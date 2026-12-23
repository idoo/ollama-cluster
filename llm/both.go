package llm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

// A model placed on both machines runs whole in a llama-server here and
// whole in a native runner on the cluster worker. Each request goes to the
// side that will finish it sooner; the scheduler sees one runner. This
// machine is the side that decides: its failure is the failure of the load,
// while the worker side only adds speed and is started again in the
// background when it fails.

// The worker side is tried again after bothRetryFirst, doubling up to
// bothRetryMax; a side without a speed is calibrated again every
// bothRetryFirst. Tests shorten them.
var (
	bothRetryFirst = 30 * time.Second
	bothRetryMax   = 5 * time.Minute
)

// Each side is calibrated by one short greedy generation alone, on both
// sides at once, before the composite reports that it runs, and a worker
// side that was started again before it is offered to the queue. A side
// whose calibration failed gets a speed from its first finished request.
const (
	bothCalibrationPrompt  = "Count from one to twenty in words, separated by commas: one, two,"
	bothCalibrationTokens  = 24
	bothCalibrationTimeout = 2 * time.Minute
)

// bothLoadedExponent derives the per-stream speed with all N slots busy from
// the speed alone until requests on a full side measured it: alone * N^-0.35.
// Measured with N = 16 the ratio was 0.38-0.39 on an M5 Max and 0.32-0.35 on
// an M1 Max.
const bothLoadedExponent = -0.35

// bothSpeedWeight is the weight of the newest request in the moving average
// of a side's decode speed.
const bothSpeedWeight = 0.3

const (
	bothLocal = iota
	bothRemote
)

var bothSideNames = [2]string{"this machine", "cluster worker"}

type bothRunner struct {
	local      LlamaServer
	localGPUs  []ml.DeviceInfo
	remoteGPUs []ml.DeviceInfo
	// startRemote makes and starts a new worker side; Load is called on it
	// afterwards.
	startRemote func() (LlamaServer, error)

	ctx    context.Context // ends with Close; bounds the retries
	cancel context.CancelFunc

	mu          sync.Mutex
	remote      LlamaServer // nil while the worker side is down
	retrying    bool
	loaded      bool // Load succeeded, so a new worker side is loaded before it serves
	systemInfo  ml.SystemInfo
	requireFull bool
	inflight    [2]int
	// The decode speed of one stream on a side depends on how many run:
	// speedAlone is one stream alone, speedLoaded the speed per stream with
	// all N slots busy. A side is measured when it has both.
	speedAlone, speedLoaded [2]float64
	hasAlone, hasLoaded     [2]bool
	starts                  [2]uint64 // requests started on each side, to tell one that ran alone
	parallel                int       // the parallel limit each side was started with
	retryDelay              time.Duration
	nextRetry               time.Time // when the worker side, down, is started again
	// the delays, copied at construction so a background loop still
	// running after Close reads nothing shared
	retryFirst, retryMax time.Duration

	wake     chan struct{} // tells the background loop that a side went down
	maintain sync.Once     // starts the background loop after the first load
	queue    []*bothWaiter // requests waiting for a free slot, oldest first

	// Every request given to the slower side is a bet on speed estimates of
	// a machine whose speed changes with its other work. A request that has
	// passed nothing on yet may run a second time on the other side when a
	// slot there is free; the first run with something to pass on wins and
	// the other is cancelled.
	running []*bothReq    // requests with a run, oldest first
	seconds [2][]*bothRun // second runs by side, oldest first
	hedges  bothHedges
	overdue *time.Timer // runs schedule when a run passes its estimated finish
	hedge   bool        // second runs on; tests of the hand-out rule alone turn them off
	backlog [2]float64  // uncached prompt tokens of runs without output yet, per side

	// Sustained demand: a time-weighted moving average of the requests in
	// the composite (waiting and running, second runs not counted). Once it
	// reaches 1.1 × N, more callers keep coming than the better side has
	// slots, and the other side takes waiting requests without the
	// one-request comparison (see assignWaiting); below N it ends.
	demandAvg   float64
	demandCount float64   // the count since demandAt
	demandAt    time.Time // last update; zero before the first
	sustained   bool
	now         func() time.Time // the clock of the average and of second runs; tests replace it
	// freeAt holds per side when each of its free slots became free, oldest
	// first; gap is the average time a slot stood free before a request
	// that came after took it, the gap of the flow. Under sustained demand
	// a second run takes a slot only after it has stood free twice that; a
	// free slot without a moment was never used and is open.
	freeAt    [2][]time.Time
	gap       [2]float64
	hasGap    [2]bool
	overdueAt time.Time                      // when the overdue timer fires; zero when not armed
	launch    func(req *bothReq, r *bothRun) // starts a second run; nil: its own goroutine (tests replace it)
	closed    bool                           // Close ran: every request fails at once

	// remoteFits reports whether the worker has the free memory for a new
	// worker side of vram bytes; nil (tests) is always yes.
	remoteFits func(vram uint64) bool
	// lastRemote is what the worker side held when it was last up, reported
	// for the worker's devices while it is started again so the scheduler
	// does not see that memory as free.
	lastRemote struct {
		known       bool
		total, vram uint64
		byGPU       map[ml.DeviceID]uint64
	}

	// llama-server keeps the processed prompt of each slot, so a request
	// that continues an earlier prompt costs only its new part on the side
	// that served the earlier one, and all of it on the other side.
	prompts        [2][]string // prompts of the last requests each side served, at most N
	promptSpeed    [2]float64  // prompt tokens per second, from finished requests
	hasPromptSpeed [2]bool
	bytesPerToken  [2]float64 // learned from finished requests; bothBytesPerToken until then
	outAvg         float64    // moving average of the output tokens of finished requests
	hasOut         bool

	// for cluster.RecordSpeeds after the start-up calibration; tests leave
	// workerName empty, which records nothing
	workerName, modelName string
	speedsRecorded        bool
}

// Without measurements a prompt is taken as 4 bytes per token and an answer
// as 256 tokens; prompts that processed fewer tokens than
// bothPromptSampleMin say nothing about the speed of prompt processing.
const (
	bothBytesPerToken   = 4
	bothDefaultOutput   = 256
	bothPromptSampleMin = 64
)

// Second runs: prompt processing is taken as bothPromptPrior times the
// decode speed alone for a side whose calibration measured no prompt speed;
// a first run's pace counts after bothPaceMin responses or bothPaceTime of
// output; a second run starts when its estimate is below bothSecondFactor
// of the first run's remaining time (the factor a simulation of wrong
// estimates found best).
const (
	bothPromptPrior  = 25
	bothPaceMin      = 8
	bothPaceTime     = 500 * time.Millisecond
	bothSecondFactor = 0.75
	// bothSecondGrace is how long a slot stays free under sustained demand
	// before a second run may take it: longer than a caller takes to ask
	// again after its answer, short against a request.
	bothSecondGrace = 250 * time.Millisecond
)

// bothRecordSpeeds stores the speeds measured at a load; tests replace it.
var bothRecordSpeeds = cluster.RecordSpeeds

// bothPlainRunner starts the runner of this machine alone when the model
// gets no composite; tests replace it.
var bothPlainRunner = NewLlamaServerRunner

// newBothServer builds the composite, or the plain runner of this machine
// when the worker cannot run the model itself or it is an embedding model.
func newBothServer(gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters, projectors []string, opts api.Options, numParallel int, kvct string, config LlamaServerConfig) (LlamaServer, error) {
	localGPUs, remoteGPUs := cluster.SplitDevices(gpus)
	// the sides are plain runners: neither builds a composite again nor
	// joins the other machine over RPC
	inner := opts
	inner.ClusterBoth = nil
	off := false
	inner.ClusterTensor = &off

	// the composite measures sides by generating, which an embedding
	// llama-server refuses, so it could never pick a side
	if f.KV().Has("pooling_type") {
		slog.Warn("embedding model placed on both machines runs on this machine only: the sides of a model on both machines are measured by generating text, which an embedding model does not do", "model", modelPath)
		return bothPlainRunner(localGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
	}
	worker := nativeWorker(remoteGPUs, inner)
	if worker == nil {
		slog.Warn("model placed on both machines runs on this machine only: the cluster worker cannot run it itself (an old worker build, OLLAMA_CLUSTER_NATIVE=0 or the worker does not answer)", "model", modelPath)
		return bothPlainRunner(localGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
	}
	modelName := config.ModelName
	if modelName == "" {
		modelName = filepath.Base(modelPath)
	}

	startRemote := func() (LlamaServer, error) {
		// asked first, so a worker that lost its runners feature never
		// gets a llama-server of this machine joining it over RPC
		if nativeWorker(remoteGPUs, inner) == nil {
			return nil, errors.New("the cluster worker does not run models itself now")
		}
		s, err := NewLlamaServerRunner(remoteGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
		if err != nil {
			return nil, err
		}
		// the feature may have gone between the check and the start
		if n, ok := any(s).(interface{ ClusterNative() bool }); !ok || !n.ClusterNative() {
			_ = s.Close()
			return nil, errors.New("the cluster worker no longer runs models itself")
		}
		return s, nil
	}
	remoteFits := func(vram uint64) bool {
		w := nativeWorker(remoteGPUs, inner)
		if w == nil {
			return false
		}
		ctx, cancel := context.WithTimeout(context.Background(), nativeWorkerProbe)
		defer cancel()
		st := cluster.CheckWorker(ctx, *w).Status
		if st == nil {
			return false
		}
		var free uint64
		for _, d := range st.Devices {
			free += d.FreeMemory
		}
		return free >= vram
	}

	var (
		wg        sync.WaitGroup
		remote    LlamaServer
		remoteErr error
	)
	wg.Add(1)
	go func() {
		defer wg.Done()
		remote, remoteErr = startRemote()
	}()
	local, err := NewLlamaServerRunner(localGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
	wg.Wait()
	if err != nil {
		if remote != nil {
			_ = remote.Close()
		}
		return nil, err
	}
	b := newBothRunner(local, remote, localGPUs, remoteGPUs, numParallel, startRemote)
	b.remoteFits = remoteFits
	b.workerName, b.modelName = worker.Name, modelName
	if remoteErr != nil {
		b.remoteDown(nil, fmt.Errorf("starting it: %w", remoteErr))
	}
	return b, nil
}

func newBothRunner(local, remote LlamaServer, localGPUs, remoteGPUs []ml.DeviceInfo, numParallel int, startRemote func() (LlamaServer, error)) *bothRunner {
	ctx, cancel := context.WithCancel(context.Background())
	return &bothRunner{
		local:       local,
		remote:      remote,
		localGPUs:   localGPUs,
		remoteGPUs:  remoteGPUs,
		startRemote: startRemote,
		ctx:         ctx,
		cancel:      cancel,
		parallel:    max(numParallel, 1),
		retryFirst:  bothRetryFirst,
		retryMax:    bothRetryMax,
		retryDelay:  bothRetryFirst,
		wake:        make(chan struct{}, 1),
		hedge:       true,
		now:         time.Now,
	}
}

// ClusterBoth reports whether the worker side serves or is being started
// again.
func (b *bothRunner) ClusterBoth() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.remote != nil || b.retrying
}

// ClusterNative is false: the composite also runs on this machine.
func (b *bothRunner) ClusterNative() bool { return false }

// remoteDown closes the worker side that failed; the background loop starts
// it again. A failure reported for a side that has been replaced since
// changes nothing, so it can never close the healthy replacement; failed
// nil means the current side. Called with b.mu not held.
func (b *bothRunner) remoteDown(failed LlamaServer, why error) {
	b.mu.Lock()
	r := b.remote
	if failed != nil && failed != r {
		b.mu.Unlock()
		return
	}
	if r != nil {
		b.rememberRemote(r)
	}
	b.remote = nil
	b.forget(bothRemote)
	b.cancelRuns(func(r *bothRun) bool { return r.a.side == bothRemote })
	if !b.retrying && b.ctx.Err() == nil {
		b.retrying = true
		b.nextRetry = time.Now().Add(b.retryDelay)
	}
	// what waits goes to this machine now
	b.schedule()
	b.mu.Unlock()
	slog.Warn("model on both machines serves from this machine only: the cluster worker side failed; trying it again in the background", "error", why)
	if r != nil {
		_ = r.Close()
	}
	select {
	case b.wake <- struct{}{}:
	default:
	}
}

// rememberRemote keeps the memory a worker side holds, for the time it is
// started again. Called with b.mu held; the side's methods do not take it.
func (b *bothRunner) rememberRemote(r LlamaServer) {
	total, vram := r.MemorySize()
	byGPU := make(map[ml.DeviceID]uint64, len(b.remoteGPUs))
	for _, g := range b.remoteGPUs {
		byGPU[g.DeviceID] = r.VRAMByGPU(g.DeviceID)
	}
	if total == 0 && vram == 0 {
		return
	}
	b.lastRemote.known = true
	b.lastRemote.total, b.lastRemote.vram, b.lastRemote.byGPU = total, vram, byGPU
}

// pendingRemote is what a worker side being started holds: its last known
// size, or for the first start what this machine's side holds, all on the
// worker's first device as a native runner reports it. ok is false when no
// worker side is being started. Called with b.mu held.
func (b *bothRunner) pendingRemote() (total, vram uint64, byGPU map[ml.DeviceID]uint64, ok bool) {
	if b.remote != nil || !b.retrying || b.closed {
		return 0, 0, nil, false
	}
	if b.lastRemote.known {
		return b.lastRemote.total, b.lastRemote.vram, b.lastRemote.byGPU, true
	}
	total, vram = b.local.MemorySize()
	byGPU = map[ml.DeviceID]uint64{}
	if len(b.remoteGPUs) > 0 {
		byGPU[b.remoteGPUs[0].DeviceID] = vram
	}
	return total, vram, byGPU, true
}

// startMaintain starts the one background loop of the composite once the
// sides are loaded.
func (b *bothRunner) startMaintain() {
	b.maintain.Do(func() { go b.maintainLoop() })
}

// maintainLoop starts a worker side that went down again, until the
// composite is closed.
func (b *bothRunner) maintainLoop() {
	for {
		b.mu.Lock()
		down := b.remote == nil && b.retrying
		next := b.nextRetry
		b.mu.Unlock()
		var tick <-chan time.Time
		if down {
			tick = time.After(max(time.Until(next), 0))
		}
		select {
		case <-b.ctx.Done():
			b.mu.Lock()
			b.retrying = false
			b.mu.Unlock()
			return
		case <-b.wake:
		case <-tick:
		}

		b.mu.Lock()
		due := b.remote == nil && b.retrying && !time.Now().Before(b.nextRetry)
		b.mu.Unlock()
		if due {
			b.restartRemote()
		}
	}
}

// restartRemote starts and loads a new worker side; a failure doubles the
// wait before the next try.
func (b *bothRunner) restartRemote() {
	// the memory may have gone to another model meanwhile
	b.mu.Lock()
	_, need, _, _ := b.pendingRemote()
	b.mu.Unlock()
	if b.remoteFits != nil && !b.remoteFits(need) {
		b.mu.Lock()
		b.nextRetry = time.Now().Add(b.retryDelay)
		b.mu.Unlock()
		slog.Info("the cluster worker has no room for the worker side of a model on both machines now; trying again later", "need", need)
		return
	}
	r, err := b.startRemote()
	if err == nil {
		b.mu.Lock()
		loaded, sys, full := b.loaded, b.systemInfo, b.requireFull
		b.mu.Unlock()
		if loaded {
			if _, err = r.Load(b.ctx, sys, b.remoteGPUs, full); err != nil {
				_ = r.Close()
			}
		}
	}
	b.mu.Lock()
	if err != nil {
		b.retryDelay = min(2*b.retryDelay, b.retryMax)
		b.nextRetry = time.Now().Add(b.retryDelay)
		delay := b.retryDelay
		b.mu.Unlock()
		slog.Warn("starting the cluster worker side of a model on both machines again", "error", err, "next", delay)
		return
	}
	if b.ctx.Err() != nil {
		b.mu.Unlock()
		_ = r.Close()
		return
	}
	b.mu.Unlock()
	// calibrated before it is offered to the queue
	cal, calErr := b.measureAlone(r)
	b.mu.Lock()
	if b.ctx.Err() != nil {
		b.mu.Unlock()
		_ = r.Close()
		return
	}
	b.remote, b.retrying = r, false
	b.forget(bothRemote)
	b.retryDelay = b.retryFirst
	if calErr == nil {
		b.recordCalibration(bothRemote, cal)
	}
	b.schedule()
	b.mu.Unlock()
	slog.Info("the cluster worker side of a model on both machines serves again")
}

// bothCalibration is what one calibration measured: the decode speed alone
// and, when the prompt was processed in a measurable time, the prompt speed.
type bothCalibration struct {
	decode, prompt float64
}

// bothCalibrationSeq makes every calibration prompt new, so that no slot's
// cache shortens its processing.
var bothCalibrationSeq atomic.Uint64

// bothCalibrationFiller pads the calibration prompt: prompt speed measured
// on a few tokens is mostly fixed cost.
const bothCalibrationFiller = "The quick brown fox jumps over the lazy dog near the quiet river bank. "

// bothCalibrationPromptTokens is the prompt length a calibration aims for;
// a model with a small context gets a quarter of it at most.
const bothCalibrationPromptTokens = 300

// calibrationPrompt is about tokens long: a line no cache has seen, filler,
// then the instruction whose answer is timed.
func calibrationPrompt(tokens int) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Calibration %d at %d.\n", bothCalibrationSeq.Add(1), time.Now().UnixNano())
	for sb.Len()+len(bothCalibrationPrompt) < tokens*bothBytesPerToken {
		sb.WriteString(bothCalibrationFiller)
	}
	sb.WriteString("\n")
	sb.WriteString(bothCalibrationPrompt)
	return sb.String()
}

// measureAlone is one greedy generation on a side with nothing else
// running, through the path requests take, after a prompt of about 300
// tokens no cache holds. It measures the decode speed alone and the prompt
// speed. Nobody sees its output.
func (b *bothRunner) measureAlone(s LlamaServer) (bothCalibration, error) {
	ctx, cancel := context.WithTimeout(b.ctx, bothCalibrationTimeout)
	defer cancel()
	opts := api.DefaultOptions()
	opts.NumPredict = bothCalibrationTokens
	opts.Temperature = 0
	opts.TopK = 1
	tokens := bothCalibrationPromptTokens
	if n := s.ContextLength(); n > 0 {
		tokens = min(tokens, n/4)
	}
	var r CompletionResponse
	err := s.Completion(ctx, CompletionRequest{Prompt: calibrationPrompt(tokens), Options: &opts}, func(resp CompletionResponse) {
		if resp.Done {
			r = resp
		}
	})
	if err == nil && (r.EvalCount < bothCalibrationTokens || r.EvalDuration <= 0) {
		err = fmt.Errorf("%d tokens are too few to measure", r.EvalCount)
	}
	if err != nil {
		return bothCalibration{}, err
	}
	cal := bothCalibration{decode: float64(r.EvalCount) / r.EvalDuration.Seconds()}
	processed := r.PromptEvalCount
	if r.PromptEvalCachedCount != nil {
		processed = max(processed-*r.PromptEvalCachedCount, 0)
	}
	if processed > 0 && r.PromptEvalDuration > 0 {
		cal.prompt = float64(processed) / r.PromptEvalDuration.Seconds()
	}
	return cal, nil
}

// recordCalibration takes a calibration's speeds as the side's first ones.
// Called with b.mu held.
func (b *bothRunner) recordCalibration(side int, cal bothCalibration) {
	if cal.prompt > 0 {
		if !b.hasPromptSpeed[side] {
			slog.Info(fmt.Sprintf("model on both machines: %s processes prompts at %.0f tok/s", bothSideNames[side], cal.prompt))
		}
		b.promptSpeed[side] = blend(b.promptSpeed[side], cal.prompt, b.hasPromptSpeed[side])
		b.hasPromptSpeed[side] = true
	}
	b.recordSpeed(side, false, cal.decode)
}

// calibrate measures the sides that have no speed yet, both at once, before
// the composite reports that it runs. A failure leaves the side without a
// speed and does not fail the load.
func (b *bothRunner) calibrate() {
	b.mu.Lock()
	servers := [2]LlamaServer{b.local, b.remote}
	need := [2]bool{!b.measured(bothLocal), servers[bothRemote] != nil && !b.measured(bothRemote)}
	b.mu.Unlock()
	var wg sync.WaitGroup
	for side, s := range servers {
		if !need[side] {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			cal, err := b.measureAlone(s)
			if err != nil {
				slog.Warn("model on both machines: measuring "+bothSideNames[side]+" failed; it gets a speed from its first request", "error", err)
				return
			}
			b.mu.Lock()
			defer b.mu.Unlock()
			// the worker side may have been replaced meanwhile
			if (side == bothLocal && s == b.local) || (side == bothRemote && s == b.remote) {
				b.recordCalibration(side, cal)
			}
		}()
	}
	wg.Wait()
}

// aliveRemote is the worker side when it is up; one that exited is marked
// down.
func (b *bothRunner) aliveRemote() LlamaServer {
	b.mu.Lock()
	r := b.remote
	b.mu.Unlock()
	if r != nil && r.HasExited() {
		b.remoteDown(r, errors.New("its runner exited"))
		return nil
	}
	return r
}

// both runs fn on this machine and on the worker side at once. The worker
// side failing only marks it down.
func (b *bothRunner) both(fn func(s LlamaServer, gpus []ml.DeviceInfo) error) error {
	b.mu.Lock()
	r := b.remote
	b.mu.Unlock()
	var remoteErr error
	var wg sync.WaitGroup
	if r != nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			remoteErr = fn(r, b.remoteGPUs)
		}()
	}
	err := fn(b.local, b.localGPUs)
	wg.Wait()
	if r != nil && remoteErr != nil {
		b.remoteDown(r, remoteErr)
	}
	return err
}

func (b *bothRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	var localIDs, remoteIDs []ml.DeviceID
	var mu sync.Mutex
	err := b.both(func(s LlamaServer, devs []ml.DeviceInfo) error {
		ids, err := s.Load(ctx, systemInfo, devs, requireFull)
		mu.Lock()
		defer mu.Unlock()
		if s == b.local {
			localIDs = ids
		} else if err == nil {
			remoteIDs = ids
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	b.mu.Lock()
	b.loaded, b.systemInfo, b.requireFull = true, systemInfo, requireFull
	b.mu.Unlock()
	b.calibrate()
	b.recordClusterSpeeds()
	b.startMaintain()
	return slices.Concat(localIDs, remoteIDs), nil
}

// recordClusterSpeeds stores the start-up speeds of both sides once per
// load, so the cluster can compare the machines for this model later.
func (b *bothRunner) recordClusterSpeeds() {
	b.mu.Lock()
	if b.speedsRecorded || b.workerName == "" || !b.measured(bothLocal) || !b.measured(bothRemote) {
		b.mu.Unlock()
		return
	}
	b.speedsRecorded = true
	worker, model := b.workerName, b.modelName
	here, there := b.speedAlone[bothLocal], b.speedAlone[bothRemote]
	b.mu.Unlock()
	if err := bothRecordSpeeds(worker, model, cluster.Speed{Gen: here}, cluster.Speed{Gen: there}); err != nil {
		slog.Debug("recording the speeds of a model on both machines", "error", err)
	}
}

func (b *bothRunner) WaitUntilRunning(ctx context.Context) error {
	if err := b.both(func(s LlamaServer, _ []ml.DeviceInfo) error { return s.WaitUntilRunning(ctx) }); err != nil {
		return err
	}
	b.calibrate()
	b.recordClusterSpeeds()
	b.startMaintain()
	return nil
}

func (b *bothRunner) Ping(ctx context.Context) error { return b.local.Ping(ctx) }

// bothWaiter is a request in the composite's queue. It is given a side only
// when that side has a free slot, so nothing waits inside a side, where it
// could no longer move to the other one.
type bothWaiter struct {
	ch         chan bothAssignment // receives the side once; buffered
	pin        int                 // the only side it may run on; -1 any
	prompt     string              // what a side may have cached of it
	numPredict int                 // the request's cap on its answer; 0 none
	arrived    time.Time           // when the request first came, kept across retries
}

type bothAssignment struct {
	side int
	s    LlamaServer // nil: the request fails with err
	err  error
	// what decides which speed the request's decode rate feeds
	seq        uint64 // starts on the side after it started
	aloneStart bool   // nothing else ran on the side at its start
	fullStart  bool   // the side ran N with it at its start
	// what tells the bytes per token of its prompt
	prompt      string
	cachedBytes int      // of prompt, cached on the side when it started
	job         *bothJob // its prompt in the side's backlog until it has output
}

// bothJob is the uncached prompt of a run in its side's prompt backlog. A
// side processes the prompts of its slots one after another, so a prompt is
// ready only after those ahead of it; a run leaves the backlog with its
// first output or its end.
type bothJob struct {
	side    int
	tokens  float64
	cleared bool
}

// bothMetrics is what a finished request reports about itself.
type bothMetrics struct {
	evalCount      int
	evalDuration   time.Duration
	promptCount    int  // prompt tokens in all, as llama_server.go reports them: cached plus processed
	promptCached   *int // of those, taken from the slot's cache, when reported
	promptDuration time.Duration
}

var (
	errBothNoSide   = errors.New("model on both machines: no side is running")
	errBothUnloaded = errors.New("model on both machines was unloaded")
)

// sideEnded reports whether a side's runner has ended. For a process of
// this machine that is any end, a signal included, which an exit code does
// not show.
func sideEnded(s LlamaServer) bool {
	if r, ok := s.(*llamaServerRunner); ok && r.remote == nil && r.done != nil {
		select {
		case <-r.done:
			return true
		default:
		}
	}
	return s.HasExited()
}

// measured reports whether the side has a speed. Called with b.mu held.
func (b *bothRunner) measured(side int) bool {
	return b.hasAlone[side]
}

// loadedSpeed is the per-stream speed of a side with all N slots busy:
// measured on a full side, else derived from its speed alone. Called with
// b.mu held.
func (b *bothRunner) loadedSpeed(side int) float64 {
	if b.hasLoaded[side] {
		return b.speedLoaded[side]
	}
	return b.speedAlone[side] * math.Pow(float64(b.parallel), bothLoadedExponent)
}

// forget drops the speeds, the cached prompts and the free-slot moments
// and gap of a side, for a worker side that is new. Called with b.mu held.
func (b *bothRunner) forget(side int) {
	b.hasAlone[side], b.hasLoaded[side] = false, false
	b.hasPromptSpeed[side] = false
	b.prompts[side] = nil
	b.freeAt[side] = nil
	b.gap[side], b.hasGap[side] = 0, false
}

// commonPrefix is the length in bytes of the common start of a and b.
func commonPrefix(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// cachedBytes is how much of prompt a side still has processed in one of
// its slots: the longest common prefix with the prompts it served last.
// Called with b.mu held.
func (b *bothRunner) cachedBytes(side int, prompt string) int {
	best := 0
	for _, p := range b.prompts[side] {
		best = max(best, commonPrefix(p, prompt))
	}
	return best
}

// promptCost is when a request's prompt would be ready on a side: the
// uncached prompts of the runs there without output yet, then its own
// uncached part, at the side's prompt speed. Nothing while the side has no
// speed at all. Called with b.mu held.
func (b *bothRunner) promptCost(side int, w *bothWaiter) float64 {
	return b.promptReady(side, w.prompt)
}

func (b *bothRunner) promptReady(side int, prompt string) float64 {
	speed := b.promptSpeedOf(side)
	if speed <= 0 {
		return 0
	}
	return (b.backlog[side] + b.uncached(side, prompt)) / speed
}

// promptCostOf is the time for a request's own uncached prompt on a side,
// without what is ahead of it. Called with b.mu held.
func (b *bothRunner) promptCostOf(side int, prompt string) float64 {
	speed := b.promptSpeedOf(side)
	if speed <= 0 {
		return 0
	}
	return b.uncached(side, prompt) / speed
}

// promptSpeedOf is a side's prompt speed in tokens per second, 0 without
// any estimate. Called with b.mu held.
func (b *bothRunner) promptSpeedOf(side int) float64 {
	if b.hasPromptSpeed[side] {
		return b.promptSpeed[side]
	}
	// A side whose calibration measured no prompt speed gets a prior: for a
	// 0.5B model prompts ran 34-46 times faster than decoding alone (41-67
	// with 512-token prompts); 25 errs on the slow side. Counting prompts as
	// free made long prompts look cheap everywhere.
	if b.hasAlone[side] {
		return bothPromptPrior * b.speedAlone[side]
	}
	return 0
}

// uncached is the part of a prompt a side has not processed, in tokens.
// Called with b.mu held.
func (b *bothRunner) uncached(side int, prompt string) float64 {
	if prompt == "" {
		return 0
	}
	return b.tokensOf(side, len(prompt)-b.cachedBytes(side, prompt))
}

// tokensOf turns prompt bytes into tokens. Called with b.mu held.
func (b *bothRunner) tokensOf(side, bytes int) float64 {
	bpt := b.bytesPerToken[side]
	if bpt <= 0 {
		bpt = bothBytesPerToken
	}
	return float64(bytes) / bpt
}

// output is the expected number of tokens of a request's answer: what this
// model answered on average, capped by the request's num_predict. Called
// with b.mu held.
func (b *bothRunner) output(w *bothWaiter) float64 {
	if w == nil {
		return b.outputOf(0)
	}
	return b.outputOf(w.numPredict)
}

func (b *bothRunner) outputOf(numPredict int) float64 {
	o := float64(bothDefaultOutput)
	if b.hasOut {
		o = b.outAvg
	}
	if numPredict > 0 {
		o = min(o, float64(numPredict))
	}
	return o
}

// est is the decode speed one more stream would get on a side that runs c:
// alone for the first, loaded for the Nth and beyond, and in between a
// geometric interpolation in the log of the stream count, which follows
// how per-stream speed falls as a batch grows. Called with b.mu held.
func (b *bothRunner) est(side, c int) float64 {
	alone, loaded := b.speedAlone[side], b.loadedSpeed(side)
	k := c + 1
	switch {
	case k <= 1:
		return alone
	case k >= b.parallel:
		return loaded
	}
	return alone * math.Pow(loaded/alone, math.Log(float64(k))/math.Log(float64(b.parallel)))
}

// next is what the next stream would get on a side: est with a free slot,
// loaded when the side is full. Called with b.mu held.
func (b *bothRunner) next(side int) float64 {
	if b.inflight[side] >= b.parallel {
		return b.loadedSpeed(side)
	}
	return b.est(side, b.inflight[side])
}

// assign gives a waiting request to a side. Called with b.mu held.
func (b *bothRunner) assign(w *bothWaiter, side int) {
	b.inflight[side]++
	if len(b.freeAt[side]) > 0 {
		// the time this slot stood free is a sample of the flow's gap, when
		// the request came after the slot became free; a slot a waiting
		// request took at once says nothing about it, and such zeros would
		// pull the average below the gaps callers leave. A sample is bounded
		// like the grace it feeds: a pause of the flow is no gap.
		freed := b.freeAt[side][0]
		b.freeAt[side] = b.freeAt[side][1:]
		if w.arrived.After(freed) {
			g := min(b.now().Sub(freed).Seconds(), bothGapMax)
			if b.hasGap[side] {
				g = 0.8*b.gap[side] + 0.2*g
			}
			b.gap[side], b.hasGap[side] = g, true
		}
	}
	b.starts[side]++
	s := b.local
	if side == bothRemote {
		s = b.remote
	}
	cached := 0
	if w.prompt != "" {
		// the prompt is remembered for the side when its run wins
		cached = b.cachedBytes(side, w.prompt)
	}
	w.ch <- bothAssignment{
		side: side, s: s, seq: b.starts[side],
		aloneStart: b.inflight[side] == 1, fullStart: b.inflight[side] >= b.parallel,
		prompt: w.prompt, cachedBytes: cached, job: b.newJob(side, w.prompt, cached),
	}
}

// newJob puts the uncached part of a prompt into a side's backlog. Called
// with b.mu held.
func (b *bothRunner) newJob(side int, prompt string, cached int) *bothJob {
	j := &bothJob{side: side, tokens: b.tokensOf(side, len(prompt)-cached)}
	b.backlog[side] += j.tokens
	return j
}

// clearJob takes a run's prompt out of its side's backlog, once. Called
// with b.mu held.
func (b *bothRunner) clearJob(j *bothJob) {
	if j == nil || j.cleared {
		return
	}
	j.cleared = true
	b.backlog[j.side] = max(b.backlog[j.side]-j.tokens, 0)
}

// schedule gives waiting requests to sides with a free slot. Called with
// b.mu held whenever a request arrives or finishes and whenever a side
// comes up, goes down or gets its speeds.
//
// The better side is the one whose next stream would be faster (est with a
// free slot, loaded when full; the worker on a tie); with a free slot it
// takes the head of the queue. Otherwise the other side takes the tail when
// the tail would finish there sooner than by waiting for the better side:
// 1/loaded_other < (p/N + 1.5)/loaded_better, p the requests waiting ahead
// of it; the 1.5 is the half round the better side needs on average for
// what it runs now plus the tail's own round. The tail is judged by the
// other side's speed when full, not by that of one more stream now: the
// streams added after it slow it down, and a tail must still be worth it
// after the side has filled up. In real runs tails judged by the speed of
// the moment finished after the worker had drained the queue. One side up,
// or only one measured,
// serves the queue in order.
//
// A request pinned to a side, one that failed on the worker without output,
// runs only there, before the others.
func (b *bothRunner) schedule() {
	fail := func(err error) {
		for _, w := range b.queue {
			w.ch <- bothAssignment{side: -1, err: err}
		}
		b.queue = nil
	}
	if b.closed {
		fail(errBothUnloaded)
		return
	}
	b.updateDemand()
	localUp := !sideEnded(b.local)
	remoteUp := b.remote != nil
	up := [2]bool{localUp, remoteUp}
	if !localUp && !remoteUp {
		fail(errBothNoSide)
		return
	}
	// pinned requests first: their side or nothing
	for i := 0; i < len(b.queue); {
		w := b.queue[i]
		switch {
		case w.pin < 0:
			i++
		case !up[w.pin]:
			b.queue = slices.Delete(b.queue, i, i+1)
			w.ch <- bothAssignment{side: -1, err: errBothNoSide}
		case b.room(w.pin):
			if b.inflight[w.pin] >= b.parallel && !b.preemptSecond(w.pin, b.preemptAge(w.arrived)) {
				i++
				continue
			}
			b.queue = slices.Delete(b.queue, i, i+1)
			b.assign(w, w.pin)
		default:
			i++
		}
	}
	b.trimFree()
	if b.hedge && !b.sustained {
		// A free slot serves the older of the oldest waiting request and the
		// oldest run that qualifies for a second run, in the order a single
		// fast machine would have served them. Under sustained demand the
		// waiting requests come first: a second run there would take the
		// slot of the caller who asks again in a moment.
		var oldest time.Time
		for _, w := range b.queue {
			if w.pin < 0 {
				oldest = w.arrived
				break
			}
		}
		if !oldest.IsZero() {
			b.startSeconds(up, oldest)
		}
	}
	b.assignWaiting(localUp, remoteUp)
	if b.hedge {
		b.startSeconds(up, time.Time{})
	}
	b.trimFree()
}

// slotFreed notes that a slot of side became free. Called with b.mu held.
func (b *bothRunner) slotFreed(side int) {
	b.freeAt[side] = append(b.freeAt[side], b.now())
}

// trimFree keeps no more free moments than a side has free slots, the
// oldest dropped first. Called with b.mu held.
func (b *bothRunner) trimFree() {
	for side := range b.freeAt {
		if over := len(b.freeAt[side]) - max(b.parallel-b.inflight[side], 0); over > 0 {
			b.freeAt[side] = b.freeAt[side][over:]
		}
	}
}

// bothGapMax bounds a gap sample and the grace time, in seconds.
const bothGapMax = 5.0

// secondGrace is how long the oldest free slot of a side must have stood
// free before a second run takes it under sustained demand: twice the gap
// of the flow, 0.25 s to 5 s. Called with b.mu held.
func (b *bothRunner) secondGrace(side int) time.Duration {
	g := bothSecondGrace.Seconds()
	if b.hasGap[side] {
		g = min(max(2*b.gap[side], g), bothGapMax)
	}
	return time.Duration(g * float64(time.Second))
}

// preemptAge is the age a waiting request needs to take a second run's
// slot: younger than the request of that second run, except under
// sustained demand, where every waiting request comes first. Called with
// b.mu held.
func (b *bothRunner) preemptAge(arrived time.Time) time.Time {
	if b.sustained {
		return time.Time{}
	}
	return arrived
}

// room reports whether a side has a slot for a waiting request: a slot that
// is free or held by a second run, which gives it up for real work. Called
// with b.mu held.
func (b *bothRunner) room(side int) bool {
	return b.inflight[side]-len(b.seconds[side]) < b.parallel
}

// assignWaiting hands waiting requests to sides by the rules above. A
// request that would go to a full side holding second runs gets the slot of
// the newest one: real work comes first. Called with b.mu held.
func (b *bothRunner) assignWaiting(localUp, remoteUp bool) {
	free := func() []int {
		var idx []int
		for i, w := range b.queue {
			if w.pin < 0 {
				idx = append(idx, i)
			}
		}
		return idx
	}
	// take gives the request at i to side, freeing the slot of a younger
	// second run when the side is full; when none gives way it does
	// nothing and reports false
	take := func(i, side int, why string, args ...any) bool {
		w := b.queue[i]
		if b.inflight[side] >= b.parallel && !b.preemptSecond(side, b.preemptAge(w.arrived)) {
			return false
		}
		b.queue = slices.Delete(b.queue, i, i+1)
		slog.Debug("model on both machines: hand-out", append([]any{"side", bothSideNames[side], "rule", why, "waiting", len(b.queue)}, args...)...)
		b.assign(w, side)
		return true
	}

	// a side without a speed is used only when the other is down, or for
	// the tail of the queue when at least N requests wait ahead of it
	only, spare := -1, -1
	switch {
	case localUp && remoteUp:
		switch {
		case b.measured(bothLocal) && b.measured(bothRemote):
		case b.measured(bothLocal):
			only, spare = bothLocal, bothRemote
		default:
			only, spare = bothRemote, bothLocal
		}
	case localUp:
		only = bothLocal
	default:
		only = bothRemote
	}
	n := float64(b.parallel)
	for {
		idx := free()
		if len(idx) == 0 {
			return
		}
		if only >= 0 {
			if b.room(only) {
				if !take(idx[0], only, "only side with a speed") {
					return
				}
				continue
			}
			if spare >= 0 && b.room(spare) && len(idx)-1 >= b.parallel {
				if !take(idx[len(idx)-1], spare, "tail to the side without a speed") {
					return
				}
				continue
			}
			return
		}
		// The head goes to the side where it would finish first: its prompt
		// after the uncached prompts ahead of it there, then its answer at
		// the speed of the next stream there (loaded when full). With short
		// prompts and nothing cached that is the side whose next stream is
		// faster.
		head := b.queue[idx[0]]
		eta := func(side int) (prompt, out float64) {
			return b.promptCost(side, head), b.output(head) / b.next(side)
		}
		lp, lo := eta(bothLocal)
		rp, ro := eta(bothRemote)
		better := bothRemote
		if lp+lo < rp+ro {
			better = bothLocal
		}
		other := 1 - better
		if b.room(better) {
			if !take(idx[0], better, "head", "here_prompt", lp, "here_output", lo, "worker_prompt", rp, "worker_output", ro) {
				return
			}
			continue
		}
		if b.room(other) && b.sustained {
			// Under sustained demand the request that moves is slower, but
			// everyone behind it is faster. The other side takes the last
			// waiting request unless reading its prompt again there would
			// take longer than writing its answer there: a shared system
			// prompt never keeps a request, a long conversation cached on
			// the better side stays where its context is. The prompt times
			// are those of the request's own uncached part, without what is
			// ahead of it; a side without a prompt speed costs nothing extra.
			moved := false
			timed := b.promptSpeedOf(other) > 0 && b.promptSpeedOf(better) > 0
			for k := len(idx) - 1; k >= 0; k-- {
				w := b.queue[idx[k]]
				extra := 0.0
				if timed {
					extra = b.promptCostOf(other, w.prompt) - b.promptCostOf(better, w.prompt)
				}
				if thereOut := b.output(w) / b.loadedSpeed(other); extra <= thereOut {
					if !take(idx[k], other, "tail, sustained demand", "average", b.demandAvg, "extra_prompt", extra, "there_output", thereOut) {
						return
					}
					moved = true
					break
				}
			}
			if moved {
				continue
			}
		}
		if b.room(other) {
			// The tail on the other side now against waiting for a slot on
			// the better one: p requests ahead take p/N rounds there, what
			// runs now half a round; a round is the prompts of a full side,
			// which it processes one after another, and an average answer.
			// Then its own prompt and answer. Speeds are those of full sides,
			// since the streams added after the tail slow it down.
			tail := b.queue[idx[len(idx)-1]]
			p := float64(len(idx) - 1)
			out := b.output(tail)
			round := b.output(nil) / b.loadedSpeed(better)
			if speed := b.promptSpeedOf(better); speed > 0 && p > 0 {
				var ahead float64
				for _, i := range idx[:len(idx)-1] {
					ahead += b.uncached(better, b.queue[i].prompt)
				}
				round += n * (ahead / p) / speed
			}
			therePrompt, thereOut := b.promptCost(other, tail), out/b.loadedSpeed(other)
			waitQueue := (p/n + 0.5) * round
			waitOwn := b.promptCostOf(better, tail.prompt) + out/b.loadedSpeed(better)
			if therePrompt+thereOut < waitQueue+waitOwn {
				if !take(idx[len(idx)-1], other, "tail", "there_prompt", therePrompt, "there_output", thereOut, "wait_queue", waitQueue, "wait_own", waitOwn) {
					return
				}
				continue
			}
		}
		return
	}
}

// demandCountNow is the number of requests in the composite: waiting, and
// running on either side as first runs. Called with b.mu held.
func (b *bothRunner) demandCountNow() float64 {
	running := b.inflight[bothLocal] + b.inflight[bothRemote] - len(b.seconds[bothLocal]) - len(b.seconds[bothRemote])
	return float64(len(b.queue) + max(running, 0))
}

// updateDemand folds the time since the last update, spent at the count of
// then, into the average, and takes the count of now for the next one. The
// time constant is two rounds of the better side (an average answer at its
// full-slot speed), 2 s to 60 s. Called with b.mu held at every arrival, end
// and departure from the queue.
func (b *bothRunner) updateDemand() {
	now := b.now()
	if !b.demandAt.IsZero() {
		tau := 2 * time.Second
		if speed := max(b.loadedSpeedIfMeasured(bothLocal), b.loadedSpeedIfMeasured(bothRemote)); speed > 0 {
			round := b.output(nil) / speed
			tau = time.Duration(min(max(2*round, 2), 60) * float64(time.Second))
		}
		if dt := now.Sub(b.demandAt); dt > 0 {
			w := 1 - math.Exp(-dt.Seconds()/tau.Seconds())
			b.demandAvg += (b.demandCount - b.demandAvg) * w
		}
	}
	b.demandAt = now
	b.demandCount = b.demandCountNow()
	n := float64(b.parallel)
	switch {
	case !b.sustained && b.demandAvg >= 1.1*n:
		b.sustained = true
		slog.Info(fmt.Sprintf("model on both machines: more requests keep coming than the faster machine has slots (%.1f on average, %d slots); the other machine now takes waiting requests too", b.demandAvg, b.parallel))
	case b.sustained && b.demandAvg < n:
		b.sustained = false
		slog.Info(fmt.Sprintf("model on both machines: demand has fallen (%.1f on average, %d slots); the other machine takes only requests it finishes sooner", b.demandAvg, b.parallel))
	}
}

// loadedSpeedIfMeasured is a side's full-slot speed, 0 without a speed.
// Called with b.mu held.
func (b *bothRunner) loadedSpeedIfMeasured(side int) float64 {
	if !b.measured(side) {
		return 0
	}
	return b.loadedSpeed(side)
}

// wait queues a request, at the head when it comes back from a side that
// is gone and pinned to a side when pin is not -1, and returns the side it
// is given. A request whose context ends while it waits leaves the queue
// with the context's error.
func (b *bothRunner) wait(ctx context.Context, head bool, pin int, prompt string, numPredict int, arrived time.Time) (bothAssignment, error) {
	w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: pin, prompt: prompt, numPredict: numPredict, arrived: arrived}
	b.mu.Lock()
	if head {
		b.queue = append([]*bothWaiter{w}, b.queue...)
	} else {
		b.queue = append(b.queue, w)
	}
	b.schedule()
	b.mu.Unlock()

	select {
	case a := <-w.ch:
		if a.s == nil {
			return bothAssignment{}, a.err
		}
		return a, nil
	case <-ctx.Done():
	}
	b.mu.Lock()
	if i := slices.Index(b.queue, w); i >= 0 {
		b.queue = slices.Delete(b.queue, i, i+1)
		// it leaves the demand with the queue
		b.updateDemand()
		b.mu.Unlock()
		return bothAssignment{}, ctx.Err()
	}
	b.mu.Unlock()
	// given a side just as the context ended: hand the slot back
	if a := <-w.ch; a.s != nil {
		b.done(a, 0, 0)
	}
	return bothAssignment{}, ctx.Err()
}

// done takes a request off its side, records its decode speed and gives
// the free slot to a waiting request. A request that ran alone from start
// to finish feeds the side's speed alone, one that ran with the side full at
// its start and at its finish feeds the loaded speed, others feed nothing.
func (b *bothRunner) done(a bothAssignment, evalCount int, evalDuration time.Duration) {
	b.finish(a, bothMetrics{evalCount: evalCount, evalDuration: evalDuration})
}

// finish is done with everything the request reported: besides the decode
// speed it feeds the side's prompt speed, its bytes per prompt token and
// the length of answers.
func (b *bothRunner) finish(a bothAssignment, m bothMetrics) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.clearJob(a.job)
	b.finishLocked(a, m, true)
	b.schedule()
}

// finishLocked records what a finished request reported; release takes it
// off its side's slots, which a second run whose slot went to a waiting
// request no longer holds. Called with b.mu held.
func (b *bothRunner) finishLocked(a bothAssignment, m bothMetrics, release bool) {
	side := a.side
	fullEnd := b.inflight[side] >= b.parallel
	// alone from start to finish: nothing ran at its start, nothing started
	// after it, nothing else runs now
	alone := a.aloneStart && a.seq == b.starts[side] && b.inflight[side] == 1
	if release {
		b.slotFreed(side)
		b.inflight[side]--
	}
	// fewer tokens than a calibration measure only the start of a stream:
	// one token alone would read as an absurd speed
	if m.evalCount >= bothCalibrationTokens && m.evalDuration > 0 {
		tps := float64(m.evalCount) / m.evalDuration.Seconds()
		switch {
		case b.parallel == 1 && alone:
			b.recordSpeed(side, false, tps)
			b.recordSpeed(side, true, tps)
		case alone:
			b.recordSpeed(side, false, tps)
		case a.fullStart && fullEnd:
			b.recordSpeed(side, true, tps)
		}
		// a side without a speed gets one from its first finished request
		if !b.hasAlone[side] {
			b.recordSpeed(side, false, tps)
		}
	}
	if m.evalCount > 0 {
		b.outAvg = blend(b.outAvg, float64(m.evalCount), b.hasOut)
		b.hasOut = true
	}
	// promptCount includes the cached tokens, which cost no time; only the
	// processed ones measure the prompt speed
	processed := m.promptCount
	if m.promptCached != nil {
		processed = max(m.promptCount-*m.promptCached, 0)
	}
	if processed >= bothPromptSampleMin && m.promptDuration > 0 {
		tps := float64(processed) / m.promptDuration.Seconds()
		if !b.hasPromptSpeed[side] {
			slog.Info(fmt.Sprintf("model on both machines: %s processes prompts at %.0f tok/s", bothSideNames[side], tps))
		}
		b.promptSpeed[side] = blend(b.promptSpeed[side], tps, b.hasPromptSpeed[side])
		b.hasPromptSpeed[side] = true
	}
	// the whole prompt in tokens; without a cached count promptCount is the
	// processed part only, the whole prompt only when nothing was cached at
	// its start
	total := m.promptCount
	if m.promptCached == nil && a.cachedBytes > 0 {
		total = 0
	}
	if len(a.prompt) > 0 && total >= bothPromptSampleMin {
		bpt := float64(len(a.prompt)) / float64(total)
		b.bytesPerToken[side] = blend(b.bytesPerToken[side], bpt, b.bytesPerToken[side] > 0)
	}
}

// blend folds a sample into a moving average; the first sample sets it.
func blend(avg, sample float64, has bool) float64 {
	if !has {
		return sample
	}
	return (1-bothSpeedWeight)*avg + bothSpeedWeight*sample
}

// recordSpeed folds a decode rate into one of the side's speeds; the first
// one sets it. Called with b.mu held.
func (b *bothRunner) recordSpeed(side int, loaded bool, tps float64) {
	speed, has := &b.speedAlone[side], &b.hasAlone[side]
	if loaded {
		speed, has = &b.speedLoaded[side], &b.hasLoaded[side]
	}
	if *has {
		*speed = (1-bothSpeedWeight)*(*speed) + bothSpeedWeight*tps
		return
	}
	*speed, *has = tps, true
	// with its speed the side may take waiting requests; the log tells at a
	// glance whether the second machine is worth it
	defer b.schedule()
	if loaded {
		slog.Info(fmt.Sprintf("model on both machines: %s generates at %.0f tok/s per stream with all %d slots busy", bothSideNames[side], tps, b.parallel))
		return
	}
	slog.Info(fmt.Sprintf("model on both machines: %s generates at %.0f tok/s", bothSideNames[side], tps))
}

// bothHedges counts second runs: started, won, and cancelled to give their
// slot to a waiting request.
type bothHedges struct {
	started, won, cancelledForWait int
	loggedWin                      bool
}

// bothReq is a request with one run or two; the first run with something to
// pass on wins.
type bothReq struct {
	ctx        context.Context
	prompt     string
	numPredict int
	// buffered: the caller reads the answer only when it is complete, so
	// each run keeps its responses and the winner's go out at its end; the
	// request can take a second run until it is done
	buffered bool
	run      func(ctx context.Context, s LlamaServer, out bothOut) (bothMetrics, error)
	deliver  func(any)
	started  time.Time // of its first run
	arrived  time.Time // when the request first came, kept across retries
	pinned   bool      // it runs only where it was pinned
	result   chan bothOutcome

	mu       sync.Mutex
	runs     []*bothRun // the live ones
	second   bool       // it had a second run
	winner   *bothRun
	finished bool
}

// bothOutcome is how a request ended: its winner's error, or the error of
// its last run when none won.
type bothOutcome struct {
	err    error
	side   int
	s      LlamaServer
	passed bool // something reached the caller
	// its last run was a second run cancelled for a waiting request after
	// its first had failed: it waits again, which is no attempt of its own
	requeue bool
}

// bothOut takes one response of a run: final for the last one, content
// when it carries output (generated text, thinking or tool calls).
type bothOut func(v any, final, content bool)

type bothRun struct {
	a        bothAssignment
	ctx      context.Context
	cancel   context.CancelFunc
	second   bool
	released atomic.Bool // its slot went to a waiting request
	buf      []any       // a buffered request's responses, kept by its own goroutine
	// what the composite sees of its pace, held back or not
	firstOut atomic.Int64 // unix nanoseconds of its first response with content; 0 before
	outputs  atomic.Int32 // responses with content
	heldWhy  string       // under b.mu: why a second run of it was last held back
}

// restartable reports whether a request may get a second run. Called with
// req.mu held.
func (r *bothReq) restartable() bool {
	return !r.finished && r.winner == nil && !r.second && !r.pinned && len(r.runs) == 1
}

// cancelRuns cancels the runs that match; their slots free when they end.
// Called with b.mu held.
func (b *bothRunner) cancelRuns(match func(*bothRun) bool) {
	for _, req := range b.running {
		req.mu.Lock()
		for _, r := range req.runs {
			if match(r) {
				r.cancel()
			}
		}
		req.mu.Unlock()
	}
}

// preemptSecond cancels the newest second run on a full side whose request
// still runs elsewhere and came after arrived, and gives its slot to a
// waiting request at once: a second run of an older request keeps its
// slot. Called with b.mu held.
func (b *bothRunner) preemptSecond(side int, arrived time.Time) bool {
	for i := len(b.seconds[side]) - 1; i >= 0; i-- {
		r := b.seconds[side][i]
		req := b.reqOf(r)
		if req == nil {
			continue
		}
		// decided and cancelled under req.mu, so that no first chunk can make
		// it the winner in between
		req.mu.Lock()
		if len(req.runs) != 2 || req.winner != nil {
			req.mu.Unlock()
			// a decided or sole run never gives its slot up: it is no second
			// run that frees room any more
			b.seconds[side] = slices.Delete(b.seconds[side], i, i+1)
			continue
		}
		if req.arrived.Before(arrived) {
			req.mu.Unlock()
			continue
		}
		r.released.Store(true)
		// its request may get a second run again later
		req.second = false
		b.clearJob(r.a.job)
		r.cancel()
		req.mu.Unlock()
		b.seconds[side] = slices.Delete(b.seconds[side], i, i+1)
		b.inflight[side]--
		b.hedges.cancelledForWait++
		slog.Debug("model on both machines: a second run gave its slot to a waiting request", "side", bothSideNames[side])
		return true
	}
	return false
}

// reqOf is the running request a run belongs to. Called with b.mu held.
func (b *bothRunner) reqOf(run *bothRun) *bothReq {
	for _, req := range b.running {
		req.mu.Lock()
		found := slices.Contains(req.runs, run)
		req.mu.Unlock()
		if found {
			return req
		}
	}
	return nil
}

// startSeconds gives free slots to second runs of the requests that have
// run longest on the other side and qualify (see secondCandidate). With
// olderThan set it starts only second runs of requests that came before
// it, ahead of the waiting requests; otherwise it also arms the timer for
// the earliest moment a held back run may qualify. Called with b.mu held.
func (b *bothRunner) startSeconds(up [2]bool, olderThan time.Time) {
	var due time.Time
	later := func(t time.Time) {
		if !t.IsZero() && (due.IsZero() || t.Before(due)) {
			due = t
		}
	}
	for _, y := range [2]int{bothRemote, bothLocal} {
		if !up[y] {
			continue
		}
		// Under sustained demand a slot goes to a second run only once it
		// has stood free for the grace time, each slot by its own moment:
		// in a flow the callers just answered ask again within the gap and
		// take the slots; when the flow stops the slots stay free and the
		// stragglers are started again. A free slot without a moment was
		// never used and is open.
		x := 1 - y
		for b.inflight[y] < b.parallel {
			if b.sustained && len(b.freeAt[y]) >= b.parallel-b.inflight[y] {
				if open := b.freeAt[y][0].Add(b.secondGrace(y)); b.now().Before(open) {
					later(open)
					break
				}
			}
			req, next := b.secondCandidate(x, y)
			later(next)
			if req == nil || (!olderThan.IsZero() && !req.arrived.Before(olderThan)) {
				break
			}
			b.startSecond(req, y)
		}
	}
	if olderThan.IsZero() {
		b.setOverdueTimer(due)
	}
}

// setOverdueTimer arms the one timer for the earliest estimated finish
// among runs that a free slot would otherwise take over; none for a zero
// time. Called with b.mu held.
func (b *bothRunner) setOverdueTimer(due time.Time) {
	if b.overdue != nil {
		b.overdue.Stop()
		b.overdue = nil
	}
	b.overdueAt = due
	if due.IsZero() || b.closed || b.launch != nil {
		// a test that starts runs itself also fires the timer itself, at
		// overdueAt on its clock
		return
	}
	b.overdue = time.AfterFunc(max(due.Sub(b.now()), 0)+time.Millisecond, func() {
		b.mu.Lock()
		defer b.mu.Unlock()
		b.schedule()
	})
}

// secondCandidate is the oldest restartable request running on x that a
// second run on y would finish sooner, judged by what the composite sees:
//   - the first run has output: its pace is known after bothPaceMin
//     responses or bothPaceTime of output, and its remaining time is the
//     expected rest of the answer at that pace; a second run starts when
//     y's estimate for the whole request is below bothSecondFactor of it;
//   - the first run has no output yet: a second run starts once it has run
//     longer than y's estimate for the whole request;
//   - y has no speed: no second run there.
//
// next is the earliest moment a held back run may qualify. Called with
// b.mu held.
func (b *bothRunner) secondCandidate(x, y int) (req *bothReq, next time.Time) {
	if !b.measured(y) {
		return nil, time.Time{}
	}
	now := b.now()
	later := func(t time.Time) {
		if next.IsZero() || t.Before(next) {
			next = t
		}
	}
	for _, r := range b.running {
		r.mu.Lock()
		ok := r.restartable() && r.runs[0].a.side == x
		var run *bothRun
		if ok {
			run = r.runs[0]
		}
		r.mu.Unlock()
		if !ok {
			continue
		}
		out := b.outputOf(r.numPredict)
		therePrompt, thereOut := b.promptReady(y, r.prompt), out/b.next(y)
		there := therePrompt + thereOut
		if first := run.firstOut.Load(); first > 0 {
			n := float64(run.outputs.Load())
			since := now.Sub(time.Unix(0, first))
			if n < bothPaceMin && since < bothPaceTime {
				b.heldBack(run, y, "pace not known yet", "outputs", n, "since", since.Seconds())
				later(time.Unix(0, first).Add(bothPaceTime))
				continue
			}
			// a run past the expected length still has some way to go
			rest := max(out-n, bothPaceMin)
			pace := (n - 1) / since.Seconds()
			if pace > 0 {
				if remaining := rest / pace; there >= bothSecondFactor*remaining {
					// held back; with no more output its pace falls, and
					// it qualifies once since reaches there*(n-1)/(f*rest)
					stall := there * (n - 1) / (bothSecondFactor * rest)
					b.heldBack(run, y, "its pace finishes sooner", "outputs", n, "pace", pace, "remaining", remaining, "there_prompt", therePrompt, "there_output", thereOut)
					later(time.Unix(0, first).Add(time.Duration(stall * float64(time.Second))))
					continue
				}
			}
			slog.Debug("model on both machines: second run", "side", bothSideNames[y], "rule", "pace", "outputs", n, "pace", pace, "rest", rest, "there_prompt", therePrompt, "there_output", thereOut, "waiting", len(b.queue))
			return r, next
		}
		running := now.Sub(r.started).Seconds()
		if running < there {
			b.heldBack(run, y, "not running longer than the estimate there", "there_prompt", therePrompt, "there_output", thereOut)
			later(r.started.Add(time.Duration(there * float64(time.Second))))
			continue
		}
		slog.Debug("model on both machines: second run", "side", bothSideNames[y], "rule", "no output", "running", running, "there_prompt", therePrompt, "there_output", thereOut, "waiting", len(b.queue))
		return r, next
	}
	return nil, next
}

// heldBack logs why a run gets no second run on y, once per run and reason.
// Called with b.mu held.
func (b *bothRunner) heldBack(run *bothRun, y int, why string, args ...any) {
	if run.heldWhy == why {
		return
	}
	run.heldWhy = why
	slog.Debug("model on both machines: second run held back", append([]any{"side", bothSideNames[y], "why", why}, args...)...)
}

// startSecond starts a second run of req on side. Its prompt is not
// remembered for the side unless it wins. Called with b.mu held.
func (b *bothRunner) startSecond(req *bothReq, side int) {
	s := b.local
	if side == bothRemote {
		s = b.remote
	}
	req.mu.Lock()
	defer req.mu.Unlock()
	// it may have been decided since it was picked
	if !req.restartable() {
		return
	}
	b.inflight[side]++
	// the oldest recorded slot is taken, unless a never used one was open
	if len(b.freeAt[side]) > b.parallel-b.inflight[side] {
		b.freeAt[side] = b.freeAt[side][1:]
	}
	b.starts[side]++
	a := bothAssignment{
		side: side, s: s, seq: b.starts[side],
		aloneStart: b.inflight[side] == 1, fullStart: b.inflight[side] >= b.parallel,
		prompt: req.prompt, cachedBytes: b.cachedBytes(side, req.prompt),
	}
	a.job = b.newJob(side, req.prompt, a.cachedBytes)
	run := newBothRun(req, a, true)
	req.runs = append(req.runs, run)
	req.second = true
	b.seconds[side] = append(b.seconds[side], run)
	b.hedges.started++
	slog.Debug("model on both machines: second run started", "side", bothSideNames[side])
	if b.launch != nil {
		b.launch(req, run)
		return
	}
	go b.runOne(req, run)
}

func newBothRun(req *bothReq, a bothAssignment, second bool) *bothRun {
	ctx, cancel := context.WithCancel(req.ctx)
	return &bothRun{a: a, ctx: ctx, cancel: cancel, second: second}
}

// emit takes one response of a run. A buffered request keeps it with the
// run until its final one: the first run to reach that wins and passes all
// of them on. Otherwise the first run to answer wins and passes its
// responses on as they come. The caller has its answer with the winner's
// final response, without waiting for the winner's run or the loser's to
// return: a llama-server busy with a long prompt can take seconds to
// notice a cancel.
func (b *bothRunner) emit(req *bothReq, run *bothRun, v any, final, content bool) {
	if content {
		if run.outputs.Add(1) == 1 {
			run.firstOut.Store(time.Now().UnixNano())
			// its prompt is done: it no longer holds back the side's next ones
			b.mu.Lock()
			b.clearJob(run.a.job)
			b.mu.Unlock()
		}
	}
	if req.buffered {
		run.buf = append(run.buf, v)
		if !final {
			return
		}
	}
	req.mu.Lock()
	// a cancelled run (preempted, or on a side going down) cannot win
	first := req.winner == nil && !req.finished && run.ctx.Err() == nil
	if first {
		req.winner = run
		for _, r := range req.runs {
			if r != run {
				r.cancel()
			}
		}
	}
	won := req.winner == run
	settle := won && final && !req.finished
	if settle {
		req.finished = true
	}
	req.mu.Unlock()
	if first && run.second {
		// passed on output is never given up for a waiting request
		b.mu.Lock()
		b.dropSecond(run)
		b.mu.Unlock()
	}
	if !won {
		return
	}
	var err error
	if req.buffered {
		err = b.flush(req, run)
	} else {
		req.deliver(v)
	}
	if settle {
		req.result <- bothOutcome{err: err, side: run.a.side, s: run.a.s, passed: true}
	}
}

// flush passes a buffered winner's responses on, and stops when the caller
// cancelled the request from its callback.
func (b *bothRunner) flush(req *bothReq, run *bothRun) error {
	defer func() { run.buf = nil }()
	for _, v := range run.buf {
		if err := req.ctx.Err(); err != nil {
			return err
		}
		req.deliver(v)
	}
	return nil
}

// runOne runs one run of a request to its end and settles the request when
// its final response did not already.
func (b *bothRunner) runOne(req *bothReq, run *bothRun) {
	m, err := req.run(run.ctx, run.a.s, func(v any, final, content bool) { b.emit(req, run, v, final, content) })
	cancelled := run.ctx.Err() != nil
	run.cancel()
	if err != nil && run.a.side == bothRemote && run.a.s.HasExited() {
		// the other run of the request may still answer; the dead side
		// goes down all the same
		b.remoteDown(run.a.s, fmt.Errorf("its runner exited: %w", err))
	}

	req.mu.Lock()
	req.runs = slices.DeleteFunc(req.runs, func(r *bothRun) bool { return r == run })
	flush := false
	if err == nil && req.winner == nil && !req.finished && !cancelled {
		req.winner = run
		flush = req.buffered
	}
	won := req.winner == run
	if won {
		// a run started on it meanwhile has nothing left to do
		for _, r := range req.runs {
			r.cancel()
		}
	}
	var outcome *bothOutcome
	if !req.finished {
		switch {
		case won:
			outcome = &bothOutcome{err: err, side: run.a.side, s: run.a.s, passed: true}
		case len(req.runs) == 0 && req.winner == nil:
			// the last run failed: the caller's rules for a failure apply
			outcome = &bothOutcome{err: err, side: run.a.side, s: run.a.s, requeue: run.released.Load()}
		}
		req.finished = outcome != nil
	}
	finished := req.finished
	req.mu.Unlock()

	if flush {
		if ferr := b.flush(req, run); ferr != nil && outcome != nil {
			outcome.err = ferr
		}
	}
	if outcome != nil {
		req.result <- *outcome
	}
	// the slot stays busy until the run has really returned
	b.endRun(req, run, won && err == nil, m, finished)
}

// endRun takes a run off its side. Only a winner feeds the statistics, and
// a second run that wins makes its prompt one its side remembers.
func (b *bothRunner) endRun(req *bothReq, run *bothRun, won bool, m bothMetrics, finished bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	side := run.a.side
	if !won {
		m = bothMetrics{}
	}
	// off the second runs first: finishLocked may schedule
	if run.second {
		b.dropSecond(run)
	}
	b.clearJob(run.a.job)
	b.finishLocked(run.a, m, !run.released.Load())
	if won {
		// the slot it ran in holds its prompt now
		if side == bothLocal || run.a.s == b.remote {
			b.rememberPrompt(side, req.prompt)
		}
	} else if req.prompt != "" && len(b.prompts[side]) > 0 {
		// a run that did not win took a slot whose prompt is gone; which
		// one is not known, so the oldest goes
		b.prompts[side] = b.prompts[side][1:]
	}
	if run.second && won {
		b.hedges.won++
		if !b.hedges.loggedWin {
			b.hedges.loggedWin = true
			slog.Info(fmt.Sprintf("model on both machines: a request started on %s was finished sooner by %s", bothSideNames[1-side], bothSideNames[side]))
		}
		slog.Debug("model on both machines: second run won", "side", bothSideNames[side])
	}
	if finished {
		b.running = slices.DeleteFunc(b.running, func(r *bothReq) bool { return r == req })
	} else {
		// a second run that is now its request's only run is real work
		req.mu.Lock()
		if len(req.runs) == 1 && req.runs[0].second {
			b.dropSecond(req.runs[0])
		}
		req.mu.Unlock()
	}
	b.schedule()
}

// dropSecond takes a second run off the runs that give up their slot to
// real work, once it is its request's only run or has won. Called with
// b.mu held.
func (b *bothRunner) dropSecond(run *bothRun) {
	side := run.a.side
	b.seconds[side] = slices.DeleteFunc(b.seconds[side], func(r *bothRun) bool { return r == run })
}

// rememberPrompt keeps a prompt a side served, at most N per side. Called
// with b.mu held.
func (b *bothRunner) rememberPrompt(side int, prompt string) {
	if prompt == "" {
		return
	}
	b.prompts[side] = append(b.prompts[side], prompt)
	if over := len(b.prompts[side]) - b.parallel; over > 0 {
		b.prompts[side] = slices.Delete(b.prompts[side], 0, over)
	}
}

// dispatch runs a generating request on the side the queue gives it, with
// a second run on the other side when one frees up (see bothReq). A request
// whose last run failed on the worker side before it answered anything,
// with its own context alive, is tried once more on this machine: the
// worker side may be dead before it is marked exited, and only an exit
// marks it down. One whose side of this machine ended goes to the worker
// once.
func (b *bothRunner) dispatch(ctx context.Context, prompt string, numPredict int, buffered bool, run func(ctx context.Context, s LlamaServer, out bothOut) (bothMetrics, error), deliver func(any)) error {
	// a worker side that exited is marked down first
	b.aliveRemote()
	pin := -1
	requeue := false
	// its age decides between it and second runs, across retries
	arrived := b.now()
	for attempt := 0; ; attempt++ {
		a, err := b.wait(ctx, attempt > 0 || requeue, pin, prompt, numPredict, arrived)
		if err != nil {
			return err
		}
		req := &bothReq{
			ctx: ctx, prompt: prompt, numPredict: numPredict, buffered: buffered,
			run: run, deliver: deliver, started: b.now(), arrived: arrived, pinned: pin >= 0,
			result: make(chan bothOutcome, 1),
		}
		first := newBothRun(req, a, false)
		req.runs = []*bothRun{first}
		b.mu.Lock()
		b.running = append(b.running, req)
		// a free side may take a second run of it at once
		b.schedule()
		b.mu.Unlock()
		go b.runOne(req, first)
		o := <-req.result
		if o.requeue && ctx.Err() == nil {
			requeue = true
			attempt--
			continue
		}
		if o.err == nil || o.passed || attempt > 0 || ctx.Err() != nil {
			return o.err
		}
		side, s := o.side, o.s
		if side == bothRemote {
			if s.HasExited() {
				b.remoteDown(s, fmt.Errorf("its runner exited: %w", o.err))
			}
			pin = bothLocal
		} else if !sideEnded(s) || b.aliveRemote() == nil {
			// a failure of this machine's own, or nowhere else to go
			return o.err
		}
		slog.Warn("model on both machines: the request failed on "+bothSideNames[side]+" before any output, sending it to the other side", "error", o.err)
	}
}

// requestNumPredict is the cap a request sets on its answer, 0 when none.
func requestNumPredict(opts *api.Options) int {
	if opts == nil || opts.NumPredict <= 0 {
		return 0
	}
	return opts.NumPredict
}

// chatPromptKey stands for a chat's prompt when comparing it with earlier
// ones: the next turn of a conversation starts with the same messages.
func chatPromptKey(messages []api.Message) string {
	var sb strings.Builder
	for _, m := range messages {
		sb.WriteString(m.Role)
		sb.WriteByte('\n')
		sb.WriteString(m.Content)
		sb.WriteByte('\n')
	}
	return sb.String()
}

// ownOptions gives a run its own copy of the request's options: the runner
// writes to them (num_predict, truncation), and two runs of one request
// would otherwise write the caller's at once.
func ownOptions(opts *api.Options) *api.Options {
	if opts == nil {
		return nil
	}
	o := *opts
	return &o
}

func (b *bothRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	return b.dispatch(ctx, req.Prompt, requestNumPredict(req.Options), req.Buffered,
		func(ctx context.Context, s LlamaServer, out bothOut) (bothMetrics, error) {
			var m bothMetrics
			req := req
			req.Options = ownOptions(req.Options)
			err := s.Completion(ctx, req, func(r CompletionResponse) {
				if r.Done {
					m = bothMetrics{r.EvalCount, r.EvalDuration, r.PromptEvalCount, r.PromptEvalCachedCount, r.PromptEvalDuration}
				}
				out(r, r.Done, r.Content != "")
			})
			return m, err
		},
		func(v any) { fn(v.(CompletionResponse)) })
}

func (b *bothRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	return b.dispatch(ctx, chatPromptKey(req.Messages), requestNumPredict(req.Options), req.Buffered,
		func(ctx context.Context, s LlamaServer, out bothOut) (bothMetrics, error) {
			var m bothMetrics
			req := req
			req.Options = ownOptions(req.Options)
			err := s.Chat(ctx, req, func(r ChatResponse) {
				if r.Done {
					m = bothMetrics{r.EvalCount, r.EvalDuration, r.PromptEvalCount, r.PromptEvalCachedCount, r.PromptEvalDuration}
				}
				out(r, r.Done, r.Message.Content != "" || r.Message.Thinking != "" || len(r.Message.ToolCalls) > 0)
			})
			return m, err
		},
		func(v any) { fn(v.(ChatResponse)) })
}

// bothEmbedding is the answer of one embedding run.
type bothEmbedding struct {
	vec   []float32
	count int
}

// Embedding answers only when complete, so it is buffered.
func (b *bothRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	var res bothEmbedding
	err := b.dispatch(ctx, input, 0, true,
		func(ctx context.Context, s LlamaServer, out bothOut) (bothMetrics, error) {
			vec, count, err := s.Embedding(ctx, input, media)
			if err == nil {
				out(bothEmbedding{vec, count}, true, true)
			}
			return bothMetrics{}, err
		},
		func(v any) { res = v.(bothEmbedding) })
	return res.vec, res.count, err
}

func (b *bothRunner) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	return b.local.ApplyChatTemplate(ctx, req)
}

func (b *bothRunner) Tokenize(ctx context.Context, content string) ([]int, error) {
	return b.local.Tokenize(ctx, content)
}

func (b *bothRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	return b.local.Detokenize(ctx, tokens)
}

func (b *bothRunner) ModelPath() string { return b.local.ModelPath() }

func (b *bothRunner) Close() error {
	b.cancel()
	b.mu.Lock()
	// waiting and arriving requests fail at once instead of reaching a
	// side that is being killed
	b.closed = true
	b.cancelRuns(func(*bothRun) bool { return true })
	b.setOverdueTimer(time.Time{})
	b.schedule()
	r := b.remote
	b.remote = nil
	b.mu.Unlock()
	err := b.local.Close()
	if r != nil {
		err = errors.Join(err, r.Close())
	}
	return err
}

func (b *bothRunner) currentRemote() LlamaServer {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.remote
}

// MemorySize and VRAMByGPU count a worker side that is being started again
// with its last known size, so the scheduler does not hand that memory to
// another model while the side uploads and loads.
func (b *bothRunner) MemorySize() (total, vram uint64) {
	total, vram = b.local.MemorySize()
	b.mu.Lock()
	r := b.remote
	pt, pv, _, pending := b.pendingRemote()
	b.mu.Unlock()
	switch {
	case r != nil:
		t, v := r.MemorySize()
		total, vram = total+t, vram+v
	case pending:
		total, vram = total+pt, vram+pv
	}
	return total, vram
}

func (b *bothRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	for _, g := range b.remoteGPUs {
		if g.DeviceID == id {
			b.mu.Lock()
			r := b.remote
			_, _, byGPU, _ := b.pendingRemote()
			b.mu.Unlock()
			if r != nil {
				return r.VRAMByGPU(id)
			}
			return byGPU[id]
		}
	}
	return b.local.VRAMByGPU(id)
}

func (b *bothRunner) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	infos := b.local.GetDeviceInfos(ctx)
	if r := b.currentRemote(); r != nil {
		infos = append(slices.Clone(infos), r.GetDeviceInfos(ctx)...)
	}
	return infos
}

func (b *bothRunner) Pid() int        { return b.local.Pid() }
func (b *bothRunner) GetPort() int    { return b.local.GetPort() }
func (b *bothRunner) HasExited() bool { return sideEnded(b.local) }

func (b *bothRunner) ContextLength() int {
	n := b.local.ContextLength()
	if r := b.currentRemote(); r != nil {
		if m := r.ContextLength(); m > 0 && (n <= 0 || m < n) {
			n = m
		}
	}
	return n
}
