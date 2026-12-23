package llm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"slices"
	"sync"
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

// A side is calibrated once it is up by short greedy generations: one alone
// and N at once. A side without both speeds gets no requests while the
// other side is up, since a guess sent requests to a side several times
// slower in a real run.
const (
	bothCalibrationPrompt       = "Count from one to twenty in words, separated by commas: one, two,"
	bothCalibrationLoadedPrompt = "Count from one to twenty in words, separated by commas: one, two, three,"
	bothCalibrationTokens       = 24
	bothCalibrationTimeout      = 2 * time.Minute
)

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
	closed   bool          // Close ran: every request fails at once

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
}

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
	if nativeWorker(remoteGPUs, inner) == nil {
		slog.Warn("model placed on both machines runs on this machine only: the cluster worker cannot run it itself (an old worker build, OLLAMA_CLUSTER_NATIVE=0 or the worker does not answer)", "model", modelPath)
		return bothPlainRunner(localGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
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

// maintainLoop calibrates the sides that have no speed and starts a worker
// side that went down again, until the composite is closed. A failed
// calibration is tried again with the next tick.
func (b *bothRunner) maintainLoop() {
	for {
		b.calibrate()

		b.mu.Lock()
		down := b.remote == nil && b.retrying
		next := b.nextRetry
		unmeasured := !b.measured(bothLocal) || (b.remote != nil && !b.measured(bothRemote))
		b.mu.Unlock()
		var tick <-chan time.Time
		if down || unmeasured {
			d := b.retryFirst
			if down {
				d = time.Until(next)
				if unmeasured {
					d = min(d, b.retryFirst)
				}
			}
			tick = time.After(max(d, 0))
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
	// a new worker side has no speed until it is calibrated
	b.remote, b.retrying = r, false
	b.forget(bothRemote)
	b.retryDelay = b.retryFirst
	b.schedule()
	b.mu.Unlock()
	slog.Info("the cluster worker side of a model on both machines serves again")
}

// calibrate measures the speeds of every side that is up, idle and lacks
// them: one short greedy generation alone, then N at once, through the path
// requests take. Its streams count as running on their side, so no request
// runs beside them beyond the side's slots; a sample during which a request
// started on the side is dropped and taken again at the next tick. Nobody
// sees its output.
func (b *bothRunner) calibrate() {
	b.mu.Lock()
	servers := [2]LlamaServer{b.local, b.remote}
	need := [2]bool{!b.measured(bothLocal), servers[bothRemote] != nil && !b.measured(bothRemote)}
	n := b.parallel
	b.mu.Unlock()

	opts := api.DefaultOptions()
	opts.NumPredict = bothCalibrationTokens
	opts.Temperature = 0
	opts.TopK = 1
	generate := func(ctx context.Context, s LlamaServer, prompt string) (float64, error) {
		var count int
		var d time.Duration
		err := s.Completion(ctx, CompletionRequest{Prompt: prompt, Options: &opts}, func(r CompletionResponse) {
			if r.Done {
				count, d = r.EvalCount, r.EvalDuration
			}
		})
		if err == nil && (count < bothCalibrationTokens || d <= 0) {
			err = fmt.Errorf("%d tokens are too few to measure", count)
		}
		if err != nil {
			return 0, err
		}
		return float64(count) / d.Seconds(), nil
	}
	current := func(side int, s LlamaServer) bool {
		return (side == bothLocal && s == b.local) || (side == bothRemote && s == b.remote)
	}
	// reserve takes k slots of an idle side; release gives them back and
	// reports whether a request started there meanwhile
	reserve := func(side int, s LlamaServer, k int) (uint64, bool) {
		b.mu.Lock()
		defer b.mu.Unlock()
		if b.closed || !current(side, s) || b.inflight[side] != 0 {
			return 0, false
		}
		b.inflight[side] += k
		b.starts[side] += uint64(k)
		return b.starts[side], true
	}
	release := func(side, k int, seq uint64) bool {
		b.mu.Lock()
		defer b.mu.Unlock()
		b.inflight[side] -= k
		b.schedule()
		return b.starts[side] != seq
	}
	var wg sync.WaitGroup
	for side, s := range servers {
		if !need[side] {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(b.ctx, bothCalibrationTimeout)
			defer cancel()
			seq, ok := reserve(side, s, 1)
			if !ok {
				return
			}
			alone, err := generate(ctx, s, bothCalibrationPrompt)
			if moved := release(side, 1, seq); err == nil && moved {
				err = errors.New("a request started beside it")
			}
			var loaded float64
			if err == nil {
				if seq, ok = reserve(side, s, n); !ok {
					return
				}
				rates := make([]float64, n)
				errs := make([]error, n)
				var all sync.WaitGroup
				for i := range n {
					all.Add(1)
					go func() {
						defer all.Done()
						rates[i], errs[i] = generate(ctx, s, bothCalibrationLoadedPrompt)
					}()
				}
				all.Wait()
				err = errors.Join(errs...)
				if moved := release(side, n, seq); err == nil && moved {
					err = errors.New("a request started beside it")
				}
				for _, r := range rates {
					loaded += r / float64(n)
				}
			}
			if err != nil {
				slog.Debug("calibrating a side of a model on both machines", "side", bothSideNames[side], "error", err)
				return
			}
			b.mu.Lock()
			defer b.mu.Unlock()
			// the worker side may have been replaced meanwhile
			if current(side, s) {
				b.recordSpeed(side, false, alone)
				b.recordSpeed(side, true, loaded)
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
	b.startMaintain()
	return slices.Concat(localIDs, remoteIDs), nil
}

func (b *bothRunner) WaitUntilRunning(ctx context.Context) error {
	if err := b.both(func(s LlamaServer, _ []ml.DeviceInfo) error { return s.WaitUntilRunning(ctx) }); err != nil {
		return err
	}
	b.startMaintain()
	return nil
}

func (b *bothRunner) Ping(ctx context.Context) error { return b.local.Ping(ctx) }

// bothWaiter is a request in the composite's queue. It is given a side only
// when that side has a free slot, so nothing waits inside a side, where it
// could no longer move to the other one.
type bothWaiter struct {
	ch  chan bothAssignment // receives the side once; buffered
	pin int                 // the only side it may run on; -1 any
}

type bothAssignment struct {
	side int
	s    LlamaServer // nil: the request fails with err
	err  error
	// what decides which speed the request's decode rate feeds
	seq        uint64 // starts on the side after it started
	aloneStart bool   // nothing else ran on the side at its start
	fullStart  bool   // the side ran N with it at its start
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

// measured reports whether the side has both speeds. Called with b.mu held.
func (b *bothRunner) measured(side int) bool {
	return b.hasAlone[side] && b.hasLoaded[side]
}

// forget drops the speeds of a side, for a worker side that is new.
// Called with b.mu held.
func (b *bothRunner) forget(side int) {
	b.hasAlone[side], b.hasLoaded[side] = false, false
}

// est is the decode speed one more stream would get on a side that runs c:
// alone for the first, loaded for the Nth and beyond, and in between a
// geometric interpolation in the log of the stream count, which follows
// how per-stream speed falls as a batch grows. Called with b.mu held.
func (b *bothRunner) est(side, c int) float64 {
	alone, loaded := b.speedAlone[side], b.speedLoaded[side]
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
		return b.speedLoaded[side]
	}
	return b.est(side, b.inflight[side])
}

// assign gives a waiting request to a side. Called with b.mu held.
func (b *bothRunner) assign(w *bothWaiter, side int) {
	b.inflight[side]++
	b.starts[side]++
	s := b.local
	if side == bothRemote {
		s = b.remote
	}
	w.ch <- bothAssignment{side: side, s: s, seq: b.starts[side], aloneStart: b.inflight[side] == 1, fullStart: b.inflight[side] >= b.parallel}
}

// schedule gives waiting requests to sides with a free slot. Called with
// b.mu held whenever a request arrives or finishes and whenever a side
// comes up, goes down or gets its speeds.
//
// The better side is the one whose next stream would be faster (est with a
// free slot, loaded when full; the worker on a tie); with a free slot it
// takes the head of the queue. Otherwise the other side takes the tail when
// the tail would finish there sooner than by waiting for the better side:
// 1/est_other < (p/N + 1.5)/loaded_better, p the requests waiting ahead of
// it; the 1.5 is the half round the better side needs on average for what
// it runs now plus the tail's own round. One side up, or only one measured,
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
		case b.inflight[w.pin] < b.parallel:
			b.queue = slices.Delete(b.queue, i, i+1)
			b.assign(w, w.pin)
		default:
			i++
		}
	}
	free := func() []int {
		var idx []int
		for i, w := range b.queue {
			if w.pin < 0 {
				idx = append(idx, i)
			}
		}
		return idx
	}
	take := func(i, side int) {
		w := b.queue[i]
		b.queue = slices.Delete(b.queue, i, i+1)
		b.assign(w, side)
	}

	only := -1
	switch {
	case localUp && remoteUp:
		switch {
		case b.measured(bothLocal) && b.measured(bothRemote):
		case b.measured(bothLocal):
			// a side without its speeds is not used while the other is up
			only = bothLocal
		default:
			only = bothRemote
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
			if b.inflight[only] >= b.parallel {
				return
			}
			take(idx[0], only)
			continue
		}
		better := bothRemote
		if b.next(bothLocal) > b.next(bothRemote) {
			better = bothLocal
		}
		other := 1 - better
		if b.inflight[better] < b.parallel {
			take(idx[0], better)
			continue
		}
		if b.inflight[other] < b.parallel {
			p := float64(len(idx) - 1)
			if 1/b.est(other, b.inflight[other]) < (p/n+1.5)/b.speedLoaded[better] {
				take(idx[len(idx)-1], other)
				continue
			}
		}
		return
	}
}

// wait queues a request, at the head when it comes back from a side that
// is gone and pinned to a side when pin is not -1, and returns the side it
// is given. A request whose context ends while it waits leaves the queue
// with the context's error.
func (b *bothRunner) wait(ctx context.Context, head bool, pin int) (bothAssignment, error) {
	w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: pin}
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
	b.mu.Lock()
	defer b.mu.Unlock()
	side := a.side
	fullEnd := b.inflight[side] >= b.parallel
	// alone from start to finish: nothing ran at its start, nothing started
	// after it, nothing else runs now
	alone := a.aloneStart && a.seq == b.starts[side] && b.inflight[side] == 1
	b.inflight[side]--
	// fewer tokens than a calibration measure only the start of a stream:
	// one token alone would read as an absurd speed
	if evalCount >= bothCalibrationTokens && evalDuration > 0 {
		tps := float64(evalCount) / evalDuration.Seconds()
		switch {
		case b.parallel == 1 && alone:
			b.recordSpeed(side, false, tps)
			b.recordSpeed(side, true, tps)
		case alone:
			b.recordSpeed(side, false, tps)
		case a.fullStart && fullEnd:
			b.recordSpeed(side, true, tps)
		}
	}
	b.schedule()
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
	was := b.measured(side)
	*speed, *has = tps, true
	if was || !b.measured(side) {
		return
	}
	// with its speeds the side may take waiting requests
	defer b.schedule()
	// tells at a glance whether the second machine is worth it
	slog.Info(fmt.Sprintf("model on both machines: %s generates at %.0f tok/s alone, %.0f per stream with %d", bothSideNames[side], b.speedAlone[side], b.speedLoaded[side], b.parallel))
}

// dispatch runs a generating request on the side the queue gives it. A
// request that fails on the worker side before it answered anything, with
// its own context alive, is tried once more on this machine: the worker
// side may be dead before it is marked exited, and only an exit marks it
// down. One whose side of this machine ended goes to the worker once.
func (b *bothRunner) dispatch(ctx context.Context, run func(s LlamaServer, output func()) (evalCount int, evalDuration time.Duration, err error)) error {
	// a worker side that exited is marked down first
	b.aliveRemote()
	pin := -1
	for attempt := 0; ; attempt++ {
		a, err := b.wait(ctx, attempt > 0, pin)
		if err != nil {
			return err
		}
		side, s := a.side, a.s
		produced := false
		n, d, err := run(s, func() { produced = true })
		b.done(a, n, d)
		if err == nil || produced || attempt > 0 || ctx.Err() != nil {
			return err
		}
		if side == bothRemote {
			if s.HasExited() {
				b.remoteDown(s, fmt.Errorf("its runner exited: %w", err))
			}
			pin = bothLocal
		} else if !sideEnded(s) || b.aliveRemote() == nil {
			// a failure of this machine's own, or nowhere else to go
			return err
		}
		slog.Warn("model on both machines: the request failed on "+bothSideNames[side]+" before any output, sending it to the other side", "error", err)
	}
}

func (b *bothRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	return b.dispatch(ctx, func(s LlamaServer, output func()) (int, time.Duration, error) {
		var n int
		var d time.Duration
		err := s.Completion(ctx, req, func(r CompletionResponse) {
			output()
			if r.Done {
				n, d = r.EvalCount, r.EvalDuration
			}
			fn(r)
		})
		return n, d, err
	})
}

func (b *bothRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	return b.dispatch(ctx, func(s LlamaServer, output func()) (int, time.Duration, error) {
		var n int
		var d time.Duration
		err := s.Chat(ctx, req, func(r ChatResponse) {
			output()
			if r.Done {
				n, d = r.EvalCount, r.EvalDuration
			}
			fn(r)
		})
		return n, d, err
	})
}

func (b *bothRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	var vec []float32
	var count int
	err := b.dispatch(ctx, func(s LlamaServer, _ func()) (int, time.Duration, error) {
		var err error
		vec, count, err = s.Embedding(ctx, input, media)
		return 0, 0, err
	})
	return vec, count, err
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
