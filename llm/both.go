package llm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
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
// bothRetryMax; tests shorten them.
var (
	bothRetryFirst = 30 * time.Second
	bothRetryMax   = 5 * time.Minute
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
	speed       [2]float64 // decode tokens per second; meaningful only where measured
	measured    [2]bool    // a request of the side finished with metrics
	parallel    int        // the parallel limit each side was started with
	// the retry delays, copied at construction so a retry still running
	// after Close reads nothing shared
	retryFirst, retryMax time.Duration
}

// newBothServer builds the composite, or the plain runner of this machine
// when the worker cannot run the model itself.
func newBothServer(gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters, projectors []string, opts api.Options, numParallel int, kvct string, config LlamaServerConfig) (LlamaServer, error) {
	localGPUs, remoteGPUs := cluster.SplitDevices(gpus)
	// the sides are plain runners: neither builds a composite again nor
	// joins the other machine over RPC
	inner := opts
	inner.ClusterBoth = nil
	off := false
	inner.ClusterTensor = &off

	if nativeWorker(remoteGPUs, inner) == nil {
		slog.Warn("model placed on both machines runs on this machine only: the cluster worker cannot run it itself (an old worker build, OLLAMA_CLUSTER_NATIVE=0 or the worker does not answer)", "model", modelPath)
		return NewLlamaServerRunner(localGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
	}

	startRemote := func() (LlamaServer, error) {
		s, err := NewLlamaServerRunner(remoteGPUs, modelPath, f, adapters, projectors, inner, numParallel, kvct, config)
		if err != nil {
			return nil, err
		}
		// the worker may have lost the runners feature since the check; a
		// runner over RPC would take the worker's devices for nothing
		if n, ok := any(s).(interface{ ClusterNative() bool }); !ok || !n.ClusterNative() {
			_ = s.Close()
			return nil, errors.New("the cluster worker no longer runs models itself")
		}
		return s, nil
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
	if remoteErr != nil {
		b.remoteDown(fmt.Errorf("starting it: %w", remoteErr))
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

// remoteDown closes the worker side and starts it again in the background.
// Called with b.mu not held.
func (b *bothRunner) remoteDown(why error) {
	b.mu.Lock()
	r := b.remote
	b.remote = nil
	start := !b.retrying && b.ctx.Err() == nil
	if start {
		b.retrying = true
	}
	b.mu.Unlock()
	slog.Warn("model on both machines serves from this machine only: the cluster worker side failed; trying it again in the background", "error", why)
	if r != nil {
		_ = r.Close()
	}
	if start {
		go b.retryRemote()
	}
}

// retryRemote starts the worker side again until it serves or the
// composite is closed.
func (b *bothRunner) retryRemote() {
	delay := b.retryFirst
	for {
		select {
		case <-b.ctx.Done():
			b.mu.Lock()
			b.retrying = false
			b.mu.Unlock()
			return
		case <-time.After(delay):
		}
		delay = min(2*delay, b.retryMax)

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
		if err != nil {
			slog.Warn("starting the cluster worker side of a model on both machines again", "error", err, "next", delay)
			continue
		}
		b.mu.Lock()
		if b.ctx.Err() != nil {
			b.retrying = false
			b.mu.Unlock()
			_ = r.Close()
			return
		}
		// a new worker side is unmeasured: it counts with this machine's
		// speed until a request of its own finished
		b.remote, b.retrying = r, false
		b.measured[bothRemote] = false
		b.mu.Unlock()
		slog.Info("the cluster worker side of a model on both machines serves again")
		return
	}
}

// aliveRemote is the worker side when it is up; one that exited is marked
// down.
func (b *bothRunner) aliveRemote() LlamaServer {
	b.mu.Lock()
	r := b.remote
	b.mu.Unlock()
	if r != nil && r.HasExited() {
		b.remoteDown(errors.New("its runner exited"))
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
		b.remoteDown(remoteErr)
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
	return slices.Concat(localIDs, remoteIDs), nil
}

func (b *bothRunner) WaitUntilRunning(ctx context.Context) error {
	return b.both(func(s LlamaServer, _ []ml.DeviceInfo) error { return s.WaitUntilRunning(ctx) })
}

func (b *bothRunner) Ping(ctx context.Context) error { return b.local.Ping(ctx) }

// pick chooses the side where the request would finish sooner, the worker
// side on a tie, and counts the request in flight there. The cost of a side
// is the rounds until the request would finish there: (inflight/N + 1) /
// speed with N the parallel limit of a side, so the faster side fills its
// free slots first and a request that would wait for a slot there is
// compared with running on the other side now. A side without a measured
// speed counts with the other side's. Sides in skip or down are not chosen.
func (b *bothRunner) pick(skip int) (int, LlamaServer) {
	// a worker side that exited is marked down first
	b.aliveRemote()
	b.mu.Lock()
	defer b.mu.Unlock()
	r := b.remote
	side := bothLocal
	if r != nil && skip != bothRemote {
		cost := func(i int) float64 {
			return float64(b.inflight[i]/b.parallel+1) / b.sideSpeed(i)
		}
		if skip == bothLocal || cost(bothRemote) <= cost(bothLocal) {
			side = bothRemote
		}
	}
	b.inflight[side]++
	if side == bothRemote {
		return side, r
	}
	return side, b.local
}

// sideSpeed is the measured speed of a side, else the other side's, else 1.
// Called with b.mu held.
func (b *bothRunner) sideSpeed(i int) float64 {
	switch {
	case b.measured[i]:
		return b.speed[i]
	case b.measured[1-i]:
		return b.speed[1-i]
	default:
		return 1
	}
}

// done takes a request off its side and folds its decode speed into the
// side's average; the first measured request sets it.
func (b *bothRunner) done(side, evalCount int, evalDuration time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.inflight[side]--
	if evalCount > 0 && evalDuration > 0 {
		tps := float64(evalCount) / evalDuration.Seconds()
		if b.measured[side] {
			tps = (1-bothSpeedWeight)*b.speed[side] + bothSpeedWeight*tps
		}
		b.speed[side], b.measured[side] = tps, true
	}
}

// dispatch runs a generating request on the picked side. A side whose
// runner is gone before it answered anything gets the request handed to the
// other side once.
func (b *bothRunner) dispatch(run func(s LlamaServer, output func()) (evalCount int, evalDuration time.Duration, err error)) error {
	skip := -1
	for attempt := 0; ; attempt++ {
		side, s := b.pick(skip)
		produced := false
		n, d, err := run(s, func() { produced = true })
		b.done(side, n, d)
		if err == nil || produced || attempt > 0 || !s.HasExited() {
			return err
		}
		if side == bothLocal {
			// this machine gone means the composite is gone; the worker
			// may still finish this one request
			if b.aliveRemote() == nil {
				return err
			}
		} else {
			b.remoteDown(fmt.Errorf("its runner exited: %w", err))
		}
		slog.Warn("model on both machines: the "+bothSideNames[side]+" side is gone, sending the request to the other side", "error", err)
		skip = side
	}
}

func (b *bothRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	return b.dispatch(func(s LlamaServer, output func()) (int, time.Duration, error) {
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
	return b.dispatch(func(s LlamaServer, output func()) (int, time.Duration, error) {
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
	err := b.dispatch(func(s LlamaServer, _ func()) (int, time.Duration, error) {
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

func (b *bothRunner) MemorySize() (total, vram uint64) {
	total, vram = b.local.MemorySize()
	if r := b.currentRemote(); r != nil {
		t, v := r.MemorySize()
		total, vram = total+t, vram+v
	}
	return total, vram
}

func (b *bothRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	for _, g := range b.remoteGPUs {
		if g.DeviceID == id {
			if r := b.currentRemote(); r != nil {
				return r.VRAMByGPU(id)
			}
			return 0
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
func (b *bothRunner) HasExited() bool { return b.local.HasExited() }

func (b *bothRunner) ContextLength() int {
	n := b.local.ContextLength()
	if r := b.currentRemote(); r != nil {
		if m := r.ContextLength(); m > 0 && (n <= 0 || m < n) {
			n = m
		}
	}
	return n
}
