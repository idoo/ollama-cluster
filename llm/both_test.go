package llm

import (
	"context"
	"errors"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/ml"
)

// fakeSide is one side of a composite; methods the composite must not call
// are left to the nil embedded interface and panic.
type fakeSide struct {
	LlamaServer
	loadErr  error
	gate     chan struct{} // when set, a completion waits for it
	calls    atomic.Int32
	exited   atomic.Bool
	failGone bool // a completion fails without output, as a runner that is gone
	closed   atomic.Bool
	vram     uint64
}

func (f *fakeSide) Load(context.Context, ml.SystemInfo, []ml.DeviceInfo, bool) ([]ml.DeviceID, error) {
	return nil, f.loadErr
}

func (f *fakeSide) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	f.calls.Add(1)
	if f.failGone {
		f.exited.Store(true)
		return errors.New("connection refused")
	}
	if f.gate != nil {
		<-f.gate
	}
	fn(CompletionResponse{Done: true, EvalCount: 10, EvalDuration: time.Second})
	return nil
}

func (f *fakeSide) HasExited() bool              { return f.exited.Load() }
func (f *fakeSide) Close() error                 { f.closed.Store(true); return nil }
func (f *fakeSide) VRAMByGPU(ml.DeviceID) uint64 { return f.vram }

func bothDevices() (local, remote []ml.DeviceInfo) {
	var l, r ml.DeviceInfo
	l.ID, l.Library = "0", "Metal"
	r.ID, r.Library = "10.0.0.2:50052/0", cluster.RemoteLibrary
	return []ml.DeviceInfo{l}, []ml.DeviceInfo{r}
}

func newTestBoth(t *testing.T, local, remote *fakeSide, start func() (LlamaServer, error)) *bothRunner {
	t.Helper()
	l, r := bothDevices()
	if start == nil {
		start = func() (LlamaServer, error) { return nil, errors.New("no worker in this test") }
	}
	var rs LlamaServer
	if remote != nil {
		rs = remote
	}
	b := newBothRunner(local, rs, l, r, 1, start)
	t.Cleanup(func() { b.Close() })
	return b
}

func complete(t *testing.T, b *bothRunner) {
	t.Helper()
	if err := b.Completion(t.Context(), CompletionRequest{}, func(CompletionResponse) {}); err != nil {
		t.Error(err)
	}
}

// The rule: a request goes to the side with the smaller
// (inflight/N + 1) / speed, the worker side on a tie, where N is the
// parallel limit of each side and a side not measured yet counts with the
// other side's speed (both unmeasured: equal). Each case starts its requests
// one after the other while none finishes.
func TestBothDispatchBySpeed(t *testing.T) {
	tests := []struct {
		name           string
		parallel       int
		speed          [2]float64 // here, worker; 0 = unmeasured
		requests       int
		here, onWorker int32
	}{
		// worker 1/1 against here 1/1: the worker; then 2/1 against 1/1
		{"unmeasured", 1, [2]float64{}, 2, 1, 1},
		// worker 1/3, 2/3, 3/3 (tie) against 1/1; the fourth costs 4/3 there
		{"measured N=1", 1, [2]float64{1, 3}, 4, 1, 3},
		// worker (0/2+1)/3 twice, (2/2+1)/3 = 0.67 twice: all four there
		{"measured N=2", 2, [2]float64{1, 3}, 4, 0, 4},
		// the 5th and 6th cost (4/2+1)/3 = 1, a tie; the 7th (6/2+1)/3 = 1.33
		// against 1/1 is the first to run here
		{"measured N=2, seventh", 2, [2]float64{1, 3}, 7, 1, 6},
		// here is unmeasured and counts with the worker's 3: once the worker
		// is busy, (1+1)/3 against (0+1)/3, the request runs here
		{"one side unmeasured", 1, [2]float64{0, 3}, 2, 1, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gate := make(chan struct{})
			local, remote := &fakeSide{gate: gate}, &fakeSide{gate: gate}
			b := newTestBoth(t, local, remote, nil)
			b.parallel = tt.parallel
			for i, v := range tt.speed {
				b.speed[i], b.measured[i] = v, v > 0
			}
			var wg sync.WaitGroup
			for i := range tt.requests {
				wg.Add(1)
				go func() {
					defer wg.Done()
					complete(t, b)
				}()
				for local.calls.Load()+remote.calls.Load() < int32(i+1) {
					time.Sleep(time.Millisecond)
				}
			}
			close(gate)
			wg.Wait()
			if l, r := local.calls.Load(), remote.calls.Load(); l != tt.here || r != tt.onWorker {
				t.Errorf("here %d, worker %d; want %d and %d", l, r, tt.here, tt.onWorker)
			}
		})
	}
}

// The first finished request of a side sets its speed; later ones blend.
func TestBothSpeedMeasured(t *testing.T) {
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.inflight = [2]int{2, 2}
	b.done(bothLocal, 50, time.Second)
	if !b.measured[bothLocal] || b.speed[bothLocal] != 50 || b.measured[bothRemote] {
		t.Fatalf("first request: speed %v measured %v", b.speed, b.measured)
	}
	b.done(bothLocal, 100, time.Second)
	if want := 0.7*50 + 0.3*100; math.Abs(b.speed[bothLocal]-want) > 1e-9 {
		t.Errorf("blended speed %v, want %v", b.speed[bothLocal], want)
	}
	if got := b.sideSpeed(bothRemote); got != b.speed[bothLocal] {
		t.Errorf("unmeasured worker counts with %v, want this machine's %v", got, b.speed[bothLocal])
	}
}

func TestBothSingleRequestGoesToWorker(t *testing.T) {
	local, remote := &fakeSide{}, &fakeSide{}
	b := newTestBoth(t, local, remote, nil)
	complete(t, b)
	if local.calls.Load() != 0 || remote.calls.Load() != 1 {
		t.Errorf("here %d, worker %d", local.calls.Load(), remote.calls.Load())
	}
	if !b.ClusterBoth() || b.ClusterNative() {
		t.Errorf("both %v native %v", b.ClusterBoth(), b.ClusterNative())
	}
}

func TestBothWorkerLoadFails(t *testing.T) {
	old := bothRetryFirst
	bothRetryFirst = time.Hour
	t.Cleanup(func() { bothRetryFirst = old })
	local, remote := &fakeSide{}, &fakeSide{loadErr: errors.New("out of memory on the worker")}
	b := newTestBoth(t, local, remote, nil)
	if _, err := b.Load(t.Context(), ml.SystemInfo{}, nil, false); err != nil {
		t.Fatalf("load failed though this machine loaded: %v", err)
	}
	if !remote.closed.Load() {
		t.Error("failed worker side not closed")
	}
	complete(t, b)
	if local.calls.Load() != 1 {
		t.Error("request not served here")
	}
	if !b.ClusterBoth() {
		t.Error("ClusterBoth false while the worker side is retried")
	}

	// this machine failing is the error of the load
	bad := newTestBoth(t, &fakeSide{loadErr: errors.New("no memory here")}, &fakeSide{}, nil)
	if _, err := bad.Load(t.Context(), ml.SystemInfo{}, nil, false); err == nil {
		t.Error("load succeeded though this machine failed")
	}
}

func TestBothWorkerDiesMidLife(t *testing.T) {
	old := bothRetryFirst
	bothRetryFirst = 10 * time.Millisecond
	t.Cleanup(func() { bothRetryFirst = old })
	fresh := &fakeSide{}
	var starts atomic.Int32
	local, remote := &fakeSide{}, &fakeSide{failGone: true}
	b := newTestBoth(t, local, remote, func() (LlamaServer, error) {
		starts.Add(1)
		return fresh, nil
	})
	if _, err := b.Load(t.Context(), ml.SystemInfo{}, nil, false); err != nil {
		t.Fatal(err)
	}

	// the worker's runner is gone before it answered: the request is
	// served here instead, and the worker side is skipped
	complete(t, b)
	if remote.calls.Load() != 1 || local.calls.Load() != 1 {
		t.Fatalf("worker %d, here %d", remote.calls.Load(), local.calls.Load())
	}
	if !remote.closed.Load() {
		t.Error("dead worker side not closed")
	}

	deadline := time.Now().Add(2 * time.Second)
	for b.currentRemote() != LlamaServer(fresh) {
		if time.Now().After(deadline) {
			t.Fatal("worker side not started again")
		}
		time.Sleep(5 * time.Millisecond)
	}
	complete(t, b)
	if fresh.calls.Load() != 1 || starts.Load() != 1 {
		t.Errorf("restarted worker side served %d, started %d times", fresh.calls.Load(), starts.Load())
	}
}

func TestBothVRAMByGPU(t *testing.T) {
	local, remote := &fakeSide{vram: 100}, &fakeSide{vram: 7}
	b := newTestBoth(t, local, remote, nil)
	l, r := bothDevices()
	if got := b.VRAMByGPU(l[0].DeviceID); got != 100 {
		t.Errorf("local device %d", got)
	}
	if got := b.VRAMByGPU(r[0].DeviceID); got != 7 {
		t.Errorf("worker device %d", got)
	}
	b.remoteDown(errors.New("test"))
	if got := b.VRAMByGPU(r[0].DeviceID); got != 0 {
		t.Errorf("worker device while down %d", got)
	}
}
