package llm

import (
	"context"
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

// fakeSide is one side of a composite; methods the composite must not call
// are left to the nil embedded interface and panic.
type fakeSide struct {
	LlamaServer
	loadErr   error
	gate      chan struct{} // when set, a completion waits for it
	calls     atomic.Int32
	exited    atomic.Bool
	failGone  bool // a completion fails without output, as a runner that is gone
	failAlive bool // a completion fails without output while the runner still reports alive
	closed    atomic.Bool
	vram      uint64
	// tps is the decode rate a calibration and a finished request report; 0
	// makes a calibration fail and a request report no metrics
	tps         int
	calibration atomic.Int32
	onCalibrate func() // runs while a calibration is in progress
	promptTps   int    // the prompt speed a calibration reports; 0 none
	startedMu   sync.Mutex
	started     []string // prompts of the requests in the order they started
}

func (f *fakeSide) Load(context.Context, ml.SystemInfo, []ml.DeviceInfo, bool) ([]ml.DeviceID, error) {
	return nil, f.loadErr
}

func (f *fakeSide) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	if strings.HasSuffix(req.Prompt, bothCalibrationPrompt) {
		f.calibration.Add(1)
		if f.onCalibrate != nil {
			f.onCalibrate()
		}
		tps := f.tps
		if tps == 0 {
			return errors.New("calibration failed")
		}
		// as many tokens as a calibration asks for at the given rate, after
		// its prompt at promptTps
		r := CompletionResponse{Done: true, EvalCount: tps * bothCalibrationTokens, EvalDuration: bothCalibrationTokens * time.Second}
		if f.promptTps > 0 {
			r.PromptEvalCount, r.PromptEvalDuration = f.promptTps*3, 3*time.Second
		}
		fn(r)
		return nil
	}
	f.calls.Add(1)
	f.startedMu.Lock()
	f.started = append(f.started, req.Prompt)
	f.startedMu.Unlock()
	if f.failGone {
		f.exited.Store(true)
		return errors.New("connection refused")
	}
	if f.failAlive {
		return errors.New("unexpected server status: 503")
	}
	if f.gate != nil {
		select {
		case <-f.gate:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	fn(CompletionResponse{Done: true, EvalCount: f.tps * bothCalibrationTokens, EvalDuration: bothCalibrationTokens * time.Second})
	return nil
}

func (f *fakeSide) MemorySize() (total, vram uint64) { return f.vram, f.vram }

func (f *fakeSide) HasExited() bool              { return f.exited.Load() }
func (f *fakeSide) Close() error                 { f.closed.Store(true); return nil }
func (f *fakeSide) ContextLength() int           { return 0 }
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

func (f *fakeSide) startedPrompts() []string {
	f.startedMu.Lock()
	defer f.startedMu.Unlock()
	return slices.Clone(f.started)
}

// queueBench drives a composite whose sides block every request until it is
// released, so the state between assignments can be read.
type queueBench struct {
	t             *testing.T
	b             *bothRunner
	local, remote *fakeSide
	wg            sync.WaitGroup
	next          int
}

// sideSpeeds are the speeds a test gives a side; zero means unmeasured.
type sideSpeeds struct{ alone, loaded float64 }

// newQueueBench builds a composite with N slots per side and the given
// speeds; workerUp false leaves the worker side down.
func newQueueBench(t *testing.T, n int, here, worker sideSpeeds, workerUp bool) *queueBench {
	q := &queueBench{t: t, local: &fakeSide{gate: make(chan struct{})}}
	if workerUp {
		q.remote = &fakeSide{gate: make(chan struct{})}
	}
	q.b = newTestBoth(t, q.local, q.remote, nil)
	q.b.parallel = n
	// these tests pin the hand-out rule; second runs have their own tests
	q.b.hedge = false
	for i, s := range [2]sideSpeeds{here, worker} {
		q.b.speedAlone[i], q.b.speedLoaded[i] = s.alone, s.loaded
		q.b.hasAlone[i], q.b.hasLoaded[i] = s.alone > 0, s.loaded > 0
	}
	// cleanups run last first: the blocked requests end before Close
	t.Cleanup(func() {
		close(q.local.gate)
		if q.remote != nil {
			close(q.remote.gate)
		}
		q.wg.Wait()
	})
	return q
}

// state is the number of waiting requests and those running here and on
// the worker.
func (q *queueBench) state() (waiting, here, worker int) {
	q.b.mu.Lock()
	defer q.b.mu.Unlock()
	return len(q.b.queue), q.b.inflight[bothLocal], q.b.inflight[bothRemote]
}

func (q *queueBench) settle(what string, ok func(waiting, here, worker int) bool) {
	q.t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		w, h, r := q.state()
		if ok(w, h, r) {
			return
		}
		if time.Now().After(deadline) {
			q.t.Fatalf("%s: waiting %d, here %d, worker %d", what, w, h, r)
		}
		time.Sleep(time.Millisecond)
	}
}

// submit sends count requests one after the other, each queued or
// assigned before the next arrives; their prompts are their numbers.
func (q *queueBench) submit(ctx context.Context, count int) <-chan error {
	q.t.Helper()
	errs := make(chan error, count)
	for range count {
		id := q.next
		q.next++
		w0, h0, r0 := q.state()
		q.wg.Add(1)
		go func() {
			defer q.wg.Done()
			errs <- q.b.Completion(ctx, CompletionRequest{Prompt: strconv.Itoa(id)}, func(CompletionResponse) {})
		}()
		q.settle("submitting", func(w, h, r int) bool { return w+h+r == w0+h0+r0+1 })
	}
	return errs
}

// submitPrompt sends one request with the given prompt and waits until it is
// queued or assigned.
func (q *queueBench) submitPrompt(ctx context.Context, prompt string) {
	q.t.Helper()
	w0, h0, r0 := q.state()
	q.wg.Add(1)
	go func() {
		defer q.wg.Done()
		_ = q.b.Completion(ctx, CompletionRequest{Prompt: prompt}, func(CompletionResponse) {})
	}()
	q.settle("submitting", func(w, h, r int) bool { return w+h+r == w0+h0+r0+1 })
}

// withPromptSpeeds gives the sides of the real 8B measurement their prompt
// speeds: this Mac 480 tok/s, the worker 1100.
func withPromptSpeeds(b *bothRunner) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.promptSpeed = [2]float64{480, 1100}
	b.hasPromptSpeed = [2]bool{true, true}
}

// longPrompt is 80 000 bytes, 20 000 tokens at 4 bytes per token: 41.7 s
// to process here, 18.2 s on the worker.
var longPrompt = strings.Repeat("the conversation so far ", 80000/24)

// The second turn of a conversation that ran here, with a long prompt: here
// only its new part needs processing (~0 s) and the answer of 256 tokens
// takes 256/37 = 6.9 s; on the worker, free and faster, the whole prompt
// takes 18.2 s before 256/92 = 2.8 s of answer. It stays here.
func TestBothSecondTurnStaysWhereCached(t *testing.T) {
	q := newQueueBench(t, 16, thisMac, workerMac, true)
	withPromptSpeeds(q.b)
	q.b.mu.Lock()
	q.b.prompts[bothLocal] = []string{longPrompt}
	q.b.mu.Unlock()
	q.submitPrompt(t.Context(), longPrompt+"and the next question")
	if w, h, r := q.state(); w != 0 || h != 1 || r != 0 {
		t.Errorf("waiting %d, here %d, worker %d; want the second turn here", w, h, r)
	}
}

// A short second turn goes to the faster side: here 6.9 s against
// 12 bytes / 4 / 1100 + 2.8 s on the worker.
func TestBothShortSecondTurnGoesFaster(t *testing.T) {
	q := newQueueBench(t, 16, thisMac, workerMac, true)
	withPromptSpeeds(q.b)
	q.b.mu.Lock()
	q.b.prompts[bothLocal] = []string{"hi"}
	q.b.mu.Unlock()
	q.submitPrompt(t.Context(), "hi, and then")
	if w, h, r := q.state(); w != 0 || h != 0 || r != 1 {
		t.Errorf("waiting %d, here %d, worker %d; want the worker", w, h, r)
	}
}

// tailWith runs the rule on a full worker with this Mac running one stream
// and waiting short requests whose tail has the given prompt; it reports
// whether the tail went here.
func tailWith(t *testing.T, waiting int, tailPrompt string) bool {
	t.Helper()
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.parallel = 16
	for i, s := range [2]sideSpeeds{thisMac, workerMac} {
		b.speedAlone[i], b.speedLoaded[i] = s.alone, s.loaded
		b.hasAlone[i], b.hasLoaded[i] = true, true
	}
	withPromptSpeeds(b)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.inflight = [2]int{1, 16}
	var tail *bothWaiter
	for i := range waiting {
		w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: "short " + strconv.Itoa(i)}
		if i == waiting-1 {
			w.prompt, tail = tailPrompt, w
		}
		b.queue = append(b.queue, w)
	}
	b.schedule()
	select {
	case a := <-tail.ch:
		return a.side == bothLocal
	default:
		return false
	}
}

// A long uncached tail goes here only when that still finishes sooner.
// Here: 41.7 s of prompt + 256/12 = 21.3 s of answer = 63 s. Waiting for the
// worker with p ahead: (p/16 + 0.5) × 256/35 + 18.2 s + 7.3 s. With p = 23
// (where a short tail goes here) that is 39.7 s: it waits. With p = 199 it
// is 120 s: it goes here.
func TestBothLongTailOnlyWhenSooner(t *testing.T) {
	if !tailWith(t, 24, "short tail") {
		t.Error("p = 23, short prompt: the tail did not go here")
	}
	if tailWith(t, 24, longPrompt) {
		t.Error("p = 23, long prompt: the tail went here, 63 s against 39.7 s")
	}
	if !tailWith(t, 200, longPrompt) {
		t.Error("p = 199, long prompt: the tail stayed, 63 s against 120 s")
	}
}

// A worker side that goes down takes its cached prompts with it.
func TestBothRestartedSideHasNoCachedPrompts(t *testing.T) {
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.mu.Lock()
	b.prompts[bothRemote] = []string{longPrompt}
	b.hasPromptSpeed[bothRemote] = true
	b.mu.Unlock()
	b.remoteDown(nil, errors.New("test"))
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.prompts[bothRemote]) != 0 || b.cachedBytes(bothRemote, longPrompt) != 0 {
		t.Errorf("cached prompts kept: %d", len(b.prompts[bothRemote]))
	}
}

// Finished requests teach the prompt speed (not from fewer than 64
// processed tokens), the bytes per token and the length of answers; a side
// remembers the prompts of its last N winning runs.
func TestBothPromptLearning(t *testing.T) {
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.parallel = 2
	start := func(prompt string) bothAssignment {
		b.mu.Lock()
		defer b.mu.Unlock()
		w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: prompt}
		b.assign(w, bothLocal)
		return <-w.ch
	}
	prompt := strings.Repeat("ab", 300) // 600 bytes
	b.finish(start(prompt), bothMetrics{evalCount: 40, evalDuration: time.Second, promptCount: 63, promptDuration: time.Second})
	if b.hasPromptSpeed[bothLocal] {
		t.Error("63 processed tokens gave a prompt speed")
	}
	// 150 tokens in all as llama-server reports them, 50 of them cached: 100
	// processed in 0.5 s
	cached := 50
	b.finish(start(prompt+"x"), bothMetrics{evalCount: 60, evalDuration: time.Second, promptCount: 150, promptCached: &cached, promptDuration: time.Second / 2})
	if !b.hasPromptSpeed[bothLocal] || b.promptSpeed[bothLocal] != 200 {
		t.Errorf("prompt speed %v, want 200", b.promptSpeed[bothLocal])
	}
	// 601 bytes in 150 tokens, the cached ones counted once
	if want := 601.0 / 150; math.Abs(b.bytesPerToken[bothLocal]-want) > 1e-9 {
		t.Errorf("bytes per token %v, want %v", b.bytesPerToken[bothLocal], want)
	}
	if want := 0.7*40 + 0.3*60; math.Abs(b.outAvg-want) > 1e-9 {
		t.Errorf("average answer %v, want %v", b.outAvg, want)
	}
	b.mu.Lock()
	for _, p := range []string{"first", "second", "third"} {
		b.rememberPrompt(bothLocal, p)
	}
	got := b.prompts[bothLocal]
	b.mu.Unlock()
	if len(got) != 2 || got[1] != "third" {
		t.Errorf("cached prompts %q, want the last 2", got)
	}
}

// A cache hit measures the prompt speed by the processed tokens only: 4000
// in all, 3900 cached, 100 processed in 0.1 s is 1000 tok/s, not 40 000;
// the bytes per token use the 4000 once.
func TestBothPromptCacheHit(t *testing.T) {
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	prompt := strings.Repeat("abcd", 4000) // 16 000 bytes
	b.mu.Lock()
	w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: prompt}
	b.assign(w, bothRemote)
	b.mu.Unlock()
	cached := 3900
	b.finish(<-w.ch, bothMetrics{promptCount: 4000, promptCached: &cached, promptDuration: 100 * time.Millisecond})
	if b.promptSpeed[bothRemote] != 1000 {
		t.Errorf("prompt speed %v, want 1000", b.promptSpeed[bothRemote])
	}
	if b.bytesPerToken[bothRemote] != 4 {
		t.Errorf("bytes per token %v, want 16000/4000 = 4", b.bytesPerToken[bothRemote])
	}
}

// After the start-up calibration the speeds of both sides are recorded
// once per load, for the worker by its name.
func TestBothRecordsSpeedsOnce(t *testing.T) {
	type call struct {
		worker, model string
		here, there   cluster.Speed
	}
	var calls []call
	old := bothRecordSpeeds
	bothRecordSpeeds = func(worker, model string, here, there cluster.Speed) error {
		calls = append(calls, call{worker, model, here, there})
		return nil
	}
	t.Cleanup(func() { bothRecordSpeeds = old })
	b := newTestBoth(t, &fakeSide{tps: 37}, &fakeSide{tps: 92}, nil)
	b.workerName, b.modelName = "m5", "qwen2.5:0.5b"
	for range 2 {
		if _, err := b.Load(t.Context(), ml.SystemInfo{}, nil, false); err != nil {
			t.Fatal(err)
		}
	}
	want := call{"m5", "qwen2.5:0.5b", cluster.Speed{Gen: 37}, cluster.Speed{Gen: 92}}
	if len(calls) != 1 || calls[0] != want {
		t.Errorf("recorded %+v, want once %+v", calls, want)
	}
}

// release finishes one request running on side and waits until the
// composite has handed out the free slot or kept it.
func (q *queueBench) release(side *fakeSide) {
	q.t.Helper()
	w, h, r := q.state()
	before := w + h + r
	side.gate <- struct{}{}
	q.settle("releasing", func(w, h, r int) bool { return w+h+r == before-1 })
}

// The Macs as measured, N = 16: the worker 92 tok/s alone and 35 per stream
// with 16, this Mac 37 alone and 12 with 16. One more stream on a side that
// runs c gets est(c+1) = alone * (loaded/alone)^(ln(c+1)/ln 16).
// Worker: est(13) = 37.6, est(14) = 36.7, est(15) = 35.8.
// Here: est(1) = 37, est(2) = 27.9, est(4) = 21.0, est(5) = 19.2.
var (
	workerMac = sideSpeeds{92, 35}
	thisMac   = sideSpeeds{37, 12}
)

func TestBothQueueOneRequest(t *testing.T) {
	// 92 alone on the worker against 37 here
	q := newQueueBench(t, 16, thisMac, workerMac, true)
	q.submit(t.Context(), 1)
	if w, h, r := q.state(); w != 0 || h != 0 || r != 1 {
		t.Errorf("waiting %d, here %d, worker %d; want the worker", w, h, r)
	}
}

func TestBothQueueThirteen(t *testing.T) {
	// the 13th: est(13) = 37.6 on the worker beats 37 alone here
	q := newQueueBench(t, 16, thisMac, workerMac, true)
	q.submit(t.Context(), 13)
	if w, h, r := q.state(); w != 0 || h != 0 || r != 13 {
		t.Errorf("waiting %d, here %d, worker %d; want all 13 on the worker", w, h, r)
	}
}

func TestBothQueueSixteen(t *testing.T) {
	// the 14th: est(14) = 36.7 on the worker < 37 alone here: here. The
	// 15th and 16th: 36.7 and 35.8 on the worker against est(2) = 27.9 here.
	q := newQueueBench(t, 16, thisMac, workerMac, true)
	q.submit(t.Context(), 16)
	if w, h, r := q.state(); w != 0 || h != 1 || r != 15 {
		t.Fatalf("waiting %d, here %d, worker %d; want 0, 1, 15", w, h, r)
	}
	q.settle("started here", func(int, int, int) bool { return len(q.local.startedPrompts()) == 1 })
	if got := q.local.startedPrompts(); got[0] != "13" {
		t.Errorf("here started %q, want the 14th (13)", got)
	}
}

// scheduleTails runs the rule on a full worker, this Mac running c and
// waiting requests queued, and returns how many this Mac took.
func scheduleTails(t *testing.T, here, worker sideSpeeds, c, waiting int) (taken, left int) {
	t.Helper()
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.parallel = 16
	for i, s := range [2]sideSpeeds{here, worker} {
		b.speedAlone[i], b.speedLoaded[i] = s.alone, s.loaded
		b.hasAlone[i], b.hasLoaded[i] = s.alone > 0, s.loaded > 0
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.inflight = [2]int{c, 16}
	for range waiting {
		b.queue = append(b.queue, &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1})
	}
	b.schedule()
	return b.inflight[bothLocal] - c, len(b.queue)
}

// With the worker full this Mac takes the tail exactly while
// 1/loaded_here < (p/16 + 1.5)/loaded_worker, p the requests ahead of the
// tail; this Mac runs one stream, so the worker (full, 35) is the better
// side against est_here(2) = 27.9.
func TestBothQueueTailRule(t *testing.T) {
	// 1/12 = 0.0833 against (22/16 + 1.5)/35 = 0.0821: not taken
	if taken, _ := scheduleTails(t, thisMac, workerMac, 1, 23); taken != 0 {
		t.Errorf("p = 22: taken %d, want 0", taken)
	}
	// (23/16 + 1.5)/35 = 0.0839 > 0.0833: taken; then p = 22: not
	if taken, left := scheduleTails(t, thisMac, workerMac, 1, 24); taken != 1 || left != 23 {
		t.Errorf("p = 23: taken %d, left %d; want 1 and 23", taken, left)
	}
	// Only alone known, 422 and 167: derived loaded 160 and 63.3, so
	// 1/63.3 = 0.0158 against (16/16 + 1.5)/160 = 0.0156: not taken
	if taken, _ := scheduleTails(t, sideSpeeds{167, 0}, sideSpeeds{422, 0}, 1, 17); taken != 0 {
		t.Errorf("derived, p = 16: taken %d, want 0", taken)
	}
	// (17/16 + 1.5)/160 = 0.0160 > 0.0158: taken
	if taken, left := scheduleTails(t, sideSpeeds{167, 0}, sideSpeeds{422, 0}, 1, 18); taken != 1 || left != 17 {
		t.Errorf("derived, p = 17: taken %d, left %d; want 1 and 17", taken, left)
	}
}

// The run that went wrong with one speed per side: the worker full at 30
// per stream, this Mac idle at 37 alone, 16 waiting. This Mac's first
// stream (37) beats the worker's loaded 30, so it takes the head; after
// that a tail needs 1/12 = 0.0833 < (p/16 + 1.5)/30, i.e. p > 16, and with
// 15 waiting none passes: 1 runs here and 15 wait for the worker.
func TestBothQueueLoadedWorkerAgainstIdleHere(t *testing.T) {
	taken, left := scheduleTails(t, thisMac, sideSpeeds{92, 30}, 0, 16)
	if taken != 1 || left != 15 {
		t.Errorf("taken here %d, left %d; want 1 and 15", taken, left)
	}
}

// A long queue keeps both sides full while more than 23 wait: the tail
// goes to this Mac at c = 15 while 1/12 = 0.0833 < (p/16 + 1.5)/35, i.e.
// p >= 23, and the worker takes the head whenever a slot frees.
func TestBothQueueLong(t *testing.T) {
	q := newQueueBench(t, 16, thisMac, workerMac, true)
	q.submit(t.Context(), 96)
	for step := 0; ; step++ {
		w, h, r := q.state()
		if w > 23 && (h != 16 || r != 16) {
			t.Fatalf("step %d: waiting %d, here %d, worker %d; want both sides full", step, w, h, r)
		}
		if w == 0 {
			break
		}
		// the worker finishes about three times as many
		if step%4 == 3 && h > 0 {
			q.release(q.local)
		} else {
			q.release(q.remote)
		}
	}
}

// Only this Mac up: it serves the queue in order, with or without a speed.
func TestBothQueueOneSide(t *testing.T) {
	q := newQueueBench(t, 2, sideSpeeds{}, sideSpeeds{}, false)
	q.submit(t.Context(), 4)
	q.settle("first two", func(int, int, int) bool { return len(q.local.startedPrompts()) == 2 })
	q.release(q.local)
	q.settle("third", func(int, int, int) bool { return len(q.local.startedPrompts()) == 3 })
	q.release(q.local)
	q.settle("fourth", func(int, int, int) bool { return len(q.local.startedPrompts()) == 4 })
	got := q.local.startedPrompts()
	if !slices.Contains(got[:2], "0") || !slices.Contains(got[:2], "1") || got[2] != "2" || got[3] != "3" {
		t.Errorf("order %q, want 0 and 1, then 2, then 3", got)
	}
}

// A side whose calibration failed gets nothing while fewer than N wait and
// the other side is up: N = 2, the worker takes 2, and of the 2 waiting the
// tail has p = 1 < 2 ahead of it.
func TestBothQueueUnmeasuredSide(t *testing.T) {
	q := newQueueBench(t, 2, sideSpeeds{}, workerMac, true)
	q.submit(t.Context(), 4)
	if w, h, r := q.state(); w != 2 || h != 0 || r != 2 {
		t.Errorf("waiting %d, here %d, worker %d; want 2, 0, 2", w, h, r)
	}
	// a fifth arrives: the tail has p = 2 = N ahead of it and runs here
	q.submit(t.Context(), 1)
	if w, h, r := q.state(); w != 2 || h != 1 || r != 2 {
		t.Errorf("waiting %d, here %d, worker %d; want 2, 1, 2", w, h, r)
	}
}

// Speeds alone only, the worker 422 and this Mac 167, N = 16: the loaded
// speeds are derived as alone * 16^-0.35 = alone * 0.379: 160 and 63.3.
// est(k) = alone * 0.379^(ln k / ln 16). The worker takes requests 1-14
// (its 14th stream gets 167.6 > 167 alone here); the 15th goes here (163.6
// on the worker < 167); the 16th goes to the worker (163.6 against 131.0 for
// a second stream here): 15 on the worker, 1 here.
func TestBothQueueDerivedLoaded(t *testing.T) {
	q := newQueueBench(t, 16, sideSpeeds{167, 0}, sideSpeeds{422, 0}, true)
	q.submit(t.Context(), 16)
	if w, h, r := q.state(); w != 0 || h != 1 || r != 15 {
		t.Errorf("waiting %d, here %d, worker %d; want 0, 1, 15", w, h, r)
	}
}

// 32 at once with the same speeds: whatever runs here is what the tail rule
// allows, so with the worker full the rule takes nothing more now.
func TestBothQueueDerivedLoadedThirtyTwo(t *testing.T) {
	q := newQueueBench(t, 16, sideSpeeds{167, 0}, sideSpeeds{422, 0}, true)
	q.submit(t.Context(), 32)
	b := q.b
	b.mu.Lock()
	defer b.mu.Unlock()
	w, h, r := len(b.queue), b.inflight[bothLocal], b.inflight[bothRemote]
	if r != 16 || h+r+w != 32 {
		t.Fatalf("waiting %d, here %d, worker %d", w, h, r)
	}
	if w > 0 && h < 16 && 1/b.loadedSpeed(bothLocal) < (float64(w-1)/16+1.5)/b.loadedSpeed(bothRemote) {
		t.Errorf("here %d with %d waiting: the tail rule would take one more", h, w)
	}
	if h > 16 {
		t.Errorf("here %d", h)
	}
}

// A waiting request whose context ends leaves the queue; the next is served.
func TestBothQueueCancelWhileWaiting(t *testing.T) {
	q := newQueueBench(t, 1, sideSpeeds{}, sideSpeeds{}, false)
	q.submit(t.Context(), 1)
	ctx, cancel := context.WithCancel(t.Context())
	cancelled := q.submit(ctx, 1)
	q.submit(t.Context(), 1)
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled request: %v", err)
	}
	if w, _, _ := q.state(); w != 1 {
		t.Fatalf("waiting %d after the cancel, want 1", w)
	}
	q.release(q.local)
	q.settle("next served", func(int, int, int) bool { return len(q.local.startedPrompts()) == 2 })
	if got := q.local.startedPrompts(); !slices.Equal(got, []string{"0", "2"}) {
		t.Errorf("order %q", got)
	}
}

// A request alone from start to finish feeds the speed alone, one with the
// side full at its start and its finish the loaded speed, a mixed one
// nothing. The first value sets a speed, later ones blend.
func TestBothSpeedMeasured(t *testing.T) {
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.parallel = 4
	start := func(side int) bothAssignment {
		b.mu.Lock()
		defer b.mu.Unlock()
		w := &bothWaiter{ch: make(chan bothAssignment, 1)}
		b.assign(w, side)
		return <-w.ch
	}

	// alone
	a := start(bothLocal)
	b.done(a, 50, time.Second)
	if !b.hasAlone[bothLocal] || b.speedAlone[bothLocal] != 50 || b.hasLoaded[bothLocal] {
		t.Fatalf("alone: %v %v", b.speedAlone, b.hasLoaded)
	}
	a = start(bothLocal)
	b.done(a, 100, time.Second)
	if want := 0.7*50 + 0.3*100; math.Abs(b.speedAlone[bothLocal]-want) > 1e-9 {
		t.Errorf("blended speed alone %v, want %v", b.speedAlone[bothLocal], want)
	}

	// mixed: started alone, another started while it ran; the side already
	// has a speed, which mixed requests do not change
	b.mu.Lock()
	b.recordSpeed(bothRemote, false, 90)
	b.mu.Unlock()
	first := start(bothRemote)
	second := start(bothRemote)
	b.done(first, 40, time.Second)
	b.done(second, 40, time.Second)
	if b.speedAlone[bothRemote] != 90 || b.hasLoaded[bothRemote] {
		t.Errorf("mixed requests fed a speed: alone %v loaded %v", b.speedAlone, b.speedLoaded)
	}
	// a side without a speed gets one from its first finished request
	third, fourth := start(bothLocal), start(bothLocal)
	b.mu.Lock()
	b.forget(bothLocal)
	b.mu.Unlock()
	b.done(third, 40, time.Second)
	b.done(fourth, 60, time.Second)
	if !b.hasAlone[bothLocal] || b.speedAlone[bothLocal] != 40 {
		t.Errorf("first request of an unmeasured side: alone %v", b.speedAlone)
	}

	// loaded: the side full at its start and at its finish
	var full []bothAssignment
	for range 4 {
		full = append(full, start(bothRemote))
	}
	b.done(full[3], 30, time.Second)
	if !b.hasLoaded[bothRemote] || b.speedLoaded[bothRemote] != 30 {
		t.Errorf("loaded: %v", b.speedLoaded)
	}
	for _, a := range full[:3] {
		b.done(a, 99, time.Second)
	}
	if b.speedLoaded[bothRemote] != 30 {
		t.Errorf("requests that did not start full fed the loaded speed: %v", b.speedLoaded)
	}
}

// Load returns only after both sides were calibrated, a failed calibration
// leaving its side without a speed; a restarted worker side is calibrated
// before it is offered to the queue.
func TestBothCalibration(t *testing.T) {
	old := bothRetryFirst
	bothRetryFirst = 10 * time.Millisecond
	t.Cleanup(func() { bothRetryFirst = old })
	release := make(chan struct{})
	local := &fakeSide{tps: 0} // its calibration fails
	remote := &fakeSide{tps: 92, onCalibrate: func() { <-release }}
	fresh := &fakeSide{tps: 50}
	b := newTestBoth(t, local, remote, func() (LlamaServer, error) { return fresh, nil })

	loaded := make(chan error, 1)
	go func() {
		_, err := b.Load(t.Context(), ml.SystemInfo{}, nil, false)
		loaded <- err
	}()
	select {
	case <-loaded:
		t.Fatal("Load returned before the worker's calibration did")
	case <-time.After(50 * time.Millisecond):
	}
	close(release)
	if err := <-loaded; err != nil {
		t.Fatalf("a failed calibration failed the load: %v", err)
	}
	b.mu.Lock()
	measuredHere, measuredWorker, workerSpeed := b.measured(bothLocal), b.measured(bothRemote), b.speedAlone[bothRemote]
	b.mu.Unlock()
	if measuredHere || !measuredWorker || workerSpeed != 92 {
		t.Errorf("after load: here %v, worker %v at %v", measuredHere, measuredWorker, workerSpeed)
	}
	if remote.calls.Load() != 0 || local.calls.Load() != 0 {
		t.Error("a calibration counted as a request")
	}

	// the restarted worker side has its speed the moment it is offered
	b.remoteDown(nil, errors.New("test"))
	deadline := time.Now().Add(2 * time.Second)
	for {
		b.mu.Lock()
		up, measured, speed := b.remote == LlamaServer(fresh), b.measured(bothRemote), b.speedAlone[bothRemote]
		b.mu.Unlock()
		if up {
			if !measured || speed != 50 {
				t.Errorf("restarted worker side offered unmeasured (speed %v)", speed)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("worker side not started again")
		}
		time.Sleep(time.Millisecond)
	}
	if fresh.calibration.Load() != 1 {
		t.Errorf("restarted worker calibrated %d times", fresh.calibration.Load())
	}
}

func TestBothSingleRequestGoesToWorker(t *testing.T) {
	local, remote := &fakeSide{}, &fakeSide{}
	b := newTestBoth(t, local, remote, nil)
	b.hedge = false // the hand-out alone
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
	// this machine has no speed here, so the restarted worker side, once
	// calibrated, takes the next request
	fresh := &fakeSide{tps: 50}
	var starts atomic.Int32
	local, remote := &fakeSide{}, &fakeSide{failGone: true}
	b := newTestBoth(t, local, remote, func() (LlamaServer, error) {
		starts.Add(1)
		return fresh, nil
	})
	// the retry after a failure, not a second run, is under test here
	b.hedge = false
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
	ready := func() bool {
		b.mu.Lock()
		defer b.mu.Unlock()
		return b.remote == LlamaServer(fresh) && b.measured(bothRemote)
	}
	for !ready() {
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
	// while the worker side is started again its devices keep its last size
	b.remoteDown(nil, errors.New("test"))
	if got := b.VRAMByGPU(r[0].DeviceID); got != 7 {
		t.Errorf("worker device while it reloads %d, want its last size 7", got)
	}
	if total, vram := b.MemorySize(); total != 107 || vram != 107 {
		t.Errorf("memory while the worker reloads %d/%d, want 107", total, vram)
	}
	b.Close()
	if got := b.VRAMByGPU(r[0].DeviceID); got != 0 {
		t.Errorf("worker device after Close %d", got)
	}
}

// A worker side that never ran reports what this machine's side holds while
// it is started.
func TestBothVRAMFirstStart(t *testing.T) {
	b := newTestBoth(t, &fakeSide{vram: 100}, nil, nil)
	b.remoteDown(nil, errors.New("starting it failed"))
	_, r := bothDevices()
	if got := b.VRAMByGPU(r[0].DeviceID); got != 100 {
		t.Errorf("worker device during its first start %d, want this machine's 100", got)
	}
}

// A failure reported for a worker side that has been replaced leaves the
// replacement up.
func TestBothStaleRemoteDown(t *testing.T) {
	old, fresh := &fakeSide{}, &fakeSide{}
	b := newTestBoth(t, &fakeSide{}, fresh, nil)
	b.remoteDown(old, errors.New("late failure of the old side"))
	if b.currentRemote() != LlamaServer(fresh) || fresh.closed.Load() {
		t.Errorf("the healthy replacement was taken down")
	}
}

// A request that fails on the worker before any output while the worker
// still reports alive is answered from this machine; the worker stays up.
func TestBothPreOutputFailureOnAliveWorker(t *testing.T) {
	local, remote := &fakeSide{}, &fakeSide{failAlive: true}
	b := newTestBoth(t, local, remote, nil)
	b.hedge = false // the retry, not a second run, is under test
	if err := b.Completion(t.Context(), CompletionRequest{}, func(CompletionResponse) {}); err != nil {
		t.Fatalf("request failed: %v", err)
	}
	if remote.calls.Load() != 1 || local.calls.Load() != 1 {
		t.Errorf("worker %d, here %d; want one each", remote.calls.Load(), local.calls.Load())
	}
	if b.currentRemote() == nil || remote.closed.Load() {
		t.Error("the worker side was marked down by a failure alone")
	}
}

// A sample shorter than a calibration measures nothing.
func TestBothShortSampleIgnored(t *testing.T) {
	b := newTestBoth(t, &fakeSide{}, &fakeSide{}, nil)
	b.mu.Lock()
	w := &bothWaiter{ch: make(chan bothAssignment, 1)}
	b.assign(w, bothLocal)
	b.mu.Unlock()
	b.done(<-w.ch, 1, time.Microsecond)
	if b.hasAlone[bothLocal] || b.hasLoaded[bothLocal] {
		t.Errorf("a 1-token answer gave a speed: %v", b.speedAlone)
	}
}

// A side without a speed serves the queue when the other side is down.
func TestBothUnmeasuredSideAloneServes(t *testing.T) {
	q := newQueueBench(t, 2, sideSpeeds{}, sideSpeeds{}, false)
	q.submit(t.Context(), 2)
	if _, h, _ := q.state(); h != 2 {
		t.Errorf("here %d, want 2", h)
	}
}

// An embedding model gets the plain runner of this machine, not a composite.
func TestBothEmbeddingGetsPlainRunner(t *testing.T) {
	plain := &fakeSide{}
	old := bothPlainRunner
	bothPlainRunner = func([]ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, string, LlamaServerConfig) (LlamaServer, error) {
		return plain, nil
	}
	t.Cleanup(func() { bothPlainRunner = old })
	f := loadTestGGUF(t, gguftest.KV{"general.architecture": "bert", "bert.pooling_type": uint32(1)})
	l, r := bothDevices()
	s, err := newBothServer(append(l, r...), "embed.gguf", f, nil, nil, api.Options{}, 1, "", LlamaServerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if s != LlamaServer(plain) {
		t.Errorf("embedding model got %T, want the plain runner", s)
	}
}

// After Close every waiting and arriving request fails at once.
func TestBothRequestsAfterClose(t *testing.T) {
	q := newQueueBench(t, 1, sideSpeeds{}, sideSpeeds{}, false)
	q.submit(t.Context(), 1)
	waiting := q.submit(t.Context(), 1)
	q.b.Close()
	if err := <-waiting; !errors.Is(err, errBothUnloaded) {
		t.Errorf("waiting request: %v", err)
	}
	if err := q.b.Completion(t.Context(), CompletionRequest{}, func(CompletionResponse) {}); !errors.Is(err, errBothUnloaded) {
		t.Errorf("arriving request: %v", err)
	}
}
