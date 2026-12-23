package llm

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

// hedgeSide is a side whose every request does what behave says; it has no
// speed of its own (its calibration fails).
type hedgeSide struct {
	LlamaServer
	name   string
	behave func(ctx context.Context, name string, fn func(CompletionResponse)) error
	calls  atomic.Int32
}

func (h *hedgeSide) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	if strings.HasSuffix(req.Prompt, bothCalibrationPrompt) {
		return errors.New("no calibration here")
	}
	h.calls.Add(1)
	// as the runner does with num_predict and truncation
	if req.Options != nil {
		req.Options.NumPredict = int(h.calls.Load())
	}
	return h.behave(ctx, h.name, fn)
}

func (h *hedgeSide) HasExited() bool                  { return false }
func (h *hedgeSide) ContextLength() int               { return 0 }
func (h *hedgeSide) Close() error                     { return nil }
func (h *hedgeSide) MemorySize() (total, vram uint64) { return 0, 0 }

// answer emits a side's complete answer: two parts and the final response.
func answer(name string, fn func(CompletionResponse)) {
	fn(CompletionResponse{Content: name + "1"})
	fn(CompletionResponse{Content: name + "2"})
	fn(CompletionResponse{Content: name + "3", Done: true})
}

func answerNow(_ context.Context, name string, fn func(CompletionResponse)) error {
	answer(name, fn)
	return nil
}

func answerNever(ctx context.Context, _ string, _ func(CompletionResponse)) error {
	<-ctx.Done()
	return ctx.Err()
}

func answerAfter(d time.Duration) func(context.Context, string, func(CompletionResponse)) error {
	return func(ctx context.Context, name string, fn func(CompletionResponse)) error {
		select {
		case <-time.After(d):
		case <-ctx.Done():
			return ctx.Err()
		}
		answer(name, fn)
		return nil
	}
}

func newHedgeBoth(t *testing.T, local, remote *hedgeSide, n int) *bothRunner {
	t.Helper()
	l, r := bothDevices()
	b := newBothRunner(local, remote, l, r, n, func() (LlamaServer, error) { return nil, errors.New("no restart in this test") })
	t.Cleanup(func() {
		b.Close()
		waitIdle(t, b)
	})
	return b
}

// measure gives both sides speeds alone (N = 1: loaded equals alone).
func measure(b *bothRunner, here, worker float64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.speedAlone = [2]float64{here, worker}
	b.speedLoaded = b.speedAlone
	b.hasAlone = [2]bool{true, true}
	b.hasLoaded = [2]bool{true, true}
}

// waitIdle waits until no run holds a slot and no request runs.
func waitIdle(t *testing.T, b *bothRunner) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for {
		b.mu.Lock()
		idle := b.inflight == [2]int{} && len(b.running) == 0 && len(b.seconds[0])+len(b.seconds[1]) == 0
		inflight := b.inflight
		b.mu.Unlock()
		if idle {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("not idle: inflight %v", inflight)
		}
		time.Sleep(time.Millisecond)
	}
}

func hedges(b *bothRunner) bothHedges {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.hedges
}

// collect runs one request and returns what reached the caller.
func collect(ctx context.Context, b *bothRunner, buffered bool) ([]string, error) {
	var mu sync.Mutex
	var got []string
	err := b.Completion(ctx, CompletionRequest{Prompt: "p", Buffered: buffered}, func(r CompletionResponse) {
		mu.Lock()
		got = append(got, r.Content)
		mu.Unlock()
	})
	mu.Lock()
	defer mu.Unlock()
	return got, err
}

// The worker never answers; this machine is free with nothing waiting: once
// the worker's run has taken longer than this machine's estimate for the
// whole request (256/1000 = 0.26 s) a second run starts here, wins, and the
// caller gets its answer once and in order; the worker's run is cancelled.
func TestBothSecondRunWinsBuffered(t *testing.T) {
	var cancelled atomic.Bool
	local := &hedgeSide{name: "here", behave: answerAfter(10 * time.Millisecond)}
	remote := &hedgeSide{name: "worker", behave: func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		err := answerNever(ctx, n, fn)
		cancelled.Store(true)
		return err
	}}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 1000, 2560)
	got, err := collect(t.Context(), b, true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []string{"here1", "here2", "here3"}) {
		t.Errorf("caller got %q", got)
	}
	waitIdle(t, b)
	if !cancelled.Load() {
		t.Error("the losing run was not cancelled")
	}
	if h := hedges(b); h.started != 1 || h.won != 1 {
		t.Errorf("hedges %+v", h)
	}
}

// The first run finishes first: the second, started after this machine's
// estimate of 256/25600 = 10 ms, is cancelled; the output passed on once.
func TestBothFirstRunFinishesFirst(t *testing.T) {
	local := &hedgeSide{name: "here", behave: answerNever}
	remote := &hedgeSide{name: "worker", behave: answerAfter(50 * time.Millisecond)}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 25600, 51200)
	got, err := collect(t.Context(), b, true)
	if err != nil || !slices.Equal(got, []string{"worker1", "worker2", "worker3"}) {
		t.Errorf("caller got %q, %v", got, err)
	}
	waitIdle(t, b)
	if h := hedges(b); h.started != 1 || h.won != 0 {
		t.Errorf("hedges %+v", h)
	}
}

// A streaming request that passed output on is never run a second time.
func TestBothStreamingWithOutputNotRestarted(t *testing.T) {
	release := make(chan struct{})
	local := &hedgeSide{name: "here", behave: answerNow}
	remote := &hedgeSide{name: "worker", behave: func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		fn(CompletionResponse{Content: n + "1"})
		select {
		case <-release:
		case <-ctx.Done():
			return ctx.Err()
		}
		fn(CompletionResponse{Content: n + "2", Done: true})
		return nil
	}}
	b := newHedgeBoth(t, local, remote, 1)
	// the worker is the faster side and answers at once
	measure(b, 100, 2560)
	done := make(chan []string)
	go func() {
		got, _ := collect(t.Context(), b, false)
		done <- got
	}()
	time.Sleep(300 * time.Millisecond)
	close(release)
	if got := <-done; !slices.Equal(got, []string{"worker1", "worker2"}) {
		t.Errorf("caller got %q", got)
	}
	if h := hedges(b); h.started != 0 {
		t.Errorf("second runs %d for a request that had passed output on", h.started)
	}
}

// A streaming request without output yet is run a second time once it has
// run longer than this machine's estimate; the run that answers first wins.
func TestBothStreamingWithoutOutputRestarted(t *testing.T) {
	local := &hedgeSide{name: "here", behave: answerAfter(5 * time.Millisecond)}
	remote := &hedgeSide{name: "worker", behave: answerNever}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 1000, 2560)
	got, err := collect(t.Context(), b, false)
	if err != nil || !slices.Equal(got, []string{"here1", "here2", "here3"}) {
		t.Errorf("caller got %q, %v", got, err)
	}
	// the counters move when the runs have returned
	waitIdle(t, b)
	if h := hedges(b); h.started != 1 || h.won != 1 {
		t.Errorf("hedges %+v", h)
	}
}

// findRunning is the running request with the given prompt.
func findRunning(b *bothRunner, prompt string) *bothReq {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, r := range b.running {
		if r.prompt == prompt {
			return r
		}
	}
	return nil
}

// A waiting request that the free side takes gets the slot; a second run
// holding it is cancelled for a new arrival.
func TestBothWaitingRequestBeforeSecondRun(t *testing.T) {
	gate := make(chan struct{})
	blocked := func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		select {
		case <-gate:
		case <-ctx.Done():
			return ctx.Err()
		}
		answer(n, fn)
		return nil
	}
	local := &hedgeSide{name: "here", behave: blocked}
	remote := &hedgeSide{name: "worker", behave: blocked}
	b := newHedgeBoth(t, local, remote, 1)
	// worker 100, here 80, N = 1: A runs on the worker (2.56 s), a second
	// run here would take 3.2 s: none. B then waits for the full worker and
	// takes the tail here: 1/80 = 0.0125 < 1.5/100 = 0.015.
	measure(b, 80, 100)
	var wg sync.WaitGroup
	send := func(prompt string) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = b.Completion(t.Context(), CompletionRequest{Prompt: prompt}, func(CompletionResponse) {})
		}()
	}
	send("A")
	waitFor(t, func() bool { return findRunning(b, "A") != nil })
	if h := hedges(b); h.started != 0 {
		t.Fatalf("second run while the estimates say the worker finishes first: %+v", h)
	}
	send("B")
	waitFor(t, func() bool { return findRunning(b, "B") != nil })
	if h := hedges(b); h.started != 0 {
		t.Errorf("second run although B took the free side: %+v", h)
	}
	close(gate)
	wg.Wait()
	waitIdle(t, b)
}

func findRunningLocked(b *bothRunner, prompt string) *bothReq {
	for _, r := range b.running {
		if r.prompt == prompt {
			return r
		}
	}
	return nil
}

func waitFor(t *testing.T, ok func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for !ok() {
		if time.Now().After(deadline) {
			t.Fatal("condition not reached")
		}
		time.Sleep(time.Millisecond)
	}
}

// A second run and a request that arrives while it holds the slot: the
// second run of a request younger than the arrival gives way at once (the
// request keeps running on its first side); that of an older request keeps
// its slot, in the order one fast machine would have served them.
func TestBothSecondRunGivesWayToArrival(t *testing.T) {
	for _, younger := range []bool{true, false} {
		t.Run(fmt.Sprintf("younger=%v", younger), func(t *testing.T) {
			secondRunAndArrival(t, younger)
		})
	}
}

func secondRunAndArrival(t *testing.T, younger bool) {
	gate := make(chan struct{})
	blocked := func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		select {
		case <-gate:
		case <-ctx.Done():
			return ctx.Err()
		}
		answer(n, fn)
		return nil
	}
	local := &hedgeSide{name: "here", behave: blocked}
	remote := &hedgeSide{name: "worker", behave: blocked}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 80, 100)
	var wg sync.WaitGroup
	results := make(chan string, 2)
	send := func(prompt string) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var last string
			_ = b.Completion(t.Context(), CompletionRequest{Prompt: prompt}, func(r CompletionResponse) { last = r.Content })
			results <- prompt + ":" + last
		}()
	}
	send("A")
	waitFor(t, func() bool { return findRunning(b, "A") != nil })
	// A is overdue: it has run longer than this machine's estimate
	b.mu.Lock()
	a := findRunningLocked(b, "A")
	a.started = time.Now().Add(-time.Minute)
	if younger {
		a.arrived = time.Now().Add(time.Hour)
	}
	b.schedule()
	b.mu.Unlock()
	if h := hedges(b); h.started != 1 {
		t.Fatalf("no second run of an overdue request: %+v", h)
	}
	send("B")
	if younger {
		waitFor(t, func() bool { return hedges(b).cancelledForWait == 1 })
	} else {
		waitFor(t, func() bool {
			b.mu.Lock()
			defer b.mu.Unlock()
			return len(b.queue) == 1
		})
		if h := hedges(b); h.cancelledForWait != 0 {
			t.Errorf("the second run of an older request gave way: %+v", h)
		}
	}
	b.mu.Lock()
	inflight := b.inflight
	b.mu.Unlock()
	if inflight != [2]int{1, 1} {
		t.Errorf("inflight %v, want one run on each side", inflight)
	}
	close(gate)
	wg.Wait()
	close(results)
	var got []string
	for r := range results {
		got = append(got, r)
	}
	slices.Sort(got)
	if len(got) != 2 || !strings.HasPrefix(got[0], "A:") || !strings.HasPrefix(got[1], "B:") || !strings.HasSuffix(got[0], "3") || !strings.HasSuffix(got[1], "3") {
		t.Errorf("answers %q", got)
	}
	if younger && got[0] != "A:worker3" {
		t.Errorf("A answered by %q after its second run gave way", got[0])
	}
	waitIdle(t, b)
}

// A second run starts only where it is estimated to finish sooner, and only
// on a side with a speed: this machine at 10 tok/s (25.6 s for the
// request) never takes one of a worker run that answers in 50 ms; without
// speeds nothing is estimated and no second run starts.
func TestBothSecondRunByEstimates(t *testing.T) {
	local := &hedgeSide{name: "here", behave: answerNever}
	remote := &hedgeSide{name: "worker", behave: answerAfter(50 * time.Millisecond)}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 10, 1000)
	if _, err := collect(t.Context(), b, true); err != nil {
		t.Fatal(err)
	}
	if h := hedges(b); h.started != 0 {
		t.Errorf("second run against the estimates: %+v", h)
	}

	b2 := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerAfter(50 * time.Millisecond)}, 1)
	if _, err := collect(t.Context(), b2, true); err != nil {
		t.Fatal(err)
	}
	if h := hedges(b2); h.started != 0 {
		t.Errorf("second run on a side without a speed: %+v", h)
	}
}

// With no other event, the timer starts the second run the moment the first
// has run longer than the free side's estimate: the worker never answers,
// this machine (256/256 = 1 s for the request) is free and idle.
func TestBothOverdueRunGetsSecondRun(t *testing.T) {
	local := &hedgeSide{name: "here", behave: answerNow}
	remote := &hedgeSide{name: "worker", behave: answerNever}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 256, 512)
	start := time.Now()
	got, err := collect(t.Context(), b, true)
	took := time.Since(start)
	if err != nil || !slices.Equal(got, []string{"here1", "here2", "here3"}) {
		t.Fatalf("caller got %q, %v", got, err)
	}
	if took < time.Second || took > 2*time.Second {
		t.Errorf("answered after %v, want shortly after 1 s", took)
	}
}

// paced emits n responses with content, one per interval, then the final.
func paced(n int, every time.Duration) func(context.Context, string, func(CompletionResponse)) error {
	return func(ctx context.Context, name string, fn func(CompletionResponse)) error {
		for i := range n {
			select {
			case <-time.After(every):
			case <-ctx.Done():
				return ctx.Err()
			}
			fn(CompletionResponse{Content: fmt.Sprintf("%s%d", name, i)})
		}
		fn(CompletionResponse{Content: name + "end", Done: true})
		return nil
	}
}

// A first run whose pace is known: at one response per 50 ms the rest of
// 256 takes about 12 s after the first 8 (0.4 s), against 0.26 s for the
// whole request here, so the second run starts then and wins.
func TestBothSlowPaceGetsSecondRun(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNow}, &hedgeSide{name: "worker", behave: paced(300, 50*time.Millisecond)}, 1)
	measure(b, 1000, 2560)
	start := time.Now()
	got, err := collect(t.Context(), b, true)
	took := time.Since(start)
	if err != nil || !slices.Equal(got, []string{"here1", "here2", "here3"}) {
		t.Fatalf("caller got %q, %v", got, err)
	}
	if took < 350*time.Millisecond || took > 900*time.Millisecond {
		t.Errorf("answered after %v, want once the pace counts (8 responses, 0.4 s)", took)
	}
}

// A first run with output at a good pace keeps its request: 256 responses
// at 1 ms against 25.6 s here.
func TestBothFastPaceKeepsRequest(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNow}, &hedgeSide{name: "worker", behave: paced(256, time.Millisecond)}, 1)
	measure(b, 10, 1000)
	if _, err := collect(t.Context(), b, true); err != nil {
		t.Fatal(err)
	}
	if h := hedges(b); h.started != 0 {
		t.Errorf("second run of a run at a good pace: %+v", h)
	}
}

// The caller has its answer with the winner's final response, not when the
// loser's run returns: the worker's run ignores its cancel for 2 s, and its
// slot stays busy until then.
func TestBothCallerNotHeldByLoser(t *testing.T) {
	var finalAt atomic.Int64
	local := &hedgeSide{name: "here", behave: func(_ context.Context, n string, fn func(CompletionResponse)) error {
		fn(CompletionResponse{Content: n + "1"})
		finalAt.Store(time.Now().UnixNano())
		fn(CompletionResponse{Content: n + "2", Done: true})
		return nil
	}}
	remote := &hedgeSide{name: "worker", behave: func(ctx context.Context, _ string, _ func(CompletionResponse)) error {
		<-ctx.Done()
		time.Sleep(2 * time.Second)
		return ctx.Err()
	}}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 1000, 2560)
	got, err := collect(t.Context(), b, true)
	returned := time.Now()
	if err != nil || !slices.Equal(got, []string{"here1", "here2"}) {
		t.Fatalf("caller got %q, %v", got, err)
	}
	if d := returned.Sub(time.Unix(0, finalAt.Load())); d > 100*time.Millisecond {
		t.Errorf("caller returned %v after the winner's final response", d)
	}
	b.mu.Lock()
	busy := b.inflight[bothRemote]
	b.mu.Unlock()
	if busy != 1 {
		t.Errorf("the loser's slot is free (%d) while its run has not returned", busy)
	}
	waitIdle(t, b)
}

// A run that fails while the other run of the same request is alive is
// dropped without an error; when both fail, the caller gets an error.
func TestBothSecondRunFailures(t *testing.T) {
	failing := func(context.Context, string, func(CompletionResponse)) error {
		return errors.New("broken")
	}
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerAfter(20 * time.Millisecond)}, &hedgeSide{name: "worker", behave: failing}, 1)
	got, err := collect(t.Context(), b, true)
	if err != nil || !slices.Equal(got, []string{"here1", "here2", "here3"}) {
		t.Errorf("one run failed: caller got %q, %v", got, err)
	}

	b2 := newHedgeBoth(t, &hedgeSide{name: "here", behave: failing}, &hedgeSide{name: "worker", behave: failing}, 1)
	if got, err := collect(t.Context(), b2, true); err == nil || len(got) != 0 {
		t.Errorf("both runs failed: caller got %q, %v", got, err)
	}
}

// The caller cancels: both runs end, their slots free.
func TestBothCallerCancelsBothRuns(t *testing.T) {
	var ended atomic.Int32
	never := func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		defer ended.Add(1)
		return answerNever(ctx, n, fn)
	}
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: never}, &hedgeSide{name: "worker", behave: never}, 1)
	measure(b, 1000, 2560)
	ctx, cancel := context.WithCancel(t.Context())
	errc := make(chan error, 1)
	go func() {
		_, err := collect(ctx, b, true)
		errc <- err
	}()
	waitFor(t, func() bool { return hedges(b).started == 1 })
	cancel()
	if err := <-errc; !errors.Is(err, context.Canceled) {
		t.Errorf("err %v", err)
	}
	waitIdle(t, b)
	if ended.Load() != 2 {
		t.Errorf("%d runs ended, want 2", ended.Load())
	}
}

// Many buffered requests with random speeds and failures: every one is
// answered once with one side's complete answer, and no slot stays taken.
func TestBothSecondRunStress(t *testing.T) {
	behave := func(failRate float64) func(context.Context, string, func(CompletionResponse)) error {
		return func(ctx context.Context, n string, fn func(CompletionResponse)) error {
			select {
			case <-time.After(time.Duration(rand.IntN(3000)) * time.Microsecond):
			case <-ctx.Done():
				return ctx.Err()
			}
			if rand.Float64() < failRate {
				return errors.New("random failure")
			}
			answer(n, fn)
			return nil
		}
	}
	// this machine never fails, so a request whose worker runs failed is
	// still answered here
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: behave(0)}, &hedgeSide{name: "worker", behave: behave(0.2)}, 4)
	// fast estimates, so that second runs start soon after a run does
	measure(b, 1e6, 2e6)
	var wg sync.WaitGroup
	errs := make(chan error, 200)
	for i := range 200 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := collect(t.Context(), b, true)
			if err != nil {
				errs <- fmt.Errorf("request %d: %w", i, err)
				return
			}
			if len(got) != 3 {
				errs <- fmt.Errorf("request %d: %q", i, got)
				return
			}
			side := strings.TrimSuffix(got[0], "1")
			if !slices.Equal(got, []string{side + "1", side + "2", side + "3"}) {
				errs <- fmt.Errorf("request %d: mixed or repeated answer %q", i, got)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	waitIdle(t, b)
}

// collectWith runs one request with the given prompt and options.
func collectWith(ctx context.Context, b *bothRunner, prompt string, opts *api.Options, buffered bool) ([]string, error) {
	var mu sync.Mutex
	var got []string
	err := b.Completion(ctx, CompletionRequest{Prompt: prompt, Options: opts, Buffered: buffered}, func(r CompletionResponse) {
		mu.Lock()
		got = append(got, r.Content)
		mu.Unlock()
	})
	mu.Lock()
	defer mu.Unlock()
	return got, err
}

// Finding 1: a run that was cancelled (preempted, or on a side going down)
// cannot become the winner with a chunk that lands after the cancel.
func TestBothCancelledRunCannotWin(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 1)
	var delivered atomic.Int32
	req := &bothReq{ctx: t.Context(), deliver: func(any) { delivered.Add(1) }, result: make(chan bothOutcome, 1)}
	first := newBothRun(req, bothAssignment{side: bothRemote}, false)
	second := newBothRun(req, bothAssignment{side: bothLocal}, true)
	req.runs = []*bothRun{first, second}
	second.cancel()
	b.emit(req, second, CompletionResponse{Content: "late"}, false, true)
	if req.winner != nil || delivered.Load() != 0 {
		t.Fatalf("the cancelled run won (delivered %d)", delivered.Load())
	}
	b.emit(req, first, CompletionResponse{Content: "first"}, false, true)
	if req.winner != first || delivered.Load() != 1 {
		t.Errorf("the live run did not win (delivered %d)", delivered.Load())
	}
}

// Finding 2: a full side whose second run cannot give way (its request is
// decided) takes no waiting request, and the run no longer counts as room.
func TestBothRefusedPreemptionAssignsNothing(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 1)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.remote = nil // only this machine serves
	req := &bothReq{ctx: t.Context(), result: make(chan bothOutcome, 1)}
	winner := newBothRun(req, bothAssignment{side: bothRemote}, false)
	loser := newBothRun(req, bothAssignment{side: bothLocal}, true)
	req.runs = []*bothRun{winner, loser}
	req.winner = winner
	b.running = []*bothReq{req}
	b.seconds[bothLocal] = []*bothRun{loser}
	b.inflight[bothLocal] = 1
	w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1}
	b.queue = []*bothWaiter{w}
	b.schedule()
	if len(w.ch) != 0 || b.inflight[bothLocal] != 1 {
		t.Errorf("assigned beside a run that does not give way: inflight %v", b.inflight)
	}
	if len(b.seconds[bothLocal]) != 0 || b.room(bothLocal) {
		t.Error("the decided run still counts as room")
	}
	b.queue, b.running, b.inflight = nil, nil, [2]int{}
}

// Finding 3: no second run starts on a request decided after it was picked.
func TestBothNoSecondRunOnDecidedRequest(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 1)
	measure(b, 1000, 2560)
	req := &bothReq{ctx: t.Context(), result: make(chan bothOutcome, 1)}
	first := newBothRun(req, bothAssignment{side: bothRemote}, false)
	req.runs = []*bothRun{first}
	req.winner = first
	b.mu.Lock()
	b.startSecond(req, bothLocal)
	inflight, started := b.inflight, b.hedges.started
	b.mu.Unlock()
	if inflight != [2]int{} || started != 0 || len(req.runs) != 1 {
		t.Errorf("second run on a decided request: inflight %v, started %d", inflight, started)
	}
}

// Finding 4: a run held back by a good pace that then stalls is looked at
// again without any other event. Answers of 200 tokens; here 200 tok/s, so
// 1 s for the request. The worker gives 100 responses in 0.1 s and stalls.
// At 1 s (its time without output would have passed) the pace is 99.5/s, the
// rest of 100 needs 1.0 s, 0.75 of it is below 1 s: held. Without output
// its pace falls, and at 1.0 × 99 / (0.75 × 100) = 1.32 s it qualifies.
func TestBothStalledRunGetsSecondRun(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNow}, &hedgeSide{name: "worker", behave: func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		for i := range 100 {
			select {
			case <-time.After(time.Millisecond):
			case <-ctx.Done():
				return ctx.Err()
			}
			fn(CompletionResponse{Content: fmt.Sprintf("%s%d", n, i)})
		}
		<-ctx.Done()
		return ctx.Err()
	}}, 1)
	measure(b, 200, 2560)
	b.mu.Lock()
	b.outAvg, b.hasOut = 200, true
	b.mu.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	start := time.Now()
	got, err := collect(ctx, b, true)
	took := time.Since(start)
	if err != nil || !slices.Equal(got, []string{"here1", "here2", "here3"}) {
		t.Fatalf("caller got %q, %v after %v", got, err, took)
	}
	if took < 1200*time.Millisecond || took > 2500*time.Millisecond {
		t.Errorf("answered after %v, want about 1.3 s", took)
	}
}

// Finding 5: each run writes its own copy of the options (the runner sets
// num_predict and truncation), never the caller's.
func TestBothRunsOwnOptions(t *testing.T) {
	local := &hedgeSide{name: "here", behave: answerAfter(10 * time.Millisecond)}
	remote := &hedgeSide{name: "worker", behave: answerNever}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 1000, 2560)
	opts := &api.Options{}
	if _, err := collectWith(t.Context(), b, "p", opts, true); err != nil {
		t.Fatal(err)
	}
	if opts.NumPredict != 0 {
		t.Errorf("a run wrote the caller's options: num_predict %d", opts.NumPredict)
	}
}

// Finding 6: a side remembers the prompt of a run that won there; a run
// that lost took a slot, so the oldest prompt of its side goes.
func TestBothPromptsRememberedOnWin(t *testing.T) {
	local := &hedgeSide{name: "here", behave: answerNever}
	remote := &hedgeSide{name: "worker", behave: answerAfter(50 * time.Millisecond)}
	b := newHedgeBoth(t, local, remote, 1)
	measure(b, 25600, 51200)
	b.mu.Lock()
	b.prompts[bothLocal] = []string{"old"}
	b.mu.Unlock()
	if _, err := collectWith(t.Context(), b, "turn one", nil, true); err != nil {
		t.Fatal(err)
	}
	waitIdle(t, b)
	b.mu.Lock()
	defer b.mu.Unlock()
	if h := b.hedges; h.started != 1 || h.won != 0 {
		t.Fatalf("hedges %+v", h)
	}
	if !slices.Equal(b.prompts[bothRemote], []string{"turn one"}) || len(b.prompts[bothLocal]) != 0 {
		t.Errorf("remembered here %q, worker %q", b.prompts[bothLocal], b.prompts[bothRemote])
	}
}

// Finding 7: a caller that cancels from inside its callback gets no more
// responses of a buffered answer, and the request ends with that error.
func TestBothFlushStopsWhenCallerCancels(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNow}, 1)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var got []string
	err := b.Completion(ctx, CompletionRequest{Prompt: "p", Buffered: true}, func(r CompletionResponse) {
		got = append(got, r.Content)
		cancel()
	})
	if !errors.Is(err, context.Canceled) || len(got) != 1 {
		t.Errorf("caller got %q, %v", got, err)
	}
}

// D: prompts on a side are processed one after another. The worker is full
// (16 runs past their prompts), 64 requests of 2500 uncached tokens wait,
// answers are 100 tokens. Worker: prompts 16 800 tok/s, 160 per stream when
// full; here: prompts 1 900 tok/s, 50 alone and 30 per stream when full.
// A round of the worker is 16 × 2500 / 16 800 = 2.38 s of prompts plus
// 100/160 = 0.63 s of answer, 3.0 s. The k-th tail here (k before it, none
// with output yet) is ready after (k+1) × 2500 / 1 900 = 1.32 s each and
// answers in 100/30 = 3.3 s; waiting for the worker with p ahead costs
// (p/16 + 0.5) × 3.0 + 0.15 + 0.63 s. k = 6, p = 57: 12.5 s against 13.0 s,
// taken; k = 7, p = 56: 13.9 s against 12.8 s, not: 7 tails here, not 16.
func TestBothPromptBacklogLimitsTails(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 16)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.speedAlone, b.speedLoaded = [2]float64{50, 165}, [2]float64{30, 160}
	b.hasAlone, b.hasLoaded = [2]bool{true, true}, [2]bool{true, true}
	b.promptSpeed, b.hasPromptSpeed = [2]float64{1900, 16800}, [2]bool{true, true}
	b.outAvg, b.hasOut = 100, true
	b.hedge = false
	b.inflight = [2]int{0, 16}
	prompt := strings.Repeat("abcd", 2500) // 2500 tokens
	for range 64 {
		b.queue = append(b.queue, &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: prompt})
	}
	b.schedule()
	if here := b.inflight[bothLocal]; here != 7 {
		t.Errorf("%d tails here, want 7", here)
	}
	b.queue, b.inflight, b.backlog = nil, [2]int{}, [2]float64{}
}

// D: a run leaves its side's prompt backlog with its first output.
func TestBothBacklogClearsWithOutput(t *testing.T) {
	start, out := make(chan struct{}), make(chan struct{})
	remote := &hedgeSide{name: "worker", behave: func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		<-start
		fn(CompletionResponse{Content: n + "1"})
		select {
		case <-out:
		case <-ctx.Done():
			return ctx.Err()
		}
		fn(CompletionResponse{Content: n + "2", Done: true})
		return nil
	}}
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, remote, 1)
	measure(b, 10, 1000) // no second run here (25.6 s)
	backlog := func() float64 {
		b.mu.Lock()
		defer b.mu.Unlock()
		return b.backlog[bothRemote]
	}
	done := make(chan error, 1)
	go func() {
		_, err := collectWith(t.Context(), b, strings.Repeat("abcd", 100), nil, false)
		done <- err
	}()
	waitFor(t, func() bool { return backlog() == 100 })
	close(start)
	waitFor(t, func() bool { return backlog() == 0 })
	close(out)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

// E: a run stuck long enough for a second run, of a request older than the
// one waiting, gets the free slot first. N = 1, worker 100, here 50: A runs
// on the worker without output past this machine's 256/50 = 5.1 s; B waits
// for the worker (the tail here would take 5.1 s against 0.5 × 2.6 + 2.6 =
// 3.8 s of waiting).
func TestBothOldStuckRunBeforeYoungerWaiting(t *testing.T) {
	gate := make(chan struct{})
	blocked := func(ctx context.Context, n string, fn func(CompletionResponse)) error {
		select {
		case <-gate:
		case <-ctx.Done():
			return ctx.Err()
		}
		answer(n, fn)
		return nil
	}
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: blocked}, &hedgeSide{name: "worker", behave: blocked}, 1)
	measure(b, 50, 100)
	var wg sync.WaitGroup
	send := func(prompt string) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = b.Completion(t.Context(), CompletionRequest{Prompt: prompt}, func(CompletionResponse) {})
		}()
	}
	send("A")
	waitFor(t, func() bool { return findRunning(b, "A") != nil })
	send("B")
	waitFor(t, func() bool {
		b.mu.Lock()
		defer b.mu.Unlock()
		return len(b.queue) == 1
	})
	if h := hedges(b); h.started != 0 {
		t.Fatalf("second run before A was stuck: %+v", h)
	}
	b.mu.Lock()
	findRunningLocked(b, "A").started = time.Now().Add(-time.Minute)
	b.schedule()
	waiting, here := len(b.queue), b.inflight[bothLocal]
	b.mu.Unlock()
	if h := hedges(b); h.started != 1 || waiting != 1 || here != 1 {
		t.Errorf("hedges %+v, waiting %d, here %d: want A's second run here and B waiting", h, waiting, here)
	}
	close(gate)
	wg.Wait()
	waitIdle(t, b)
}

// The start-up calibration measures the prompt speed of both sides, so no
// request is placed on a prior.
func TestBothCalibrationMeasuresPromptSpeed(t *testing.T) {
	b := newTestBoth(t, &fakeSide{tps: 58, promptTps: 1979}, &fakeSide{tps: 357, promptTps: 16340}, nil)
	if _, err := b.Load(t.Context(), ml.SystemInfo{}, nil, false); err != nil {
		t.Fatal(err)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.hasPromptSpeed != [2]bool{true, true} || b.promptSpeed != [2]float64{1979, 16340} {
		t.Errorf("prompt speeds %v (%v)", b.promptSpeed, b.hasPromptSpeed)
	}
}

// A burst of 64 requests of 2500 uncached tokens with the measured speeds
// (prompts 16 340 tok/s on the worker, 1 979 here; decode 357 and 58 alone,
// loaded derived as × 16^-0.35 = 135 and 22; answers 256 tokens): the
// worker's k-th slot is ready after k × 0.153 s of prompts and answers at
// est(k) ≥ 135 tok/s, at most 2.45 + 1.90 = 4.35 s for the 16th; here the
// first would take 1.26 + 256/58 = 5.67 s. So the worker's 16 slots fill
// first, and the tails that follow here are those the backlog rule allows.
func TestBothBurstFillsWorkerFirst(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 16)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.speedAlone, b.hasAlone = [2]float64{58, 357}, [2]bool{true, true}
	b.promptSpeed, b.hasPromptSpeed = [2]float64{1979, 16340}, [2]bool{true, true}
	b.hedge = false
	prompt := strings.Repeat("abcd", 2500)
	var waiters []*bothWaiter
	for range 64 {
		w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: prompt}
		waiters = append(waiters, w)
		b.queue = append(b.queue, w)
	}
	b.schedule()
	for i, w := range waiters[:16] {
		if a := <-w.ch; a.side != bothRemote {
			t.Fatalf("request %d went %s before the worker was full", i, bothSideNames[a.side])
		}
	}
	here := b.inflight[bothLocal]
	if b.inflight[bothRemote] != 16 || here != 3 {
		t.Errorf("worker %d, here %d: want the worker full and 3 tails here", b.inflight[bothRemote], here)
	}
	b.queue, b.inflight, b.backlog = nil, [2]int{}, [2]float64{}
}
