package llm

import (
	"context"
	"slices"
	"testing"
	"time"
)

// hedgeSim is flowSim with second runs: every run is a request of the
// composite with the real second-run rules deciding, runs report output at
// their side's pace, and the composite's overdue timer fires on the fake
// clock. Nothing runs in a goroutine.
type hedgeSim struct {
	t        *testing.T
	b        *bothRunner
	now      time.Time
	speed    [2]float64
	out      float64
	runs     []*hsRun
	pending  []*bothWaiter
	arrivals []time.Time // callers asking again
	think    time.Duration
	flowing  bool
	from     time.Time // window of the useful tokens
	until    time.Time
	useful   float64
}

type hsRun struct {
	req        *bothReq
	run        *bothRun
	side       int
	start, end time.Time
}

func newHedgeSim(t *testing.T, here, worker float64) *hedgeSim {
	t.Helper()
	s := &hedgeSim{t: t, now: time.Unix(1_000_000, 0), speed: [2]float64{here, worker}, out: 100}
	s.b = newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 16)
	b := s.b
	b.mu.Lock()
	defer b.mu.Unlock()
	b.speedAlone, b.speedLoaded = s.speed, s.speed
	b.hasAlone, b.hasLoaded = [2]bool{true, true}, [2]bool{true, true}
	b.outAvg, b.hasOut = s.out, true
	b.now = func() time.Time { return s.now }
	b.launch = func(req *bothReq, r *bothRun) { s.add(req, r) }
	t.Cleanup(func() {
		b.mu.Lock()
		b.queue, b.running, b.inflight, b.seconds = nil, nil, [2]int{}, [2][]*bothRun{}
		b.mu.Unlock()
	})
	return s
}

func (s *hedgeSim) add(req *bothReq, r *bothRun) {
	s.runs = append(s.runs, &hsRun{req: req, run: r, side: r.a.side, start: s.now,
		end: s.now.Add(time.Duration(s.out / s.speed[r.a.side] * float64(time.Second)))})
}

// schedule reports the runs' output so far, runs the hand-out and starts
// what it handed out. Called with b.mu held.
func (s *hedgeSim) schedule() {
	for _, h := range s.runs {
		if n := int32(s.now.Sub(h.start).Seconds() * s.speed[h.side]); n > 0 {
			if h.run.firstOut.Load() == 0 {
				h.run.firstOut.Store(h.start.UnixNano())
			}
			h.run.outputs.Store(n)
		}
	}
	s.b.schedule()
	kept := s.pending[:0]
	for _, w := range s.pending {
		select {
		case a := <-w.ch:
			req := &bothReq{ctx: context.Background(), buffered: true, started: s.now, arrived: w.arrived, result: make(chan bothOutcome, 1)}
			r := newBothRun(req, a, false)
			req.runs = []*bothRun{r}
			s.b.running = append(s.b.running, req)
			s.add(req, r)
		default:
			kept = append(kept, w)
		}
	}
	s.pending = kept
	// a second run given up for a waiting request is gone
	s.runs = slices.DeleteFunc(s.runs, func(h *hsRun) bool {
		if !h.run.released.Load() {
			return false
		}
		h.req.runs = slices.DeleteFunc(h.req.runs, func(r *bothRun) bool { return r == h.run })
		return true
	})
}

func (s *hedgeSim) arrive() {
	w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, arrived: s.now}
	s.b.queue = append(s.b.queue, w)
	s.pending = append(s.pending, w)
}

// finish ends a run the way production does (finishLocked frees its slot
// and records the moment): the first run of a request to end wins, the
// other is cancelled and frees its slot at once. Called with b.mu held.
func (s *hedgeSim) finish(h *hsRun) {
	b := s.b
	s.runs = slices.DeleteFunc(s.runs, func(x *hsRun) bool { return x == h })
	b.dropSecond(h.run)
	b.clearJob(h.run.a.job)
	b.finishLocked(h.run.a, bothMetrics{}, true)
	if h.run.second {
		b.hedges.won++
	}
	for _, o := range s.runs {
		if o.req == h.req {
			s.runs = slices.DeleteFunc(s.runs, func(x *hsRun) bool { return x == o })
			b.dropSecond(o.run)
			b.clearJob(o.run.a.job)
			b.finishLocked(o.run.a, bothMetrics{}, !o.run.released.Load())
			break
		}
	}
	h.req.winner, h.req.finished, h.req.runs = h.run, true, nil
	b.running = slices.DeleteFunc(b.running, func(r *bothReq) bool { return r == h.req })
	if lo, hi := maxTime(h.start, s.from), minTime(h.end, s.until); hi.After(lo) {
		s.useful += s.out * hi.Sub(lo).Seconds() / h.end.Sub(h.start).Seconds()
	}
	if s.flowing {
		s.arrivals = append(s.arrivals, s.now.Add(s.think))
	}
}

func maxTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

func minTime(a, b time.Time) time.Time {
	if a.Before(b) {
		return a
	}
	return b
}

// runUntil processes events (ends, arrivals, the overdue timer) up to t, or
// until nothing is left. Called with b.mu held.
func (s *hedgeSim) runUntil(t time.Time, each func()) {
	for {
		next := time.Time{}
		var end *hsRun
		for _, h := range s.runs {
			if next.IsZero() || h.end.Before(next) {
				next, end = h.end, h
			}
		}
		arrival := -1
		for i, a := range s.arrivals {
			if next.IsZero() || a.Before(next) {
				next, end, arrival = a, nil, i
			}
		}
		timer := false
		if at := s.b.overdueAt; !at.IsZero() && (next.IsZero() || at.Before(next)) {
			next, end, arrival, timer = maxTime(at, s.now), nil, -1, true
		}
		if next.IsZero() || next.After(t) {
			return
		}
		s.now = next
		switch {
		case timer:
			s.b.overdueAt = time.Time{}
		case arrival >= 0:
			s.arrivals = slices.Delete(s.arrivals, arrival, arrival+1)
			s.arrive()
		default:
			s.finish(end)
		}
		s.schedule()
		if each != nil {
			each()
		}
	}
}

// flowWithSecondRuns runs callers callers (thinking think between answers)
// for 13 rounds of the worker and returns the useful tokens per second over
// rounds 3 to 13 (those of answers that won), the second runs started
// during the flow, and the sim, stopped.
func flowWithSecondRuns(t *testing.T, r float64, think time.Duration, rounds int) (float64, int, *hedgeSim) {
	s := newHedgeSim(t, 30, 30*r)
	b := s.b
	b.mu.Lock()
	defer b.mu.Unlock()
	round := time.Duration(s.out / s.speed[bothRemote] * float64(time.Second))
	start := s.now
	s.from, s.until = start.Add(3*round), start.Add(time.Duration(3+rounds)*round)
	s.think, s.flowing = think, true
	for range 32 {
		s.arrive()
	}
	s.schedule()
	s.runUntil(s.from, nil)
	warmup := b.hedges.started
	s.runUntil(s.until, nil)
	// what runs at the end of the window counts for its part in it; no
	// second run is in flight in a flow
	for _, h := range s.runs {
		if lo, hi := maxTime(h.start, s.from), minTime(h.end, s.until); hi.After(lo) && !h.run.second {
			s.useful += s.out * hi.Sub(lo).Seconds() / h.end.Sub(h.start).Seconds()
		}
	}
	return s.useful / s.until.Sub(s.from).Seconds(), b.hedges.started - warmup, s
}

// With second runs on, a steady flow of 2N callers keeps the sum: a slot
// the faster side frees goes to the caller who asks again, not to a second
// run of what the slower side does.
func TestBothSteadyFlowWithSecondRuns(t *testing.T) {
	for _, r := range []float64{3, 5} {
		rate, started, s := flowWithSecondRuns(t, r, 0, 10)
		sum := 16 * (s.speed[bothLocal] + s.speed[bothRemote])
		t.Logf("r = %v: %.0f tok/s useful, %.0f %% of the sum %.0f; %d second runs started during the flow", r, rate, 100*rate/sum, sum, started)
		if rate < 0.95*sum {
			t.Errorf("r = %v: %.0f tok/s, want at least 95 %% of %.0f", r, rate, sum)
		}
		if started > 4 {
			t.Errorf("r = %v: %d second runs during the flow", r, started)
		}

		// the flow stops just after this machine started requests: the
		// stragglers here are started again on the worker a grace time after
		// its slots stay free, and the batch ends when the worker has redone
		// them, not when this machine is through
		b := s.b
		b.mu.Lock()
		workerRound := time.Duration(s.out / s.speed[bothRemote] * float64(time.Second))
		for fresh := false; !fresh; {
			target := s.now.Add(workerRound / 8)
			s.runUntil(target, nil)
			s.now = maxTime(s.now, target)
			for _, h := range s.runs {
				fresh = fresh || (h.side == bothLocal && h.end.Sub(s.now) > 2*workerRound)
			}
		}
		s.flowing = false
		s.arrivals = nil
		stop := s.now
		var hereDone time.Time
		for _, h := range s.runs {
			if h.side == bothLocal && h.end.After(hereDone) {
				hereDone = h.end
			}
		}
		before := b.hedges.won
		s.runUntil(stop.Add(time.Minute), nil)
		won, done := b.hedges.won-before, s.now
		b.mu.Unlock()
		t.Logf("r = %v: after the flow stopped %d stragglers were finished by the worker; the batch ended %v after the stop, this machine would have needed %v", r, won, done.Sub(stop), hereDone.Sub(stop))
		if won == 0 || !done.Before(hereDone) {
			t.Errorf("r = %v: stragglers not redone on the worker (won %d, ended %v, here %v)", r, won, done.Sub(stop), hereDone.Sub(stop))
		}
	}
}

// Callers that think 2 s between answers keep fewer requests in the system
// than the worker has slots: no sustained demand, the worker answers each at
// once, nothing is left on this machine to start again, and the composite
// gives what the callers ask for.
func TestBothThinkingCallersWithSecondRuns(t *testing.T) {
	// 32 callers each thinking 2 s: at most 32 × 100 / (2 + 1.1) tokens/s
	// even if the worker answered every one at once
	rate, started, s := flowWithSecondRuns(t, 3, 2*time.Second, 40)
	limit := 32 * s.out / (2 + s.out/s.speed[bothRemote])
	t.Logf("callers thinking 2 s: %.0f tok/s useful (the callers ask for at most %.0f), %d second runs, sustained %v", rate, limit, started, s.b.sustained)
	if s.b.sustained || started != 0 {
		t.Errorf("sustained %v, %d second runs; want neither with callers thinking", s.b.sustained, started)
	}
	// the window cuts runs at its edges: a percent either way
	if rate < 0.95*limit || rate > 1.02*limit {
		t.Errorf("%.0f tok/s useful, want what the callers ask for (%.0f)", rate, limit)
	}
}

// A second run that gave its slot to an arriving request can be started
// again once the flow stops and the slot stays free.
func TestBothPreemptedSecondRunStartsAgain(t *testing.T) {
	s := newHedgeSim(t, 1, 90)
	b := s.b
	b.mu.Lock()
	defer b.mu.Unlock()
	// the request runs here, as one moved under sustained demand does
	s.arrive()
	w := b.queue[0]
	b.queue = nil
	b.assign(w, bothLocal)
	s.schedule()
	if len(s.runs) != 1 || s.runs[0].side != bothLocal {
		t.Fatalf("runs %d, want one here", len(s.runs))
	}
	// this machine is slow: after 10 s its pace is known and the worker
	// would finish sooner
	s.now = s.now.Add(10 * time.Second)
	s.schedule()
	if b.hedges.started != 1 {
		t.Fatalf("second runs started: %d, want 1", b.hedges.started)
	}
	if !b.preemptSecond(bothRemote, time.Time{}) {
		t.Fatal("the second run did not give way")
	}
	req := s.runs[0].req
	req.mu.Lock()
	second := req.second
	req.mu.Unlock()
	if second {
		t.Error("a preempted second run still marks its request")
	}
	// the slot it gave up stays free (nobody arrived): it starts again
	s.schedule()
	s.now = s.now.Add(time.Second)
	s.schedule()
	if b.hedges.started != 2 {
		t.Errorf("second runs started: %d, want 2 after the preempted one", b.hedges.started)
	}
}

// Callers that take 0.35 s between an answer and their next request, 32 of
// them: the worker's slots stand free in those gaps, which must not go to
// second runs of what this machine does. Each side does at most N slots ×
// one answer per (answer time + gap); the composite reaches 93 % of their
// sum, this machine's own answers making up its share.
func TestBothFlowWithCallerGaps(t *testing.T) {
	for _, r := range []float64{3, 7.6} {
		gap := 350 * time.Millisecond
		rate, started, s := flowWithSecondRuns(t, r, gap, 20)
		var sum float64
		for _, sp := range s.speed {
			sum += 16 * s.out / (s.out/sp + gap.Seconds())
		}
		t.Logf("r = %v, gap 0.35 s: %.0f tok/s useful, %.0f %% of %.0f; %d second runs started, %d won", r, rate, 100*rate/sum, sum, started, s.b.hedges.won)
		if rate < 0.93*sum {
			t.Errorf("r = %v: %.0f tok/s, want at least 93 %% of %.0f", r, rate, sum)
		}
		// a second run that starts in a gap longer than the average gives
		// way to the next arrival; none may win and throw this machine's
		// work away
		if s.b.hedges.won > 0 {
			t.Errorf("r = %v: %d second runs won during the flow", r, s.b.hedges.won)
		}
	}
}
