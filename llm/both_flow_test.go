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

// finish ends a run: the first run of a request to end wins, the other is
// cancelled and frees its slot at once. Called with b.mu held.
func (s *hedgeSim) finish(h *hsRun) {
	b := s.b
	s.runs = slices.DeleteFunc(s.runs, func(x *hsRun) bool { return x == h })
	b.inflight[h.side]--
	b.dropSecond(h.run)
	if h.run.second {
		b.hedges.won++
	}
	for _, o := range s.runs {
		if o.req == h.req {
			s.runs = slices.DeleteFunc(s.runs, func(x *hsRun) bool { return x == o })
			if !o.run.released.Load() {
				b.inflight[o.side]--
			}
			b.dropSecond(o.run)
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
	s.runUntil(s.until, nil)
	// what runs at the end of the window counts for its part in it; no
	// second run is in flight in a flow
	for _, h := range s.runs {
		if lo, hi := maxTime(h.start, s.from), minTime(h.end, s.until); hi.After(lo) && !h.run.second {
			s.useful += s.out * hi.Sub(lo).Seconds() / h.end.Sub(h.start).Seconds()
		}
	}
	return s.useful / s.until.Sub(s.from).Seconds(), b.hedges.started, s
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

// Callers that think 2 s between answers leave slots free longer than the
// grace time: second runs start in them.
func TestBothThinkingCallersWithSecondRuns(t *testing.T) {
	// 32 callers each thinking 2 s: at most 32 × 100 / (2 + 1.1) tokens/s
	// even if the worker answered every one at once
	rate, started, s := flowWithSecondRuns(t, 3, 2*time.Second, 40)
	limit := 32 * s.out / (2 + s.out/s.speed[bothRemote])
	t.Logf("callers thinking 2 s: %.0f tok/s useful (the callers ask for at most %.0f), %d second runs, sustained %v", rate, limit, started, s.b.sustained)
}
