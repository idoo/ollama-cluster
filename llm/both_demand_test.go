package llm

import (
	"fmt"
	"strings"
	"testing"
	"time"
)

// flowSim drives a composite's hand-out by itself on a fake clock: requests
// run for an answer of out tokens at their side's full-slot speed, and a
// caller asks again as soon as it is answered while the flow lasts.
type flowSim struct {
	t       *testing.T
	b       *bothRunner
	now     time.Time
	speed   [2]float64 // per stream, all slots busy
	out     float64
	running []flowRun
	pending []*bothWaiter
	old     bool          // the rule before sustained demand
	prompt  func() string // the prompt of the next request; nil: none
}

type flowRun struct {
	end    time.Time
	a      bothAssignment
	prompt string
}

func newFlowSim(t *testing.T, n int, here, worker float64) *flowSim {
	t.Helper()
	s := &flowSim{t: t, now: time.Unix(1_000_000, 0), speed: [2]float64{here, worker}, out: 100}
	s.b = newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, n)
	b := s.b
	b.mu.Lock()
	defer b.mu.Unlock()
	b.hedge = false
	b.speedAlone, b.speedLoaded = s.speed, s.speed
	b.hasAlone, b.hasLoaded = [2]bool{true, true}, [2]bool{true, true}
	b.outAvg, b.hasOut = s.out, true
	b.now = func() time.Time { return s.now }
	t.Cleanup(func() {
		b.mu.Lock()
		b.queue, b.inflight = nil, [2]int{}
		b.mu.Unlock()
	})
	return s
}

// arrive queues one request. Called with b.mu held.
func (s *flowSim) arrive(prompt string) {
	w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: prompt, arrived: s.now}
	s.b.queue = append(s.b.queue, w)
	s.pending = append(s.pending, w)
}

// next is the prompt of the next request. Called with b.mu held.
func (s *flowSim) next() string {
	if s.prompt == nil {
		return ""
	}
	return s.prompt()
}

// schedule runs the hand-out and starts what it handed out. Called with
// b.mu held.
func (s *flowSim) schedule() {
	if s.old {
		// the average never builds up: the rule before sustained demand
		s.b.demandAvg, s.b.demandAt, s.b.sustained = 0, time.Time{}, false
	}
	s.b.schedule()
	kept := s.pending[:0]
	for _, w := range s.pending {
		select {
		case a := <-w.ch:
			if a.side < 0 {
				s.t.Fatalf("request failed: %v", a.err)
			}
			s.running = append(s.running, flowRun{end: s.now.Add(time.Duration(s.out / s.speed[a.side] * float64(time.Second))), a: a, prompt: a.prompt})
		default:
			kept = append(kept, w)
		}
	}
	s.pending = kept
}

// step ends the run that finishes first the way production ends a run that
// won (finish, then the side remembers its prompt) and returns its side.
// Called with b.mu held.
func (s *flowSim) step() int {
	first := 0
	for i, r := range s.running {
		if r.end.Before(s.running[first].end) {
			first = i
		}
	}
	r := s.running[first]
	s.running = append(s.running[:first], s.running[first+1:]...)
	s.now = r.end
	s.b.clearJob(r.a.job)
	s.b.finishLocked(r.a, bothMetrics{}, true)
	s.b.rememberPrompt(r.a.side, r.prompt)
	return r.a.side
}

// run lets callers callers ask for d of fake time (again after every answer
// while flowing) and calls each after every event. It returns the tokens
// generated between from and until: each running stream generates at its
// side's full-slot speed.
func (s *flowSim) run(callers int, d time.Duration, flowing bool, from, until time.Duration, each func(at time.Duration)) float64 {
	b := s.b
	b.mu.Lock()
	defer b.mu.Unlock()
	start := s.now
	for range callers {
		s.arrive(s.next())
	}
	s.schedule()
	var tokens float64
	for len(s.running) > 0 && s.now.Sub(start) < d {
		rate := 0.0
		for _, r := range s.running {
			rate += s.speed[r.a.side]
		}
		was := s.now.Sub(start)
		s.step()
		at := s.now.Sub(start)
		if lo, hi := max(was, from), min(at, until); hi > lo {
			tokens += rate * (hi - lo).Seconds()
		}
		if flowing {
			s.arrive(s.next())
		}
		s.schedule()
		if each != nil {
			each(at)
		}
	}
	return tokens
}

// A steady flow of 2N callers with N = 16 and the worker r times faster per
// stream than this machine: within 3 rounds of the worker this machine is
// full and stays full, and over the next 10 rounds the composite answers at
// least 95 % of the two sides' full-slot speeds together. The rule before
// sustained demand left this machine empty: the worker alone.
func TestBothSteadyFlowReachesSum(t *testing.T) {
	for _, r := range []float64{3, 5} {
		run := func(old bool) (rate float64, s *flowSim) {
			s = newFlowSim(t, 16, 30, 30*r)
			s.old = old
			round := time.Duration(s.out / s.speed[bothRemote] * float64(time.Second))
			tokens := s.run(32, 13*round, true, 3*round, 13*round, func(at time.Duration) {
				if !old && at >= 3*round && s.b.inflight[bothLocal] != 16 {
					t.Errorf("r = %v: this machine runs %d at %v, want 16 from 3 rounds on", r, s.b.inflight[bothLocal], at)
				}
			})
			return tokens / (10 * round).Seconds(), s
		}
		newRate, s := run(false)
		oldRate, _ := run(true)
		sum := 16 * (s.speed[bothLocal] + s.speed[bothRemote])
		t.Logf("r = %v: %.0f tok/s, %.0f %% of the sum %.0f; the old rule %.0f tok/s (%.0f %%)", r, newRate, 100*newRate/sum, sum, oldRate, 100*oldRate/sum)
		if newRate < 0.95*sum {
			t.Errorf("r = %v: %.0f tok/s, want at least 95 %% of %.0f", r, newRate, sum)
		}
	}
}

// The same flow of 2N callers whose prompts share a 400-byte system text
// and differ in a short tail, with the sides remembering prompts as in
// production: the worker has the system text cached and this machine has
// nothing at first, and still this machine is full within 3 rounds (or the
// 2 s the average of demand needs at least to pass 1.1 N, whichever is
// later) and the composite reaches 95 % of the sum. A comparison of cached
// bytes never moved a request here, since the worker always had the longer
// prefix.
func TestBothSteadyFlowSharedPrefix(t *testing.T) {
	system := strings.Repeat("You are a helpful agent. ", 16) // 400 bytes
	for _, r := range []float64{3, 7.6} {
		s := newFlowSim(t, 16, 30, 30*r)
		asked := 0
		s.prompt = func() string {
			asked++
			return system + fmt.Sprintf("caller %d asks", asked)
		}
		round := time.Duration(s.out / s.speed[bothRemote] * float64(time.Second))
		settle := max(3*round, 2*time.Second)
		tokens := s.run(32, 13*round, true, 3*round, 13*round, func(at time.Duration) {
			if at >= settle && s.b.inflight[bothLocal] != 16 {
				t.Errorf("r = %v: this machine runs %d at %v, want 16 from %v on", r, s.b.inflight[bothLocal], at, settle)
			}
		})
		if s.b.inflight[bothLocal] != 16 {
			t.Errorf("r = %v: this machine runs %d at the end, want 16", r, s.b.inflight[bothLocal])
		}
		rate := tokens / (10 * round).Seconds()
		sum := 16 * (s.speed[bothLocal] + s.speed[bothRemote])
		t.Logf("r = %v, shared prefix: %.0f tok/s, %.0f %% of the sum %.0f", r, rate, 100*rate/sum, sum)
		if rate < 0.95*sum {
			t.Errorf("r = %v: %.0f tok/s, want at least 95 %% of %.0f", r, rate, sum)
		}
	}
}

// A run that ends through the production path records the moment its slot
// became free; the second-run grace depends on it.
func TestBothFinishedRunRecordsFreeSlot(t *testing.T) {
	s := newFlowSim(t, 16, 30, 90)
	b := s.b
	b.mu.Lock()
	defer b.mu.Unlock()
	s.arrive("")
	s.schedule()
	s.step()
	if len(b.freeAt[bothRemote]) != 1 || !b.freeAt[bothRemote][0].Equal(s.now) {
		t.Errorf("free moments after a run ended: %v, want [%v]", b.freeAt[bothRemote], s.now)
	}
}

// A flow of N + 4 callers: the 4 the worker has no slot for run here.
func TestBothFlowOfNPlusFour(t *testing.T) {
	s := newFlowSim(t, 16, 30, 90)
	round := time.Duration(s.out / s.speed[bothRemote] * float64(time.Second))
	var here, samples float64
	s.run(20, 30*round, true, 0, 0, func(at time.Duration) {
		if at >= 10*round {
			here += float64(s.b.inflight[bothLocal])
			samples++
		}
	})
	if mean := here / samples; mean < 3.5 || mean > 4 {
		t.Errorf("this machine runs %.1f on average, want the 4 extra", mean)
	}
}

// A burst that ends gets the rule as before: 2N at once, or 20, and nothing
// after: this machine takes nothing, both waves on the worker are faster.
func TestBothBurstStaysOnBetterSide(t *testing.T) {
	for _, burst := range []int{32, 20} {
		s := newFlowSim(t, 16, 30, 90)
		s.run(burst, time.Minute, false, 0, 0, func(time.Duration) {
			if s.b.inflight[bothLocal] != 0 {
				t.Fatalf("burst of %d: this machine took a request", burst)
			}
		})
		if s.b.sustained {
			t.Errorf("burst of %d counted as sustained demand", burst)
		}
	}
}

// A flow that stops ends sustained demand.
func TestBothSustainedDemandEnds(t *testing.T) {
	s := newFlowSim(t, 16, 30, 90)
	round := time.Duration(s.out / s.speed[bothRemote] * float64(time.Second))
	s.run(32, 10*round, true, 0, 0, nil)
	if !s.b.sustained {
		t.Fatal("no sustained demand under a flow of 2N")
	}
	// the flow stops: what runs ends, nothing comes
	b := s.b
	b.mu.Lock()
	for len(s.running) > 0 {
		s.step()
		s.schedule()
	}
	s.now = s.now.Add(10 * round)
	b.schedule()
	ended := !b.sustained
	b.mu.Unlock()
	if !ended {
		t.Errorf("sustained demand did not end (average %.1f)", b.demandAvg)
	}
}

// Under sustained demand a turn whose long context is cached on the better
// side stays there: reading it again here takes longer than its answer.
// A request that shares only the system text with what the better side
// served moves.
func TestBothSustainedDemandKeepsConversations(t *testing.T) {
	b := newHedgeBoth(t, &hedgeSide{name: "here", behave: answerNever}, &hedgeSide{name: "worker", behave: answerNever}, 16)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.hedge = false
	for i, sp := range [2]sideSpeeds{thisMac, workerMac} {
		b.speedAlone[i], b.speedLoaded[i] = sp.alone, sp.loaded
		b.hasAlone[i], b.hasLoaded[i] = true, true
	}
	b.promptSpeed, b.hasPromptSpeed = [2]float64{480, 1100}, [2]bool{true, true}
	b.demandAvg, b.sustained = 40, true
	b.inflight = [2]int{0, 16}
	system := strings.Repeat("You are a helpful agent. ", 16)
	fresh := system + "a new question"
	turnB, turnC := system+longPrompt+"next turn of B", system+longPrompt+"next turn of C"
	b.prompts[bothRemote] = []string{system + longPrompt}
	var ws []*bothWaiter
	for _, p := range []string{fresh, turnB, turnC} {
		w := &bothWaiter{ch: make(chan bothAssignment, 1), pin: -1, prompt: p}
		ws = append(ws, w)
		b.queue = append(b.queue, w)
	}
	b.demandAt = time.Time{} // keep the set average
	b.now = func() time.Time { return time.Unix(1, 0) }
	b.schedule()
	if len(ws[0].ch) == 0 {
		t.Error("the request sharing only the system text was not moved")
	} else if a := <-ws[0].ch; a.side != bothLocal {
		t.Errorf("the request sharing only the system text went %s", bothSideNames[a.side])
	}
	if len(ws[1].ch)+len(ws[2].ch) != 0 {
		t.Error("a turn cached on the worker was moved here")
	}
	b.queue, b.inflight = nil, [2]int{}
}
