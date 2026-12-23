package clustercmd

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// With --where both the model runs on this machine and on the worker at
// once, and each generation request goes to one of them. What the slower
// machine adds can only be told from the caller's own traffic: real answers
// are long, start at different moments and share the machine with prompts
// being processed, and a burst of short answers measured at the start says
// nothing of that (it showed a worker flat from 16 streams that was not).
// So the router starts as the faster machine alone and lets the slower one
// hold give requests at once only while the total of real traffic shows it
// pays: it compares the current give with a candidate in alternating
// windows and keeps the candidate when it is clearly better.

// Windows of real traffic: one lasts until 2 x slots answers finished, at
// least windowMin and at most windowMax, and counts only when the caller
// kept at least windowBusy of the slots busy on average over it.
const (
	windowMin  = 10 * time.Second
	windowMax  = 30 * time.Second
	windowBusy = 0.75
)

// Search: a larger give is kept when its windows' mean total is gainUp
// above the current one's and each of its windows beat each of the
// current's; a smaller one when it is not worse than keepDown. After two
// rejections in a row the search rests for searchRest; with give above 0 a
// smaller give is tried every searchRest too, as the slower machine may have
// become busy.
const (
	gainUp     = 1.07
	keepDown   = 0.98
	searchRest = 5 * time.Minute
	// a search starts only after the caller kept windowBusy of the slots
	// busy this long without a break, and a comparison ends the moment it
	// stops: a caller in batches shorter than this never pays for a try
	pushFor = time.Minute
)

// calibrationLevels are the stream counts a side is calibrated at: 1, 2,
// 4, ... and the slot count itself last. The calibration only informs: its
// line on stderr, and which machine is the faster one.
func calibrationLevels(slots int) []int {
	var levels []int
	for k := 1; k < slots; k *= 2 {
		levels = append(levels, k)
	}
	return append(levels, slots)
}

// routeSide is one machine as the router sees it.
type routeSide struct {
	name    string
	slots   int
	running int
	dead    bool
}

// router hands generation requests to the sides in the order they came.
type router struct {
	mu    sync.Mutex
	cond  *sync.Cond
	sides []*routeSide
	now   func() time.Time
	log   func(string)

	next, serving uint64
	abandoned     map[uint64]bool

	slots      int // the caller's -np: slots of each side
	fast, slow int // indexes of the faster and the slower side
	give       int // requests at once the slower side may hold

	// the current window
	winStart time.Time
	busyArea float64 // integral of the requests running on both sides
	busyLast time.Time
	// since when the caller keeps windowBusy of the slots busy; zero while
	// it does not
	pushingSince time.Time
	tokens       float64
	answers      int

	search giveSearch
}

// giveSearch is a comparison of give g0 with cand under way, and the state
// of the search between comparisons.
type giveSearch struct {
	g0, cand  int
	active    bool
	down      bool
	phase     int          // windows of the comparison done: g0, cand, g0, cand
	totals    [2][]float64 // window totals at g0 and at cand
	step      int
	rejects   int
	reported  bool // a rejection was reported since the last change
	settle    bool // the window after a change of give does not count: answers started before it still run
	downStep  bool // the next smaller give tried is g0-step, not 0
	restUntil time.Time
	downAt    time.Time // when a smaller give is tried next
}

// routeTicket is one request on one side.
type routeTicket struct {
	side int
}

var errNoSide = errors.New("no server is left on either machine")

func newRouter(now func() time.Time, slots int, log func(string), sides ...*routeSide) *router {
	r := &router{sides: sides, now: now, log: log, abandoned: map[uint64]bool{}, slots: slots, fast: 0, slow: 1}
	r.cond = sync.NewCond(&r.mu)
	r.search.step = max(slots/4, 1)
	t := now()
	r.winStart, r.busyLast = t, t
	r.search.downAt = t.Add(searchRest)
	return r
}

// setFaster names the faster side; until then it is the first.
func (r *router) setFaster(i int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.fast, r.slow = i, 1-i
}

func (r *router) free(i, exclude int) bool {
	s := r.sides[i]
	return i != exclude && !s.dead && s.running < s.slots
}

// pickLocked is where the next request goes: the faster side while it runs
// fewer than slots-give, the slower side while it runs fewer than give,
// else whichever has a free slot, the faster first; -1 when none has.
func (r *router) pickLocked(exclude int) int {
	f, s := r.fast, r.slow
	switch {
	case r.free(f, exclude) && r.sides[f].running < r.slots-r.give:
		return f
	case r.free(s, exclude) && r.sides[s].running < r.give:
		return s
	case r.free(f, exclude):
		return f
	case r.free(s, exclude):
		return s
	}
	return -1
}

func (r *router) aliveLocked(exclude int) bool {
	for i, s := range r.sides {
		if i != exclude && !s.dead {
			return true
		}
	}
	return false
}

// busyLocked advances the integral of running requests to now.
func (r *router) busyLocked(now time.Time) {
	running := 0
	for _, s := range r.sides {
		running += s.running
	}
	r.busyArea += float64(running) * now.Sub(r.busyLast).Seconds()
	r.busyLast = now
}

// pushLocked follows whether the caller keeps windowBusy of the slots
// busy; a comparison under way ends when it stops.
func (r *router) pushLocked(now time.Time) {
	running := 0
	for _, s := range r.sides {
		running += s.running
	}
	// one answer ending before the caller sends the next is no break
	if float64(running+1) >= windowBusy*float64(r.slots) {
		if r.pushingSince.IsZero() {
			r.pushingSince = now
		}
		return
	}
	r.pushingSince = time.Time{}
	if s := &r.search; s.active {
		r.give, s.active = s.g0, false
		if s.down {
			s.downAt = now.Add(searchRest)
		}
	}
}

// tryAcquire starts a request on its side at once; false when no side has
// a free slot.
func (r *router) tryAcquire(exclude int) (routeTicket, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.startLocked(exclude)
}

func (r *router) startLocked(exclude int) (routeTicket, bool) {
	i := r.pickLocked(exclude)
	if i < 0 {
		return routeTicket{}, false
	}
	now := r.now()
	r.busyLocked(now)
	r.sides[i].running++
	r.pushLocked(now)
	return routeTicket{side: i}, true
}

// acquire waits for a free slot, first come first served, and starts the
// request on its side; exclude is a side the request already failed on.
func (r *router) acquire(ctx context.Context, exclude int) (routeTicket, error) {
	stop := context.AfterFunc(ctx, func() {
		r.mu.Lock()
		r.cond.Broadcast()
		r.mu.Unlock()
	})
	defer stop()
	r.mu.Lock()
	defer r.mu.Unlock()
	ticket := r.next
	r.next++
	for {
		if !r.aliveLocked(exclude) {
			r.leaveLocked(ticket)
			return routeTicket{}, errNoSide
		}
		if ctx.Err() != nil {
			r.leaveLocked(ticket)
			return routeTicket{}, ctx.Err()
		}
		if ticket == r.serving {
			if t, ok := r.startLocked(exclude); ok {
				r.leaveLocked(ticket)
				return t, nil
			}
		}
		r.cond.Wait()
	}
}

// leaveLocked takes a ticket out of the queue.
func (r *router) leaveLocked(ticket uint64) {
	r.abandoned[ticket] = true
	for r.abandoned[r.serving] {
		delete(r.abandoned, r.serving)
		r.serving++
	}
	r.cond.Broadcast()
}

// release ends a request; tokens is the length of its answer, 0 when it
// had none (an error, an embedding).
func (r *router) release(t routeTicket, tokens int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.now()
	r.busyLocked(now)
	r.sides[t.side].running--
	r.pushLocked(now)
	if tokens > 0 {
		r.tokens += float64(tokens)
		r.answers++
	}
	elapsed := now.Sub(r.winStart)
	if elapsed >= windowMin && (r.answers >= 2*r.slots || elapsed >= windowMax) {
		total := r.tokens / elapsed.Seconds()
		busy := r.busyArea / elapsed.Seconds()
		r.winStart, r.tokens, r.answers, r.busyArea = now, 0, 0, 0
		if busy >= windowBusy*float64(r.slots) && !r.sides[r.slow].dead && !r.sides[r.fast].dead {
			r.windowLocked(now, total)
		}
	}
	r.cond.Broadcast()
}

// windowLocked takes the total of a window that counts.
func (r *router) windowLocked(now time.Time, total float64) {
	s := &r.search
	if !s.active {
		r.startSearchLocked(now)
		return
	}
	if s.settle {
		s.settle = false
		return
	}
	s.totals[s.phase%2] = append(s.totals[s.phase%2], total)
	s.phase++
	if s.phase < 4 {
		r.give = []int{s.g0, s.cand}[s.phase%2]
		s.settle = true
		return
	}
	s.active = false
	g0, g1 := mean(s.totals[0]), mean(s.totals[1])
	better := g1 >= gainUp*g0 && minOf(s.totals[1]) > maxOf(s.totals[0])
	if s.down {
		better = g1 >= keepDown*g0
		s.downAt = now.Add(searchRest)
	}
	if better {
		r.give = s.cand
		s.rejects, s.reported = 0, false
		r.log(r.changeLine(s.cand, g1, s.g0, g0))
		s.downStep = false
		return
	}
	r.give = s.g0
	if !s.down {
		s.step = max(s.step/2, r.slots/8, 1)
		s.rejects++
		if s.rejects >= 2 {
			s.rejects = 0
			s.restUntil = now.Add(searchRest)
		}
	}
	if !s.reported {
		s.reported = true
		r.log(r.rejectLine(s.cand, g1, s.g0, g0))
	}
}

// startSearchLocked starts the next comparison, if any is due: a smaller
// give every searchRest while give is above 0, else a larger one unless the
// search rests or give is at three quarters of the slots.
func (r *router) startSearchLocked(now time.Time) {
	s := &r.search
	g0 := r.give
	if r.pushingSince.IsZero() || now.Sub(r.pushingSince) < pushFor {
		return
	}
	switch {
	case g0 > 0 && !now.Before(s.downAt):
		// first straight to 0, as a slower machine that became busy
		// should be dropped at once; after that fails, one step down
		s.cand, s.down = 0, true
		if s.downStep {
			s.cand = max(g0-s.step, 0)
		}
		s.downStep = !s.downStep
	case now.Before(s.restUntil) || g0+s.step > r.slots*3/4:
		return
	default:
		s.cand, s.down = g0+s.step, false
	}
	s.g0, s.active, s.phase, s.settle = g0, true, 0, false
	s.totals = [2][]float64{}
}

func (r *router) slowName() string { return r.sides[r.slow].name }
func (r *router) fastName() string { return r.sides[r.fast].name }

func (r *router) changeLine(give int, total float64, was int, wasTotal float64) string {
	if give == 0 {
		return fmt.Sprintf("%s now runs alone: %.0f tok/s in total against %.0f with %s taking %d of %d requests at once", r.fastName(), total, wasTotal, r.slowName(), was, r.slots)
	}
	without := "without it"
	if was > 0 {
		without = fmt.Sprintf("with %d", was)
	}
	return fmt.Sprintf("%s now takes up to %d of %d requests at once: %.0f tok/s in total against %.0f %s", r.slowName(), give, r.slots, total, wasTotal, without)
}

func (r *router) rejectLine(cand int, total float64, g0 int, g0Total float64) string {
	staying := fmt.Sprintf("staying with %s alone", r.fastName())
	if g0 > 0 {
		staying = fmt.Sprintf("staying with %d", g0)
	}
	return fmt.Sprintf("tried giving %s %d of %d requests at once: %.0f tok/s against %.0f; %s", r.slowName(), cand, r.slots, total, g0Total, staying)
}

func mean(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

func minOf(v []float64) float64 {
	m := v[0]
	for _, x := range v[1:] {
		m = min(m, x)
	}
	return m
}

func maxOf(v []float64) float64 {
	m := v[0]
	for _, x := range v[1:] {
		m = max(m, x)
	}
	return m
}

// markDead takes a side out; requests waiting for it go to the other one.
func (r *router) markDead(i int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.sides[i].dead = true
	r.cond.Broadcast()
}

func (r *router) dead(i int) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.sides[i].dead
}

// giveNow is the give adopted, not one being tried, for tests.
func (r *router) giveNow() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.search.active {
		return r.search.g0
	}
	return r.give
}
