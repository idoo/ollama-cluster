package clustercmd

import (
	"math/rand/v2"
	"slices"
	"testing"
	"time"
)

// simCurve is a side's true total speed by streams: straight lines between
// the points from (0, 0), flat after the last one.
func simCurve(pts ...[2]float64) func(int) float64 {
	return func(k int) float64 {
		x := float64(k)
		prev := [2]float64{0, 0}
		for _, p := range pts {
			if x <= p[0] {
				return prev[1] + (p[1]-prev[1])*(x-prev[0])/(p[0]-prev[0])
			}
			prev = p
		}
		return prev[1]
	}
}

type simRun struct {
	fast, slow func(int) float64
	slots      int
	callers    int
	length     time.Duration
	seed       uint64
	// batches: callers send batch answers, wait for all of them, pause
	batch int
	pause time.Duration
	// at changeAt the slower side's curve becomes change
	changeAt time.Duration
	change   func(int) float64
	// alone keeps the faster side alone: the reference
	alone bool
}

type simResult struct {
	total float64     // tokens over the whole run per second
	after float64     // tokens per second from afterFrom on
	gives []int       // give at each simulated minute
	lines []string    // what the router said
	end   int         // give at the end
	times []time.Time // when each line came
}

// simulate runs callers that each send one request after the other, the
// answers 100 to 300 tokens long, against two sides with true curves on a
// fake clock; each request's speed carries +-10 % noise.
func simulate(t *testing.T, s simRun, afterFrom time.Duration) simResult {
	t.Helper()
	rng := rand.New(rand.NewPCG(s.seed, s.seed+1))
	base := time.Unix(0, 0)
	now := 0.0
	clock := func() time.Time { return base.Add(time.Duration(now * float64(time.Second))) }
	var res simResult
	r := newRouter(clock, s.slots, func(line string) {
		res.lines = append(res.lines, line)
		res.times = append(res.times, clock())
	}, &routeSide{name: "the cluster worker work", slots: s.slots}, &routeSide{name: "this machine", slots: s.slots})
	if s.alone {
		r.search.restUntil = base.Add(1000 * time.Hour)
		r.search.downAt = r.search.restUntil
	}
	curves := [2]func(int) float64{s.fast, s.slow}

	type req struct {
		ticket routeTicket
		tokens float64
		left   float64
		speed  float64 // noise of this request
	}
	var reqs []*req
	waiting := 0 // callers without a request
	issued, finishedInBatch := 0, 0
	pauseUntil := -1.0
	send := func() bool {
		if s.batch > 0 && issued >= s.batch {
			return false
		}
		tk, ok := r.tryAcquire(-1)
		if !ok {
			return false
		}
		issued++
		n := 100 + 200*rng.Float64()
		reqs = append(reqs, &req{ticket: tk, tokens: n, left: n, speed: 1 + 0.2*(rng.Float64()-0.5)})
		return true
	}
	fill := func() {
		for waiting > 0 && send() {
			waiting--
		}
	}
	waiting = s.callers
	fill()
	produced, producedAfter := 0.0, 0.0
	end := s.length.Seconds()
	nextMinute := 60.0
	changed := false
	for now < end {
		var count [2]int
		for _, q := range reqs {
			count[q.ticket.side]++
		}
		rate := func(q *req) float64 {
			k := count[q.ticket.side]
			return curves[q.ticket.side](k) / float64(k) * q.speed
		}
		dt := end - now
		for _, q := range reqs {
			dt = min(dt, q.left/rate(q))
		}
		if pauseUntil > now {
			dt = min(dt, pauseUntil-now)
		}
		if s.change != nil && !changed {
			dt = min(dt, s.changeAt.Seconds()-now)
		}
		dt = min(dt, nextMinute-now)
		dt = max(dt, 0)
		now += dt
		for _, q := range reqs {
			produced += rate(q) * dt
			if now > afterFrom.Seconds() {
				producedAfter += rate(q) * dt
			}
		}
		if now >= nextMinute {
			res.gives = append(res.gives, r.giveNow())
			nextMinute += 60
		}
		if s.change != nil && !changed && now >= s.changeAt.Seconds() {
			curves[1], changed = s.change, true
		}
		var running []*req
		for _, q := range reqs {
			q.left -= rate(q) * dt
			if q.left > 1e-6 {
				running = append(running, q)
				continue
			}
			r.release(q.ticket, int(q.tokens))
			waiting++
			finishedInBatch++
		}
		reqs = running
		if s.batch > 0 && finishedInBatch >= s.batch && pauseUntil < now {
			pauseUntil = now + s.pause.Seconds()
			finishedInBatch, issued = 0, 0
		}
		if pauseUntil <= now {
			fill()
		}
	}
	res.total = produced / end
	res.after = producedAfter / (end - afterFrom.Seconds())
	res.end = r.giveNow()
	return res
}

var (
	// (a) a faster side far from saturated at 32 streams
	fastA = simCurve([2]float64{16, 1104}, [2]float64{24, 1400}, [2]float64{32, 1645})
	slowA = simCurve([2]float64{8, 300}, [2]float64{16, 500}, [2]float64{32, 590})
	// (b) a faster side flat from 32 streams on
	fastB = simCurve([2]float64{16, 1104}, [2]float64{32, 1650}, [2]float64{64, 1700})
	slowB = simCurve([2]float64{8, 300}, [2]float64{16, 500}, [2]float64{32, 590})
)

// (a) The faster side alone is best (a small give gains under 7 %): after
// the probes give is 0 again, and the run loses little to them.
func TestBothRouterStaysAlone(t *testing.T) {
	for seed := range uint64(10) {
		res := simulate(t, simRun{fast: fastA, slow: slowA, slots: 32, callers: 32, length: 20 * time.Minute, seed: seed}, 0)
		t.Logf("seed %d: %.0f tok/s, %.1f %% of the faster alone; gives %v; %q", seed, res.total, 100*res.total/fastA(32), res.gives, res.lines)
		// a give kept by noise must at least not lose against the faster
		// side alone in truth
		if truth := fastA(32-res.end) + slowA(res.end); truth < fastA(32) || res.total < 0.96*fastA(32) {
			t.Errorf("seed %d: give %d at the end, %.0f tok/s against %.0f alone", seed, res.end, res.total, fastA(32))
		}
	}
}

// (b) A faster side flat from 32 on with 64 at once: give settles between
// 16 and 48 within 3 minutes and the total is near the sum.
func TestBothRouterGives(t *testing.T) {
	for seed := range uint64(10) {
		res := simulate(t, simRun{fast: fastB, slow: slowB, slots: 64, callers: 64, length: 15 * time.Minute, seed: seed}, 3*time.Minute)
		t.Logf("seed %d: after 3 min %.0f tok/s, %.1f %% of %.0f; gives %v; %q", seed, res.after, 100*res.after/(1645+590), 1645.0+590, res.gives, res.lines)
		if g := res.gives[2]; g < 16 || g > 48 {
			t.Errorf("seed %d: give %d after 3 minutes", seed, g)
		}
		if res.after < 0.93*(1645+590) {
			t.Errorf("seed %d: %.0f tok/s after 3 minutes", seed, res.after)
		}
	}
}

// (c) The slower side falls to 100 tok/s in the middle: within 10 minutes
// the give is one that is right for the new curves. With a faster side flat
// from 32 streams, 8 streams on a 100 tok/s side still add to the total, so
// the right give is not always 0; the test holds the router to within 5 %
// of the best give in truth (a downward try is kept when it is within 2 %
// of the current give by its windows, which carry noise of their own).
func TestBothRouterTakesBack(t *testing.T) {
	busy := func(k int) float64 { return min(100, 12.5*float64(k)) }
	truth := func(g int) float64 { return fastB(64-g) + busy(g) }
	best := 0.0
	for g := 0; g <= 48; g++ {
		best = max(best, truth(g))
	}
	for seed := range uint64(10) {
		res := simulate(t, simRun{fast: fastB, slow: slowB, slots: 64, callers: 64, length: 20 * time.Minute, seed: seed, changeAt: 5 * time.Minute, change: busy}, 0)
		t.Logf("seed %d: gives %v; %q", seed, res.gives, res.lines)
		if res.gives[4] == 0 {
			t.Errorf("seed %d: nothing given before the change", seed)
		}
		if g := res.gives[14]; truth(g) < 0.95*best {
			t.Errorf("seed %d: give %d ten minutes after the slower side fell: %.0f tok/s in truth against %.0f at best", seed, g, truth(g), best)
		}
	}
}

// (c') A faster side that keeps growing: once the slower side falls, every
// stream given to it costs, and give goes back to 0.
func TestBothRouterDropsABusySide(t *testing.T) {
	grows := simCurve([2]float64{16, 1104}, [2]float64{32, 1650}, [2]float64{48, 1700}, [2]float64{64, 2000})
	busy := func(k int) float64 { return min(100, 12.5*float64(k)) }
	for seed := range uint64(10) {
		res := simulate(t, simRun{fast: grows, slow: slowB, slots: 64, callers: 64, length: 20 * time.Minute, seed: seed, changeAt: 5 * time.Minute, change: busy}, 0)
		t.Logf("seed %d: gives %v; %q", seed, res.gives, res.lines)
		if g := res.gives[14]; g != 0 {
			t.Errorf("seed %d: give %d ten minutes after the slower side fell", seed, g)
		}
	}
}

// (d) A caller in batches with pauses, the slower side 6 times slower per
// stream: the run is hardly slower than the faster side alone.
func TestBothRouterBatches(t *testing.T) {
	slow6 := func(k int) float64 { return fastA(k) / 6 }
	for seed := range uint64(10) {
		run := simRun{fast: fastA, slow: slow6, slots: 32, callers: 32, length: 30 * time.Minute, seed: seed, batch: 200, pause: 20 * time.Second}
		res := simulate(t, run, 0)
		run.alone = true
		ref := simulate(t, run, 0)
		t.Logf("seed %d: %.0f tok/s against %.0f alone (%.1f %%); %q", seed, res.total, ref.total, 100*res.total/ref.total, res.lines)
		if res.total < 0.95*ref.total {
			t.Errorf("seed %d: %.0f tok/s, more than 5 %% below %.0f alone", seed, res.total, ref.total)
		}
	}
}

func TestBothRouterPick(t *testing.T) {
	r := newRouter(time.Now, 4, func(string) {}, &routeSide{name: "w", slots: 4}, &routeSide{name: "h", slots: 4})
	r.give = 1
	var sides []int
	for range 6 {
		tk, ok := r.tryAcquire(-1)
		if !ok {
			t.Fatal("no slot")
		}
		sides = append(sides, tk.side)
	}
	// 3 to the faster (slots-give), 1 to the slower (give), then the faster
	// first while it has a free slot
	if want := []int{0, 0, 0, 1, 0, 1}; !slices.Equal(sides, want) {
		t.Errorf("sides %v, want %v", sides, want)
	}
	if got := calibrationLevels(6); !slices.Equal(got, []int{1, 2, 4, 6}) {
		t.Errorf("levels of 6: %v", got)
	}
	if got := calibrationLevels(8); !slices.Equal(got, []int{1, 2, 4, 8}) {
		t.Errorf("levels of 8: %v", got)
	}
}
