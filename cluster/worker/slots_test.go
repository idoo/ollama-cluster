package worker

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

// fakeSockets is the socket state of the RPC ports in a test.
type fakeSockets struct {
	mu        sync.Mutex
	listening map[int]bool
	clients   map[int]int
}

func (f *fakeSockets) get(port int) (bool, int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.listening[port], f.clients[port]
}

func (f *fakeSockets) set(port int, listening bool, clients int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.listening[port] = listening
	f.clients[port] = clients
}

// fakeAddrs are the addresses of this machine's interfaces in a test.
type fakeAddrs struct {
	mu    sync.Mutex
	addrs []string
}

func (f *fakeAddrs) get() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.addrs...)
}

func (f *fakeAddrs) set(addrs ...string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.addrs = addrs
}

// fakeRun is an RPC server that listens as soon as it runs and stops
// listening when it ends.
func fakeRun(sockets *fakeSockets) func(ctx context.Context, s *slot) error {
	return func(ctx context.Context, s *slot) error {
		sockets.set(s.port, true, 0)
		<-ctx.Done()
		sockets.set(s.port, false, 0)
		return ctx.Err()
	}
}

// testWorker returns a worker whose first slot listens on 10.0.0.2 without
// being supervised, with a clock the test moves.
func testWorker(t *testing.T, maxSlots int) (*Worker, *fakeSockets, *time.Time) {
	t.Helper()
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, MaxSlots: maxSlots, SlotIdle: time.Minute})
	w.slots[0].addr = "10.0.0.2"
	sockets := &fakeSockets{listening: map[int]bool{}, clients: map[int]int{}}
	sockets.set(cluster.DefaultRPCPort, true, 0)
	now := time.Date(2026, 10, 25, 12, 0, 0, 0, time.UTC)
	w.now = func() time.Time { return now }
	w.sockets = sockets.get
	w.run = fakeRun(sockets)
	return w, sockets, &now
}

const (
	cableAddr = "10.100.48.2"
	lanAddr   = "192.168.1.20"
)

// routeWorker returns a worker on a cable and a LAN route whose first slot
// runs under supervise, on the addresses present.
func routeWorker(t *testing.T, maxSlots int, present ...string) (*Worker, *fakeSockets, *fakeAddrs, func() int) {
	t.Helper()
	w := newWorker(Options{Addrs: []string{cableAddr, lanAddr}, MaxSlots: maxSlots, SlotIdle: time.Minute})
	w.poll = 10 * time.Millisecond
	sockets := &fakeSockets{listening: map[int]bool{}, clients: map[int]int{}}
	addrs := &fakeAddrs{addrs: present}
	var mu sync.Mutex
	starts := 0
	run := fakeRun(sockets)
	w.sockets = sockets.get
	w.localAddrs = addrs.get
	w.devices = func(context.Context) ([]cluster.RemoteDevice, error) {
		return []cluster.RemoteDevice{{Name: "CUDA0", TotalMemory: 1 << 30, FreeMemory: 1 << 30}}, nil
	}
	w.run = func(ctx context.Context, s *slot) error {
		mu.Lock()
		starts++
		mu.Unlock()
		return run(ctx, s)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		_ = w.supervise(ctx)
		close(done)
	}()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return w, sockets, addrs, func() int {
		mu.Lock()
		defer mu.Unlock()
		return starts
	}
}

// waitFor polls the status until ok holds.
func waitFor(t *testing.T, w *Worker, what string, ok func(cluster.WorkerStatus) bool) cluster.WorkerStatus {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		st := w.snapshot()
		if ok(st) {
			return st
		}
		if time.Now().After(deadline) {
			t.Fatalf("%s: status %+v", what, st)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func runningOn(addr string) func(cluster.WorkerStatus) bool {
	return func(st cluster.WorkerStatus) bool {
		return st.Running && st.Endpoint == addr+":50052"
	}
}

func slotCount(w *Worker) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return len(w.slots)
}

func TestAcquireUsesFreeSlotFirst(t *testing.T) {
	w, _, _ := testWorker(t, 3)
	lease, err := w.acquire(t.Context(), "10.0.0.2")
	if err != nil {
		t.Fatal(err)
	}
	if lease.Index != 0 || lease.Endpoint != "10.0.0.2:50052" {
		t.Fatalf("got %+v, want the first slot", lease)
	}
	if n := slotCount(w); n != 1 {
		t.Fatalf("started %d slots, want only the first one", n)
	}
}

func TestAcquireStartsSlotsUpToLimit(t *testing.T) {
	w, sockets, _ := testWorker(t, 3)
	sockets.set(cluster.DefaultRPCPort, true, 1) // a model on the first slot

	want := []string{"10.0.0.2:50054", "10.0.0.2:50055"} // 50053 is the status port
	for i, ep := range want {
		lease, err := w.acquire(t.Context(), "10.0.0.2")
		if err != nil {
			t.Fatal(err)
		}
		if lease.Index != i+1 || lease.Endpoint != ep {
			t.Fatalf("got %+v, want slot %d on %s", lease, i+1, ep)
		}
	}
	// both new slots stay reserved until their llama-server connects
	if _, err := w.acquire(t.Context(), "10.0.0.2"); !errors.Is(err, errNoSlot) {
		t.Fatalf("got %v, want errNoSlot", err)
	}
	st := w.snapshot()
	if st.MaxSlots != 3 || st.FreeSlots != 0 || len(st.Slots) != 3 {
		t.Fatalf("status %d of %d free, %d slots", st.FreeSlots, st.MaxSlots, len(st.Slots))
	}
}

func TestLeaseEndsWhenClientConnectsOrTimeRunsOut(t *testing.T) {
	w, sockets, now := testWorker(t, 1)
	if _, err := w.acquire(t.Context(), "10.0.0.2"); err != nil {
		t.Fatal(err)
	}
	if _, err := w.acquire(t.Context(), "10.0.0.2"); !errors.Is(err, errNoSlot) {
		t.Fatalf("reserved slot given twice: %v", err)
	}

	// the reservation ran out without a client
	*now = now.Add(cluster.SlotLeaseTTL + time.Second)
	if _, err := w.acquire(t.Context(), "10.0.0.2"); err != nil {
		t.Fatalf("slot not free after the reservation ran out: %v", err)
	}

	// the client connected and left again
	sockets.set(cluster.DefaultRPCPort, true, 1)
	if st := w.snapshot(); st.FreeSlots != 0 || st.Slots[0].Reserved {
		t.Fatalf("connected slot: %+v", st.Slots[0])
	}
	sockets.set(cluster.DefaultRPCPort, true, 0)
	if st := w.snapshot(); st.FreeSlots != 1 {
		t.Fatalf("slot not free after its client left: %+v", st.Slots[0])
	}
}

func TestReleaseEndsReservation(t *testing.T) {
	w, _, _ := testWorker(t, 1)
	lease, err := w.acquire(t.Context(), "10.0.0.2")
	if err != nil {
		t.Fatal(err)
	}
	w.release(lease.Endpoint)
	if _, err := w.acquire(t.Context(), "10.0.0.2"); err != nil {
		t.Fatalf("released slot not free: %v", err)
	}
}

func TestReapStopsIdleExtraSlots(t *testing.T) {
	w, sockets, now := testWorker(t, 2)
	sockets.set(cluster.DefaultRPCPort, true, 1)
	lease, err := w.acquire(t.Context(), "10.0.0.2")
	if err != nil || lease.Index != 1 {
		t.Fatalf("got %+v, %v", lease, err)
	}
	port := 50054
	sockets.set(port, true, 1) // its model runs

	*now = now.Add(time.Hour)
	w.reap()
	if n := slotCount(w); n != 2 {
		t.Fatalf("slot with a client stopped")
	}

	sockets.set(port, true, 0) // the model unloaded
	sockets.set(cluster.DefaultRPCPort, true, 0)
	w.reap()
	*now = now.Add(59 * time.Second)
	w.reap()
	if n := slotCount(w); n != 2 {
		t.Fatalf("slot stopped before the idle time")
	}
	*now = now.Add(time.Second)
	w.reap()
	deadline := time.Now().Add(5 * time.Second)
	for slotCount(w) != 1 {
		if time.Now().After(deadline) {
			t.Fatal("idle slot not stopped")
		}
		time.Sleep(10 * time.Millisecond)
	}

	// the first slot always runs, however long it is idle
	*now = now.Add(24 * time.Hour)
	w.reap()
	w.reap()
	if n := slotCount(w); n != 1 {
		t.Fatalf("first slot stopped")
	}
}

func TestAcquireReportsSlotThatDoesNotStart(t *testing.T) {
	w, sockets, _ := testWorker(t, 2)
	sockets.set(cluster.DefaultRPCPort, true, 1)
	w.run = func(ctx context.Context, s *slot) error { return errors.New("no GPU") }
	if _, err := w.acquire(t.Context(), "10.0.0.2"); err == nil || errors.Is(err, errNoSlot) {
		t.Fatalf("got %v, want the start error", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for slotCount(w) != 1 {
		if time.Now().After(deadline) {
			t.Fatal("failed slot kept")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestAcquireMovesIdleFirstSlotToRequestRoute(t *testing.T) {
	w, _, _, _ := routeWorker(t, 2, cableAddr, lanAddr)
	waitFor(t, w, "first slot on the cable", runningOn(cableAddr))

	lease, err := w.acquire(t.Context(), lanAddr)
	if err != nil {
		t.Fatal(err)
	}
	if lease.Index != 0 || lease.Endpoint != lanAddr+":50052" {
		t.Fatalf("got %+v, want the first slot moved to the LAN", lease)
	}
	if n := slotCount(w); n != 1 {
		t.Fatalf("%d slots, want the first one moved, not a new one", n)
	}
	st := w.snapshot()
	if st.Restarts != 0 || st.LastError != "" || !st.Slots[0].Reserved {
		t.Fatalf("move counted as a failure or lost its reservation: %+v", st)
	}
}

func TestAcquireKeepsBusyFirstSlotAndStartsOneOnRoute(t *testing.T) {
	w, sockets, _, _ := routeWorker(t, 2, cableAddr, lanAddr)
	waitFor(t, w, "first slot on the cable", runningOn(cableAddr))
	sockets.set(cluster.DefaultRPCPort, true, 1) // a model on the first slot

	lease, err := w.acquire(t.Context(), lanAddr)
	if err != nil {
		t.Fatal(err)
	}
	if lease.Index != 1 || lease.Endpoint != lanAddr+":50054" {
		t.Fatalf("got %+v, want a new slot on the LAN", lease)
	}
	if st := w.snapshot(); st.Endpoint != cableAddr+":50052" {
		t.Fatalf("busy first slot moved to %s", st.Endpoint)
	}
}

func TestFirstSlotWaitsForRoute(t *testing.T) {
	w, _, addrs, starts := routeWorker(t, 1)
	time.Sleep(100 * time.Millisecond) // several polls
	st := w.snapshot()
	if st.Running || st.Restarts != 0 || !strings.HasPrefix(st.LastError, "no route is up") {
		t.Fatalf("without an address: %+v", st)
	}
	if n := starts(); n != 0 {
		t.Fatalf("rpc server started %d times without an address", n)
	}

	addrs.set(lanAddr)
	st = waitFor(t, w, "first slot on the LAN", runningOn(lanAddr))
	if st.Restarts != 0 || st.LastError != "" {
		t.Fatalf("waiting counted as a failure: %+v", st)
	}
}

// A model whose route went away for good is given up: its RPC server stops,
// which frees the memory of the model, and the first one restarts on the
// route that is left. A better route alone restarts nothing: an idle server
// that moved on its own left the worker without a running one just when the
// main Ollama asked over the new route, and the model loaded there alone.
func TestRehomeGivesUpModelOnGoneRoute(t *testing.T) {
	w, sockets, addrs, starts := routeWorker(t, 2, lanAddr)
	w.goneGrace = 30 * time.Millisecond
	waitFor(t, w, "first slot on the LAN", runningOn(lanAddr))

	addrs.set(cableAddr, lanAddr) // the cable is plugged in
	w.rehome(w.presentAddrs())
	if st := w.snapshot(); !runningOn(lanAddr)(st) || starts() != 1 {
		t.Fatalf("an idle server was restarted for a better route (%d starts): %+v", starts(), st)
	}
	sockets.set(cluster.DefaultRPCPort, true, 1) // a llama-server is connected
	w.rehome(w.presentAddrs())
	if st := w.snapshot(); !runningOn(lanAddr)(st) || st.Clients != 1 {
		t.Fatalf("a better route interrupted the model: %+v", st)
	}

	addrs.set(cableAddr) // the network of the model goes away
	w.rehome(w.presentAddrs())
	if st := w.snapshot(); !runningOn(lanAddr)(st) {
		t.Fatalf("the model was given up before the grace: %+v", st)
	}
	time.Sleep(40 * time.Millisecond)
	w.rehome(w.presentAddrs())
	st := waitFor(t, w, "first slot on the cable", runningOn(cableAddr))
	if st.Clients != 0 || st.Restarts != 0 {
		t.Fatalf("after the move: %+v", st)
	}
}

func TestAcquireRefusesAddressOutsideRoutes(t *testing.T) {
	// the test server listens on 127.0.0.1, not a route of this worker
	w, _, _ := testWorker(t, 1)
	srv := httptest.NewServer(w.handler())
	defer srv.Close()
	resp, err := http.Post(srv.URL+"/v1/slots/acquire", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("got %s, want 400", resp.Status)
	}
	if n := slotCount(w); n != 1 {
		t.Fatalf("started a slot for a foreign address")
	}
}
