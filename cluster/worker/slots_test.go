package worker

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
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
	// selfAddr and selfAddr2 are the self-assigned addresses of a USB-C
	// cable before and after it is plugged in again.
	selfAddr  = "169.254.10.2"
	selfAddr2 = "169.254.20.3"
)

// routeWorker returns a worker on a cable and a LAN route whose first slot
// runs under supervise, on the addresses present.
func routeWorker(t *testing.T, maxSlots int, present ...string) (*Worker, *fakeSockets, *fakeAddrs, func() int) {
	t.Helper()
	return supervisedWorker(t, Options{Addrs: []string{cableAddr, lanAddr}, MaxSlots: maxSlots, SlotIdle: time.Minute}, present...)
}

// supervisedWorker returns a worker whose first slot runs under supervise, on
// the addresses present. They are also what the machine reports as
// self-assigned: the worker keeps only those in 169.254.0.0/16, as the real
// list holds nothing else.
func supervisedWorker(t *testing.T, opts Options, present ...string) (*Worker, *fakeSockets, *fakeAddrs, func() int) {
	t.Helper()
	w := newWorker(opts)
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
	w.selfAssigned = addrs.get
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

// statusListeners makes the status listeners of w loopback ones that record
// the address they were asked for, and returns a sync that runs
// syncListeners once and returns the addresses listened on.
func statusListeners(t *testing.T, w *Worker) func() []string {
	t.Helper()
	w.listen = func(network, address string) (net.Listener, error) {
		host, _, err := net.SplitHostPort(address)
		if err != nil {
			return nil, err
		}
		if ip := net.ParseIP(host); ip == nil || ip.IsUnspecified() {
			t.Errorf("listen on %s", address)
		}
		return net.Listen(network, "127.0.0.1:0")
	}
	srv := &http.Server{Handler: w.handler()}
	listeners := map[string]net.Listener{}
	t.Cleanup(func() {
		_ = srv.Close()
		for _, ln := range listeners {
			_ = ln.Close()
		}
	})
	return func() []string {
		t.Helper()
		if err := w.syncListeners(srv, listeners, w.usableAddrs()); err != nil {
			t.Fatal(err)
		}
		got := w.snapshot().Addrs
		if len(got) != len(listeners) {
			t.Fatalf("status lists %v, listeners on %d addresses", got, len(listeners))
		}
		for _, a := range got {
			if listeners[a] == nil {
				t.Fatalf("status lists %s without a listener", a)
			}
		}
		return got
	}
}

// requestOn is an acquire request that came in on addr.
func requestOn(addr string) *http.Request {
	r := httptest.NewRequest(http.MethodPost, "/v1/slots/acquire", nil)
	local := &net.TCPAddr{IP: net.ParseIP(addr), Port: cluster.DefaultStatusPort}
	return r.WithContext(context.WithValue(r.Context(), http.LocalAddrContextKey, local))
}

func TestAutoCableWaitsForSelfAssignedAddr(t *testing.T) {
	w, _, addrs, starts := supervisedWorker(t, Options{AutoCable: true, MaxSlots: 1})
	sync := statusListeners(t, w)
	time.Sleep(100 * time.Millisecond) // several polls
	st := w.snapshot()
	if st.Running || st.Restarts != 0 || !strings.HasPrefix(st.LastError, "no route is up") {
		t.Fatalf("without an address: %+v", st)
	}
	if n := starts(); n != 0 {
		t.Fatalf("rpc server started %d times without an address", n)
	}
	if got := sync(); len(got) != 0 {
		t.Fatalf("status server listens on %v without an address", got)
	}

	addrs.set(selfAddr) // the USB-C cable is plugged in
	st = waitFor(t, w, "first slot on the cable", runningOn(selfAddr))
	if st.Restarts != 0 || st.LastError != "" {
		t.Fatalf("waiting counted as a failure: %+v", st)
	}
	if got := sync(); !slices.Equal(got, []string{selfAddr}) {
		t.Fatalf("status server listens on %v, want %s", got, selfAddr)
	}
}

// Plugged in again, the cable may bring another self-assigned address: the
// status server follows it, an idle RPC server moves at the next request on
// it, and a model on the old one is given up after the grace.
func TestAutoCableFollowsChangedAddr(t *testing.T) {
	w, sockets, addrs, _ := supervisedWorker(t, Options{AutoCable: true, MaxSlots: 1}, selfAddr)
	w.goneGrace = 30 * time.Millisecond
	sync := statusListeners(t, w)
	waitFor(t, w, "first slot on the cable", runningOn(selfAddr))
	if got := sync(); !slices.Equal(got, []string{selfAddr}) {
		t.Fatalf("status server listens on %v", got)
	}

	addrs.set(selfAddr2)
	if got := sync(); !slices.Equal(got, []string{selfAddr2}) {
		t.Fatalf("after the address changed the status server listens on %v", got)
	}
	addr, err := w.requestAddr(requestOn(selfAddr2))
	if err != nil {
		t.Fatal(err)
	}
	lease, err := w.acquire(t.Context(), addr)
	if err != nil {
		t.Fatal(err)
	}
	if lease.Index != 0 || lease.Endpoint != selfAddr2+":50052" {
		t.Fatalf("got %+v, want the first slot moved to the new address", lease)
	}

	sockets.set(cluster.DefaultRPCPort, true, 1) // a model on it
	addrs.set(selfAddr)                          // plugged in again, the old address is back
	w.rehome(w.presentAddrs())
	if st := w.snapshot(); !runningOn(selfAddr2)(st) {
		t.Fatalf("the model was given up before the grace: %+v", st)
	}
	time.Sleep(40 * time.Millisecond)
	w.rehome(w.presentAddrs())
	st := waitFor(t, w, "first slot on the address now", runningOn(selfAddr))
	if st.Clients != 0 || st.Restarts != 0 {
		t.Fatalf("after the move: %+v", st)
	}
	if got := sync(); !slices.Equal(got, []string{selfAddr}) {
		t.Fatalf("status server listens on %v", got)
	}
}

func TestAutoCableRefusesAddrNotOnMachine(t *testing.T) {
	w := newWorker(Options{AutoCable: true})
	w.selfAssigned = func() []string { return []string{selfAddr} }
	if got, err := w.requestAddr(requestOn(selfAddr)); err != nil || got != selfAddr {
		t.Fatalf("request on the cable: %q, %v", got, err)
	}
	if _, err := w.requestAddr(requestOn(selfAddr2)); err == nil {
		t.Fatal("request on a self-assigned address this machine does not have was accepted")
	}
	w.selfAssigned = func() []string { return nil }
	_, err := w.requestAddr(requestOn(selfAddr))
	if err == nil {
		t.Fatal("request on a self-assigned address that went away was accepted")
	}
	if !strings.Contains(err.Error(), "no self-assigned address") {
		t.Fatalf("error does not say why: %v", err)
	}

	// without AutoCable a self-assigned address is no route, even when present
	w = newWorker(Options{Addrs: []string{lanAddr}})
	w.localAddrs = func() []string { return []string{lanAddr, selfAddr} }
	w.selfAssigned = func() []string { return []string{selfAddr} }
	if got := statusListeners(t, w)(); !slices.Equal(got, []string{lanAddr}) {
		t.Fatalf("status server listens on %v, want only %s", got, lanAddr)
	}
	if _, err := w.requestAddr(requestOn(selfAddr)); err == nil {
		t.Fatal("request on a self-assigned address accepted without AutoCable")
	}
}

func TestAutoCableListsFixedAddrsFirst(t *testing.T) {
	w := newWorker(Options{Addrs: []string{lanAddr}, AutoCable: true})
	w.localAddrs = func() []string { return []string{selfAddr2, "10.0.0.9", lanAddr, selfAddr} }
	// only 169.254 addresses are taken from the self-assigned list
	w.selfAssigned = func() []string { return []string{selfAddr2, "10.0.0.9", selfAddr, selfAddr2} }
	want := []string{lanAddr, selfAddr, selfAddr2}
	if got := statusListeners(t, w)(); !slices.Equal(got, want) {
		t.Fatalf("status server listens on %v, want %v", got, want)
	}
	if got := bestAddr(w.usableAddrs()); got != lanAddr {
		t.Fatalf("best address %s, want the fixed one", got)
	}
}
