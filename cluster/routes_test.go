package cluster

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/version"
)

// routeWorker has a direct cable and the local network.
var routeWorker = Worker{
	Name: "gx10", Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: RouteDirect,
	LAN: &Route{Addr: "192.168.1.20", LocalAddr: "192.168.1.10"},
}

// fakeRoutes makes this machine have the addresses local and the worker
// answer on the addresses in answering; it returns the dialled addresses.
func fakeRoutes(t *testing.T, local []string, answering ...string) func() []string {
	t.Helper()
	var mu sync.Mutex
	var dialled []string
	oldLocal, oldProbe := localAddrs, probe
	t.Cleanup(func() { localAddrs, probe = oldLocal, oldProbe })
	localAddrs = func() []string { return local }
	probe = func(ctx context.Context, w Worker) (*WorkerStatus, error) {
		mu.Lock()
		dialled = append(dialled, w.Addr)
		mu.Unlock()
		for _, a := range answering {
			if a == w.Addr {
				return &WorkerStatus{
					Version: version.Version, LlamaCpp: LlamaCppVersion, Running: true,
					Devices: []RemoteDevice{{Name: "CUDA0", TotalMemory: 100, FreeMemory: 90}},
				}, nil
			}
		}
		return nil, errors.New("connection refused")
	}
	return func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), dialled...)
	}
}

func TestCheckWorkerRoutes(t *testing.T) {
	both := []string{"10.100.48.1", "192.168.1.10"}

	t.Run("cable up and answering", func(t *testing.T) {
		dialled := fakeRoutes(t, both, "10.100.48.2", "192.168.1.20")
		c := CheckWorker(t.Context(), routeWorker)
		if !c.Usable || c.Worker.Addr != "10.100.48.2" || c.Worker.LAN != nil {
			t.Fatalf("got %+v, want usable over the cable", c)
		}
		if !c.Routes[0].Used || c.Routes[1].Used || len(dialled()) != 1 {
			t.Fatalf("routes %+v dialled %v", c.Routes, dialled())
		}
	})

	t.Run("cable unplugged", func(t *testing.T) {
		dialled := fakeRoutes(t, []string{"192.168.1.10"}, "10.100.48.2", "192.168.1.20")
		c := CheckWorker(t.Context(), routeWorker)
		if !c.Usable || c.Worker.Addr != "192.168.1.20" || c.Worker.Kind != RouteLAN {
			t.Fatalf("got %+v, want usable over the LAN", c)
		}
		if got := dialled(); len(got) != 1 || got[0] != "192.168.1.20" {
			t.Fatalf("dialled %v, the cable address must not be tried", got)
		}
		if c.Routes[0].Up || !c.Routes[1].Up || !c.Routes[1].Used {
			t.Fatalf("routes %+v", c.Routes)
		}
		if !strings.Contains(fallbackNote(c), "cable is not connected") {
			t.Fatalf("note %q", fallbackNote(c))
		}
	})

	t.Run("cable up but silent", func(t *testing.T) {
		fakeRoutes(t, both, "192.168.1.20")
		c := CheckWorker(t.Context(), routeWorker)
		if !c.Usable || c.Worker.Addr != "192.168.1.20" {
			t.Fatalf("got %+v, want usable over the LAN", c)
		}
		if c.Routes[0].Error == "" || c.Routes[0].Used {
			t.Fatalf("routes %+v, want the cable error recorded", c.Routes)
		}
	})

	// The other end of the cable is down while this end has its address:
	// the probe there runs into its timeout. The local network is asked
	// after the head start and the check does not wait for the cable.
	t.Run("cable up, probe hangs", func(t *testing.T) {
		fakeRoutes(t, both, "192.168.1.20")
		answering := probe
		probe = func(ctx context.Context, w Worker) (*WorkerStatus, error) {
			if w.Addr == "10.100.48.2" {
				select {
				case <-ctx.Done():
				case <-time.After(2 * time.Second):
				}
				return nil, errors.New("timeout")
			}
			return answering(ctx, w)
		}
		old := routeHeadStart
		routeHeadStart = 20 * time.Millisecond
		t.Cleanup(func() { routeHeadStart = old })

		start := time.Now()
		c := CheckWorker(t.Context(), routeWorker)
		if !c.Usable || c.Worker.Addr != "192.168.1.20" {
			t.Fatalf("got %+v, want usable over the LAN", c)
		}
		if d := time.Since(start); d > time.Second {
			t.Fatalf("the check waited %s for the silent cable", d)
		}
		if !strings.Contains(c.Routes[0].Error, "no answer within") {
			t.Fatalf("routes %+v, want the silent cable recorded", c.Routes)
		}
	})

	t.Run("nothing answers", func(t *testing.T) {
		fakeRoutes(t, []string{"192.168.1.10"})
		c := CheckWorker(t.Context(), routeWorker)
		if c.Usable || c.Worker.Addr != "10.100.48.2" || c.Fix != "ollama cluster doctor" {
			t.Fatalf("got %+v", c)
		}
		if !strings.Contains(c.Problem, "the cable to worker gx10 is not connected (this machine has no address 10.100.48.1)") ||
			!strings.Contains(c.Problem, "192.168.1.20:50053") {
			t.Fatalf("problem %q", c.Problem)
		}
	})

	t.Run("no route looks up", func(t *testing.T) {
		dialled := fakeRoutes(t, nil, "192.168.1.20")
		c := CheckWorker(t.Context(), routeWorker)
		if !c.Usable || len(dialled()) != 2 {
			t.Fatalf("got %+v dialled %v, want both routes tried", c, dialled())
		}
	})

	t.Run("LAN only worker", func(t *testing.T) {
		fakeRoutes(t, nil)
		w := Worker{Name: "w", Addr: "192.168.1.20", Kind: RouteLAN}
		c := CheckWorker(t.Context(), w)
		if c.Usable || strings.Contains(c.Problem, "cable") {
			t.Fatalf("problem %q must not mention a cable", c.Problem)
		}
	})
}

func saveRouteConfig(t *testing.T) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cluster.json")
	if err := (&Config{Workers: []Worker{routeWorker}}).SaveFile(path); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_CLUSTER_CONFIG", path)
}

func TestVerifyEndpointsLAN(t *testing.T) {
	cfg := Config{Workers: []Worker{routeWorker}}
	lanEp := "192.168.1.20:50052"
	w, ok := cfg.WorkerByEndpoint(lanEp)
	if !ok || w.Addr != "192.168.1.20" || w.LAN != nil || w.Kind != RouteLAN {
		t.Fatalf("WorkerByEndpoint(%s) = %+v, %v", lanEp, w, ok)
	}

	saveRouteConfig(t)
	// the cable is plugged and answers, but the model was planned over the LAN
	dialled := fakeRoutes(t, []string{"10.100.48.1", "192.168.1.10"}, "10.100.48.2", "192.168.1.20")
	if err := VerifyEndpoints(t.Context(), []string{lanEp}); err != nil {
		t.Fatal(err)
	}
	if got := dialled(); len(got) != 1 || got[0] != "192.168.1.20" {
		t.Fatalf("dialled %v, want the LAN route only", got)
	}
	if err := VerifyEndpoints(t.Context(), []string{"10.9.9.9:50052"}); err == nil {
		t.Fatal("unknown endpoint accepted")
	}
}

// The endpoint of a loaded model is up only while this machine has its own
// end of that route: an unplugged cable takes the address away without a
// word on the connection, and the runner is stopped by this answer.
func TestEndpointUp(t *testing.T) {
	saveRouteConfig(t)
	cableSlot, lanSlot := "10.100.48.2:50054", "192.168.1.20:50052"

	fakeRoutes(t, []string{"10.100.48.1", "192.168.1.10"})
	if !EndpointUp(cableSlot) || !EndpointUp(lanSlot) {
		t.Fatal("both routes are plugged")
	}
	fakeRoutes(t, []string{"192.168.1.10"})
	if EndpointUp(cableSlot) {
		t.Error("the cable is unplugged, its endpoint must be gone")
	}
	if !EndpointUp(lanSlot) {
		t.Error("the local network is still there")
	}
	// a self-assigned cable plugged in again with other addresses
	if EndpointUp("169.254.190.5:50052") {
		t.Error("an address of no route counts as up")
	}
}

func TestReleasedOverLAN(t *testing.T) {
	fakeRoutes(t, []string{"192.168.1.10"}, "192.168.1.20")
	cfg := &Config{Workers: []Worker{routeWorker}}
	c := cachedChecks(t.Context(), cfg)[0]
	if c.Worker.Addr != "192.168.1.20" {
		t.Fatalf("check over %s, want the LAN", c.Worker.Addr)
	}
	Released([]string{c.Worker.Endpoint()})
	checkCacheMu.Lock()
	n := len(checkCache)
	checkCacheMu.Unlock()
	if n != 0 {
		t.Fatalf("%d cache entries left after a release over the LAN", n)
	}

	cachedChecks(t.Context(), cfg)
	releasedMu.Lock()
	_, left := released[c.Worker.Endpoint()]
	releasedMu.Unlock()
	if left {
		t.Fatal("release still recorded after the worker was found free")
	}
}

// The scheduler polls the devices under a deadline while a model unloads. A
// check cut short by that deadline must not be remembered as a failure of
// the worker: the model loaded next would stay off the worker.
func TestCachedChecksCallerOutOfTime(t *testing.T) {
	fakeRoutes(t, []string{"192.168.1.10"}, "192.168.1.20")
	answer := probe
	probe = func(ctx context.Context, w Worker) (*WorkerStatus, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return answer(ctx, w)
	}
	checkCacheMu.Lock()
	clear(checkCache)
	checkCacheMu.Unlock()
	cfg := &Config{Workers: []Worker{routeWorker}}
	if c := cachedChecks(t.Context(), cfg)[0]; !c.Usable {
		t.Fatalf("worker not usable: %s", c.Problem)
	}
	// the usable check has run out, so the next call probes again
	checkCacheMu.Lock()
	for k, c := range checkCache {
		c.at = c.at.Add(-2 * time.Second)
		checkCache[k] = c
	}
	checkCacheMu.Unlock()

	late, cancel := context.WithCancel(t.Context())
	cancel()
	if c := cachedChecks(late, cfg)[0]; !c.Usable {
		t.Errorf("caller out of time: got %q, want the last full check", c.Problem)
	}
	if c := cachedChecks(t.Context(), cfg)[0]; !c.Usable {
		t.Errorf("the next model load does not see the worker: %s", c.Problem)
	}
}

func TestLogTransitionRouteSwitch(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	t.Cleanup(func() { slog.SetDefault(old) })
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))

	label := "switch-" + t.Name()
	// the states are kept for the life of the process: a repeated run
	// (-count) must not start from the last state of the run before
	stateMu.Lock()
	delete(lastState, label)
	stateMu.Unlock()
	fakeRoutes(t, []string{"10.100.48.1", "192.168.1.10"}, "10.100.48.2", "192.168.1.20")
	cable := CheckWorker(t.Context(), routeWorker)
	fakeRoutes(t, []string{"192.168.1.10"}, "192.168.1.20")
	lan := CheckWorker(t.Context(), routeWorker)

	for _, c := range []WorkerCheck{cable, cable, lan, lan, cable} {
		logTransition(label, c)
	}
	if n := strings.Count(buf.String(), "cluster worker available"); n != 3 {
		t.Fatalf("%d lines, want 3:\n%s", n, buf.String())
	}
	if n := strings.Count(buf.String(), "cable is not connected"); n != 1 {
		t.Fatalf("%d LAN notes, want 1:\n%s", n, buf.String())
	}
}

// usbWorker has a USB-C cable found now (self-assigned addresses) and the
// local network.
var usbWorker = Worker{
	Name: "air", Addr: "192.168.1.20", LocalAddr: "192.168.1.10", Kind: RouteLAN,
	AutoCable: true, Host: "air.local",
}.WithCable(&Route{Kind: RouteDirect, Addr: "169.254.9.2", LocalAddr: "169.254.9.1"})

func TestCheckWorkerSelfAssignedCable(t *testing.T) {
	both := []string{"169.254.9.1", "192.168.1.10"}

	t.Run("cable answers", func(t *testing.T) {
		dialled := fakeRoutes(t, both, "169.254.9.2", "192.168.1.20")
		c := CheckWorker(t.Context(), usbWorker)
		if !c.Usable || c.Worker.Addr != "169.254.9.2" || c.Worker.Kind != RouteDirect {
			t.Fatalf("got %+v, want usable over the USB-C cable", c)
		}
		if len(c.Routes) != 2 || !c.Routes[0].SelfAssigned() || !c.Routes[0].Used || len(dialled()) != 1 {
			t.Fatalf("routes %+v dialled %v", c.Routes, dialled())
		}
	})

	t.Run("cable silent", func(t *testing.T) {
		fakeRoutes(t, both, "192.168.1.20")
		cableMu.Lock()
		cableLookups[usbWorker.Host] = &cableLookup{route: &Route{Kind: RouteDirect, Addr: "169.254.9.2"}, at: time.Now()}
		cableMu.Unlock()
		t.Cleanup(func() { ForgetCable(usbWorker) })

		c := CheckWorker(t.Context(), usbWorker)
		if !c.Usable || c.Worker.Addr != "192.168.1.20" || c.Worker.Kind != RouteLAN {
			t.Fatalf("got %+v, want usable over the LAN", c)
		}
		if !c.Routes[0].SelfAssigned() || c.Routes[0].Error == "" || c.Routes[0].Used {
			t.Fatalf("routes %+v, want the USB-C cable listed with its error", c.Routes)
		}
		cableMu.Lock()
		_, left := cableLookups[usbWorker.Host]
		cableMu.Unlock()
		if left {
			t.Fatal("the lookup of the silent cable is still cached")
		}
		if note := fallbackNote(c); note != ", reached over the local network: it does not answer over the USB-C cable" {
			t.Fatalf("note %q", note)
		}
	})

	t.Run("nothing answers", func(t *testing.T) {
		fakeRoutes(t, []string{"192.168.1.10"})
		c := CheckWorker(t.Context(), usbWorker)
		if c.Usable || !strings.Contains(c.Problem, "the USB-C cable to worker air is not connected") ||
			strings.Contains(c.Problem, "Thunderbolt") {
			t.Fatalf("problem %q", c.Problem)
		}
	})
}

// A model loaded over a USB-C cable that was plugged in again since holds an
// endpoint no route has any more.
func TestGoneSelfAssignedEndpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cluster.json")
	w := usbWorker.WithCable(nil)
	if err := (&Config{Workers: []Worker{w}}).SaveFile(path); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_CLUSTER_CONFIG", path)
	oldFind := findCable
	t.Cleanup(func() { findCable = oldFind })
	findCable = func(context.Context, Worker) (*Route, error) {
		return &Route{Kind: RouteDirect, Addr: "169.254.7.7", LocalAddr: "169.254.7.1"}, nil
	}
	fakeRoutes(t, []string{"169.254.7.1", "192.168.1.10"}, "169.254.7.7", "192.168.1.20")

	gone := "169.254.190.5:50052"
	Released([]string{gone})
	releasedMu.Lock()
	delete(released, gone)
	releasedMu.Unlock()

	err := VerifyEndpoints(t.Context(), []string{gone})
	if err == nil || !strings.Contains(err.Error(), "cable route "+gone+" is gone") {
		t.Fatalf("err %v, want the cable route reported gone", err)
	}
}

func TestValidateRoutes(t *testing.T) {
	if err := routeWorker.Validate(); err != nil {
		t.Fatal(err)
	}
	if err := usbWorker.Validate(); err != nil {
		t.Fatal(err)
	}
	bad := []func(w *Worker){
		func(w *Worker) { w.Kind = "wifi" },
		func(w *Worker) { w.LAN = &Route{Addr: "$(id)"} },
		func(w *Worker) { w.LAN = &Route{Addr: "0.0.0.0"} },
		func(w *Worker) { w.LAN = &Route{Addr: "224.0.0.1"} },
		func(w *Worker) { w.LAN = &Route{Addr: w.Addr} },
		func(w *Worker) { w.LAN = &Route{Addr: "192.168.1.20", LocalAddr: "x; id"} },
		func(w *Worker) { w.AutoCable = true },
		func(w *Worker) { w.AutoCable, w.Host = true, "air local" },
		func(w *Worker) { w.AutoCable, w.Host = true, "air..local" },
		func(w *Worker) { w.AutoCable, w.Host = true, "$(id).local" },
	}
	for i, f := range bad {
		w := routeWorker
		f(&w)
		if err := w.Validate(); err == nil {
			t.Fatalf("case %d must be rejected: %+v", i, w)
		}
	}
}
