package cluster

import (
	"context"
	"errors"
	"maps"
	"net"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// cableWorker is a Mac found over a cable with self-assigned addresses.
var cableWorker = Worker{Name: "air", Host: "air.local", AutoCable: true, Kind: RouteDirect}

// fakeCable makes this machine have the self-assigned addresses in *local
// and the resolver give answer; nothing is remembered from earlier lookups.
// It returns the number of times the resolver was asked.
func fakeCable(t *testing.T, local *[]string, answer func(host string) ([]net.IP, error)) *int {
	t.Helper()
	asked := new(int)
	oldAddrs, oldLookup := selfAssignedAddrs, lookupIP
	forgetCables()
	t.Cleanup(func() {
		selfAssignedAddrs, lookupIP = oldAddrs, oldLookup
		forgetCables()
	})
	selfAssignedAddrs = func() []string { return slices.Clone(*local) }
	lookupIP = func(ctx context.Context, host string) ([]net.IP, error) {
		*asked++
		return answer(host)
	}
	return asked
}

func forgetCables() {
	cableMu.Lock()
	defer cableMu.Unlock()
	clear(cableLookups)
}

// cableTimes sets how long lookups are kept for one test.
func cableTimes(t *testing.T, found, retry, slow time.Duration, quick int) {
	t.Helper()
	oldFound, oldRetry, oldSlow, oldQuick := cableFoundTTL, cableRetry, cableRetrySlow, cableQuickRetries
	t.Cleanup(func() {
		cableFoundTTL, cableRetry, cableRetrySlow, cableQuickRetries = oldFound, oldRetry, oldSlow, oldQuick
	})
	cableFoundTTL, cableRetry, cableRetrySlow, cableQuickRetries = found, retry, slow, quick
}

func ips(addrs ...string) func(string) ([]net.IP, error) {
	return func(string) ([]net.IP, error) {
		var out []net.IP
		for _, a := range addrs {
			out = append(out, net.ParseIP(a))
		}
		return out, nil
	}
}

func TestParseHardwarePorts(t *testing.T) {
	out := `
Hardware Port: Ethernet Adapter (en4)
Device: en4
Ethernet Address: 3a:12:f1:6c:a0:e4

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 36:1b:7a:c4:9c:40

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: f0:2f:4b:0a:11:22

Hardware Port: Thunderbolt 1
Device: en1
Ethernet Address: 36:1b:7a:c4:9c:40

VLAN Configurations
===================
`
	got := parseHardwarePorts(out)
	want := map[string]string{"en4": "Ethernet Adapter (en4)", "bridge0": "Thunderbolt Bridge", "en0": "Wi-Fi", "en1": "Thunderbolt 1"}
	if !maps.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	if got := parseHardwarePorts(""); len(got) != 0 {
		t.Fatalf("got %v for no output, want nothing", got)
	}
}

// A Thunderbolt cable is also a USB 2.0 link, and the worker answers on
// both: models go over Thunderbolt whatever the order of the answers.
func TestFindCablePrefersThunderbolt(t *testing.T) {
	old := cableLink
	t.Cleanup(func() { cableLink = old })
	cableLink = func(addr string, locals []string) (string, bool) {
		if addr == "169.254.37.168" {
			return "169.254.244.173", true
		}
		return "169.254.99.71", false
	}
	local := []string{"169.254.99.71", "169.254.244.173"}
	want := Route{Kind: RouteDirect, Addr: "169.254.37.168", LocalAddr: "169.254.244.173"}
	for _, answer := range [][]string{
		{"169.254.198.114", "169.254.37.168", "192.168.1.64"},
		{"192.168.1.64", "169.254.37.168", "169.254.198.114"},
	} {
		fakeCable(t, &local, ips(answer...))
		r, err := FindCable(t.Context(), cableWorker)
		if err != nil {
			t.Fatal(err)
		}
		if *r != want {
			t.Errorf("answers %v: got %+v, want %+v", answer, *r, want)
		}
	}

	// the USB 2.0 link alone (a charging cable) is still a cable
	fakeCable(t, &local, ips("192.168.1.64", "169.254.198.114"))
	r, err := FindCable(t.Context(), cableWorker)
	if err != nil {
		t.Fatal(err)
	}
	if want := (Route{Kind: RouteDirect, Addr: "169.254.198.114", LocalAddr: "169.254.99.71"}); *r != want {
		t.Errorf("USB only: got %+v, want %+v", *r, want)
	}
}

func TestFindCable(t *testing.T) {
	t.Run("no cable here", func(t *testing.T) {
		local := []string{}
		asked := fakeCable(t, &local, ips("169.254.190.5"))
		r, err := FindCable(t.Context(), cableWorker)
		if r != nil || !errors.Is(err, ErrNoCable) {
			t.Fatalf("got %v, %v, want ErrNoCable", r, err)
		}
		if *asked != 0 {
			t.Fatalf("resolver asked %d times without a cable", *asked)
		}
	})

	t.Run("no name recorded", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		asked := fakeCable(t, &local, ips("169.254.190.5"))
		w := cableWorker
		w.Host = ""
		r, err := FindCable(t.Context(), w)
		if r != nil || err == nil || errors.Is(err, ErrNoCable) {
			t.Fatalf("got %v, %v, want an error about the name", r, err)
		}
		if *asked != 0 {
			t.Fatalf("resolver asked %d times without a name", *asked)
		}
	})

	t.Run("worker on the cable", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		var hosts []string
		fakeCable(t, &local, func(host string) ([]net.IP, error) {
			hosts = append(hosts, host)
			return ips("169.254.190.5", "192.168.1.64")(host)
		})
		r, err := FindCable(t.Context(), cableWorker)
		if err != nil {
			t.Fatal(err)
		}
		want := Route{Kind: RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"}
		if r == nil || *r != want {
			t.Fatalf("got %+v, want %+v", r, want)
		}
		if !r.SelfAssigned() {
			t.Fatalf("%+v is not self-assigned", r)
		}
		if !slices.Equal(hosts, []string{"air.local"}) {
			t.Fatalf("resolver asked for %v, want air.local", hosts)
		}
	})

	t.Run("self-assigned address not first", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		fakeCable(t, &local, ips("192.168.1.64", "169.254.190.5"))
		r, err := FindCable(t.Context(), cableWorker)
		if err != nil || r == nil || r.Addr != "169.254.190.5" {
			t.Fatalf("got %+v, %v, want 169.254.190.5", r, err)
		}
	})

	t.Run("worker only on the local network", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		fakeCable(t, &local, ips("192.168.1.64"))
		r, err := FindCable(t.Context(), cableWorker)
		if r != nil || err == nil || errors.Is(err, ErrNoCable) {
			t.Fatalf("got %+v, %v, want an error other than ErrNoCable", r, err)
		}
	})

	t.Run("nobody answers to the name", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		timeout := errors.New("i/o timeout")
		fakeCable(t, &local, func(string) ([]net.IP, error) { return nil, timeout })
		r, err := FindCable(t.Context(), cableWorker)
		if r != nil || !errors.Is(err, timeout) || errors.Is(err, ErrNoCable) {
			t.Fatalf("got %+v, %v, want the resolver error", r, err)
		}
	})

	t.Run("returned route is a copy", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		fakeCable(t, &local, ips("169.254.190.5"))
		r, err := FindCable(t.Context(), cableWorker)
		if err != nil {
			t.Fatal(err)
		}
		r.Addr = "10.0.0.1"
		again, err := FindCable(t.Context(), cableWorker)
		if err != nil || again.Addr != "169.254.190.5" {
			t.Fatalf("got %+v, %v after the caller changed its route", again, err)
		}
	})
}

func TestFindCableKept(t *testing.T) {
	t.Run("found cable is not asked for again", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		asked := fakeCable(t, &local, ips("169.254.190.5"))
		for range 3 {
			if _, err := FindCable(t.Context(), cableWorker); err != nil {
				t.Fatal(err)
			}
		}
		if *asked != 1 {
			t.Fatalf("resolver asked %d times, want 1", *asked)
		}

		ForgetCable(cableWorker)
		if _, err := FindCable(t.Context(), cableWorker); err != nil {
			t.Fatal(err)
		}
		if *asked != 2 {
			t.Fatalf("resolver asked %d times after ForgetCable, want 2", *asked)
		}
	})

	t.Run("found cable is asked for again after a while", func(t *testing.T) {
		cableTimes(t, 30*time.Millisecond, time.Hour, time.Hour, 3)
		local := []string{"169.254.253.154"}
		asked := fakeCable(t, &local, ips("169.254.190.5"))
		if _, err := FindCable(t.Context(), cableWorker); err != nil {
			t.Fatal(err)
		}
		time.Sleep(60 * time.Millisecond)
		if _, err := FindCable(t.Context(), cableWorker); err != nil {
			t.Fatal(err)
		}
		if *asked != 2 {
			t.Fatalf("resolver asked %d times, want 2", *asked)
		}
	})

	t.Run("cable plugged in again", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		answer := "169.254.190.5"
		asked := fakeCable(t, &local, func(host string) ([]net.IP, error) { return ips(answer)(host) })
		if _, err := FindCable(t.Context(), cableWorker); err != nil {
			t.Fatal(err)
		}

		// The Macs swapped USB roles: both ends have new addresses.
		local, answer = []string{"169.254.12.7"}, "169.254.44.9"
		r, err := FindCable(t.Context(), cableWorker)
		if err != nil {
			t.Fatal(err)
		}
		want := Route{Kind: RouteDirect, Addr: "169.254.44.9", LocalAddr: "169.254.12.7"}
		if *asked != 2 || *r != want {
			t.Fatalf("asked %d times, got %+v, want a new lookup giving %+v", *asked, r, want)
		}
	})

	t.Run("miss is kept when the cable is plugged in", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		answer := "192.168.1.64"
		asked := fakeCable(t, &local, func(host string) ([]net.IP, error) { return ips(answer)(host) })
		if r, err := FindCable(t.Context(), cableWorker); r != nil || err == nil {
			t.Fatalf("got %+v, %v, want a miss", r, err)
		}

		// A cable to the worker is plugged in instead: no waiting for the retry.
		local, answer = []string{"169.254.12.7"}, "169.254.190.5"
		r, err := FindCable(t.Context(), cableWorker)
		if err != nil || r == nil || r.Addr != "169.254.190.5" || *asked != 2 {
			t.Fatalf("asked %d times, got %+v, %v, want the worker found at once", *asked, r, err)
		}
	})

	t.Run("workers are kept apart", func(t *testing.T) {
		local := []string{"169.254.253.154"}
		asked := fakeCable(t, &local, func(host string) ([]net.IP, error) {
			if host == "air.local" {
				return ips("169.254.190.5")(host)
			}
			return ips("192.168.1.70")(host)
		})
		other := cableWorker
		other.Name, other.Host = "mini", "mini.local"
		if r, err := FindCable(t.Context(), cableWorker); err != nil || r == nil {
			t.Fatalf("air: got %+v, %v", r, err)
		}
		if r, err := FindCable(t.Context(), other); err == nil || r != nil {
			t.Fatalf("mini: got %+v, %v, want a miss", r, err)
		}
		if *asked != 2 {
			t.Fatalf("resolver asked %d times, want once for each worker", *asked)
		}
	})
}

func TestFindCableMisses(t *testing.T) {
	const (
		retry = 40 * time.Millisecond
		slow  = 400 * time.Millisecond
		pause = retry + retry/2
	)
	// One quick retry: the first lookup and one more come cableRetry apart,
	// the ones after that cableRetrySlow apart.
	cableTimes(t, time.Hour, retry, slow, 1)
	local := []string{"169.254.253.154"}
	asked := fakeCable(t, &local, ips("192.168.1.64"))
	find := func(want int, when string) {
		t.Helper()
		if r, err := FindCable(t.Context(), cableWorker); r != nil || err == nil || errors.Is(err, ErrNoCable) {
			t.Fatalf("%s: got %+v, %v, want a miss", when, r, err)
		}
		if *asked != want {
			t.Fatalf("%s: resolver asked %d times, want %d", when, *asked, want)
		}
	}

	find(1, "first lookup")
	find(1, "at once after a miss")
	time.Sleep(pause)
	find(2, "after cableRetry")
	find(2, "at once after the second miss")
	time.Sleep(pause)
	find(2, "after cableRetry when the quick retries are used up")
	time.Sleep(slow)
	find(3, "after cableRetrySlow")

	// A found worker starts the count again.
	ForgetCable(cableWorker)
	find(4, "after ForgetCable")
	time.Sleep(pause)
	find(5, "after cableRetry, counting anew")
}

func TestRoutesWithCable(t *testing.T) {
	found := &Route{Kind: RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"}
	lan := &Route{Addr: "192.168.1.64", LocalAddr: "192.168.1.10"}
	lanRoute := Route{Kind: RouteLAN, Addr: "192.168.1.64", LocalAddr: "192.168.1.10"}
	fixed := Route{Kind: RouteDirect, Addr: "10.100.48.2", LocalAddr: "10.100.48.1"}
	seen := Route{Kind: RouteDirect, Addr: "169.254.7.7", LocalAddr: "169.254.8.8"}

	tests := []struct {
		name   string
		worker Worker
		cable  *Route
		want   []Route
	}{
		{
			name:   "fixed cable, found cable and local network",
			worker: Worker{Name: "air", AutoCable: true, Kind: fixed.Kind, Addr: fixed.Addr, LocalAddr: fixed.LocalAddr, LAN: lan},
			cable:  found,
			want:   []Route{fixed, *found, lanRoute},
		},
		{
			name:   "found cable replaces the recorded self-assigned pair",
			worker: Worker{Name: "air", AutoCable: true, Kind: seen.Kind, Addr: seen.Addr, LocalAddr: seen.LocalAddr, LAN: lan},
			cable:  found,
			want:   []Route{*found, lanRoute},
		},
		{
			name:   "found cable goes before the local network",
			worker: Worker{Name: "air", AutoCable: true, Kind: RouteLAN, Addr: lan.Addr, LocalAddr: lan.LocalAddr},
			cable:  found,
			want:   []Route{*found, lanRoute},
		},
		{
			name:   "nothing found, fixed cable",
			worker: Worker{Name: "air", AutoCable: true, Kind: fixed.Kind, Addr: fixed.Addr, LocalAddr: fixed.LocalAddr, LAN: lan},
			want:   []Route{fixed, lanRoute},
		},
		{
			name:   "nothing found, recorded self-assigned pair",
			worker: Worker{Name: "air", AutoCable: true, Kind: seen.Kind, Addr: seen.Addr, LocalAddr: seen.LocalAddr, LAN: lan},
			want:   []Route{seen, lanRoute},
		},
		{
			name:   "nothing found, local network only",
			worker: Worker{Name: "air", AutoCable: true, Kind: RouteLAN, Addr: lan.Addr, LocalAddr: lan.LocalAddr},
			want:   []Route{lanRoute},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			before := tt.worker.Routes()
			w := tt.worker.WithCable(tt.cable)
			if got := w.Routes(); !slices.Equal(got, tt.want) {
				t.Fatalf("got %+v, want %+v", got, tt.want)
			}
			var addrs []string
			for _, r := range tt.want {
				addrs = append(addrs, r.Addr)
			}
			if got := w.Addrs(); !slices.Equal(got, addrs) {
				t.Fatalf("Addrs %v, want %v", got, addrs)
			}
			// WithCable gives a copy: the worker it was called on is as before.
			if got := tt.worker.Routes(); !slices.Equal(got, before) {
				t.Fatalf("WithCable changed its receiver: %+v, was %+v", got, before)
			}
			// Taking the cable away again gives the recorded routes.
			if got := w.WithCable(nil).Routes(); !slices.Equal(got, before) {
				t.Fatalf("WithCable(nil) gives %+v, want %+v", got, before)
			}
		})
	}
}

func TestFixedAndHeadAddrs(t *testing.T) {
	found := &Route{Kind: RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"}
	lan := &Route{Addr: "192.168.1.64", LocalAddr: "192.168.1.10"}
	usb := Worker{Name: "air", Kind: RouteDirect, Addr: "169.254.7.7", LocalAddr: "169.254.8.8", LAN: lan}
	auto := usb
	auto.AutoCable, auto.Host = true, "air.local"
	fixed := Worker{
		Name: "air", Host: "air.local", AutoCable: true,
		Kind: RouteDirect, Addr: "10.100.48.2", LocalAddr: "10.100.48.1", LAN: lan,
	}
	only := Worker{Name: "air", Host: "air.local", AutoCable: true, Kind: RouteDirect, Addr: "169.254.7.7", LocalAddr: "169.254.8.8"}

	tests := []struct {
		name        string
		worker      Worker
		fixed, head []string
	}{
		{"self-assigned pair without AutoCable", usb, []string{"169.254.7.7", "192.168.1.64"}, []string{"169.254.8.8", "192.168.1.10"}},
		{"self-assigned pair with AutoCable", auto, []string{"192.168.1.64"}, []string{"192.168.1.10"}},
		{"found cable", auto.WithCable(found), []string{"192.168.1.64"}, []string{"192.168.1.10"}},
		{"fixed cable and found cable", fixed.WithCable(found), []string{"10.100.48.2", "192.168.1.64"}, []string{"10.100.48.1", "192.168.1.10"}},
		{"nothing but the USB-C cable", only.WithCable(found), nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.worker.FixedAddrs(); !slices.Equal(got, tt.fixed) {
				t.Errorf("FixedAddrs %v, want %v", got, tt.fixed)
			}
			if got := tt.worker.HeadAddrs(); !slices.Equal(got, tt.head) {
				t.Errorf("HeadAddrs %v, want %v", got, tt.head)
			}
		})
	}
}

func TestViaHasOneRoute(t *testing.T) {
	found := &Route{Kind: RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"}
	w := Worker{
		Name: "air", Host: "air.local", AutoCable: true,
		Kind: RouteDirect, Addr: "10.100.48.2", LocalAddr: "10.100.48.1",
		LAN: &Route{Addr: "192.168.1.64", LocalAddr: "192.168.1.10"},
	}.WithCable(found)

	for _, r := range w.Routes() {
		via := w.Via(r)
		if got := via.Routes(); len(got) != 1 || got[0] != r {
			t.Errorf("Via(%+v) has routes %+v, want that one", r, got)
		}
		if via.Addr != r.Addr || via.LocalAddr != r.LocalAddr || via.Kind != r.Kind {
			t.Errorf("Via(%+v) is at %s from %s over %s", r, via.Addr, via.LocalAddr, via.Kind)
		}
	}
	if got := w.Routes(); len(got) != 3 {
		t.Fatalf("Via changed its receiver: %+v", got)
	}
}

func TestLoadConfigAppliesCable(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", path)
	lan := &Route{Addr: "192.168.1.64", LocalAddr: "192.168.1.10"}
	saved := Config{Workers: []Worker{
		{Name: "air", Host: "air.local", AutoCable: true, Kind: RouteDirect, Addr: "169.254.7.7", LocalAddr: "169.254.8.8", LAN: lan},
		{Name: "gx10", Kind: RouteDirect, Addr: "10.100.48.2", LocalAddr: "10.100.48.1"},
		{Name: "mini", Host: "mini.local", AutoCable: true, Disabled: true, Kind: RouteDirect, Addr: "169.254.9.9", LocalAddr: "169.254.8.8"},
	}}
	if err := saved.SaveFile(path); err != nil {
		t.Fatal(err)
	}

	found := Route{Kind: RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"}
	var looked []string
	var findErr error
	old := findCable
	t.Cleanup(func() { findCable = old })
	findCable = func(ctx context.Context, w Worker) (*Route, error) {
		looked = append(looked, w.Name)
		if findErr != nil {
			return nil, findErr
		}
		r := found
		return &r, nil
	}

	c, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Workers) != 3 {
		t.Fatalf("got %d workers, want 3", len(c.Workers))
	}
	if !slices.Equal(looked, []string{"air"}) {
		t.Fatalf("looked for %v, want only air", looked)
	}
	lanRoute := Route{Kind: RouteLAN, Addr: lan.Addr, LocalAddr: lan.LocalAddr}
	if got, want := c.Workers[0].Routes(), []Route{found, lanRoute}; !slices.Equal(got, want) {
		t.Fatalf("air: routes %+v, want %+v", got, want)
	}
	if !c.Workers[0].AutoCable || c.Workers[0].Host != "air.local" {
		t.Fatalf("air: AutoCable %v, Host %q after loading", c.Workers[0].AutoCable, c.Workers[0].Host)
	}
	if got, want := c.Workers[1].Routes(), saved.Workers[1].Routes(); !slices.Equal(got, want) {
		t.Fatalf("gx10: routes %+v, want %+v", got, want)
	}
	if got, want := c.Workers[2].Routes(), saved.Workers[2].Routes(); !slices.Equal(got, want) {
		t.Fatalf("mini: routes %+v, want %+v", got, want)
	}

	// The found cable is not written back: the next plug gives other
	// addresses.
	if err := c.SaveFile(path); err != nil {
		t.Fatal(err)
	}
	onDisk, err := LoadConfigFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := onDisk.Workers[0].Routes(), saved.Workers[0].Routes(); !slices.Equal(got, want) {
		t.Fatalf("air: saved routes %+v, want the recorded %+v", got, want)
	}

	// No cable now: the configuration loads with the recorded routes.
	findErr = ErrNoCable
	c, err = LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if got, want := c.Workers[0].Routes(), saved.Workers[0].Routes(); !slices.Equal(got, want) {
		t.Fatalf("air without a cable: routes %+v, want %+v", got, want)
	}
}
