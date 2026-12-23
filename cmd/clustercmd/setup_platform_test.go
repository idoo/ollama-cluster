package clustercmd

import (
	"context"
	"errors"
	"net"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

func TestDockerGPUFlags(t *testing.T) {
	cases := map[string][]string{
		"CUDA":   {"--gpus", "all"},
		"ROCm":   {"--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video", "--group-add", "render"},
		"Vulkan": {"--device", "/dev/dri"},
		"":       nil,
	}
	for backend, want := range cases {
		if got := dockerGPUFlags(backend); !slices.Equal(got, want) {
			t.Errorf("%q: %v, want %v", backend, got, want)
		}
	}
}

func TestDescribeWorker(t *testing.T) {
	const gb = 1 << 30
	cases := []struct {
		f    hostFacts
		want string
	}{
		{hostFacts{OS: "darwin", OSVersion: "27.2.1", Arch: "arm64", GPU: "Apple M1", Backend: "Metal", MemTotal: 8 * gb, MemAvail: 5 * gb},
			"air: macOS 27.2.1 arm64, Apple M1 (Metal), " + humanBytes(8*gb) + " memory (" + humanBytes(5*gb) + " free)"},
		{hostFacts{OS: "linux", OSVersion: "6.11.0", Arch: "arm64", GPU: "NVIDIA GB10", Backend: "CUDA", Driver: "580.95", CUDA: "13.0", MemTotal: 128 * gb, MemAvail: 100 * gb},
			"air: Linux 6.11.0 arm64, NVIDIA GB10 (CUDA, driver 580.95, CUDA 13.0), " + humanBytes(128*gb) + " memory (" + humanBytes(100*gb) + " free)"},
		{hostFacts{OS: "linux", OSVersion: "6.8.0", Arch: "amd64", MemTotal: 16 * gb, MemAvail: 8 * gb},
			"air: Linux 6.8.0 amd64, no GPU (CPU only), " + humanBytes(16*gb) + " memory (" + humanBytes(8*gb) + " free)"},
	}
	for _, c := range cases {
		if got := describeWorker("air", &c.f); got != c.want {
			t.Errorf("got  %q\nwant %q", got, c.want)
		}
	}
}

func TestAccelLine(t *testing.T) {
	cases := []struct {
		f    hostFacts
		want string
		ok   bool
	}{
		{hostFacts{GPU: "Apple M1 Max", Backend: "Metal"}, "Metal, Apple M1 Max", true},
		{hostFacts{GPU: "NVIDIA GB10", Backend: "CUDA", Driver: "580.95", CUDA: "13.0"}, "CUDA, NVIDIA GB10, driver 580.95, CUDA 13.0", true},
		{hostFacts{GPU: "AMD Radeon 8060S", Backend: "ROCm"}, "ROCm, AMD Radeon 8060S", true},
		{hostFacts{}, "", false},
	}
	for _, c := range cases {
		if got, ok := accelLine(&c.f); got != c.want || ok != c.ok {
			t.Errorf("%+v: %q %v, want %q %v", c.f, got, ok, c.want, c.ok)
		}
	}
}

func TestChooseRoutes(t *testing.T) {
	side := func(addr, port string) netIf {
		ip, n, _ := net.ParseCIDR(addr + "/24")
		return netIf{Name: "en0", Addr: ip.To4(), Net: n, Port: port}
	}
	pair := func(local, remote, port, kind string) linkPair {
		return linkPair{Local: side(local, port), Remote: side(remote, port), Kind: kind}
	}
	mac := func(active bool) *hostFacts { return &hostFacts{OS: "darwin", TBBridge: true, TBActive: active} }
	plan := cablePlan{Local: "10.100.48.1", Remote: "10.100.48.2", Mask: "255.255.255.0"}
	fixedCable := pair("10.100.48.1", "10.100.48.2", portBridge, cluster.RouteDirect)
	selfCable := pair("169.254.1.1", "169.254.1.2", portBridge, cluster.RouteDirect)
	lan := pair("192.168.1.10", "192.168.1.20", "", cluster.RouteLAN)

	// a cable with fixed addresses is used as it is
	c, err := chooseRoutes(routeInput{pairs: []linkPair{fixedCable}, local: mac(true), remote: mac(true), plan: plan, planOK: true})
	if err != nil || c.service || !c.connected || c.primary().Remote.Addr.String() != "10.100.48.2" || c.lanRoute() != nil {
		t.Fatalf("fixed cable: %+v %v", c, err)
	}

	// a self-assigned cable gets the service and stays as the fallback
	// until the fixed addresses answer
	c, err = chooseRoutes(routeInput{pairs: []linkPair{selfCable}, local: mac(true), remote: mac(true), plan: plan, planOK: true})
	if err != nil || !c.service || !c.connected || c.cable == nil || c.cable.Remote.Addr.String() != "169.254.1.2" {
		t.Fatalf("self-assigned cable: %+v %v", c, err)
	}

	// cable unplugged, LAN allowed: the planned cable is recorded and the
	// LAN carries the traffic now
	c, err = chooseRoutes(routeInput{pairs: []linkPair{lan}, local: mac(true), remote: mac(false), plan: plan, planOK: true, allowLAN: true})
	if err != nil || !c.service || c.connected {
		t.Fatalf("planned cable: %+v %v", c, err)
	}
	if p := c.primary(); p.Kind != cluster.RouteDirect || p.Remote.Addr.String() != "10.100.48.2" || p.Local.Addr.String() != "10.100.48.1" {
		t.Fatalf("primary %+v", p)
	}
	if c.up().Remote.Addr.String() != "192.168.1.20" {
		t.Fatalf("up %+v", c.up())
	}
	if r := c.lanRoute(); r == nil || *r != (cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.20", LocalAddr: "192.168.1.10"}) {
		t.Fatalf("lan route %+v", r)
	}
	w := cluster.Worker{Addr: c.primary().Remote.Addr.String(), LocalAddr: c.primary().Local.Addr.String(), Kind: c.primary().Kind, LAN: c.lanRoute()}
	if !slices.Equal(w.Addrs(), []string{"10.100.48.2", "192.168.1.20"}) {
		t.Fatalf("addrs %v", w.Addrs())
	}

	// two Macs, no cable, no --allow-lan: the error names a USB-C cable
	for _, tc := range []struct{ local, remote bool }{{false, true}, {true, false}, {false, false}} {
		_, err = chooseRoutes(routeInput{local: mac(tc.local), remote: mac(tc.remote), name: "air", plan: plan, planOK: true})
		if err == nil || !strings.Contains(err.Error(), "USB-C cable") || strings.Contains(err.Error(), "carries no network") || !strings.Contains(err.Error(), "--allow-lan") {
			t.Fatalf("%+v: %v", tc, err)
		}
	}

	// LAN only (Linux worker): no service, the LAN is the only route
	linux := &hostFacts{OS: "linux"}
	c, err = chooseRoutes(routeInput{pairs: []linkPair{lan}, local: mac(false), remote: linux, allowLAN: true})
	if err != nil || c.service || c.cable != nil || c.primary().Kind != cluster.RouteLAN || c.up().Remote.Addr.String() != "192.168.1.20" || c.lanRoute() != nil {
		t.Fatalf("lan only: %+v %v", c, err)
	}

	// nothing at all on a Linux pair: the general cable error
	if _, err = chooseRoutes(routeInput{local: linux, remote: linux}); err == nil || !strings.Contains(err.Error(), "no direct cable between the machines") {
		t.Fatalf("no link: %v", err)
	}
}

func TestChooseRoutesTwoMacs(t *testing.T) {
	side := func(addr, port string) netIf {
		ip, n, _ := net.ParseCIDR(addr + "/16")
		return netIf{Name: "en5", Addr: ip.To4(), Net: n, Port: port}
	}
	pair := func(local, remote, port, kind string) linkPair {
		return linkPair{Local: side(local, port), Remote: side(remote, port), Kind: kind}
	}
	mac := func(tb bool, bonjour string) *hostFacts {
		return &hostFacts{OS: "darwin", TBBridge: true, TBActive: tb, BonjourName: bonjour}
	}
	plan := cablePlan{Local: "10.100.48.1", Remote: "10.100.48.2", Mask: "255.255.255.0"}
	tbCable := pair("169.254.1.1", "169.254.1.2", portBridge, cluster.RouteDirect)
	usbCable := pair("169.254.253.154", "169.254.190.5", portUSB, cluster.RouteDirect)
	lan := pair("192.168.1.10", "192.168.1.20", "", cluster.RouteLAN)
	worker := func(c routeChoice) cluster.Worker {
		p := c.primary()
		return cluster.Worker{Addr: p.Remote.Addr.String(), LocalAddr: p.Local.Addr.String(), Kind: p.Kind, LAN: c.lanRoute(), AutoCable: c.host != "", Host: c.host}
	}

	// 1. Thunderbolt link up: the cable service as before, plus AutoCable
	c, err := chooseRoutes(routeInput{pairs: []linkPair{tbCable}, local: mac(true, ""), remote: mac(true, "air.local"), plan: plan, planOK: true})
	if err != nil || !c.service || c.usb || c.host != "air.local" {
		t.Fatalf("thunderbolt: %+v %v", c, err)
	}

	// 2. USB-C cable: the pair as it is, no service; the LAN stays second
	c, err = chooseRoutes(routeInput{pairs: []linkPair{usbCable, lan}, local: mac(false, ""), remote: mac(false, "air.local"), plan: plan, planOK: true, allowLAN: true})
	if err != nil || c.service || !c.usb || !c.connected || c.host != "air.local" {
		t.Fatalf("usb: %+v %v", c, err)
	}
	w := worker(c)
	if w.Kind != cluster.RouteDirect || w.Addr != "169.254.190.5" || w.LocalAddr != "169.254.253.154" || !w.AutoCable || w.Host != "air.local" || w.LAN == nil || w.LAN.Addr != "192.168.1.20" {
		t.Fatalf("usb worker: %+v", w)
	}
	if c.up().Remote.Addr.String() != "169.254.190.5" {
		t.Fatalf("usb up: %+v", c.up())
	}

	// 2b. USB-C cable without a Bonjour name: a plain recorded route
	c, err = chooseRoutes(routeInput{pairs: []linkPair{usbCable}, local: mac(false, ""), remote: mac(false, ""), plan: plan, planOK: true})
	if err != nil || c.service || !c.usb || c.host != "" || worker(c).AutoCable {
		t.Fatalf("usb without name: %+v %v", c, err)
	}

	// 3. no cable, --allow-lan: the cable service is prepared, AutoCable set
	c, err = chooseRoutes(routeInput{pairs: []linkPair{lan}, local: mac(false, ""), remote: mac(false, "air.local"), plan: plan, planOK: true, allowLAN: true})
	if err != nil || !c.service || c.connected || c.usb || c.host != "air.local" || c.up().Remote.Addr.String() != "192.168.1.20" {
		t.Fatalf("lan: %+v %v", c, err)
	}

	// 4. nothing: the error, which says any USB-C cable works
	_, err = chooseRoutes(routeInput{local: mac(false, ""), remote: mac(false, "air.local"), name: "air", plan: plan, planOK: true})
	if err == nil || !strings.Contains(err.Error(), "USB-C cable") || strings.Contains(err.Error(), "carries no network") || !strings.Contains(err.Error(), "Nothing was changed") {
		t.Fatalf("no link: %v", err)
	}

	// a Mac and a Linux machine never get AutoCable, whatever they report
	linux := &hostFacts{OS: "linux", BonjourName: "spark.local"}
	c, err = chooseRoutes(routeInput{pairs: []linkPair{usbCable, lan}, local: mac(false, ""), remote: linux, allowLAN: true})
	if err != nil || c.usb || c.host != "" || worker(c).AutoCable {
		t.Fatalf("mac+linux: %+v %v", c, err)
	}
}

func TestWorkerArgsAutoCable(t *testing.T) {
	w := cluster.Worker{
		Addr: "169.254.190.5", LocalAddr: "169.254.253.154", Kind: cluster.RouteDirect,
		LAN:       &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.20", LocalAddr: "192.168.1.10"},
		AutoCable: true, Host: "air.local", RPCPort: 50052, StatusPort: 50053,
	}
	args := workerArgs(w, false)
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "--addr 192.168.1.20 --auto-cable") || strings.Contains(joined, "169.254.") {
		t.Fatalf("args: %v", args)
	}
	if got := listenText(w); got != "192.168.1.20 and on a cable with self-assigned addresses" {
		t.Fatalf("listen text: %q", got)
	}
	// without AutoCable the recorded pair is a fixed address
	w.AutoCable = false
	if args := workerArgs(w, false); slices.Contains(args, "--auto-cable") || !slices.Contains(args, "169.254.190.5") {
		t.Fatalf("plain args: %v", args)
	}
}

func TestVerifyCable(t *testing.T) {
	find, probe, forget, pause := addFindCable, addProbeWorker, addForgetCable, cableVerifyPause
	t.Cleanup(func() { addFindCable, addProbeWorker, addForgetCable, cableVerifyPause = find, probe, forget, pause })
	cableVerifyPause = time.Millisecond

	w := cluster.Worker{Name: "air", Addr: "169.254.190.5", LocalAddr: "169.254.253.154", Kind: cluster.RouteDirect, AutoCable: true, Host: "air.local"}
	found := &cluster.Route{Kind: cluster.RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"}
	tries, forgets := 0, 0
	addFindCable = func(context.Context, cluster.Worker) (*cluster.Route, error) { return found, nil }
	addForgetCable = func(cluster.Worker) { forgets++ }
	addProbeWorker = func(_ context.Context, v cluster.Worker) (*cluster.WorkerStatus, error) {
		tries++
		if v.Addr != found.Addr || len(v.Routes()) != 1 {
			t.Errorf("probed %+v", v)
		}
		if tries < 3 {
			return nil, errors.New("connection refused")
		}
		return &cluster.WorkerStatus{}, nil
	}
	if r, err := verifyCable(context.Background(), w, time.Second); err != nil || r != found || forgets != 2 {
		t.Fatalf("retry: %v %v forgets=%d", r, err, forgets)
	}

	// never found: the error names the Bonjour name and both addresses
	addFindCable = func(context.Context, cluster.Worker) (*cluster.Route, error) {
		return nil, errors.New("air.local does not resolve")
	}
	_, err := verifyCable(context.Background(), w, 10*time.Millisecond)
	if err == nil {
		t.Fatal("no error")
	}
	for _, s := range []string{"air.local", "169.254.190.5", "169.254.253.154", "USB-C cable"} {
		if !strings.Contains(err.Error(), s) {
			t.Fatalf("error lacks %q: %v", s, err)
		}
	}
}
