package clustercmd

import (
	"net"
	"slices"
	"strings"
	"testing"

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

	// two Macs, no cable, no --allow-lan: the side without a link is named
	for _, tc := range []struct {
		local, remote bool
		want          string
	}{{false, true, "this Mac"}, {true, false, "air"}, {false, false, "both Macs"}} {
		_, err = chooseRoutes(routeInput{local: mac(tc.local), remote: mac(tc.remote), name: "air", plan: plan, planOK: true})
		if err == nil || !strings.Contains(err.Error(), "no cable between the Macs: the Thunderbolt ports report no link on "+tc.want+".") || !strings.Contains(err.Error(), "--allow-lan") {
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
