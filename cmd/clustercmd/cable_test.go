package clustercmd

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

func mac(ifs ...netIf) *hostFacts {
	return &hostFacts{OS: "darwin", TBBridge: true, Interfaces: ifs}
}

func TestPlanCable(t *testing.T) {
	head := mac(iface("en0", "192.168.1.6/24", ""))
	air := mac(iface("en0", "192.168.1.14/24", ""))

	p, ok := planCable(head, air, nil)
	if !ok || p != (cablePlan{Local: "10.100.48.1", Remote: "10.100.48.2", Mask: "255.255.255.0"}) {
		t.Fatalf("fresh: %+v %v", p, ok)
	}
	l := p.pair()
	if l.Kind != cluster.RouteDirect || l.Local.Port != portBridge || l.Remote.Name != "bridge0" || l.Local.Net.String() != "10.100.48.0/24" || !l.Local.Net.Contains(l.Remote.Addr) {
		t.Fatalf("pair: %+v", l)
	}
	if r := l.Route(); r.Addr != "10.100.48.2" || r.LocalAddr != "10.100.48.1" {
		t.Fatalf("route: %+v", r)
	}

	// A network already on 10.100.48.0/24 (here a DGX ConnectX port of the
	// worker) moves the cable to the next subnet.
	busy := mac(iface("en0", "192.168.1.14/24", ""), iface("en5", "10.100.48.7/24", ""))
	if p, ok := planCable(head, busy, nil); !ok || p.Local != "10.100.49.1" || p.Remote != "10.100.49.2" {
		t.Fatalf("taken subnet: %+v %v", p, ok)
	}

	// The service already on this Mac keeps its subnet; the second worker
	// gets the next free address.
	head.CableAddr = "10.100.50.1"
	first := cluster.Worker{Addr: "10.100.50.2", LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.14"}}
	if p, ok := planCable(head, mac(iface("en0", "192.168.1.15/24", "")), []cluster.Worker{first}); !ok || p.Local != "10.100.50.1" || p.Remote != "10.100.50.3" {
		t.Fatalf("second worker: %+v %v", p, ok)
	}
	// A worker that already has the service in the subnet keeps its address.
	air.CableAddr = "10.100.50.2"
	if p, ok := planCable(head, air, []cluster.Worker{first}); !ok || p.Remote != "10.100.50.2" {
		t.Fatalf("re-add: %+v %v", p, ok)
	}

	if _, ok := planCable(head, &hostFacts{OS: "linux", Interfaces: air.Interfaces}, nil); ok {
		t.Fatal("a Linux worker has no Thunderbolt Bridge service")
	}
	if _, ok := planCable(head, &hostFacts{OS: "darwin"}, nil); ok {
		t.Fatal("a Mac without Thunderbolt Bridge gets no plan")
	}
}

// fakeNetworksetup puts a networksetup on PATH that logs its arguments,
// lists the services in list and prints an error for the subcommand fail.
func fakeNetworksetup(t *testing.T, list, fail string) (log func() string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("needs sh")
	}
	dir := t.TempDir()
	logFile := filepath.Join(dir, "log")
	script := `#!/bin/sh
echo "$*" >> "$NS_LOG"
[ "$1" = "$NS_FAIL" ] && echo "** Error: The parameters were not valid."
[ "$1" = -listallnetworkservices ] && printf 'An asterisk (*) denotes that a network service is disabled.\n%s\n' "$NS_LIST"
exit 0
`
	if err := os.WriteFile(filepath.Join(dir, "networksetup"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("NS_LOG", logFile)
	t.Setenv("NS_LIST", list)
	t.Setenv("NS_FAIL", fail)
	return func() string {
		b, _ := os.ReadFile(logFile)
		return string(b)
	}
}

func TestEnsureCableService(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		list, want, not string
	}{
		{"Wi-Fi\nThunderbolt Bridge", `-createnetworkservice Ollama cluster Thunderbolt Bridge`, "-setnetworkserviceenabled"},
		{"Wi-Fi\n*Ollama cluster", `-setnetworkserviceenabled Ollama cluster on`, "-createnetworkservice"},
		{"Wi-Fi\nOllama cluster", `-setmanual Ollama cluster 10.100.48.1 255.255.255.0`, "-createnetworkservice"},
	} {
		log := fakeNetworksetup(t, tc.list, "")
		if err := ensureCableService(ctx, localRunner, "10.100.48.1", "255.255.255.0"); err != nil {
			t.Fatalf("%q: %v", tc.list, err)
		}
		got := log()
		if !strings.Contains(got, tc.want) || strings.Contains(got, tc.not) || !strings.Contains(got, "-setmanual Ollama cluster 10.100.48.1 255.255.255.0") || !strings.Contains(got, "-setv6off Ollama cluster") {
			t.Fatalf("%q:\n%s", tc.list, got)
		}
	}

	fakeNetworksetup(t, "Wi-Fi", "-setmanual")
	err := ensureCableService(ctx, localRunner, "10.100.48.1", "255.255.255.0")
	if err == nil || !strings.Contains(err.Error(), "parameters were not valid") {
		t.Fatalf("networksetup error must surface: %v", err)
	}
}

func TestRemoveCableService(t *testing.T) {
	ctx := context.Background()
	for list, removed := range map[string]bool{"Wi-Fi\nOllama cluster": true, "Wi-Fi\n*Ollama cluster": true, "Wi-Fi\nThunderbolt Bridge": false} {
		log := fakeNetworksetup(t, list, "")
		if err := removeCableService(ctx, localRunner); err != nil {
			t.Fatalf("%q: %v", list, err)
		}
		if got := strings.Contains(log(), "-removenetworkservice Ollama cluster"); got != removed {
			t.Fatalf("%q: removed %v, want %v", list, got, removed)
		}
	}
}
