package clustercmd

import (
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

var fwWorker = cluster.Worker{Addr: "10.100.48.2", LocalAddr: "10.100.48.1", RPCPort: 50052, StatusPort: 50053}

func TestFirewallRulesListPorts(t *testing.T) {
	ports := []int{50052, 50054, 50055, 51052, 51054, 51055, 50053}
	if got := workerPorts(fwWorker); joinPorts(got, ",") != joinPorts(ports, ",") {
		t.Fatalf("ports %v", got)
	}
	nft := nftRuleset(fwWorker)
	if !strings.Contains(nft, "tcp dport { 50052, 50054, 50055, 51052, 51054, 51055, 50053 } ip saddr != 10.100.48.1 drop") ||
		!strings.HasPrefix(nft, "add table inet ollama_cluster; delete table inet ollama_cluster; ") {
		t.Errorf("nft: %s", nft)
	}
	pf := pfRule(fwWorker)
	if pf != "block drop in quick on ! lo0 proto tcp from ! 10.100.48.1 to any port { 50052, 50054, 50055, 51052, 51054, 51055, 50053 }" {
		t.Errorf("pf: %s", pf)
	}
	mac := fwWorker
	mac.OS = "darwin"
	if got := firewallFixCommand(mac); got != "echo '"+pf+"' | sudo pfctl -a com.apple/ollama-cluster -f - && sudo pfctl -E" {
		t.Errorf("darwin fix: %s", got)
	}
	if got := firewallFixCommand(fwWorker); got != "sudo iptables -I "+firewallRule(fwWorker) {
		t.Errorf("linux fix: %s", got)
	}
}

func TestFirewallProbe(t *testing.T) {
	mac := fwWorker
	mac.OS = "darwin"
	// pfctl -sr lists one rule per port
	var pfOut strings.Builder
	pfOut.WriteString("tool=pfctl\n")
	for _, p := range workerPorts(mac) {
		pfOut.WriteString("block drop in quick on ! lo0 inet proto tcp from ! 10.100.48.1 to any port = " + strconv.Itoa(p) + "\n")
	}
	pfOut.WriteString("rc=0\n")
	cases := []struct {
		w         cluster.Worker
		out, tool string
		state     string
	}{
		{fwWorker, "tool=iptables\nrc=0\nlegacy=1\n", toolIptables, fwPresent},
		{fwWorker, "tool=iptables\niptables: Bad rule\nrc=1\nlegacy=0\n", toolIptables, fwOutdated},
		{fwWorker, "tool=iptables\nsudo: a password is required\nrc=1\n", toolIptables, fwUnknown},
		{fwWorker, "tool=\n", toolNone, fwUnsupported},
		{fwWorker, "", toolNone, fwUnknown},
		{fwWorker, "tool=nft\nError: No such file or directory\nrc=1\n", toolNft, fwAbsent},
		{fwWorker, "tool=nft\ntable inet ollama_cluster {\n\tchain input {\n\t\ttype filter hook input priority filter; policy accept;\n\t\tiifname != \"lo\" tcp dport { 50052, 50053, 50054, 50055, 51052, 51054, 51055 } ip saddr != 10.100.48.1 drop\n\t}\n}\nrc=0\n", toolNft, fwPresent},
		{mac, pfOut.String(), toolPf, fwPresent},
		{mac, "tool=pfctl\nrc=0\n", toolPf, fwAbsent},
		{mac, "tool=pfctl\nblock drop in quick on ! lo0 inet proto tcp from ! 10.100.48.1 to any port = 50052\nrc=0\n", toolPf, fwOutdated},
	}
	for i, c := range cases {
		tool, state := parseFirewallProbe(c.w, c.out)
		if tool != c.tool || state != c.state {
			t.Errorf("case %d: got %q %q, want %q %q", i, tool, state, c.tool, c.state)
		}
	}
}

func TestFirewallAppFw(t *testing.T) {
	bin := "/Users/a/.ollama-cluster/worker/bin/ollama"
	rpc := "/Users/a/.ollama-cluster/worker/lib/ollama/ggml-rpc-server"
	bins := []string{bin, rpc}
	const on = "== global\nFirewall is enabled. (State = 1)\n== signed\nAutomatically allow built-in signed software ENABLED.\nAutomatically allow downloaded signed software ENABLED.\n"
	apps := func(lines string) string { return "== apps\nALF: total number of apps = 1 \n\n" + lines }
	cases := []struct {
		out, want string
	}{
		{"== none\n", appFwOff},
		{"== global\nFirewall is disabled. (State = 0)\n", appFwOff},
		{"ssh: connect failed\n", appFwUnknown},
		// ad-hoc build, not listed: a prompt nobody answers
		{on + apps("") + "== bin " + bin + "\n== bin " + rpc + "\n", appFwBlocked},
		// Developer ID with "allow downloaded signed software"
		{on + apps("") + "== bin " + bin + "\nAuthority=Developer ID Application: Ivan (ABC)\n== bin " + rpc + "\nAuthority=Developer ID Application: Ivan (ABC)\n", appFwAllowed},
		// exceptions added (listed under /private when the path is a symlink)
		{on + apps("1 : "+bin+" \n             (Allow incoming connections)\n2 : /private"+rpc+" \n             (Allow incoming connections)\n"), appFwAllowed},
		{on + apps("1 : "+bin+" \n             (Block incoming connections)\n") + "== bin " + bin + "\nAuthority=Developer ID Application: Ivan (ABC)\n", appFwBlocked},
		{"== global\nFirewall is blocking all non-essential incoming connections. (State = 2)\n", appFwBlocked},
	}
	for i, c := range cases {
		if got := parseAppFirewall(c.out, bins); got != c.want {
			t.Errorf("case %d: got %s, want %s", i, got, c.want)
		}
	}
	if got := appFirewallState(t.Context(), nil, "linux", bins); got != appFwOff {
		t.Errorf("linux: %s", got)
	}
	if got := appFirewallCommand([]string{rpc}); got != "sudo /usr/libexec/ApplicationFirewall/socketfilterfw --add "+rpc+" --unblockapp "+rpc {
		t.Errorf("command: %s", got)
	}
}
