package clustercmd

import (
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

var fwWorker = cluster.Worker{Addr: "10.100.48.2", LocalAddr: "10.100.48.1", RPCPort: 50052, StatusPort: 50053}

// fwTwo has a cable and the local network.
var fwTwo = cluster.Worker{Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect, RPCPort: 50052, StatusPort: 50053,
	LAN: &cluster.Route{Addr: "192.168.1.20", LocalAddr: "192.168.1.10"}}

// fwUSB takes a USB-C cable (self-assigned addresses) and has the local
// network; fwUSBOnly has the cable alone, so no fixed address of the head.
var (
	fwUSB = cluster.Worker{Addr: "169.254.190.5", LocalAddr: "169.254.253.154", Kind: cluster.RouteDirect, RPCPort: 50052, StatusPort: 50053,
		AutoCable: true, Host: "air.local", LAN: &cluster.Route{Addr: "192.168.1.20", LocalAddr: "192.168.1.10"}}
	fwUSBOnly = cluster.Worker{Addr: "169.254.190.5", LocalAddr: "169.254.253.154", Kind: cluster.RouteDirect, RPCPort: 50052, StatusPort: 50053,
		AutoCable: true, Host: "air.local"}
)

func TestFirewallAutoCable(t *testing.T) {
	if got := fwSources(fwTwo); strings.Join(got, ",") != "10.100.48.1,192.168.1.10" {
		t.Errorf("sources without cable: %v", got)
	}
	if got := fwSources(fwUSB); strings.Join(got, ",") != "192.168.1.10,169.254.0.0/16" {
		t.Errorf("sources with cable and LAN: %v", got)
	}
	if got := fwSources(fwUSBOnly); strings.Join(got, ",") != "169.254.0.0/16" {
		t.Errorf("sources with cable only: %v", got)
	}
	if got := fwSourcesText(fwUSB); got != "192.168.1.10 and 169.254.0.0/16 (cable with self-assigned addresses)" {
		t.Errorf("text: %s", got)
	}
	if got := fwSourcesText(fwTwo); got != "10.100.48.1 and 192.168.1.10" {
		t.Errorf("text without cable: %s", got)
	}

	jump := "iptables -A OLLAMA_CLUSTER -j DROP && iptables -I INPUT"
	if got := firewallAddCommand(toolIptables, fwUSB, "sudo -n"); !strings.Contains(got, "-A OLLAMA_CLUSTER -s 192.168.1.10 -j RETURN && iptables -A OLLAMA_CLUSTER -s 169.254.0.0/16 -j RETURN && "+jump) ||
		strings.Contains(got, "169.254.253.154") {
		t.Errorf("iptables cable and LAN: %s", got)
	}
	if got := firewallAddCommand(toolIptables, fwUSBOnly, "sudo -n"); !strings.Contains(got, "iptables -F OLLAMA_CLUSTER && iptables -A OLLAMA_CLUSTER -s 169.254.0.0/16 -j RETURN && "+jump) {
		t.Errorf("iptables cable only: %s", got)
	}
	if nft := nftRuleset(fwUSB); !strings.Contains(nft, "ip saddr != { 192.168.1.10, 169.254.0.0/16 } drop") || strings.Count(nft, "drop") != 1 {
		t.Errorf("nft cable and LAN: %s", nft)
	}
	if nft := nftRuleset(fwUSBOnly); !strings.Contains(nft, "ip saddr != { 169.254.0.0/16 } drop") {
		t.Errorf("nft cable only: %s", nft)
	}
	if pf := pfRules(fwUSB); pf[0] != "table <ollama_cluster> const { 192.168.1.10, 169.254.0.0/16 }" {
		t.Errorf("pf cable and LAN: %q", pf)
	}
	if pf := pfRules(fwUSBOnly); pf[0] != "table <ollama_cluster> const { 169.254.0.0/16 }" {
		t.Errorf("pf cable only: %q", pf)
	}

	// the probe recognises what the generators above add, and a rule without
	// the range is outdated for a cable worker
	mac, macOnly := fwUSB, fwUSBOnly
	mac.OS, macOnly.OS = "darwin", "darwin"
	pfList := func(table ...string) string {
		var b strings.Builder
		b.WriteString("tool=pfctl\n")
		for _, p := range workerPorts(mac) {
			b.WriteString("block drop in quick on ! lo0 inet proto tcp from ! <ollama_cluster> to any port = " + strconv.Itoa(p) + "\n")
		}
		b.WriteString("rc=0\n")
		for _, a := range table {
			b.WriteString("   " + a + "\n")
		}
		return b.String() + "table=0\n"
	}
	chain := func(srcs ...string) string {
		s := "tool=iptables\n-N OLLAMA_CLUSTER\n"
		for _, a := range srcs {
			s += "-A OLLAMA_CLUSTER -s " + a + " -j RETURN\n"
		}
		return s + "-A OLLAMA_CLUSTER -j DROP\nchain=0\nrc=0\nold=1\nlegacy=1\n"
	}
	nftList := func(saddr string) string {
		return "tool=nft\ntable inet ollama_cluster {\n\tchain input {\n\t\ttype filter hook input priority filter; policy accept;\n\t\tiifname != \"lo\" tcp dport { 50052, 50053, 50054, 50055, 51052, 51054, 51055 } ip saddr != " + saddr + " drop\n\t}\n}\nrc=0\n"
	}
	cases := []struct {
		name  string
		w     cluster.Worker
		out   string
		state string
	}{
		{"iptables cable and LAN current", fwUSB, chain("192.168.1.10/32", "169.254.0.0/16"), fwPresent},
		{"iptables cable only current", fwUSBOnly, chain("169.254.0.0/16"), fwPresent},
		{"iptables cable worker, rule without range", fwUSB, chain("192.168.1.10/32"), fwOutdated},
		{"iptables plain worker, rule with range", fwTwo, chain("10.100.48.1/32", "192.168.1.10/32", "169.254.0.0/16"), fwOutdated},
		{"iptables cable worker, single-source rule", fwUSB, "tool=iptables\nchain=1\nrc=1\nold=0\nlegacy=1\n", fwOutdated},
		{"nft cable and LAN current", fwUSB, nftList("{ 169.254.0.0/16, 192.168.1.10 }"), fwPresent},
		{"nft cable only current", fwUSBOnly, nftList("169.254.0.0/16"), fwPresent},
		{"nft cable worker, rule without range", fwUSB, nftList("192.168.1.10"), fwOutdated},
		{"pf cable and LAN current", mac, pfList("192.168.1.10", "169.254.0.0/16"), fwPresent},
		{"pf cable only current", macOnly, pfList("169.254.0.0/16"), fwPresent},
		{"pf cable worker, table without range", mac, pfList("192.168.1.10"), fwOutdated},
	}
	for _, c := range cases {
		if _, state := parseFirewallProbe(c.w, c.out); state != c.state {
			t.Errorf("%s: got %q, want %q", c.name, state, c.state)
		}
	}
}

const fwPorts = "50052, 50054, 50055, 51052, 51054, 51055, 50053"

func TestFirewallRules(t *testing.T) {
	ports := []int{50052, 50054, 50055, 51052, 51054, 51055, 50053}
	if got := workerPorts(fwWorker); joinPorts(got, ",") != joinPorts(ports, ",") {
		t.Fatalf("ports %v", got)
	}

	nft := nftRuleset(fwWorker)
	if !strings.Contains(nft, "tcp dport { "+fwPorts+" } ip saddr != { 10.100.48.1 } drop") ||
		!strings.HasPrefix(nft, "add table inet ollama_cluster; delete table inet ollama_cluster; ") {
		t.Errorf("nft one: %s", nft)
	}
	if nft := nftRuleset(fwTwo); !strings.Contains(nft, "ip saddr != { 10.100.48.1, 192.168.1.10 } drop") || strings.Count(nft, "drop") != 1 {
		t.Errorf("nft two: %s", nft)
	}
	v6 := fwTwo
	v6.LAN = &cluster.Route{Addr: "fd00::2", LocalAddr: "fd00::1"}
	if nft := nftRuleset(v6); !strings.Contains(nft, "ip saddr != { 10.100.48.1 } drop") || !strings.Contains(nft, "ip6 saddr != { fd00::1 } drop") {
		t.Errorf("nft mixed families: %s", nft)
	}

	pfOne, pfTwo := pfRules(fwWorker), pfRules(fwTwo)
	block := "block drop in quick on ! lo0 proto tcp from ! <ollama_cluster> to any port { " + fwPorts + " }"
	if pfOne[0] != "table <ollama_cluster> const { 10.100.48.1 }" || pfOne[1] != block {
		t.Errorf("pf one: %q", pfOne)
	}
	if pfTwo[0] != "table <ollama_cluster> const { 10.100.48.1, 192.168.1.10 }" || pfTwo[1] != block {
		t.Errorf("pf two: %q", pfTwo)
	}
	mac := fwTwo
	mac.OS = "darwin"
	if got := firewallFixCommand(mac); got != `printf '%s\n' '`+pfTwo[0]+`' '`+block+`' | sudo pfctl -a com.apple/ollama-cluster -f - && sudo pfctl -E` {
		t.Errorf("darwin fix: %s", got)
	}

	jump := "iptables -I INPUT ! -i lo -p tcp -m multiport --dports 50052,50054,50055,51052,51054,51055,50053 -j OLLAMA_CLUSTER"
	one := firewallFixCommand(fwWorker)
	if !strings.HasPrefix(one, "sudo sh -c '") || !strings.Contains(one, "-A OLLAMA_CLUSTER -s 10.100.48.1 -j RETURN && iptables -A OLLAMA_CLUSTER -j DROP && "+jump) {
		t.Errorf("iptables one: %s", one)
	}
	two := firewallAddCommand(toolIptables, fwTwo, "sudo -n")
	if !strings.Contains(two, "-A OLLAMA_CLUSTER -s 10.100.48.1 -j RETURN && iptables -A OLLAMA_CLUSTER -s 192.168.1.10 -j RETURN && iptables -A OLLAMA_CLUSTER -j DROP && "+jump) {
		t.Errorf("iptables two: %s", two)
	}
	// installing replaces the rule an older version added for either address
	for _, a := range []string{"10.100.48.1", "192.168.1.10"} {
		if !strings.Contains(two, "iptables -D "+singleSourceRule(fwTwo, a)) || !strings.Contains(two, "iptables -D "+legacyFirewallRule(fwTwo, a)) {
			t.Errorf("iptables two keeps the old rule of %s: %s", a, two)
		}
	}
}

func TestFirewallRemoveCoversAllShapes(t *testing.T) {
	rm := firewallRemoveCommand(toolIptables, fwTwo, "sudo -n")
	for _, want := range []string{
		"iptables -F OLLAMA_CLUSTER", "iptables -X OLLAMA_CLUSTER", `grep -e "-j OLLAMA_CLUSTER"`,
		"iptables -D " + singleSourceRule(fwTwo, "10.100.48.1"), "iptables -D " + singleSourceRule(fwTwo, "192.168.1.10"),
		"iptables -D " + legacyFirewallRule(fwTwo, "10.100.48.1"), "iptables -D " + legacyFirewallRule(fwTwo, "192.168.1.10"),
	} {
		if !strings.Contains(rm, want) {
			t.Errorf("iptables remove lacks %q: %s", want, rm)
		}
	}
	if strings.Contains(rm, "sed -e 1d") {
		t.Errorf("iptables remove keeps a jump: %s", rm)
	}
	// nft and pf replace their table or anchor whole, whatever shape it had
	if got := firewallRemoveCommand(toolNft, fwTwo, "sudo"); got != "sudo nft delete table inet ollama_cluster" {
		t.Errorf("nft remove: %s", got)
	}
	if got := firewallRemoveCommand(toolPf, fwTwo, "sudo"); got != "sudo pfctl -a com.apple/ollama-cluster -F rules" {
		t.Errorf("pf remove: %s", got)
	}
}

func TestFirewallProbe(t *testing.T) {
	mac, macTwo := fwWorker, fwTwo
	mac.OS, macTwo.OS = "darwin", "darwin"
	pfList := func(src string, table ...string) string {
		var b strings.Builder
		b.WriteString("tool=pfctl\n")
		for _, p := range workerPorts(mac) {
			b.WriteString("block drop in quick on ! lo0 inet proto tcp from ! " + src + " to any port = " + strconv.Itoa(p) + "\n")
		}
		b.WriteString("rc=0\n")
		if len(table) == 0 {
			b.WriteString("pfctl: Table does not exist.\ntable=1\n")
		} else {
			for _, a := range table {
				b.WriteString("   " + a + "\n")
			}
			b.WriteString("table=0\n")
		}
		return b.String()
	}
	chain := func(srcs ...string) string {
		s := "tool=iptables\n-N OLLAMA_CLUSTER\n"
		for _, a := range srcs {
			s += "-A OLLAMA_CLUSTER -s " + a + "/32 -j RETURN\n"
		}
		return s + "-A OLLAMA_CLUSTER -j DROP\nchain=0\nrc=0\nold=1\nlegacy=1\nold=1\nlegacy=1\n"
	}
	const noChain = "tool=iptables\niptables: No chain/target/match by that name.\nchain=1\niptables: Bad rule\nrc=1\n"
	nftList := func(saddr string) string {
		return "tool=nft\ntable inet ollama_cluster {\n\tchain input {\n\t\ttype filter hook input priority filter; policy accept;\n\t\tiifname != \"lo\" tcp dport { 50052, 50053, 50054, 50055, 51052, 51054, 51055 } ip saddr != " + saddr + " drop\n\t}\n}\nrc=0\n"
	}
	cases := []struct {
		name      string
		w         cluster.Worker
		out, tool string
		state     string
	}{
		{"iptables two current", fwTwo, chain("10.100.48.1", "192.168.1.10"), toolIptables, fwPresent},
		{"iptables one of two", fwTwo, chain("10.100.48.1"), toolIptables, fwOutdated},
		{"iptables extra source", fwWorker, chain("10.100.48.1", "192.168.1.10"), toolIptables, fwOutdated},
		{"iptables single-source rule, two routes", fwTwo, noChain + "old=0\nlegacy=1\nold=1\nlegacy=1\n", toolIptables, fwOutdated},
		{"iptables single-source rule, one route", fwWorker, noChain + "old=0\nlegacy=1\n", toolIptables, fwPresent},
		{"iptables one-server rule", fwWorker, noChain + "old=1\nlegacy=0\n", toolIptables, fwOutdated},
		{"iptables missing", fwTwo, noChain + "old=1\nlegacy=1\nold=1\nlegacy=1\n", toolIptables, fwAbsent},
		{"iptables sudo", fwWorker, "tool=iptables\nsudo: a password is required\nchain=1\n", toolIptables, fwUnknown},
		{"no tool", fwWorker, "tool=\n", toolNone, fwUnsupported},
		{"ssh failed", fwWorker, "", toolNone, fwUnknown},
		{"nft missing", fwTwo, "tool=nft\nError: No such file or directory\nrc=1\n", toolNft, fwAbsent},
		{"nft two current", fwTwo, nftList("{ 10.100.48.1, 192.168.1.10 }"), toolNft, fwPresent},
		{"nft one of two", fwTwo, nftList("10.100.48.1"), toolNft, fwOutdated},
		{"nft one current", fwWorker, nftList("10.100.48.1"), toolNft, fwPresent},
		{"pf two current", macTwo, pfList("<ollama_cluster>", "10.100.48.1", "192.168.1.10"), toolPf, fwPresent},
		{"pf one of two in table", macTwo, pfList("<ollama_cluster>", "10.100.48.1"), toolPf, fwOutdated},
		{"pf single-source rule, two routes", macTwo, pfList("10.100.48.1"), toolPf, fwOutdated},
		{"pf single-source rule, one route", mac, pfList("10.100.48.1"), toolPf, fwPresent},
		{"pf missing", macTwo, "tool=pfctl\nrc=0\npfctl: Table does not exist.\ntable=1\n", toolPf, fwAbsent},
		{"pf missing ports", mac, "tool=pfctl\nblock drop in quick on ! lo0 inet proto tcp from ! 10.100.48.1 to any port = 50052\nrc=0\ntable=1\n", toolPf, fwOutdated},
	}
	for _, c := range cases {
		tool, state := parseFirewallProbe(c.w, c.out)
		if tool != c.tool || state != c.state {
			t.Errorf("%s: got %q %q, want %q %q", c.name, tool, state, c.tool, c.state)
		}
	}
}

func TestFirewallListenAddrs(t *testing.T) {
	if got := listenAddrs(fwTwo); got != "the cable address 10.100.48.2 and the local network address 192.168.1.20" {
		t.Errorf("two routes: %s", got)
	}
	lan := cluster.Worker{Addr: "192.168.1.20", Kind: cluster.RouteLAN}
	if got := listenAddrs(lan); got != "the local network address 192.168.1.20" {
		t.Errorf("lan: %s", got)
	}
	usb := cluster.Worker{Name: "air", Kind: cluster.RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154", AutoCable: true, Host: "air.local",
		LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.20", LocalAddr: "192.168.1.10"}}
	if got := listenAddrs(usb); got != "the local network address 192.168.1.20 and a cable with self-assigned addresses" {
		t.Errorf("auto cable: %s", got)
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
