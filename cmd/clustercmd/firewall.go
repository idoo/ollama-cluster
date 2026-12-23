package clustercmd

import (
	"context"
	"fmt"
	"net/netip"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/cluster"
)

// Firewall states reported by firewallState.
const (
	fwPresent  = "present"  // the rule admits only this machine, on each of its routes
	fwOutdated = "outdated" // a rule of an older setup admits other addresses or leaves ports open
	fwAbsent   = "absent"   // no rule
	fwUnknown  = "unknown"  // not checked: sudo on the worker asks for a password
	// no firewall tool on the worker (iptables, nft or pfctl)
	fwUnsupported = "unsupported"
)

// None of the rules below survives a reboot of the worker: iptables and nft
// rules live in the kernel only, the pf anchor is not in /etc/pf.conf.
// 'ollama cluster doctor' checks them.

// Firewall tools, picked by firewallTool.
const (
	toolIptables = "iptables"
	toolNft      = "nft"
	toolPf       = "pfctl"
	toolNone     = ""
)

const (
	iptablesChain = "OLLAMA_CLUSTER"
	nftTable      = "inet ollama_cluster"
	pfAnchor      = "com.apple/ollama-cluster"
	pfTable       = "ollama_cluster"
)

// workerPorts are the ports the firewall closes: the RPC ports of all slots,
// the ports the first of the two RPC servers of a model split by tensors
// listens on for the second one (on all interfaces), and the status port.
func workerPorts(w cluster.Worker) []int {
	var ports []int
	ports = append(ports, w.SlotPorts()...)
	for _, p := range w.SlotPorts() {
		ports = append(ports, p+cluster.TensorPortOffset)
	}
	return append(ports, w.StatusPortNumber())
}

func joinPorts(ports []int, sep string) string {
	s := make([]string, len(ports))
	for i, p := range ports {
		s[i] = strconv.Itoa(p)
	}
	return strings.Join(s, sep)
}

// fwSources are the sources the firewall admits to the worker ports: the
// fixed addresses of this machine on its routes and, for a worker that takes
// a USB-C cable, the whole self-assigned range. The address of this machine
// on such a cable changes when the cable is plugged in again, and that
// range is never routed, so a source in it is on a cable plugged straight
// into the worker.
func fwSources(w cluster.Worker) []string {
	heads := w.HeadAddrs()
	if !w.AutoCable || slices.Contains(heads, cluster.SelfAssignedNet) {
		return heads
	}
	return append(slices.Clone(heads), cluster.SelfAssignedNet)
}

// fwSourcesText names the sources of fwSources for messages.
func fwSourcesText(w cluster.Worker) string {
	srcs := fwSources(w)
	for i, a := range srcs {
		if a == cluster.SelfAssignedNet {
			srcs = slices.Clone(srcs)
			srcs[i] = a + " (cable with self-assigned addresses)"
		}
	}
	return strings.Join(srcs, " and ")
}

// firewallJump sends connections to the worker ports through the chain that
// admits only this machine. A negated source (! -s) takes one address and a
// worker has up to two routes, so the sources are rules of a chain instead.
func firewallJump(w cluster.Worker) string {
	return fmt.Sprintf("INPUT ! -i lo -p tcp -m multiport --dports %s -j %s", joinPorts(workerPorts(w), ","), iptablesChain)
}

// singleSourceRule is the iptables rule of versions where a worker had one
// route: it admits src alone.
func singleSourceRule(w cluster.Worker, src string) string {
	return fmt.Sprintf("INPUT ! -i lo -p tcp -m multiport --dports %s ! -s %s -j DROP", joinPorts(workerPorts(w), ","), shellQuote(src))
}

// legacyFirewallRule is the rule of workers with one RPC server, which left
// the tensor parallelism port open.
func legacyFirewallRule(w cluster.Worker, src string) string {
	return fmt.Sprintf("INPUT ! -i lo -p tcp -m multiport --dports %d,%d ! -s %s -j DROP", w.RPCPort, w.StatusPort, shellQuote(src))
}

// iptablesScript wraps the commands in one sh under sudo: sudo asks for the
// password once, and the script does not depend on the login shell of the
// worker. sbin is added because sudo may keep the PATH of a plain user.
func iptablesScript(sudo, script string) string {
	return sudo + " sh -c " + shellQuote("PATH=$PATH:/usr/sbin:/sbin; "+script)
}

// iptablesDropJumps deletes the jumps to the chain, all of them or all but
// the first rule of INPUT that is one.
func iptablesDropJumps(keepFirst bool) string {
	sed := `sed "s/^-A/-D/"`
	if keepFirst {
		sed = `sed -e 1d -e "s/^-A/-D/"`
	}
	return `iptables -S INPUT 2>/dev/null | grep -e "-j ` + iptablesChain + `" | ` + sed + ` | while read -r r; do iptables $r </dev/null; done; `
}

// iptablesDropOld deletes the rules of older versions, which an older
// version may have added for any of the addresses of this machine.
func iptablesDropOld(w cluster.Worker) string {
	var b strings.Builder
	for _, a := range w.HeadAddrs() {
		b.WriteString("iptables -D " + singleSourceRule(w, a) + " 2>/dev/null; ")
		b.WriteString("iptables -D " + legacyFirewallRule(w, a) + " 2>/dev/null; ")
	}
	return b.String()
}

// iptablesAddCommand fills the chain with the addresses of this machine and
// jumps to it for the worker ports. It can be repeated: the chain is
// refilled, and jumps for other ports and the rules of older versions go
// once the new jump is in place, so the ports are never left open.
func iptablesAddCommand(w cluster.Worker, sudo string) string {
	var b strings.Builder
	b.WriteString("iptables -N " + iptablesChain + " 2>/dev/null; iptables -F " + iptablesChain)
	for _, a := range fwSources(w) {
		b.WriteString(" && iptables -A " + iptablesChain + " -s " + shellQuote(a) + " -j RETURN")
	}
	b.WriteString(" && iptables -A " + iptablesChain + " -j DROP")
	// -I puts the new jump first in INPUT, so every jump below it is stale
	b.WriteString(" && iptables -I " + firewallJump(w))
	b.WriteString(" && { " + iptablesDropJumps(true) + iptablesDropOld(w) + "true; }")
	return iptablesScript(sudo, b.String())
}

// iptablesRemoveCommand deletes the chain with its jumps and the rules of
// older versions; what is not there is skipped.
func iptablesRemoveCommand(w cluster.Worker, sudo string) string {
	return iptablesScript(sudo, "iptables -F "+iptablesChain+" 2>/dev/null; "+iptablesDropJumps(false)+
		"iptables -X "+iptablesChain+" 2>/dev/null; "+iptablesDropOld(w)+"true")
}

// nftRuleset is the one table the worker owns in nftables (Linux without
// iptables). Adding first deletes it, so the command can be repeated. A set
// holds addresses of one family, so each family has its own rule.
func nftRuleset(w cluster.Worker) string {
	var v4, v6 []string
	for _, a := range fwSources(w) {
		if strings.Contains(a, ":") {
			v6 = append(v6, a)
		} else {
			v4 = append(v4, a)
		}
	}
	var rules strings.Builder
	for _, f := range []struct {
		family string
		addrs  []string
	}{{"ip", v4}, {"ip6", v6}} {
		if len(f.addrs) > 0 {
			fmt.Fprintf(&rules, ` iifname != "lo" tcp dport { %s } %s saddr != { %s } drop;`, joinPorts(workerPorts(w), ", "), f.family, strings.Join(f.addrs, ", "))
		}
	}
	return fmt.Sprintf(`add table %[1]s; delete table %[1]s; table %[1]s { chain input { type filter hook input priority 0; policy accept;%[2]s }; }`, nftTable, rules.String())
}

// pfRules are the lines of the pf anchor on a macOS worker. The default
// /etc/pf.conf evaluates every com.apple/* anchor. The addresses are a
// table: pf expands 'from ! { a, b }' into one rule per address, which
// together block every source.
func pfRules(w cluster.Worker) []string {
	return []string{
		fmt.Sprintf("table <%s> const { %s }", pfTable, strings.Join(fwSources(w), ", ")),
		fmt.Sprintf("block drop in quick on ! lo0 proto tcp from ! <%s> to any port { %s }", pfTable, joinPorts(workerPorts(w), ", ")),
	}
}

// firewallAddCommand adds the rule with the tool, replacing what an older
// version added; sudo is "sudo" or "sudo -n".
func firewallAddCommand(tool string, w cluster.Worker, sudo string) string {
	switch tool {
	case toolNft:
		return sudo + " nft " + shellQuote(nftRuleset(w))
	case toolPf:
		lines := pfRules(w)
		return `printf '%s\n' ` + shellQuote(lines[0]) + " " + shellQuote(lines[1]) + " | " + sudo + " pfctl -a " + pfAnchor + " -f - && " + sudo + " pfctl -E"
	}
	return iptablesAddCommand(w, sudo)
}

// firewallRemoveCommand deletes the rule with the tool, in the current shape
// and in the ones of older versions.
func firewallRemoveCommand(tool string, w cluster.Worker, sudo string) string {
	switch tool {
	case toolNft:
		return sudo + " nft delete table " + nftTable
	case toolPf:
		// the table is not persistent: it goes with the last rule that uses it
		return sudo + " pfctl -a " + pfAnchor + " -F rules"
	}
	return iptablesRemoveCommand(w, sudo)
}

// firewallProbeScript prints tool=<name> and, for the tool, what is
// installed, each check followed by <key>=<exit status>.
func firewallProbeScript(w cluster.Worker) string {
	if w.System() == "darwin" {
		return `PATH=$PATH:/sbin
command -v pfctl >/dev/null 2>&1 || { echo tool=; exit 0; }
echo tool=pfctl
sudo -n pfctl -a ` + pfAnchor + ` -sr 2>&1; echo rc=$?
sudo -n pfctl -a ` + pfAnchor + ` -t ` + pfTable + ` -T show 2>&1; echo table=$?`
	}
	var old strings.Builder
	for _, a := range w.HeadAddrs() {
		fmt.Fprintf(&old, "\n  sudo -n iptables -C %s 2>&1; echo old=$?", singleSourceRule(w, a))
		fmt.Fprintf(&old, "\n  sudo -n iptables -C %s 2>&1; echo legacy=$?", legacyFirewallRule(w, a))
	}
	return fmt.Sprintf(`PATH=$PATH:/usr/sbin:/sbin
if command -v iptables >/dev/null 2>&1; then
  echo tool=iptables
  sudo -n iptables -S %s 2>&1; echo chain=$?
  sudo -n iptables -C %s 2>&1; echo rc=$?%s
elif command -v nft >/dev/null 2>&1; then
  echo tool=nft
  sudo -n nft list table %s 2>&1; echo rc=$?
else
  echo tool=
fi`, iptablesChain, firewallJump(w), old.String(), nftTable)
}

// parseFirewallProbe reads the output of firewallProbeScript. The rule is
// present only when it admits exactly the addresses of this machine on the
// routes to the worker and covers every worker port.
func parseFirewallProbe(w cluster.Worker, out string) (tool, state string) {
	tool = toolNone
	for _, l := range strings.Split(out, "\n") {
		if t, ok := strings.CutPrefix(strings.TrimSpace(l), "tool="); ok {
			tool = t
		}
	}
	switch {
	case !strings.Contains(out, "tool="):
		return toolNone, fwUnknown // ssh failed
	case tool == toolNone:
		return tool, fwUnsupported
	case strings.Contains(out, "password") || strings.Contains(out, "sudo:"):
		return tool, fwUnknown
	}
	heads := fwSources(w)
	switch tool {
	case toolIptables:
		admitted, exact := chainSources(out)
		jump, old := probeOK(out, "rc"), probeOK(out, "old")
		switch {
		case jump && exact && sameAddrs(admitted, heads):
			return tool, fwPresent
		case old && !jump && len(heads) == 1:
			// the rule of a version with one route still admits the only
			// address of this machine
			return tool, fwPresent
		case jump || old || probeOK(out, "chain") || probeOK(out, "legacy"):
			return tool, fwOutdated
		}
		return tool, fwAbsent
	case toolNft:
		// nft lists the table in its own format: check the parts
		if !probeOK(out, "rc") {
			return tool, fwAbsent
		}
		if !strings.Contains(out, "drop") || !sameAddrs(nftSources(out), heads) || !allPorts(out, w, "") {
			return tool, fwOutdated
		}
		return tool, fwPresent
	default:
		// pfctl expands the port list into one rule per port
		if !probeOK(out, "rc") || !strings.Contains(out, "block drop in quick") {
			return tool, fwAbsent
		}
		if !sameAddrs(pfSources(out), heads) || !allPorts(out, w, "port = ") {
			return tool, fwOutdated
		}
		return tool, fwPresent
	}
}

// probeOK reports whether the check named key ended with exit status 0.
func probeOK(out, key string) bool {
	for _, l := range strings.Split(out, "\n") {
		if strings.TrimSpace(l) == key+"=0" {
			return true
		}
	}
	return false
}

// hostAddr drops the prefix length tools print after a single address.
func hostAddr(a string) string {
	return strings.TrimSuffix(strings.TrimSuffix(a, "/32"), "/128")
}

// sameAddrs reports whether a and b hold the same addresses.
func sameAddrs(a, b []string) bool {
	a, b = slices.Clone(a), slices.Clone(b)
	slices.Sort(a)
	slices.Sort(b)
	return slices.Equal(slices.Compact(a), slices.Compact(b))
}

// chainSources reads 'iptables -S' of the chain: the sources it admits, and
// whether it holds nothing but those and the final DROP.
func chainSources(out string) (addrs []string, exact bool) {
	drops, other := false, false
	for _, l := range strings.Split(out, "\n") {
		rule, ok := strings.CutPrefix(strings.TrimSpace(l), "-A "+iptablesChain+" ")
		if !ok {
			continue
		}
		src, isSource := strings.CutPrefix(rule, "-s ")
		src, isReturn := strings.CutSuffix(src, " -j RETURN")
		switch {
		case rule == "-j DROP":
			drops = true
		case isSource && isReturn:
			addrs = append(addrs, hostAddr(src))
		default:
			other = true
		}
	}
	return addrs, drops && !other
}

// nftSources are the addresses after 'saddr !=' in a listed table. nft
// prints a set of one address without braces.
func nftSources(out string) []string {
	var addrs []string
	for _, part := range strings.Split(out, "saddr != ")[1:] {
		if set, ok := strings.CutPrefix(part, "{"); ok {
			set, _, _ = strings.Cut(set, "}")
			for _, a := range strings.Split(set, ",") {
				addrs = append(addrs, strings.TrimSpace(a))
			}
		} else if f := strings.Fields(part); len(f) > 0 {
			addrs = append(addrs, f[0])
		}
	}
	return addrs
}

// pfSources are the addresses the listed rules of the anchor admit: the
// content of the table (printed between rc= and table=) for rules that name
// it, the address itself for the rule of a version with one route.
func pfSources(out string) []string {
	var addrs, table []string
	named, inTable := false, false
	for _, l := range strings.Split(out, "\n") {
		l = strings.TrimSpace(l)
		switch {
		case strings.HasPrefix(l, "rc="):
			inTable = true
		case strings.HasPrefix(l, "table="):
			inTable = false
		case inTable:
			// a table entry is an address or, for the self-assigned
			// range, a network
			if _, err := netip.ParseAddr(hostAddr(l)); err == nil {
				table = append(table, hostAddr(l))
			} else if _, err := netip.ParsePrefix(l); err == nil {
				table = append(table, l)
			}
		}
		if _, src, ok := strings.Cut(l, "from ! "); ok {
			if f := strings.Fields(src); len(f) > 0 && f[0] == "<"+pfTable+">" {
				named = true
			} else if len(f) > 0 {
				addrs = append(addrs, f[0])
			}
		}
	}
	if named {
		addrs = append(addrs, table...)
	}
	return addrs
}

func allPorts(out string, w cluster.Worker, prefix string) bool {
	for _, p := range workerPorts(w) {
		if !strings.Contains(out, prefix+strconv.Itoa(p)) {
			return false
		}
	}
	return true
}

func firewallProbe(ctx context.Context, rm remote, w cluster.Worker) (tool, state string) {
	out, _ := rm.run(ctx, firewallProbeScript(w))
	return parseFirewallProbe(w, out)
}

// firewallState reports fwPresent, fwOutdated, fwAbsent, fwUnknown or
// fwUnsupported for the firewall rule of the worker.
func firewallState(ctx context.Context, rm remote, w cluster.Worker) string {
	_, state := firewallProbe(ctx, rm, w)
	return state
}

// firewallFixCommand is what the user runs on the worker to add the rule
// (and drop an outdated one), for messages: pf on macOS, iptables on Linux
// (ensureFirewall uses nft where iptables is missing).
func firewallFixCommand(w cluster.Worker) string {
	if w.System() == "darwin" {
		return firewallAddCommand(toolPf, w, "sudo")
	}
	return firewallAddCommand(toolIptables, w, "sudo")
}

// listenAddrs names the addresses the worker listens on, each by the kind
// of its route, for messages. With AutoCable the self-assigned ones are not
// named: the next plug gives others.
func listenAddrs(w cluster.Worker) string {
	var parts []string
	for _, r := range w.WithCable(nil).Routes() {
		switch {
		case w.AutoCable && r.SelfAssigned():
		case r.Kind == cluster.RouteRDMA || r.Kind == cluster.RouteDirect:
			parts = append(parts, "the cable address "+r.Addr)
		case r.Kind == cluster.RouteLAN:
			parts = append(parts, "the local network address "+r.Addr)
		default:
			parts = append(parts, "the address "+r.Addr)
		}
	}
	if w.AutoCable {
		parts = append(parts, "a cable with self-assigned addresses")
	}
	return strings.Join(parts, " and ")
}

func ensureFirewall(ctx context.Context, rm remote, w cluster.Worker) {
	if len(fwSources(w)) == 0 {
		return
	}
	admitted := fwSourcesText(w)
	tool, state := firewallProbe(ctx, rm, w)
	switch state {
	case fwPresent:
		step("Firewall on %s already admits only %s to the worker ports", w.Label(), admitted)
		return
	case fwUnsupported:
		fmt.Printf("  WARNING: no firewall tool (iptables, nft or pfctl) on %s. The worker listens only on %s; any host that can reach it there can use it.\n", w.Label(), listenAddrs(w))
		return
	case fwAbsent, fwOutdated:
		if _, err := rm.run(ctx, firewallAddCommand(tool, w, "sudo -n")); err == nil {
			step("Firewall on %s: worker ports open only to %s", w.Label(), admitted)
			return
		}
	}
	if tool == toolNone {
		tool = toolIptables
		if w.System() == "darwin" {
			tool = toolPf
		}
	}

	cmdline := firewallAddCommand(tool, w, "sudo")
	if interactive() {
		fmt.Printf("  The RPC server has no authentication. A firewall rule on %s will admit only %s.\n  This needs sudo on %s once (the rule does not survive a reboot; 'ollama cluster doctor' checks it).\n", w.Label(), admitted, w.Label())
		if confirm("  Add the rule now?", true) {
			if err := rm.runTTY(ctx, cmdline); err == nil {
				step("Firewall on %s: worker ports open only to %s", w.Label(), admitted)
				return
			}
		}
	}
	fmt.Printf("  WARNING: no firewall rule on %s. The worker listens only on %s; to also block other hosts run there:\n    %s\n", w.Label(), listenAddrs(w), cmdline)
}

// removeFirewall deletes the rule of a worker that is being removed, in the
// current shape and in the ones of older versions, asking for the sudo
// password there when needed.
func removeFirewall(ctx context.Context, rm remote, w cluster.Worker) {
	if len(fwSources(w)) == 0 {
		return
	}
	tool, state := firewallProbe(ctx, rm, w)
	switch state {
	case fwPresent, fwOutdated:
		if _, err := rm.run(ctx, firewallRemoveCommand(tool, w, "sudo -n")); err == nil {
			step("Firewall rule on %s removed", w.Label())
		}
	case fwUnknown:
		if tool == toolNone {
			return
		}
		cmdline := firewallRemoveCommand(tool, w, "sudo")
		if interactive() && confirm(fmt.Sprintf("  Remove the firewall rule on %s (sudo password there)?", w.Label()), true) {
			_ = rm.runTTY(ctx, cmdline+" 2>/dev/null; true")
		} else {
			fmt.Printf("  Remove the firewall rule on %s by hand if present:\n    %s\n", w.Label(), cmdline)
		}
	}
}

// Application Firewall states (macOS) reported by appFirewallState.
const (
	appFwOff     = "off"     // the Application Firewall is off
	appFwAllowed = "allowed" // every listed binary may accept connections
	appFwBlocked = "blocked" // a binary would be blocked or prompt nobody can answer
	appFwUnknown = "unknown"
)

const socketfilterfw = "/usr/libexec/ApplicationFirewall/socketfilterfw"

// appFirewallScript prints the Application Firewall settings, its app list
// and the signing authority of each binary, in sections parseAppFirewall
// reads. --getappblocked is no use: it says "permitted" for unlisted apps.
func appFirewallScript(bins []string) string {
	var b strings.Builder
	b.WriteString("F=" + socketfilterfw + "\n[ -x \"$F\" ] || { echo '== none'; exit 0; }\n")
	b.WriteString("echo '== global'; \"$F\" --getglobalstate\necho '== signed'; \"$F\" --getallowsigned\necho '== apps'; \"$F\" --listapps\n")
	for _, bin := range bins {
		q := shellQuote(bin)
		// Authority lines appear only from verbosity 2 (-dvv)
		fmt.Fprintf(&b, "echo '== bin '%s; codesign -dvv %s 2>&1 | grep '^Authority='\n", q, q)
	}
	return b.String()
}

// parseAppFirewall turns the output of appFirewallScript into a state.
func parseAppFirewall(out string, bins []string) string {
	sections := map[string]string{}
	var cur string
	for _, l := range strings.Split(out, "\n") {
		if name, ok := strings.CutPrefix(l, "== "); ok {
			cur = strings.TrimSpace(name)
			sections[cur] += ""
			continue
		}
		sections[cur] += l + "\n"
	}
	if _, ok := sections["none"]; ok {
		return appFwOff
	}
	global, ok := sections["global"]
	switch {
	case !ok || !strings.Contains(global, "State ="):
		return appFwUnknown
	case strings.Contains(global, "State = 0"):
		return appFwOff
	case strings.Contains(global, "State = 2"):
		return appFwBlocked // block all incoming connections
	}
	signedOK := strings.Contains(sections["signed"], "downloaded signed software ENABLED")

	// the app list: "N : /path" followed by "(Allow|Block incoming connections)"
	listed := map[string]bool{}
	lines := strings.Split(sections["apps"], "\n")
	for i, l := range lines {
		_, path, ok := strings.Cut(l, " : ")
		if !ok || i+1 >= len(lines) {
			continue
		}
		listed[strings.TrimSpace(path)] = strings.Contains(lines[i+1], "Allow")
	}
	for _, bin := range bins {
		allow, ok := listed[bin]
		if !ok {
			allow, ok = listed["/private"+bin]
		}
		if ok {
			if !allow {
				return appFwBlocked
			}
			continue
		}
		if signedOK && strings.Contains(sections["bin "+bin], "Authority=Developer ID Application") {
			continue
		}
		return appFwBlocked
	}
	return appFwAllowed
}

// appFirewallState reports whether the macOS Application Firewall on the
// machine reached by rm (nil: this machine) lets the binaries accept
// incoming connections. Always appFwOff on Linux.
func appFirewallState(ctx context.Context, rm *remote, osName string, bins []string) string {
	if osName != "darwin" {
		return appFwOff
	}
	var out string
	var err error
	if rm != nil {
		out, err = rm.run(ctx, appFirewallScript(bins))
	} else {
		var b []byte
		cmd := exec.CommandContext(ctx, "sh", "-s")
		cmd.Stdin = strings.NewReader(appFirewallScript(bins))
		b, err = cmd.Output()
		out = string(b)
	}
	if err != nil && out == "" {
		return appFwUnknown
	}
	return parseAppFirewall(out, bins)
}

// appFirewallCommand adds an exception for every binary.
func appFirewallCommand(bins []string) string {
	var cmds []string
	for _, bin := range bins {
		q := shellQuote(bin)
		cmds = append(cmds, "sudo "+socketfilterfw+" --add "+q+" --unblockapp "+q)
	}
	return strings.Join(cmds, " && ")
}

// ensureAppFirewall adds Application Firewall exceptions on macOS for the
// binaries that accept connections from the other machine (the worker's
// ollama and ggml-rpc-server; on the head, its ggml-rpc-server for tensor
// parallelism). rm nil means this machine. It asks before using sudo.
func ensureAppFirewall(ctx context.Context, rm *remote, label, osName string, bins []string) {
	if appFirewallState(ctx, rm, osName, bins) != appFwBlocked {
		return
	}
	cmdline := appFirewallCommand(bins)
	fmt.Printf("  The macOS Application Firewall on %s is on and does not know these binaries. Incoming connections to an unsigned binary wait\n  for someone to click Allow on that Mac's screen, so the other machine hangs. An exception lets them through (a Developer ID\n  signed build, scripts/build_cluster_darwin.sh with CODESIGN_IDENTITY, needs none).\n", label)
	if interactive() && confirm(fmt.Sprintf("  Add the exception now (asks for the sudo password on %s)?", label), true) {
		var err error
		if rm != nil {
			err = rm.runTTY(ctx, cmdline)
		} else {
			cmd := exec.CommandContext(ctx, "sh", "-c", cmdline)
			cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
			err = cmd.Run()
		}
		if err == nil {
			step("Application Firewall on %s admits the cluster binaries", label)
			return
		}
	}
	fmt.Printf("  WARNING: the Application Firewall on %s may hold incoming connections. Run there:\n    %s\n", label, cmdline)
}
