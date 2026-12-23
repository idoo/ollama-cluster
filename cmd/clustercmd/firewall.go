package clustercmd

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"

	"github.com/ollama/ollama/cluster"
)

// Firewall states reported by firewallState.
const (
	fwPresent  = "present"  // the rule admits only this machine
	fwOutdated = "outdated" // a rule from a version with one RPC server leaves ports open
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
	nftTable = "inet ollama_cluster"
	pfAnchor = "com.apple/ollama-cluster"
)

// firewallRule admits only this machine to the worker ports: the RPC ports
// of all slots, the ports the first of the two RPC servers of a model split
// by tensors listens on for the second one (on all interfaces), and the
// status port.
func firewallRule(w cluster.Worker) string {
	var ports []string
	for _, p := range w.SlotPorts() {
		ports = append(ports, strconv.Itoa(p))
	}
	for _, p := range w.SlotPorts() {
		ports = append(ports, strconv.Itoa(p+cluster.TensorPortOffset))
	}
	ports = append(ports, strconv.Itoa(w.StatusPortNumber()))
	return fmt.Sprintf("INPUT ! -i lo -p tcp -m multiport --dports %s ! -s %s -j DROP", strings.Join(ports, ","), shellQuote(w.LocalAddr))
}

// legacyFirewallRule is the rule of workers with one RPC server, which left
// the tensor parallelism port open.
func legacyFirewallRule(w cluster.Worker) string {
	return fmt.Sprintf("INPUT ! -i lo -p tcp -m multiport --dports %d,%d ! -s %s -j DROP", w.RPCPort, w.StatusPort, shellQuote(w.LocalAddr))
}

// workerPorts are the ports firewallRule closes, in its order.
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

// nftRuleset is the one table the worker owns in nftables (Linux without
// iptables). Adding first deletes it, so the command can be repeated.
func nftRuleset(w cluster.Worker) string {
	family := "ip"
	if strings.Contains(w.LocalAddr, ":") {
		family = "ip6"
	}
	return fmt.Sprintf(`add table %[1]s; delete table %[1]s; table %[1]s { chain input { type filter hook input priority 0; policy accept; iifname != "lo" tcp dport { %[2]s } %[3]s saddr != %[4]s drop; }; }`,
		nftTable, joinPorts(workerPorts(w), ", "), family, w.LocalAddr)
}

// pfRule is the rule of the pf anchor on a macOS worker. The default
// /etc/pf.conf evaluates every com.apple/* anchor.
func pfRule(w cluster.Worker) string {
	return fmt.Sprintf("block drop in quick on ! lo0 proto tcp from ! %s to any port { %s }", w.LocalAddr, joinPorts(workerPorts(w), ", "))
}

// firewallAddCommand adds the rule with the tool; sudo is "sudo" or "sudo -n".
func firewallAddCommand(tool string, w cluster.Worker, sudo string) string {
	switch tool {
	case toolNft:
		return sudo + " nft " + shellQuote(nftRuleset(w))
	case toolPf:
		return "echo " + shellQuote(pfRule(w)) + " | " + sudo + " pfctl -a " + pfAnchor + " -f - && " + sudo + " pfctl -E"
	}
	return sudo + " iptables -I " + firewallRule(w)
}

// firewallRemoveCommand deletes the rule with the tool.
func firewallRemoveCommand(tool string, w cluster.Worker, sudo string) string {
	switch tool {
	case toolNft:
		return sudo + " nft delete table " + nftTable
	case toolPf:
		return sudo + " pfctl -a " + pfAnchor + " -F rules"
	}
	return sudo + " iptables -D " + firewallRule(w)
}

// firewallProbeScript prints tool=<name> and, for the tool, the rule check
// followed by rc=<exit status>.
func firewallProbeScript(w cluster.Worker) string {
	if w.System() == "darwin" {
		return `PATH=$PATH:/sbin
command -v pfctl >/dev/null 2>&1 || { echo tool=; exit 0; }
echo tool=pfctl
sudo -n pfctl -a ` + pfAnchor + ` -sr 2>&1; echo rc=$?`
	}
	return fmt.Sprintf(`PATH=$PATH:/usr/sbin:/sbin
if command -v iptables >/dev/null 2>&1; then
  echo tool=iptables
  sudo -n iptables -C %s 2>&1; echo rc=$?
  sudo -n iptables -C %s 2>&1; echo legacy=$?
elif command -v nft >/dev/null 2>&1; then
  echo tool=nft
  sudo -n nft list table %s 2>&1; echo rc=$?
else
  echo tool=
fi`, firewallRule(w), legacyFirewallRule(w), nftTable)
}

// parseFirewallProbe reads the output of firewallProbeScript.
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
	case !strings.Contains(out, "rc=0"):
		if tool == toolIptables && strings.Contains(out, "legacy=0") {
			return tool, fwOutdated
		}
		return tool, fwAbsent
	}
	switch tool {
	case toolIptables:
		return tool, fwPresent
	case toolNft:
		// nft lists the table in its own format: check the parts
		if !strings.Contains(out, "drop") || !strings.Contains(out, "saddr != "+w.LocalAddr) || !allPorts(out, w, "") {
			return tool, fwOutdated
		}
		return tool, fwPresent
	default:
		// pfctl expands the port list into one rule per port
		if !strings.Contains(out, "block drop in quick") || !strings.Contains(out, "from ! "+w.LocalAddr) {
			return tool, fwAbsent
		}
		if !allPorts(out, w, "port = ") {
			return tool, fwOutdated
		}
		return tool, fwPresent
	}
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

func ensureFirewall(ctx context.Context, rm remote, w cluster.Worker) {
	if w.LocalAddr == "" {
		return
	}
	tool, state := firewallProbe(ctx, rm, w)
	switch state {
	case fwPresent:
		step("Firewall on %s already admits only %s to the worker ports", w.Label(), w.LocalAddr)
		return
	case fwUnsupported:
		fmt.Printf("  WARNING: no firewall tool (iptables, nft or pfctl) on %s. The worker listens only on the cable address %s; any host on that link can use it.\n", w.Label(), w.Addr)
		return
	case fwAbsent, fwOutdated:
		if _, err := rm.run(ctx, firewallAddCommand(tool, w, "sudo -n")); err == nil {
			step("Firewall on %s: worker ports open only to %s", w.Label(), w.LocalAddr)
			dropLegacyFirewall(ctx, rm, tool, w)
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
		fmt.Printf("  The RPC server has no authentication. A firewall rule on %s will admit only %s.\n  This needs sudo on %s once (the rule does not survive a reboot; 'ollama cluster doctor' checks it).\n", w.Label(), w.LocalAddr, w.Label())
		if confirm("  Add the rule now?", true) {
			if err := rm.runTTY(ctx, cmdline); err == nil {
				step("Firewall on %s: worker ports open only to %s", w.Label(), w.LocalAddr)
				return
			}
		}
	}
	fmt.Printf("  WARNING: no firewall rule on %s. The worker listens only on the cable address %s; to also block other hosts run there:\n    %s\n", w.Label(), w.Addr, cmdline)
}

// dropLegacyFirewall removes the iptables rule of a worker with one RPC
// server once the current rule covers its ports.
func dropLegacyFirewall(ctx context.Context, rm remote, tool string, w cluster.Worker) {
	if tool != toolIptables {
		return
	}
	if legacy := legacyFirewallRule(w); legacy != firewallRule(w) {
		_, _ = rm.run(ctx, "sudo -n iptables -D "+legacy+" 2>/dev/null; true")
	}
}

// removeFirewall deletes the rule of a worker that is being removed, asking
// for the sudo password there when needed.
func removeFirewall(ctx context.Context, rm remote, w cluster.Worker) {
	if w.LocalAddr == "" {
		return
	}
	tool, state := firewallProbe(ctx, rm, w)
	switch state {
	case fwPresent:
		if _, err := rm.run(ctx, firewallRemoveCommand(tool, w, "sudo -n")); err == nil {
			step("Firewall rule on %s removed", w.Label())
		}
		dropLegacyFirewall(ctx, rm, tool, w)
	case fwOutdated:
		if tool == toolIptables {
			dropLegacyFirewall(ctx, rm, tool, w)
		} else {
			_, _ = rm.run(ctx, firewallRemoveCommand(tool, w, "sudo -n"))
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
