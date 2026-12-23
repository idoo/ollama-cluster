package clustercmd

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/cluster"
)

// --- status -----------------------------------------------------------------

func statusCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "status",
		Short: "Show the machines, their memory and where loaded models sit",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			m, err := detectMain(ctx, cmd)
			if err != nil {
				return err
			}
			if m.status == nil {
				return m.statusErr
			}
			printStatus(m)
			return nil
		},
	}
}

func printStatus(m *mainOllama) {
	st := m.status
	fmt.Printf("Ollama    %s (%s), llama.cpp %s\n", st.Version, m.where(), st.LlamaCpp)
	fmt.Printf("Policy    %s\n", policySummary(&st.Config))

	fmt.Println("\nMachines")
	for _, d := range st.Devices {
		where := "this machine"
		if d.Remote {
			where = d.Description
		} else if d.Description != "" {
			where = d.Description + ", this machine"
		}
		fmt.Printf("  %-26s %-40s %9s total %9s free\n", d.Name, where, humanBytes(d.TotalMemory), humanBytes(d.FreeMemory))
	}
	for _, c := range st.Workers {
		switch {
		case !c.Usable:
			fmt.Printf("  %-26s PROBLEM: %s\n  %-26s Fix: %s\n", c.Worker.Label(), c.Problem, "", c.Fix)
		default:
			parts := []string{c.Worker.Endpoint()}
			if route := routeInUse(configuredWorker(&st.Config, c.Worker), c.Worker); route != "" {
				parts = append(parts, route)
			}
			parts = append(parts, c.Status.TransportLabel(), busyState(c))
			fmt.Printf("  worker %-19s %s\n", c.Worker.Label(), strings.Join(parts, ", "))
			fmt.Printf("  %-26s %s\n", "", workerSpeedLine(c.Worker.Name, time.Now()))
		}
	}
	if len(st.Config.Workers) == 0 {
		fmt.Println("  no second machine; add one with: ollama cluster add <user@host>")
	}
	host, _ := os.Hostname()
	if lines := runnerLines(st.Workers, host, time.Now()); len(lines) > 0 {
		fmt.Println("\nRunners on workers")
		for _, line := range lines {
			fmt.Println("  " + line)
		}
	}

	fmt.Println("\nLoaded models")
	if len(st.Loaded) == 0 {
		fmt.Println("  none")
	}
	for _, l := range st.Loaded {
		var parts []string
		for _, d := range l.Devices {
			parts = append(parts, fmt.Sprintf("%s on %s", humanBytes(d.Size), d.Name))
		}
		note := ""
		if l.FellBack {
			note = "  (no worker took it at the start; it moves there on a request once the worker is back)"
		}
		fmt.Printf("  %-34s context %-7d %s%s\n", l.Model, l.Context, strings.Join(parts, " + "), note)
	}

	if len(st.Config.Locations) > 0 {
		fmt.Println("\nModel locations (in order)")
		for i, l := range st.Config.Locations {
			fmt.Printf("  %d. %s%s\n", i+1, l.Path, locationNote(l))
		}
	}
}

// runnerLines lists the models the workers run themselves, one line each. A
// runner started by another head is marked: it takes memory of the worker
// that this machine did not ask for.
func runnerLines(workers []cluster.WorkerCheck, host string, now time.Time) []string {
	var lines []string
	for _, c := range workers {
		if c.Status == nil {
			continue
		}
		for _, ri := range c.Status.Runners {
			state := ri.State
			lease := "lease ran out"
			switch {
			case ri.State == cluster.RunnerExited:
				// an ended runner has no lease to wait for; say why it ended
				lease = ""
				if ri.Exit != "" {
					state += " (" + ri.Exit + ")"
				}
			case ri.LeaseEnd.After(now):
				lease = "lease " + humanDuration(ri.LeaseEnd.Sub(now))
			}
			parts := []string{state}
			if lease != "" {
				parts = append(parts, lease)
			}
			if ri.Head != "" && ri.Head != host {
				parts = append(parts, "other head")
			}
			lines = append(lines, fmt.Sprintf("%-26s %-34s %s", "worker "+c.Worker.Label(), ri.Model, strings.Join(parts, ", ")))
		}
	}
	return lines
}

func locationNote(l cluster.Location) string {
	var notes []string
	if l.Archive {
		notes = append(notes, "archive, never loaded from")
	}
	if free, ok := diskFree(l.Path); ok {
		notes = append(notes, humanBytes(free)+" free")
	} else {
		notes = append(notes, "NOT AVAILABLE")
	}
	return " (" + strings.Join(notes, ", ") + ")"
}

// --- doctor -----------------------------------------------------------------

func doctorCmd() *cobra.Command {
	var fix bool
	cmd := &cobra.Command{
		Use:   "doctor",
		Short: "Check everything the cluster depends on and explain each problem",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runDoctor(cmd, fix)
		},
	}
	cmd.Flags().BoolVar(&fix, "fix", false, "repair what is safe to repair (model links)")
	return cmd
}

func runDoctor(cmd *cobra.Command, fix bool) error {
	ctx := cmd.Context()
	r := &report{}

	m, err := detectMain(ctx, cmd)
	if err != nil {
		r.problem("Ollama", "does not answer", err.Error(), "start Ollama")
		return errors.New("1 problem")
	}
	r.ok("Ollama", fmt.Sprintf("%s (%s)", m.version, m.where()))

	if m.status == nil {
		if errors.Is(m.statusErr, errNoClusterAPI) {
			r.problem("Cluster build", "no", "The running Ollama is not an ollama-cluster build (an update may have replaced it).", "ollama cluster upgrade --image <cluster image>")
		} else {
			r.problem("Cluster", "status unavailable", m.statusErr.Error(), "check the Ollama log")
		}
		return fmt.Errorf("%d problem(s)", r.problems)
	}
	st := m.status
	r.ok("llama.cpp", st.LlamaCpp)

	if c := m.container; c != nil {
		doctorContainer(ctx, r, m)
	}

	for _, loc := range st.Config.Locations {
		if _, ok := diskFree(loc.Path); !ok {
			r.problem("Location", loc.Path, "The directory is not available (disk not mounted or node powered off). Models linked there load from the next location that has a copy.", "mount it, or: ollama cluster locations remove "+loc.Path)
		} else if m.container != nil && !m.container.mounted(loc.Path) {
			r.problem("Location", loc.Path, "Ollama in Docker does not see this directory at the same path.", "ollama cluster add (it recreates the container with the location mounted)")
		} else {
			r.ok("Location", loc.Path+locationNote(loc))
		}
	}

	var links cluster.LinksResponse
	if err := m.api.do(ctx, http.MethodGet, "/api/cluster/links", nil, &links); err == nil {
		broken := 0
		for _, l := range links.Links {
			if !l.OK {
				broken++
			}
		}
		switch {
		case fix:
			var res cluster.RelinkResponse
			if err := m.api.do(ctx, http.MethodPost, "/api/cluster/relink", nil, &res); err != nil {
				r.problem("Model links", fmt.Sprintf("%d broken", broken), err.Error(), "")
			} else {
				missing := 0
				for _, c := range res.Changes {
					if c.Missing {
						missing++
						fmt.Printf("%14s missing everywhere: %s\n", "", c.From)
					}
				}
				if missing > 0 {
					r.problem("Model links", fmt.Sprintf("%d with no copy left", missing), "No location has these files anymore.", "ollama cluster pull <repo:tag> (downloads them again)")
				} else {
					r.ok("Model links", fmt.Sprintf("%d switched to the best copy, %d in total", len(res.Changes), len(links.Links)))
				}
			}
		case broken > 0:
			r.problem("Model links", fmt.Sprintf("%d of %d broken", broken, len(links.Links)), "Some model files point at a location that is not available.", "ollama cluster doctor --fix")
		case len(links.Links) > 0:
			r.ok("Model links", fmt.Sprintf("%d, all reachable", len(links.Links)))
		}
		if unused, size := unusedMoved(&st.Config, links.Links); len(unused) > 0 {
			r.warn("Moved files", fmt.Sprintf("%d unused, %s", len(unused), humanBytes(uint64(size))), "No model uses these files moved by 'ollama cluster mv' anymore (the model was removed with 'ollama rm' or pulled again with new files).", removeCommand(unused))
		}
	}

	if len(st.Config.Workers) == 0 {
		r.info("Worker", "none configured (ollama cluster add <user@host>)")
	}
	for _, c := range st.Workers {
		doctorWorker(ctx, r, m, c)
	}
	for _, w := range st.Config.Workers {
		if w.Disabled {
			r.info("Worker", w.Label()+" disabled in the configuration")
		}
	}

	if c, ok := speedCheck(st.Workers, time.Now()); ok {
		if c.ok {
			r.ok("Speed", c.value)
		} else {
			r.warn("Speed", c.value, c.why, c.fix)
		}
	}

	if m.container == nil && len(st.Config.Workers) > 0 {
		// A native Ollama logs wherever its service manager sends it; there
		// is no single log to count fallbacks in.
		r.info("Fallbacks", "not counted (this Ollama runs without a container; its log shows 'cluster worker unavailable at model start')")
	} else if m.container != nil {
		logs := containerLogs(ctx, m.container.name(), "24h")
		// "skipped" is logged when the worker becomes unusable (also for a few
		// seconds during an upgrade, with no model loading); only "unavailable
		// at model start" means that a load really fell back to this machine.
		unusable := strings.Count(logs, "cluster worker skipped")
		fellBack := strings.Count(logs, "cluster worker unavailable at model start")
		fix := "docker logs " + m.container.name() + " 2>&1 | grep 'cluster worker'"
		switch {
		case fellBack > 0:
			r.warn("Fallbacks", fmt.Sprintf("%d in the last 24 h, worker unusable: %s", fellBack, times(unusable)), "Models loaded on this machine only because the worker failed when they started. Ollama kept working.", fix)
		case unusable > 0:
			r.info("Fallbacks", fmt.Sprintf("no failed start in the last 24 h; worker unusable %s (upgrades and restarts count too)", times(unusable)))
			r.explain("While the worker is unusable, models that need it load on this machine only. Details: "+fix, "")
		default:
			r.ok("Fallbacks", "none in the last 24 h")
		}
	}

	if r.problems > 0 {
		return fmt.Errorf("%d problem(s)", r.problems)
	}
	fmt.Println("Everything checked.")
	return nil
}

// containerLogs returns the log of a container; Ollama logs to stderr.
func containerLogs(ctx context.Context, name, since string) string {
	out, _ := exec.CommandContext(ctx, "docker", "logs", "--since", since, name).CombinedOutput()
	return string(out)
}

func doctorContainer(ctx context.Context, r *report, m *mainOllama) {
	c := m.container
	if imageHasCluster(ctx, c.Config.Image) {
		r.ok("Image", c.Config.Image)
	} else {
		r.problem("Image", c.Config.Image, "The image has no RPC module.", "ollama cluster upgrade --image <cluster image>")
	}
	if len(m.status.Config.Workers) == 0 {
		return
	}
	if c.HostConfig.NetworkMode == "host" {
		r.ok("Network", "host")
	} else {
		r.warn("Network", c.HostConfig.NetworkMode, "RDMA needs host networking; the worker is reached over TCP, which is slower.", "ollama cluster add <worker> (recreates the container)")
	}
	if _, err := os.Stat("/dev/infiniband"); err == nil {
		if c.hasDevice("/dev/infiniband") {
			r.ok("RDMA device", "/dev/infiniband in the container")
		} else {
			r.warn("RDMA device", "missing in the container", "Without it the link falls back to TCP.", "ollama cluster add <worker>")
		}
	}
	if c.memlockUnlimited() {
		r.ok("Locked memory", "unlimited")
	} else {
		r.warn("Locked memory", "limited", "RDMA needs unlimited locked memory (--ulimit memlock=-1).", "ollama cluster add <worker>")
	}
	if v, ok := c.env("OLLAMA_CONTEXT_LENGTH"); ok {
		r.ok("Context limit", v)
	} else {
		r.warn("Context limit", "not set", "Large models take their full trained context and can fill both machines.", "ollama cluster add <worker> (sets OLLAMA_CONTEXT_LENGTH)")
	}
}

// runnerRow is the "Runner" row of doctor for a usable worker: whether the
// worker can run a model itself. Without that every model placed on it goes
// through RPC, which works but costs more than half of the speed.
func runnerRow(c cluster.WorkerCheck) (routeRow, bool) {
	if !c.Usable || c.Status == nil {
		return routeRow{}, false
	}
	if !c.Status.HasFeature(cluster.FeatureRunners) {
		return routeRow{
			Level: "warn",
			Value: "worker build has no native runner",
			Why:   "Models placed on this worker run through RPC, which is slower: the worker computes, but every token waits for this machine.",
			Fix:   "update Ollama on the worker and start 'ollama cluster worker' again",
		}, true
	}
	return routeRow{
		Level: "ok",
		Value: fmt.Sprintf("native, model cache %s in %s", humanBytes(uint64(max(c.Status.BlobCacheBytes, 0))), c.Status.BlobCacheDir),
	}, true
}

// bothRuleRow warns when models have the rule both but the worker cannot run
// a model itself: such a model then runs on this machine only.
func bothRuleRow(cfg *cluster.Config, c cluster.WorkerCheck) (routeRow, bool) {
	if !c.Usable || c.Status == nil || c.Status.HasFeature(cluster.FeatureRunners) {
		return routeRow{}, false
	}
	var names []string
	for name, p := range cfg.Models {
		if p == cluster.PlaceBoth {
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return routeRow{}, false
	}
	slices.Sort(names)
	return routeRow{
		Level: "warn",
		Value: strings.Join(names, ", ") + ": this machine only",
		Why:   "The rule both needs a worker that runs the model itself; this worker build has no native runner, so these models run on this machine only.",
		Fix:   "update Ollama on the worker and start 'ollama cluster worker' again",
	}, true
}

// doctorFix is the fix doctor prints for a problem of the worker conf. A
// fix that points to doctor itself becomes the next step: the log of the
// worker, or, for a worker this machine has no SSH access to, the command
// that starts it there.
func doctorFix(conf cluster.Worker, fix string) string {
	switch {
	case fix != cluster.DoctorFix:
		return fix
	case conf.SSH != "":
		return "ssh " + conf.SSH + " " + workerLogHint(conf)
	}
	return "on the worker: ollama " + strings.Join(workerArgs(conf, false), " ")
}

func doctorWorker(ctx context.Context, r *report, m *mainOllama, c cluster.WorkerCheck) {
	w := c.Worker
	osName := w.System()
	// The check carries only the route it used; the fix, the firewall and
	// the route rows are about every route the worker was added with.
	conf := configuredWorker(&m.status.Config, w)
	name := "Worker"
	switch {
	case !c.Usable:
		r.problem(name, w.Label(), c.Problem, doctorFix(conf, c.Fix))
	case strings.Contains(c.Problem, "Local Network"):
		// Usable through another path, but this machine may not open
		// connections to the LAN; the text comes from cluster/status.go.
		r.problem("Local Network", w.Label(), c.Problem, doctorFix(conf, c.Fix))
	default:
		r.ok(name, fmt.Sprintf("%s %s, Ollama %s, %s", w.Label(), w.Endpoint(), c.Status.Version, busyState(c)))
	}
	if row, ok := runnerRow(c); ok {
		if row.Level == "ok" {
			r.ok("Runner", row.Value)
		} else {
			r.warn("Runner", row.Value, row.Why, row.Fix)
		}
	}
	if row, ok := bothRuleRow(&m.status.Config, c); ok {
		r.warn("Rule both", row.Value, row.Why, row.Fix)
	}
	tbActive := false
	if cableIdle(conf, c) {
		// The check knows only that the cable address is missing here, not
		// whether a cable is plugged.
		if f := localFacts(ctx); f != nil {
			tbActive = f.TBActive
		}
	}
	for _, row := range routeRows(conf, c, tbActive) {
		switch row.Level {
		case "ok":
			r.ok("Route", row.Value)
		case "warn":
			r.warn("Route", row.Value, row.Why, row.Fix)
		default:
			r.info("Route", row.Value)
			r.explain(row.Why, row.Fix)
		}
	}
	found, live := false, false
	for _, rt := range checkRoutes(conf, c) {
		if isCable(rt.Kind) && rt.SelfAssigned() {
			s := routeState(c, rt)
			found, live = true, live || s.Used || s.Up
		}
	}
	if live {
		if note := usbCableNote(ctx); note != "" {
			r.info("Cable", note)
		}
	}
	if conf.AutoCable && !found {
		// The server found no worker on a cable. Ask from here as well: a
		// cable that is plugged in but leads elsewhere, or to a worker set
		// up before it served self-assigned addresses, looks the same to
		// the server as no cable.
		if _, err := cluster.FindCable(ctx, conf); err != nil && !errors.Is(err, cluster.ErrNoCable) {
			row := strayCableRow(conf, cluster.SelfAssignedAddrs(), err)
			r.warn("Route", row.Value, row.Why, row.Fix)
		}
	}
	rdmaFix := "check /dev/infiniband and memlock on both machines; docker logs of the worker show the RDMA lines"
	if osName == "darwin" {
		rdmaFix = "RDMA needs macOS 26.2 or later and Thunderbolt 5 on both Macs, 'rdma_ctl enable' once in Recovery, 'ibv_devinfo -d rdma_enX' showing PORT_ACTIVE, and the address on the Thunderbolt port enX, not on bridge0"
	}
	if c.Status != nil {
		// a link without RDMA ports here (Wi-Fi, Ethernet, Thunderbolt
		// without RDMA) can only run TCP: say so instead of warning
		tcpOnly := !localAddrHasRDMA(w.LocalAddr)
		switch {
		case strings.HasPrefix(c.Status.Link, "RDMA"):
			r.ok("Transport", c.Status.Link+", last connection")
		case tcpOnly && (c.Status.Link != "" || c.Status.Transport != ""):
			r.info("Transport", "TCP (this link has no RDMA port here)")
		case c.Status.Link != "":
			r.warn("Transport", c.Status.Link+", last connection", "The worker offers RDMA, but the last connection stayed on TCP: model loading and generation are slower.", rdmaFix)
		case strings.Contains(strings.ToUpper(c.Status.Transport), "RDMA"):
			r.ok("Transport", c.Status.TransportLabel())
		case c.Status.Transport != "":
			fix := "check /dev/infiniband and memlock on the worker; ollama cluster upgrade"
			if osName == "darwin" {
				fix = rdmaFix
			}
			r.warn("Transport", c.Status.Transport, "The link runs without RDMA, model loading and generation are slower.", fix)
		}
		if off := tensorOff(&m.status.Config); tcpOnly && len(off) > 0 {
			r.warn("Tensor", "on, over a link without RDMA", "Tensor parallelism exchanges partial results many times per token, and over TCP each exchange waits for the network: generation is slower than on one machine (between two Macs over a USB-C cable llama3.1:8b gave 2.7 tok/s, against 26 with the whole model on the worker).", strings.Join(off, "; "))
		}
		if c.Status.Restarts > 0 {
			why := "The RPC server on the worker exited and was started again."
			if c.Status.LastError != "" {
				why += " Last error: " + c.Status.LastError
			}
			r.warn("RPC restarts", strconv.Itoa(c.Status.Restarts), why, "ollama cluster status")
		}
	}

	if w.SSH == "" {
		return
	}
	rm := remote{target: w.SSH}
	out, err := rm.run(ctx, doctorWorkerScript(osName))
	if err != nil {
		r.problem("SSH", w.SSH, "Cannot reach the worker over SSH: "+err.Error(), "ssh "+w.SSH)
		return
	}
	home := ""
	for _, line := range strings.Split(out, "\n") {
		key, v, _ := strings.Cut(line, "=")
		v = strings.Trim(v, "; ")
		switch key {
		case "home":
			home = v
		case "restarts":
			if v != "" && v != "0" {
				r.warn("Worker restarts", v, "The worker service was restarted.", "ssh "+w.SSH+" "+workerLogHint(w))
			}
		case "last_exit":
			if v != "" && v != "0" && v != "(never exited)" {
				r.warn("Worker exit", "last exit code "+v, "The worker LaunchAgent exited and launchd started it again.", "ssh "+w.SSH+" "+workerLogHint(w))
			}
		case "gpu_apps":
			if v != "" {
				r.warn("Other GPU use", v, "Other processes use the GPU of the worker, it has less memory for Ollama.", "")
			}
		case "containers":
			if v != "" {
				r.warn("Other servers", v, "Other model servers run on the worker and compete for its memory.", "")
			}
		}
	}
	if osName == "darwin" && home != "" {
		bins := []string{home + "/.ollama-cluster/worker/bin/ollama", home + "/.ollama-cluster/worker/lib/ollama/ggml-rpc-server"}
		switch appFirewallState(ctx, &rm, "darwin", bins) {
		case appFwOff:
			r.ok("App firewall", "off")
		case appFwAllowed:
			r.ok("App firewall", "admits the worker")
		case appFwBlocked:
			r.problem("App firewall", "worker not allowed", "The macOS Application Firewall holds incoming connections until someone clicks Allow on the worker's screen, so the head hangs.", "ssh -t "+w.SSH+" '"+appFirewallCommand(bins)+"'")
		default:
			r.info("App firewall", "not checked")
		}
	}
	if head := conf.HeadAddrs(); len(head) > 0 {
		// the fix is one script with pipes, so it goes to ssh as one word
		fix := "ssh -t " + w.SSH + " " + shellQuote(firewallFixCommand(conf))
		switch firewallState(ctx, rm, conf) {
		case fwPresent:
			r.ok("Firewall", "worker ports only for "+strings.Join(head, ", "))
		case fwOutdated:
			r.warn("Firewall", "outdated rule", "The firewall rule on the worker leaves the ports of the extra RPC servers and of tensor parallelism open.", fix)
		case fwAbsent:
			r.warn("Firewall", "no rule", fmt.Sprintf("The worker listens only on %s, but any host there can use it (no authentication).", listenAddrs(conf)), fix)
		case fwUnsupported:
			r.warn("Firewall", "no firewall tool", "The worker has no iptables, nft or pf, so nothing limits its ports to this machine.", "install nftables or iptables on the worker, then: ollama cluster doctor")
		default:
			r.info("Firewall", "not checked (sudo on the worker asks for a password)")
		}
	}
}

// configuredWorker is the worker of a check as the configuration has it,
// with all its routes; the check carries only the route it used.
func configuredWorker(cfg *cluster.Config, w cluster.Worker) cluster.Worker {
	for _, cw := range cfg.Workers {
		if w.Name != "" && cw.Name == w.Name || w.SSH != "" && cw.SSH == w.SSH {
			return cw
		}
	}
	return w
}

// checkedWorker is configuredWorker with the self-assigned cable the check
// found: the configuration the server sends never carries it, and a model
// loaded over it is named by its address.
func checkedWorker(cfg *cluster.Config, c cluster.WorkerCheck) cluster.Worker {
	conf := configuredWorker(cfg, c.Worker)
	if !conf.AutoCable {
		return conf
	}
	for _, s := range c.Routes {
		if isCable(s.Kind) && s.SelfAssigned() {
			rt := s.Route
			return conf.WithCable(&rt)
		}
	}
	return conf
}

func isCable(kind string) bool {
	return kind == cluster.RouteRDMA || kind == cluster.RouteDirect
}

// routeWords names a kind of route; a worker added before kinds were
// recorded has none.
func routeWords(kind string) string {
	switch kind {
	case cluster.RouteDirect:
		return "cable (Thunderbolt/USB4)"
	case cluster.RouteRDMA:
		return "cable, RDMA"
	case cluster.RouteLAN:
		return "local network"
	}
	return ""
}

// routeInUse names the route a check went over, and says when that is the
// local network only because the cable of the worker is unplugged.
func routeInUse(conf, used cluster.Worker) string {
	words := routeWords(used.Kind)
	if isCable(used.Kind) && (cluster.Route{Kind: used.Kind, Addr: used.Addr}).SelfAssigned() {
		words = "cable (" + cableKind(used.LocalAddr) + ")"
	}
	if used.Kind == cluster.RouteLAN && isCable(conf.Kind) {
		words += ", cable not connected"
	}
	return words
}

// routeLabel is a route in a doctor row: what it is and the worker address.
// A self-assigned address changes with every plug, so the row says what it
// is instead of leaving an unknown 169.254 address unexplained.
func routeLabel(rt cluster.Route) string {
	switch {
	case isCable(rt.Kind) && rt.SelfAssigned():
		return "cable " + rt.Addr + " (" + cableKind(rt.LocalAddr) + ", self-assigned address)"
	case isCable(rt.Kind):
		return "cable " + rt.Addr
	case rt.Kind == cluster.RouteLAN:
		return "local network " + rt.Addr
	}
	return rt.Addr
}

// cableKind names the link of a cable with self-assigned addresses by the
// address of this machine on it: a Thunderbolt cable is a Thunderbolt link
// and a USB 2.0 one at once, any other USB-C cable a USB link only.
func cableKind(local string) string {
	if local != "" && cluster.ThunderboltAddr(local) {
		return "Thunderbolt"
	}
	return "USB-C"
}

// checkRoutes is the routes of a worker as the server checked them: it
// knows the self-assigned cable it found, which the configuration never
// records. A check without routes falls back to the configured ones.
func checkRoutes(conf cluster.Worker, c cluster.WorkerCheck) []cluster.Route {
	if len(c.Routes) == 0 {
		return conf.Routes()
	}
	routes := make([]cluster.Route, len(c.Routes))
	for i, s := range c.Routes {
		routes[i] = s.Route
	}
	return routes
}

// routeState is what the check found on one configured route. A check from
// a server that reports no routes went over the address it carries.
func routeState(c cluster.WorkerCheck, rt cluster.Route) cluster.RouteState {
	for _, s := range c.Routes {
		if s.Addr == rt.Addr {
			return s
		}
	}
	return cluster.RouteState{Route: rt, Used: len(c.Routes) == 0 && c.Status != nil && rt.Addr == c.Worker.Addr}
}

// cableIdle reports whether the worker has a cable the check did not go
// over and that does not look connected from the addresses of this machine.
func cableIdle(conf cluster.Worker, c cluster.WorkerCheck) bool {
	cable := false
	for _, rt := range checkRoutes(conf, c) {
		if !isCable(rt.Kind) {
			continue
		}
		if s := routeState(c, rt); s.Used || s.Up {
			return false
		}
		cable = true
	}
	return cable
}

// cableHint says which cable to plug. Between two Macs any USB-C cable with
// data wires brings up a link; an RDMA link elsewhere has its own cable.
func cableHint(conf cluster.Worker, kind string) string {
	switch {
	case kind == cluster.RouteRDMA && conf.System() != "darwin":
		return "connect the direct cable between the machines"
	case conf.AutoCable:
		return "plug a USB-C cable between the Macs (any cable with data wires works; Thunderbolt 3/4/5 or USB4 loads models faster)"
	}
	return "plug a Thunderbolt 3/4/5 or USB4 cable, or a network cable, between the machines"
}

// oneCable leaves one cable among the states of a worker that has both a
// prepared cable with fixed addresses and a self-assigned one: the cables
// that are used or connected, the used one first, else the first one, so
// that an unplugged cable is reported once. Other routes follow as they
// were.
func oneCable(states []cluster.RouteState) []cluster.RouteState {
	var cables, live, rest []cluster.RouteState
	for _, s := range states {
		switch {
		case !isCable(s.Kind):
			rest = append(rest, s)
		case s.Used:
			cables = append(cables, s)
			live = append([]cluster.RouteState{s}, live...)
		case s.Up:
			cables = append(cables, s)
			live = append(live, s)
		default:
			cables = append(cables, s)
		}
	}
	if len(cables) < 2 {
		return states
	}
	if len(live) == 0 {
		live = cables[:1]
	}
	return append(live, rest...)
}

// strayCableRow is the doctor row for a cable with self-assigned addresses
// (addrs, of this machine) on which the worker was not found.
func strayCableRow(conf cluster.Worker, addrs []string, err error) routeRow {
	host := conf.Host
	if host == "" {
		host = conf.Label()
	}
	target := conf.SSH
	if target == "" {
		target = "<user@host>"
	}
	return routeRow{
		Level: "warn",
		Value: fmt.Sprintf("a cable is plugged in here (%s), but %s does not answer on it", strings.Join(addrs, ", "), host),
		Why:   fmt.Sprintf("This machine has a self-assigned address on a cable, but the worker was not found there: %v.", err),
		Fix:   fmt.Sprintf("check that the cable goes to %s; a worker added before this version needs: ollama cluster add %s", host, target),
	}
}

// usbHostData is the USB device tree of this Mac; tests replace it.
var usbHostData = func(ctx context.Context) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "system_profiler", "SPUSBHostDataType").Output()
	return string(out), err
}

// usbMacLinkSpeed is the link speed of the other Mac in the output of
// system_profiler SPUSBHostDataType ("480 Mb/s"). Only the Mac that became
// USB host lists the other one, as a block "Mac:"; without it the result is
// empty.
func usbMacLinkSpeed(out string) string {
	indent := func(s string) int { return len(s) - len(strings.TrimLeft(s, " \t")) }
	block := -1
	for _, line := range strings.Split(out, "\n") {
		text := strings.TrimSpace(line)
		switch {
		case text == "":
		case text == "Mac:":
			block = indent(line)
		case block >= 0 && indent(line) <= block:
			// the next device: the block ended without a speed
			block = -1
		case block >= 0:
			if v, ok := strings.CutPrefix(text, "Link Speed:"); ok {
				return strings.TrimSpace(v)
			}
		}
	}
	return ""
}

// usbPortData is the registry of the ports of this Mac with what is plugged
// into each; tests replace it.
var usbPortData = func(ctx context.Context) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ioreg", "-rw0", "-c", "IOPort").Output()
	return string(out), err
}

// usb2CableToHost reports whether the output of ioreg -rw0 -c IOPort has a
// USB-C port that is connected to a USB host over USB 2.0 only. A Mac is a
// USB device only towards another computer, so that is the cable to the
// other Mac when this one became the USB device.
func usb2CableToHost(out string) bool {
	var own, host, connected, usb2, faster bool
	found := func() bool { return host && connected && usb2 && !faster }
	for _, line := range strings.Split(out, "\n") {
		text := strings.TrimLeft(line, " |")
		if name, ok := strings.CutPrefix(text, "+-o "); ok {
			if found() {
				return true
			}
			// the properties of the port itself come before its child nodes
			own = strings.HasPrefix(name, "Port-USB-C@")
			host, connected, usb2, faster = false, false, false, false
			continue
		}
		key, value, ok := strings.Cut(text, " = ")
		if !own || !ok {
			continue
		}
		switch key {
		case `"IOAccessoryUSBConnectString"`:
			host = value == `"Host"`
		case `"ConnectionActive"`:
			connected = value == "Yes"
		case `"TransportsActive"`:
			usb2 = strings.Contains(value, `"USB2"`)
			faster = strings.Contains(value, `"USB3"`) || strings.Contains(value, `"CIO"`)
		}
	}
	return found()
}

// tensorOff lists the commands that turn off what asks for tensor
// parallelism in the configuration: the default and the rules of single
// models. Empty when nothing asks for it.
func tensorOff(c *cluster.Config) []string {
	var cmds []string
	if c.Tensor {
		cmds = append(cmds, "ollama cluster policy tensor off")
	}
	var names []string
	for n, place := range c.Models {
		if place == cluster.PlaceTensor {
			names = append(names, n)
		}
	}
	slices.Sort(names)
	for _, n := range names {
		cmds = append(cmds, "ollama cluster policy model "+n+" auto")
	}
	return cmds
}

// usbCableNote warns about a USB 2.0 cable to the other Mac. The Mac that
// became USB host reads the speed of the other one; the one that became USB
// device sees only what its own port carries. It is empty when neither
// says USB 2.0.
func usbCableNote(ctx context.Context) string {
	if runtime.GOOS != "darwin" {
		return ""
	}
	usb2 := false
	if out, err := usbHostData(ctx); err == nil && usbMacLinkSpeed(out) == "480 Mb/s" {
		usb2 = true
	} else if out, err := usbPortData(ctx); err == nil {
		usb2 = usb2CableToHost(out)
	}
	if !usb2 {
		return ""
	}
	return "USB 2.0 cable (480 Mb/s): a model loads onto the worker at about 40 MB/s and generates there at 25-35 tok/s at most; a USB 3, USB4 or Thunderbolt cable is faster"
}

// routeRow is one "Route" row of doctor; Level is "ok", "info" or "warn".
type routeRow struct {
	Level, Value, Why, Fix string
}

// routeRows says for each route of a worker whether models go over it now
// and, when they do not, why. tbActive is whether a Thunderbolt or USB4
// cable has a link on this machine; the check only knows whether this
// machine has the cable address.
func routeRows(conf cluster.Worker, c cluster.WorkerCheck, tbActive bool) []routeRow {
	routes := checkRoutes(conf, c)
	states := make([]cluster.RouteState, len(routes))
	used := false
	for i, rt := range routes {
		states[i] = routeState(c, rt)
		used = used || states[i].Used
	}
	states = oneCable(states)
	again := "ollama cluster add <user@host> (runs the setup again)"
	if conf.SSH != "" {
		again = "ollama cluster add " + conf.SSH + " (runs the setup again)"
	}

	var rows []routeRow
	for _, s := range states {
		label := routeLabel(s.Route)
		cable := isCable(s.Kind)
		// a Thunderbolt link says nothing about a self-assigned cable
		linked := s.Up || tbActive && !s.SelfAssigned()
		switch {
		case s.Used:
			rows = append(rows, routeRow{Level: "ok", Value: label + ", in use"})

		// No route answers: the Worker row holds the problem, these rows
		// add what is known about each route.
		case !used && cable && linked:
			rows = append(rows, routeRow{Level: "info", Value: label + ", connected, no answer"})
		case !used && cable && s.SelfAssigned():
			// the address is the one 'add' saw; the next plug gives another
			rows = append(rows, routeRow{Level: "info", Value: "USB-C cable not connected", Fix: cableHint(conf, s.Kind)})
		case !used && cable:
			rows = append(rows, routeRow{Level: "info", Value: label + ", not connected", Fix: cableHint(conf, s.Kind)})
		case !used:
			rows = append(rows, routeRow{Level: "info", Value: label + ", no answer"})

		// Models go over the local network although the worker has a cable.
		case cable && linked:
			why := fmt.Sprintf("The cable is connected, but this machine has no address %s on it.", s.LocalAddr)
			switch {
			case s.Error != "":
				why = fmt.Sprintf("The cable is connected, but the worker does not answer on %s (%s).", s.Addr, s.Error)
			case s.Up:
				why = fmt.Sprintf("The cable is connected, but the worker does not answer on %s.", s.Addr)
			}
			if c.Status != nil && !slices.Contains(c.Status.Addrs, s.Addr) {
				why += fmt.Sprintf(" The worker has no cable address yet (it does not listen on %s).", s.Addr)
			}
			rows = append(rows, routeRow{Level: "warn", Value: label + ", connected, worker does not answer", Why: why, Fix: again})
		case cable:
			rows = append(rows, routeRow{Level: "info", Value: "cable not connected, models go over the local network (slower loading)", Fix: cableHint(conf, s.Kind)})

		default:
			rows = append(rows, routeRow{Level: "info", Value: label + ", fallback"})
		}
	}
	return rows
}

// doctorWorkerScript prints key=value lines about the worker service and
// other programs that compete for the worker's GPU memory.
func doctorWorkerScript(osName string) string {
	if osName == "darwin" {
		// Apple GPUs have no per-process list; other model servers stand in.
		return `echo "home=$HOME"
p=$(launchctl print gui/$(id -u)/` + launchdLabel + ` 2>/dev/null)
echo "restarts=$(echo "$p" | awk '$1=="runs"{print $3-1}')"
echo "last_exit=$(echo "$p" | awk -F' = ' '/last exit code/{print $2; exit}')"
echo "gpu_apps=$(ps -Ao pid,comm | grep -v -e '/.ollama-cluster/worker/' -e grep | grep -i -e ollama -e llama-server -e mlx -e '[/ ]lms$' | awk '{print $1, $NF}' | tr '\n' ';')"
`
	}
	return fmt.Sprintf(`echo "home=$HOME"
r=$(docker inspect %s --format '{{.RestartCount}}' 2>/dev/null)
[ -z "$r" ] && r=$(systemctl --user show ollama-cluster-worker -p NRestarts --value 2>/dev/null)
echo "restarts=$r"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "gpu_apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v -e ggml-rpc -e rpc-server | tr '\n' ';')"
elif command -v amd-smi >/dev/null 2>&1; then
  echo "gpu_apps=$(amd-smi process 2>/dev/null | grep -i 'name:' | grep -v -e ggml-rpc -e rpc-server | awk '{print $2}' | sort -u | tr '\n' ';')"
elif command -v rocm-smi >/dev/null 2>&1; then
  echo "gpu_apps=$(rocm-smi --showpids 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {print $1, $2}' | grep -v -e ggml-rpc -e rpc-server | tr '\n' ';')"
fi
echo "containers=$(docker ps --format '{{.Names}} {{.Image}}' 2>/dev/null | grep -i -e llama -e vllm -e sglang -e ollama | grep -v %s | tr '\n' ';')"
`, workerContainer, workerContainer)
}

// times formats a count of occurrences: "1 time", "3 times".
func times(n int) string {
	if n == 1 {
		return "1 time"
	}
	return strconv.Itoa(n) + " times"
}

// speedRow is the doctor row about the speed comparison of the machines.
type speedRow struct {
	ok              bool
	value, why, fix string
}

// speedCheck is the doctor row for the comparison of this machine with the
// one usable worker; false without exactly one.
func speedCheck(workers []cluster.WorkerCheck, now time.Time) (speedRow, bool) {
	name := benchWorkerName(&cluster.StatusResponse{Workers: workers})
	if name == "" {
		return speedRow{}, false
	}
	const why = "Models without a rule stay on this machine even if the worker is faster."
	ratio, ok := cluster.WorkerSpeedRatio(name)
	cs := cluster.SpeedComparisons(name)
	switch {
	case ok && len(cs) > 0:
		return speedRow{ok: true, value: fmt.Sprintf("worker %s %.1fx this machine (%s)", name, ratio, ago(now.Sub(cs[0].Time)))}, true
	case len(cs) > 0:
		return speedRow{value: fmt.Sprintf("worker %s last compared %s", name, ago(now.Sub(cs[0].Time))), why: why, fix: speedCompareCmd}, true
	default:
		return speedRow{value: fmt.Sprintf("worker %s never compared with this machine", name), why: why, fix: speedCompareCmd}, true
	}
}
