package clustercmd

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/llm"
)

const (
	workerContainer      = "ollama-cluster-worker"
	defaultContextLength = 32768
	clusterImageHint     = "build the cluster image (docs/cluster.md) and pass it with --image"
)

// mainOllama is the Ollama this command manages.
type mainOllama struct {
	api       *apiClient
	version   string
	container *containerInfo // nil for a native install
	status    *cluster.StatusResponse
	statusErr error
}

func detectMain(ctx context.Context, cmd *cobra.Command) (*mainOllama, error) {
	m := &mainOllama{api: newAPI()}
	v, err := m.api.version(ctx)
	if err != nil {
		return nil, fmt.Errorf("Ollama does not answer at %s: %w. Start it first (or set OLLAMA_HOST)", m.api.base, err)
	}
	m.version = v

	name, _ := cmd.Flags().GetString("container")
	m.container, err = findOllamaContainer(ctx, name)
	if err != nil {
		return nil, err
	}
	m.status, m.statusErr = m.api.status(ctx)
	if m.status != nil {
		// the fields go into SSH commands on the worker
		if err := m.status.Config.Validate(); err != nil {
			return nil, fmt.Errorf("the cluster configuration (cluster.json) is not valid: %w", err)
		}
	}
	return m, nil
}

func (m *mainOllama) where() string {
	if m.container != nil {
		return fmt.Sprintf("Docker, container %q", m.container.name())
	}
	return "native"
}

func (m *mainOllama) config() *cluster.Config {
	if m.status != nil {
		c := m.status.Config
		return &c
	}
	return &cluster.Config{}
}

// --- init -------------------------------------------------------------------

func initCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "init",
		Short: "Check this machine before attaching a second one (changes nothing)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			r := &report{}
			m, err := detectMain(ctx, cmd)
			if err != nil {
				r.problem("Ollama", "does not answer", err.Error(), "start Ollama")
				return errors.New("fix the problem above and run 'ollama cluster init' again")
			}

			r.ok("Ollama", fmt.Sprintf("%s (%s)", m.version, m.where()))
			switch {
			case m.status != nil:
				r.ok("llama.cpp", fmt.Sprintf("%s (from the Ollama build)", m.status.LlamaCpp))
				r.ok("Cluster", "this Ollama build supports a second machine")
			case errors.Is(m.statusErr, errNoClusterAPI):
				r.warn("Cluster", "this Ollama build has no cluster support",
					"The official image cannot use a second machine.", "ollama cluster add <host> --image <cluster image>; "+clusterImageHint)
			default:
				r.problem("Cluster", "status unavailable", m.statusErr.Error(), "ollama cluster doctor")
			}

			facts := localFacts(ctx)
			if accel, ok := accelLine(facts); ok {
				r.ok("GPU", accel)
			} else {
				r.warn("GPU", "none, CPU only",
					"No CUDA, ROCm, Metal or Vulkan device was found; models run on the CPU here.", "")
			}
			initLink(r, facts.Interfaces)

			if facts.OS == "darwin" {
				r.info("macOS", facts.OSVersion+" (RDMA over Thunderbolt needs macOS 26.2 and Thunderbolt 5 on both Macs)")
				if !facts.SleepOff {
					r.warn("Sleep", "enabled",
						"A sleeping Mac drops the cluster and Thunderbolt has no wake-on-LAN.", "sudo pmset -a sleep 0")
				}
			}

			if m.container != nil {
				if err := dockerAvailable(ctx); err != nil {
					r.problem("Docker", "unavailable", err.Error(), "add your user to the docker group")
				} else {
					r.ok("Docker", "available")
				}
			}

			cfg := m.config()
			if len(cfg.Workers) > 0 {
				for _, w := range cfg.Workers {
					r.info("Worker", fmt.Sprintf("%s at %s (already added)", w.Label(), w.Endpoint()))
				}
			}

			if r.problems > 0 {
				return fmt.Errorf("%d problem(s) to fix first", r.problems)
			}
			fmt.Println("Ready. Next step: ollama cluster add <address of the second machine>")
			return nil
		},
	}
}

// --- add --------------------------------------------------------------------

type addOptions struct {
	addr          string
	image         string
	yes           bool
	allowLAN      bool
	keepNetwork   bool
	contextLength int
	rpcPort       int
	statusPort    int
	name          string
	mode          string
	cache         bool
	maxSlots      int
	slotIdle      time.Duration
	testModel     string
	noTest        bool
	pkg           string

	// locationsOnly limits a container update to mounting the locations.
	locationsOnly bool
}

func addCmd() *cobra.Command {
	var o addOptions
	cmd := &cobra.Command{
		Use:   "add <user@host>",
		Short: "Attach a second machine: install the worker there and enable it here",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return runAdd(cmd, args[0], o)
		},
	}
	f := cmd.Flags()
	f.StringVar(&o.addr, "addr", "", "worker address on the direct cable (detected when empty)")
	f.StringVar(&o.image, "image", "", "cluster image for Docker (default: the image of the running container)")
	f.BoolVarP(&o.yes, "yes", "y", false, "do not ask before restarting Ollama")
	f.BoolVar(&o.allowLAN, "allow-lan", false, "allow a worker on the local network instead of a direct cable (the RPC server has no authentication)")
	f.BoolVar(&o.keepNetwork, "keep-network", false, "keep the container network mode (RDMA may not work outside host networking)")
	f.IntVar(&o.contextLength, "context", defaultContextLength, "OLLAMA_CONTEXT_LENGTH set when the container has none (0 leaves it unset)")
	f.IntVar(&o.rpcPort, "rpc-port", cluster.DefaultRPCPort, "worker RPC port")
	f.IntVar(&o.statusPort, "status-port", cluster.DefaultStatusPort, "worker status port")
	f.StringVar(&o.name, "name", "", "worker name (default: its hostname)")
	f.StringVar(&o.mode, "mode", "", "worker installation: docker or native (default: docker when available there)")
	f.BoolVar(&o.cache, "cache", false, "enable the worker tensor cache")
	f.IntVar(&o.maxSlots, "max-slots", 0, fmt.Sprintf("models the worker serves at once, one RPC server each (default %d)", cluster.DefaultMaxSlots))
	f.DurationVar(&o.slotIdle, "slot-idle", 0, fmt.Sprintf("how long a released extra RPC server is kept (default %s)", cluster.DefaultSlotIdle))
	f.StringVar(&o.testModel, "test-model", "", "model for the final split test (default: the smallest local model)")
	f.BoolVar(&o.noTest, "no-test", false, "skip the final split test")
	f.StringVar(&o.pkg, "package", "", "ollama-cluster build for the worker's OS and architecture, a directory or .tgz with bin/ollama and lib/ollama (default: this machine's build when the systems match)")
	return cmd
}

func runAdd(cmd *cobra.Command, target string, o addOptions) error {
	ctx := cmd.Context()
	start := time.Now()
	rm := remote{target: target}

	// 1. This machine.
	m, err := detectMain(ctx, cmd)
	if err != nil {
		return err
	}
	step("Ollama %s here (%s)", m.version, m.where())

	image := o.image
	if m.container != nil {
		if image == "" {
			image = m.container.Config.Image
		}
		if !imageHasCluster(ctx, image) {
			return fmt.Errorf("image %s has no cluster support (no RPC worker inside); %s", image, clusterImageHint)
		}
		step("Image %s has the RPC module and worker", image)
	} else if errors.Is(m.statusErr, errNoClusterAPI) {
		return fmt.Errorf("the running native Ollama has no cluster support; install an ollama-cluster build first")
	}

	// 2. The worker, checked before anything changes.
	step("Connecting to %s over SSH", target)
	if err := rm.ensureAccess(ctx); err != nil {
		return err
	}
	facts, err := collectWorkerFacts(ctx, rm)
	if err != nil {
		return fmt.Errorf("checking %s: %w", target, err)
	}
	name := o.name
	if name == "" {
		name = facts.Hostname
	}

	local := localFacts(ctx)
	if local.CUDA != "" && facts.CUDA != "" && majorOf(facts.CUDA) != majorOf(local.CUDA) {
		return fmt.Errorf("%s supports CUDA %s, this machine CUDA %s; update the NVIDIA driver on the older one. Nothing was changed", name, facts.CUDA, local.CUDA)
	}
	step("%s", describeWorker(name, facts))
	if facts.Backend == "" {
		fmt.Printf("  WARNING: %s has no GPU that llama.cpp can use; its share of a model is computed on its CPU.\n", name)
	}

	link, ok := findLink(localLinkInterfaces(), facts.Interfaces, o.addr, o.allowLAN)
	if !ok {
		if o.addr != "" {
			return fmt.Errorf("address %s is not on a direct cable to this machine (no Thunderbolt or RDMA port on the same subnet on both ends). Use --allow-lan only if you accept an unauthenticated RPC port on your network. Nothing was changed", o.addr)
		}
		return errors.New("no direct cable between the machines: no Thunderbolt or QSFP/RDMA port on this machine shares a subnet with one on the worker. Connect the cable, give both ends an address on one subnet (e.g. 10.100.48.1 and .2) and run 'ollama cluster add' again, or pass --allow-lan for a worker on the local network. Nothing was changed")
	}
	if err := ping(ctx, link.Remote.Addr.String()); err != nil {
		return fmt.Errorf("%s does not answer ping on the address %s; check the cable or network. Nothing was changed", name, link.Remote.Addr)
	}
	step("Link: %s (%s) <-> %s (%s), %s", link.Local.Addr, link.Local.Name, link.Remote.Addr, link.Remote.Name, link.Describe())
	if advice := linkAdvice(link); advice != "" {
		fmt.Printf("  Note: %s.\n", advice)
	}

	mode := o.mode
	if facts.OS == "darwin" {
		// macOS has no Docker GPU passthrough: Metal works only natively
		if mode == "docker" {
			return fmt.Errorf("%s runs macOS, where the worker runs natively (Docker has no Metal); drop --mode docker. Nothing was changed", name)
		}
		mode = "native"
	}
	if mode == "" {
		mode = "native"
		if facts.Docker != "" && m.container != nil {
			mode = "docker"
		}
	}
	if mode == "docker" && m.container == nil {
		return errors.New("--mode docker needs the main Ollama in Docker (the worker runs the same image); use --mode native")
	}

	w := cluster.Worker{
		Name:       name,
		SSH:        target,
		Addr:       link.Remote.Addr.String(),
		LocalAddr:  link.Local.Addr.String(),
		RPCPort:    o.rpcPort,
		StatusPort: o.statusPort,
		Mode:       mode,
		OS:         facts.OS,
		Arch:       facts.Arch,
		Cache:      o.cache,
		MaxSlots:   o.maxSlots,
		SlotIdle:   int(o.slotIdle / time.Second),
	}
	if err := w.Validate(); err != nil {
		return err
	}

	// 3. Worker installation.
	switch mode {
	case "docker":
		if facts.Docker == "" {
			return fmt.Errorf("%s: Docker is not available to %s (add the user to the docker group). Nothing was changed", name, rm.user())
		}
		w.Image = image
		if err := installDockerWorker(ctx, rm, m, w, image, facts, o.cache); err != nil {
			return err
		}
	case "native":
		if err := installNativeWorker(ctx, rm, m, image, w, o.cache, o.pkg, facts); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown --mode %q (docker or native)", mode)
	}

	step("Waiting for the worker to report")
	check, err := waitWorker(ctx, w, 120*time.Second)
	if err != nil {
		return err
	}
	if check.Status != nil {
		var total uint64
		for _, d := range check.Status.Devices {
			total += d.TotalMemory
		}
		step("Worker up: llama.cpp %s, %s, transport %s", check.Status.LlamaCpp, humanBytes(total), check.Status.Transport)
	}

	// 4. Firewall: the RPC port only for this machine.
	ensureFirewall(ctx, rm, w)
	if runtime.GOOS == "darwin" {
		headAppFirewall(ctx)
	}

	// 5. This Ollama.
	if m.container != nil {
		changed, err := updateMainContainer(ctx, m, image, o)
		if err != nil {
			return err
		}
		if changed {
			if err := m.api.waitReady(ctx, 120*time.Second); err != nil {
				return err
			}
			step("Ollama restarted")
		} else {
			step("Ollama container already set up, no restart needed")
		}
	} else {
		ensureNativeContext(ctx, o)
	}

	// 6. Register the worker.
	st, err := m.api.status(ctx)
	if err != nil {
		return fmt.Errorf("cluster status after the restart: %w", err)
	}
	cfg := st.Config
	cfg.Workers = slices.DeleteFunc(cfg.Workers, func(x cluster.Worker) bool { return x.Addr == w.Addr || x.SSH == w.SSH })
	cfg.Workers = append(cfg.Workers, w)
	if err := m.api.saveConfig(ctx, &cfg); err != nil {
		return fmt.Errorf("saving the cluster configuration: %w", err)
	}
	step("Worker %s registered in %s", w.Label(), st.ConfigPath)

	// 7. Final test.
	st, err = m.api.status(ctx)
	if err != nil {
		return err
	}
	var localMem, remoteMem uint64
	for _, d := range st.Devices {
		if d.Remote {
			remoteMem += d.TotalMemory
		} else {
			localMem += d.TotalMemory
		}
	}
	if remoteMem == 0 {
		for _, c := range st.Workers {
			if c.Problem != "" {
				return fmt.Errorf("Ollama does not see the worker: %s Run: %s", c.Problem, c.Fix)
			}
		}
		return errors.New("Ollama does not see the worker device; run 'ollama cluster doctor'")
	}
	step("Ollama sees %d devices: %s here + %s on %s", len(st.Devices), humanBytes(localMem), humanBytes(remoteMem), w.Label())

	if !o.noTest {
		res, err := splitTest(ctx, m.api, o.testModel)
		if err != nil {
			return fmt.Errorf("split test: %w", err)
		}
		step("Test: %s loaded in %s, %s here + %s on %s, answered %q",
			res.model, humanDuration(res.load), humanBytes(res.local), humanBytes(res.remote), w.Label(), res.answer)
	}

	fmt.Printf("\nDone in %s. Ollama can now use %s of GPU memory on two machines.\n", humanDuration(time.Since(start)), humanBytes(localMem+remoteMem))
	fmt.Println("Models that fit here stay here; larger ones are split automatically.")
	fmt.Println("Check:   ollama cluster status")
	fmt.Println("Undo:    ollama cluster remove")
	return nil
}

func majorOf(v string) string {
	major, _, _ := strings.Cut(v, ".")
	return major
}

func waitWorker(ctx context.Context, w cluster.Worker, timeout time.Duration) (cluster.WorkerCheck, error) {
	deadline := time.Now().Add(timeout)
	var last cluster.WorkerCheck
	for {
		st, err := cluster.ProbeWorker(ctx, w)
		if err == nil && st.Running && len(st.Devices) > 0 {
			return cluster.WorkerCheck{Worker: w, Status: st, Usable: true}, nil
		}
		last = cluster.WorkerCheck{Worker: w, Status: st}
		if err != nil {
			last.Problem = err.Error()
		} else if st.LastError != "" {
			last.Problem = st.LastError
		}
		if time.Now().After(deadline) {
			return last, fmt.Errorf("the worker did not start within %s: %s (see '%s' on the worker)", timeout, last.Problem, workerLogHint(w))
		}
		select {
		case <-ctx.Done():
			return last, ctx.Err()
		case <-time.After(2 * time.Second):
		}
	}
}

func workerArgs(w cluster.Worker, cache bool) []string {
	args := []string{"cluster", "worker", "--addr", w.Addr,
		"--port", strconv.Itoa(w.RPCPort), "--status-port", strconv.Itoa(w.StatusPort)}
	// upgrade passes false and keeps what add set
	if cache || w.Cache {
		args = append(args, "--cache")
	}
	if w.MaxSlots > 0 {
		args = append(args, "--max-slots", strconv.Itoa(w.MaxSlots))
	}
	if w.SlotIdle > 0 {
		args = append(args, "--slot-idle", (time.Duration(w.SlotIdle) * time.Second).String())
	}
	return args
}

// installDockerWorker runs the worker from the same image as the main Ollama,
// which guarantees both sides come from one llama.cpp build.
func installDockerWorker(ctx context.Context, rm remote, m *mainOllama, w cluster.Worker, image string, facts *hostFacts, cache bool) error {
	localID, err := imageID(ctx, image)
	if err != nil {
		return err
	}

	remoteID, _ := rm.run(ctx, fmt.Sprintf("docker image inspect --format '{{.Id}}' %s 2>/dev/null", shellQuote(image)))
	if strings.TrimSpace(remoteID) != localID {
		size, _ := docker(ctx, "image", "inspect", "--format", "{{.Size}}", image)
		n, _ := strconv.ParseUint(size, 10, 64)
		step("Copying image %s to %s (%s, once per version)", image, w.Label(), humanBytes(n))
		t := time.Now()
		via := rm
		// the direct cable is much faster than the LAN when SSH answers there
		if u := rm.user(); u != "" {
			cable := remote{target: u + "@" + w.Addr}
			if _, err := cable.run(ctx, "true"); err == nil {
				via = cable
			}
		}
		if err := via.pipeTo(ctx, exec.CommandContext(ctx, "docker", "save", image), "docker load"); err != nil {
			return fmt.Errorf("copying the image: %w", err)
		}
		step("Image copied in %s", humanDuration(time.Since(t)))
	} else {
		step("Image already on %s", w.Label())
	}

	args := workerArgs(w, cache)
	want := strings.Join(args, " ")
	current, _ := rm.run(ctx, fmt.Sprintf("docker inspect %s --format '{{.Image}}|{{.State.Status}}|{{index .Config.Labels \"ollama.cluster.args\"}}' 2>/dev/null", workerContainer))
	if parts := strings.SplitN(strings.TrimSpace(current), "|", 3); len(parts) == 3 && parts[0] == localID && parts[1] == "running" && parts[2] == want {
		step("Worker container already running with these settings")
		return nil
	}

	run := []string{"docker", "run", "-d", "--name", workerContainer, "--restart", "unless-stopped"}
	run = append(run, dockerGPUFlags(facts.Backend)...)
	run = append(run, "--network", "host", "--ulimit", "memlock=-1:-1",
		"--label", "ollama.cluster.args="+want, "--entrypoint", "/usr/bin/ollama")
	if facts.Infiniband {
		run = append(run, "--device", "/dev/infiniband")
	}
	run = append(run, image)
	run = append(run, args...)

	quoted := make([]string, len(run))
	for i, a := range run {
		quoted[i] = shellQuote(a)
	}
	// a native worker from an earlier 'add --mode native' holds the ports
	script := fmt.Sprintf("%s\ndocker rm -f %s >/dev/null 2>&1; %s", stopNativeWorkerScript("linux"), workerContainer, strings.Join(quoted, " "))
	step("Starting the worker on %s (listens only on %s)", w.Label(), w.Addr)
	if _, err := rm.run(ctx, script); err != nil {
		return fmt.Errorf("starting the worker container: %w", err)
	}
	return nil
}

// updateMainContainer recreates the main container with what the cluster
// needs: the cluster image, host networking, the RDMA device, unlimited
// locked memory, a context limit and the model locations.
// hostListenAddr is the OLLAMA_HOST that keeps Ollama reachable exactly as
// its published port 11434 was once the container uses host networking: the
// same host port and the same bind address, so a port published only on
// 127.0.0.1 does not become reachable from the network. Empty when nothing
// needs setting (all interfaces, port 11434, or no published port).
func hostListenAddr(ports []string) string {
	var addrs []string
	for _, p := range ports {
		// [hostIP:]hostPort:containerPort[/proto]; hostIP may be IPv6
		parts := strings.Split(p, ":")
		if len(parts) < 2 || strings.Split(parts[len(parts)-1], "/")[0] != "11434" {
			continue
		}
		hostPort := parts[len(parts)-2]
		hostIP := strings.Trim(strings.Join(parts[:len(parts)-2], ":"), "[]")
		if hostIP == "" || hostIP == "0.0.0.0" || hostIP == "::" {
			if hostPort == "11434" {
				return ""
			}
			return "0.0.0.0:" + hostPort
		}
		addrs = append(addrs, net.JoinHostPort(hostIP, hostPort))
	}
	if len(addrs) == 0 {
		return ""
	}
	// Ollama listens on one address; prefer IPv4 loopback when published there
	slices.Sort(addrs)
	for _, a := range addrs {
		if strings.HasPrefix(a, "127.") {
			return a
		}
	}
	return addrs[0]
}

func updateMainContainer(ctx context.Context, m *mainOllama, image string, o addOptions) (bool, error) {
	c := m.container
	prev := specFromContainer(ctx, c)
	spec := specFromContainer(ctx, c)
	spec.Image = image

	var changes []string
	if image != c.Config.Image {
		changes = append(changes, fmt.Sprintf("image %s -> %s", c.Config.Image, image))
	} else if id, err := imageID(ctx, image); err == nil && id != c.Image && !o.locationsOnly {
		changes = append(changes, "image "+image+" was updated")
	}

	if !o.locationsOnly && !o.keepNetwork && spec.NetworkMode != "host" {
		spec.NetworkMode = "host"
		if listen := hostListenAddr(spec.Ports); listen != "" {
			spec.setEnv("OLLAMA_HOST", listen)
			changes = append(changes, "host networking, listening on "+listen+" as the published port did (needed for RDMA)")
		} else {
			changes = append(changes, "host networking (same port, needed for RDMA)")
		}
	}
	if _, err := os.Stat("/dev/infiniband"); err == nil && !o.locationsOnly && !c.hasDevice("/dev/infiniband") {
		spec.addDevice("/dev/infiniband")
		changes = append(changes, "RDMA device /dev/infiniband")
	}
	if !o.locationsOnly && !c.memlockUnlimited() {
		spec.setUlimit("memlock", "-1:-1")
		changes = append(changes, "unlimited locked memory (RDMA)")
	}
	if _, ok := spec.getEnv("OLLAMA_CONTEXT_LENGTH"); !ok && !o.locationsOnly && o.contextLength > 0 {
		spec.setEnv("OLLAMA_CONTEXT_LENGTH", strconv.Itoa(o.contextLength))
		changes = append(changes, fmt.Sprintf("OLLAMA_CONTEXT_LENGTH=%d (without it large models take the full trained context)", o.contextLength))
	}
	for _, loc := range m.config().Locations {
		if !c.mounted(loc.Path) {
			spec.addBind(loc.Path)
			changes = append(changes, "location "+loc.Path)
		}
	}

	if len(changes) == 0 && reflect.DeepEqual(spec, prev) {
		return false, nil
	}

	fmt.Printf("  The Ollama container %q will be recreated with:\n", c.name())
	for _, ch := range changes {
		fmt.Printf("    - %s\n", ch)
	}
	fmt.Println("  Ollama stops answering for a few seconds; applications using it will see that.")
	if !o.yes && !confirm("  Restart Ollama now?", false) {
		return false, errors.New("Ollama was not restarted; the worker is installed. Run 'ollama cluster add' again when it is a good moment")
	}

	backup, err := backupContainer(ctx, c.name())
	if err != nil {
		return false, fmt.Errorf("backing up the container settings: %w", err)
	}
	st, _ := loadState()
	if st.Backup == "" || st.Container != c.name() {
		// keep the first backup: it is the state before the cluster
		st.Container, st.Backup, st.OriginalImage = c.name(), backup, c.Config.Image
	}
	st.ChangedAt = time.Now()
	if err := st.save(); err != nil {
		return false, err
	}
	step("Container settings saved to %s", backup)

	if err := recreate(ctx, spec, prev, c.Image); err != nil {
		return false, err
	}
	return true, nil
}

// ensureNativeContext reminds about the context limit for a native install,
// where the service environment is outside this command's reach.
func ensureNativeContext(ctx context.Context, o addOptions) {
	if v := os.Getenv("OLLAMA_CONTEXT_LENGTH"); v != "" || o.contextLength == 0 {
		return
	}
	if runtime.GOOS == "darwin" {
		// launchd services take their environment from the plist or from
		// launchctl setenv; neither is readable without guessing the label
		fmt.Printf("  Set a context limit for the Ollama server, otherwise large models take their full trained context:\n"+
			"    in the EnvironmentVariables of the LaunchAgent/LaunchDaemon plist that starts 'ollama serve': OLLAMA_CONTEXT_LENGTH = %d\n"+
			"    or, for the Ollama app started by launchd: launchctl setenv OLLAMA_CONTEXT_LENGTH %d, then restart Ollama\n", o.contextLength, o.contextLength)
		return
	}
	out, err := exec.CommandContext(ctx, "systemctl", "show", "ollama", "-p", "Environment").Output()
	if err == nil && strings.Contains(string(out), "OLLAMA_CONTEXT_LENGTH=") {
		return
	}
	fmt.Printf("  Set a context limit for the Ollama service, otherwise large models take their full trained context:\n    sudo systemctl edit ollama   # [Service] Environment=\"OLLAMA_CONTEXT_LENGTH=%d\"\n", o.contextLength)
}

// headAppFirewall reports whether the macOS Application Firewall lets this
// machine's ggml-rpc-server accept connections. Only tensor parallelism has
// the worker connect back here, so it is a note with the fix, not a sudo.
func headAppFirewall(ctx context.Context) {
	bin, err := llm.FindLlamaCppBinary("ggml-rpc-server")
	if err != nil {
		return
	}
	if appFirewallState(ctx, nil, "darwin", []string{bin}) != appFwBlocked {
		return
	}
	fmt.Printf("  Note: the Application Firewall here would hold connections to %s. Only tensor parallelism needs them (the worker\n  connects back); a Developer ID signed build needs no exception. Otherwise run:\n    %s\n", bin, appFirewallCommand([]string{bin}))
}

// accelLine describes this machine's accelerator for 'init', false when only
// the CPU computes.
func accelLine(f *hostFacts) (string, bool) {
	if f.Backend == "" {
		return "", false
	}
	parts := []string{f.Backend}
	if f.GPU != "" {
		parts = append(parts, f.GPU)
	}
	if f.Driver != "" {
		parts = append(parts, "driver "+f.Driver)
	}
	if f.CUDA != "" {
		parts = append(parts, "CUDA "+f.CUDA)
	}
	return strings.Join(parts, ", "), true
}

// initLink reports the direct cable 'init' can see: RDMA ports first, then
// Thunderbolt ports with an address (TCP only). Neither is a problem, since a
// worker on the local network works with --allow-lan.
func initLink(r *report, ifs []netIf) {
	var rdma, tb []string
	var advice string
	for _, i := range ifs {
		switch {
		case i.RDMADev != "":
			rdma = append(rdma, fmt.Sprintf("%s (%s, RDMA)", i.Addr, i.RDMADev))
		case i.Port == portThunderbolt || i.Port == portBridge:
			tb = append(tb, fmt.Sprintf("%s (%s)", i.Addr, i.Name))
			if advice == "" {
				advice = linkAdvice(linkPair{Local: i, Remote: i, Kind: linkDirect})
			}
		}
	}
	switch {
	case len(rdma) > 0:
		r.ok("Direct cable", strings.Join(rdma, ", "))
	case len(tb) > 0:
		r.ok("Direct cable", "Thunderbolt, TCP (no RDMA): "+strings.Join(tb, ", "))
		if advice != "" {
			r.explain(advice+".", "")
		}
	default:
		r.warn("Direct cable", "not found",
			"No Thunderbolt or RDMA port has an IPv4 address; a worker on the local network needs --allow-lan.", "")
	}
}

// describeWorker is the line 'add' prints about the worker, e.g.
// "air: macOS 27.2.1 arm64, Apple M1 (Metal), 8 GB memory (5 GB free)".
func describeWorker(name string, f *hostFacts) string {
	system := "Linux " + f.OSVersion
	if f.OS == "darwin" {
		system = "macOS " + f.OSVersion
	}
	accel := "no GPU (CPU only)"
	if f.Backend != "" {
		accel = f.GPU + " (" + f.Backend
		if f.Driver != "" {
			accel += ", driver " + f.Driver
		}
		if f.CUDA != "" {
			accel += ", CUDA " + f.CUDA
		}
		accel += ")"
	}
	return fmt.Sprintf("%s: %s %s, %s, %s memory (%s free)", name, system, f.Arch, accel, humanBytes(f.MemTotal), humanBytes(f.MemAvail))
}

// dockerGPUFlags gives the worker container its accelerator by backend.
func dockerGPUFlags(backend string) []string {
	switch backend {
	case "CUDA":
		return []string{"--gpus", "all"}
	case "ROCm":
		return []string{"--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video", "--group-add", "render"}
	case "Vulkan":
		return []string{"--device", "/dev/dri"}
	}
	return nil
}

type splitResult struct {
	model         string
	load          time.Duration
	local, remote uint64
	answer        string
}

// splitTest loads a small model forced across both machines and checks that
// part of it sits on the worker.
func splitTest(ctx context.Context, a *apiClient, model string) (*splitResult, error) {
	if model == "" {
		var err error
		model, err = smallestIdleModel(ctx, a)
		if err != nil {
			return nil, err
		}
	}
	step("Test: loading %s split across both machines", model)

	split := true
	var resp api.GenerateResponse
	req := map[string]any{
		"model":      model,
		"prompt":     "Reply with the single word OK.",
		"stream":     false,
		"think":      false,
		"keep_alive": "2m",
		// a small context keeps the test small on servers without a context
		// limit, where even an 8B model would take its full trained context
		"options": map[string]any{"cluster_split": split, "num_predict": 16, "num_ctx": 4096, "temperature": 0},
	}
	if err := a.do(ctx, http.MethodPost, "/api/generate", req, &resp); err != nil {
		return nil, err
	}
	res := &splitResult{model: model, load: resp.LoadDuration, answer: strings.TrimSpace(resp.Response)}

	st, err := a.status(ctx)
	if err != nil {
		return nil, err
	}
	for _, l := range st.Loaded {
		if !sameModel(l.Model, model) {
			continue
		}
		for _, d := range l.Devices {
			if d.Remote {
				res.remote += d.Size
			} else {
				res.local += d.Size
			}
		}
	}
	_ = a.do(ctx, http.MethodPost, "/api/generate", map[string]any{"model": model, "keep_alive": 0}, nil)
	if res.remote == 0 {
		return res, fmt.Errorf("%s loaded, but nothing was placed on the worker; check 'ollama cluster doctor' and the Ollama log", model)
	}
	return res, nil
}

func sameModel(a, b string) bool {
	norm := func(s string) string {
		if !strings.Contains(s, ":") {
			s += ":latest"
		}
		return s
	}
	return norm(a) == norm(b) || strings.HasSuffix(norm(a), "/"+norm(b))
}

// smallestIdleModel picks the smallest generative model that is not loaded,
// so the test does not reload a model other applications are using.
func smallestIdleModel(ctx context.Context, a *apiClient) (string, error) {
	var tags api.ListResponse
	if err := a.do(ctx, http.MethodGet, "/api/tags", nil, &tags); err != nil {
		return "", err
	}
	var ps api.ProcessResponse
	_ = a.do(ctx, http.MethodGet, "/api/ps", nil, &ps)
	loaded := map[string]bool{}
	for _, p := range ps.Models {
		loaded[p.Name] = true
	}

	models := slices.DeleteFunc(tags.Models, func(m api.ListModelResponse) bool {
		n := strings.ToLower(m.Name)
		return loaded[m.Name] || m.Size == 0 || m.RemoteModel != "" ||
			strings.Contains(n, "embed") || strings.Contains(n, "rerank") || strings.Contains(n, "whisper")
	})
	if len(models) == 0 {
		return "", errors.New("no idle local model for the test; pass --test-model or --no-test")
	}
	sort.Slice(models, func(i, j int) bool { return models[i].Size < models[j].Size })
	return models[0].Name, nil
}

func shellQuote(s string) string {
	if s != "" && !strings.ContainsAny(s, " \t\n'\"\\$`!*?[]{}()<>|&;#~") {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// --- remove -----------------------------------------------------------------

func removeCmd() *cobra.Command {
	var yes bool
	cmd := &cobra.Command{
		Use:   "remove",
		Short: "Detach the second machine and restore Ollama as it was before 'add'",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			m, err := detectMain(ctx, cmd)
			if err != nil {
				return err
			}
			st, err := loadState()
			if err != nil {
				return err
			}
			cfg := m.config()

			fmt.Println("This will:")
			for _, w := range cfg.Workers {
				fmt.Printf("  - stop and remove the worker on %s and its firewall rule\n", w.Label())
			}
			if st.Backup != "" && m.container != nil {
				fmt.Printf("  - recreate the Ollama container %q from %s (image %s); Ollama stops for a few seconds\n", st.Container, st.Backup, st.OriginalImage)
			}
			if len(cfg.Workers) == 0 && st.Backup == "" {
				fmt.Println("  nothing: no worker is configured and no container backup exists")
				return nil
			}
			if !yes && !confirm("Continue?", false) {
				return errors.New("nothing was changed")
			}

			for _, w := range cfg.Workers {
				if w.SSH == "" {
					step("Worker %s has no SSH target; remove it there by hand", w.Label())
					continue
				}
				rm := remote{target: w.SSH}
				script := fmt.Sprintf("docker rm -f %s >/dev/null 2>&1\n%s\ntrue", workerContainer, stopNativeWorkerScript(w.System()))
				if _, err := rm.run(ctx, script); err != nil {
					fmt.Printf("  WARNING: could not remove the worker on %s: %v\n", w.Label(), err)
				} else {
					step("Worker on %s removed", w.Label())
				}
				removeFirewall(ctx, rm, w)
			}

			if m.status != nil && len(cfg.Workers) > 0 {
				cfg.Workers = nil
				if err := m.api.saveConfig(ctx, cfg); err != nil {
					fmt.Printf("  WARNING: could not update the cluster configuration: %v\n", err)
				} else {
					step("Workers removed from the cluster configuration")
				}
			}

			if st.Backup != "" && m.container != nil {
				orig, err := loadBackup(st.Backup)
				if err != nil {
					return err
				}
				cur, err := inspectContainer(ctx, st.Container)
				if err != nil {
					return err
				}
				spec := specFromContainer(ctx, orig)
				if err := recreate(ctx, spec, specFromContainer(ctx, cur), cur.Image); err != nil {
					return err
				}
				if err := m.api.waitReady(ctx, 120*time.Second); err != nil {
					return err
				}
				step("Ollama container restored (image %s)", orig.Config.Image)
				_ = os.Remove(stateDir() + "/state.json")
			}

			v, err := m.api.version(ctx)
			if err != nil {
				return err
			}
			if st2, err := m.api.status(ctx); err == nil {
				for _, d := range st2.Devices {
					if d.Remote {
						return fmt.Errorf("Ollama %s still sees worker device %s", v, d.Name)
					}
				}
			}
			fmt.Printf("Done. Ollama %s answers and uses this machine only.\n", v)
			return nil
		},
	}
	cmd.Flags().BoolVarP(&yes, "yes", "y", false, "do not ask for confirmation")
	return cmd
}

// --- upgrade ----------------------------------------------------------------

func upgradeCmd() *cobra.Command {
	var image string
	var yes bool
	var pkg string
	cmd := &cobra.Command{
		Use:   "upgrade",
		Short: "Bring Ollama and the workers to one build after an update",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			m, err := detectMain(ctx, cmd)
			if err != nil {
				return err
			}

			if m.container != nil {
				img := image
				if img == "" {
					img = m.container.Config.Image
				}
				if !imageHasCluster(ctx, img) {
					return fmt.Errorf("Ollama runs %s, an image without cluster support (an update replaced the cluster build?). Run 'ollama cluster upgrade --image <cluster image>'; %s", img, clusterImageHint)
				}
				changed, err := updateMainContainer(ctx, m, img, addOptions{yes: yes, keepNetwork: true})
				if err != nil {
					return err
				}
				if changed {
					if err := m.api.waitReady(ctx, 120*time.Second); err != nil {
						return err
					}
					if m, err = detectMain(ctx, cmd); err != nil {
						return err
					}
					step("Ollama restarted on %s", img)
				} else {
					step("Ollama already runs the current build of %s", img)
				}
			}
			if m.status == nil {
				return m.statusErr
			}
			cfg := m.config()
			if len(cfg.Workers) == 0 {
				fmt.Println("Done. No worker is configured, so only Ollama was checked.")
				return nil
			}

			for i, w := range cfg.Workers {
				if w.SSH == "" {
					if c := cluster.CheckWorker(ctx, w); !c.Usable {
						return fmt.Errorf("worker %s has no SSH target and does not match: %s", w.Label(), c.Problem)
					}
					continue
				}
				rm := remote{target: w.SSH}
				switch {
				case w.Mode == "docker" && m.container != nil:
					facts, err := collectWorkerFacts(ctx, rm)
					if err != nil {
						return err
					}
					// installDockerWorker skips a worker already on this image
					cfg.Workers[i].Image = m.container.Config.Image
					if err := installDockerWorker(ctx, rm, m, w, m.container.Config.Image, facts, false); err != nil {
						return err
					}
				case cluster.CheckWorker(ctx, w).Usable:
					step("Worker %s already matches", w.Label())
					continue
				default:
					facts, err := collectWorkerFacts(ctx, rm)
					if err != nil {
						return err
					}
					// workers added before macOS support carry no OS
					if w.OS == "" {
						w.OS, w.Arch = facts.OS, facts.Arch
						cfg.Workers[i].OS, cfg.Workers[i].Arch = facts.OS, facts.Arch
					}
					img := ""
					if m.container != nil {
						img = m.container.Config.Image
					}
					if err := installNativeWorker(ctx, rm, m, img, w, false, pkg, facts); err != nil {
						return err
					}
				}
				if _, err := waitWorker(ctx, w, 120*time.Second); err != nil {
					return err
				}
				c := cluster.CheckWorker(ctx, w)
				if !c.Usable {
					return fmt.Errorf("worker %s still does not match: %s", w.Label(), c.Problem)
				}
				step("Worker %s on Ollama %s, llama.cpp %s", w.Label(), c.Status.Version, c.Status.LlamaCpp)
				// a rule from a version with one RPC server leaves the
				// ports of the extra slots open
				ensureFirewall(ctx, rm, w)
			}
			if err := m.api.saveConfig(ctx, cfg); err != nil {
				return err
			}
			fmt.Println("Done. Ollama and the workers run one build.")
			return nil
		},
	}
	cmd.Flags().StringVar(&image, "image", "", "switch Ollama to this cluster image")
	cmd.Flags().BoolVarP(&yes, "yes", "y", false, "do not ask before restarting Ollama")
	cmd.Flags().StringVar(&pkg, "package", "", "ollama-cluster build for native workers of another OS or architecture, a directory or .tgz with bin/ollama and lib/ollama")
	return cmd
}
