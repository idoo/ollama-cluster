// Package worker runs the cluster worker: the ggml RPC servers from Ollama's
// own llama.cpp build plus a small status server that tells the main Ollama
// which build the worker runs, how much memory it has and which RPC servers
// are free. An RPC server serves one model at a time, so the worker runs one
// per model (a slot): the first one always, the others on request from the
// main Ollama, up to MaxSlots.
package worker

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/version"
)

// Options configure a worker.
type Options struct {
	// Addrs are the addresses to listen on, one per route to the main
	// Ollama, best first: the cable before the local network.
	Addrs []string

	// AutoCable also serves on the self-assigned addresses of this machine
	// (cluster.SelfAssignedAddrs) while they are there: a USB-C cable to the
	// main Mac, whose addresses change when it is plugged in again. With it
	// Addrs may be empty.
	AutoCable bool

	RPCPort    int
	StatusPort int

	// Cache enables the RPC server tensor cache (-c), which can shorten
	// repeated loads of the same model.
	Cache bool

	// Threads is the CPU thread count passed to the RPC server (0 = default).
	Threads int

	// MaxSlots is how many RPC servers run at most (0 = default).
	MaxSlots int

	// SlotIdle is how long a released extra RPC server is kept (0 = default).
	SlotIdle time.Duration

	// BlobDir is where the model files of runners are kept, by digest
	// (default <user cache dir>/ollama-cluster/blobs).
	BlobDir string

	// BlobKeepFree is the disk space the blob cache leaves free, evicting
	// unused blobs to stay above it (0 = default, 10 GiB).
	BlobKeepFree uint64

	// MaxRunners is how many llama-servers the worker runs at once for the
	// main Ollama (0 = default, 4).
	MaxRunners int
}

// Worker supervises the RPC server processes.
type Worker struct {
	opts  Options
	ports []int

	mu     sync.Mutex
	status cluster.WorkerStatus
	// slots are the RPC servers that run or start, ordered by index; the
	// first one is always there.
	slots []*slot

	// run runs the RPC server of a slot until it exits or ctx ends; sockets
	// reports whether a port listens and how many clients it has;
	// localAddrs lists the addresses of the interfaces of this machine that
	// have a link;
	// devices lists the devices the RPC server serves. Tests replace them.
	run        func(ctx context.Context, s *slot) error
	sockets    func(port int) (listening bool, clients int)
	localAddrs func() []string
	devices    func(ctx context.Context) ([]cluster.RemoteDevice, error)
	now        func() time.Time

	// selfAssigned lists the self-assigned addresses of this machine now,
	// asked at every poll with AutoCable: they change when the cable is
	// plugged in again. listen opens a status listener. Tests replace them.
	selfAssigned func() []string
	listen       func(network, address string) (net.Listener, error)

	// poll is how often the worker looks for addresses that came or went
	// with a cable or a network; goneGrace is how long the address of a slot
	// may be missing before the worker gives up the model on it.
	poll      time.Duration
	goneGrace time.Duration

	// blobs holds the model files of runners; runners are the llama-servers
	// this worker runs itself, by id, guarded by mu; runnerSeq numbers them.
	blobs     *blobCache
	runners   map[string]*runner
	runnerSeq int
	// runLlama runs a llama-server until it exits or ctx ends; tests
	// replace it. runnerTransport reaches the runners on 127.0.0.1.
	runLlama        func(ctx context.Context, p *runnerProc) error
	runnerTransport http.RoundTripper

	// procCommand gives the command line of a process, llamaExe the path of
	// the bundled llama-server and killProc kills a process: they find and
	// end the runners a killed worker left. Tests replace them. pidMu
	// orders the writes of the pid file.
	procCommand func(pid int) (string, bool)
	llamaExe    func() (string, error)
	killProc    func(pid int) error
	pidMu       sync.Mutex

	// children are the processes the worker started (startChild); once
	// stopping is set none starts any more. childStop is how long a
	// stopping child may take before it is killed. rpcExe and portListener
	// find an RPC server a killed worker left on a port. Tests replace
	// them.
	childMu      sync.Mutex
	children     map[*child]struct{}
	stopping     bool
	childStop    time.Duration
	rpcExe       func() (string, error)
	portListener func(port int) (int, bool)
}

// slot is one RPC server.
type slot struct {
	index int
	port  int
	// addr is the address its RPC server listens on; empty while the first
	// slot waits for one.
	addr string

	// link is the transport negotiated with the last client.
	link string
	// reservedUntil keeps the slot for the llama-server that got it until
	// that one connects.
	reservedUntil time.Time
	// idleSince is when an extra slot was first seen without a client.
	idleSince time.Time
	stopping  bool

	// moving is set while its process is stopped to start one on another
	// address; that restart is no failure. moved, when set, gets the exit of
	// the process started for the move, for the acquire that waits for it.
	moving bool
	moved  chan error
	// goneSince is when the address of the slot was first seen missing from
	// this machine (cable unplugged, network off); zero while it is there.
	goneSince time.Time

	// servingSince is when the RPC server printed its transport line, right
	// before it binds the port; zero while it starts or after it exited.
	// accepted and closed count its client connections. They replace
	// /proc/net/tcp where there is none (macOS).
	servingSince     time.Time
	accepted, closed int

	// cancel stops the current process of the slot.
	cancel context.CancelFunc
}

// errNoSlot means every slot serves a model and no more may start.
var errNoSlot = errors.New("all RPC servers of the worker serve a model")

func newWorker(opts Options) *Worker {
	if opts.RPCPort == 0 {
		opts.RPCPort = cluster.DefaultRPCPort
	}
	if opts.StatusPort == 0 {
		opts.StatusPort = cluster.DefaultStatusPort
	}
	if opts.MaxSlots <= 0 {
		opts.MaxSlots = cluster.DefaultMaxSlots
	}
	opts.MaxSlots = min(opts.MaxSlots, cluster.MaxSlotLimit)
	if opts.SlotIdle <= 0 {
		opts.SlotIdle = cluster.DefaultSlotIdle
	}
	if opts.BlobDir == "" {
		// without a cache directory there is no blob directory: the temp
		// directory is shared with every user of the machine
		if dir, err := os.UserCacheDir(); err == nil {
			opts.BlobDir = filepath.Join(dir, "ollama-cluster", "blobs")
		}
	}
	if opts.BlobKeepFree == 0 {
		opts.BlobKeepFree = 10 << 30
	}
	if opts.MaxRunners <= 0 {
		opts.MaxRunners = defaultMaxRunners
	}
	w := &Worker{
		opts:       opts,
		ports:      cluster.SlotPorts(opts.RPCPort, opts.StatusPort, opts.MaxSlots),
		sockets:    rpcSockets,
		localAddrs: cluster.LinkedAddrs,
		devices: func(ctx context.Context) ([]cluster.RemoteDevice, error) {
			return listDevices(ctx, rpcLibDirs())
		},
		now:          time.Now,
		poll:         2 * time.Second,
		goneGrace:    cluster.RouteGoneGrace,
		runners:      map[string]*runner{},
		children:     map[*child]struct{}{},
		childStop:    childStopWait,
		rpcExe:       func() (string, error) { return llm.FindLlamaCppBinary("ggml-rpc-server") },
		portListener: portListener,
		// no response timeout: a generation streams as long as it takes;
		// no compression, so the bytes of llama-server pass as they are.
		// A new connection per request, as the main Ollama uses towards its
		// own llama-server: llama-server closes a connection that sat idle,
		// and a request sent into it just then failed with "EOF" or "server
		// closed idle connection" (5 of 96 requests queued at once).
		runnerTransport: &http.Transport{DisableCompression: true, DisableKeepAlives: true},
		procCommand:     processCommand,
		llamaExe:        func() (string, error) { return llm.FindLlamaCppBinary("llama-server") },
		killProc:        killProcess,
	}
	if opts.BlobDir != "" {
		w.blobs = newBlobCache(opts.BlobDir, opts.BlobKeepFree)
	}
	if runtime.GOOS != "linux" {
		w.sockets = w.outputSockets
	}
	w.run = w.runServer
	w.runLlama = w.runLlamaServer
	w.selfAssigned = cluster.SelfAssignedAddrs
	w.listen = net.Listen
	w.slots = []*slot{{index: 0, port: opts.RPCPort}}
	return w
}

// Run starts the RPC server and the status server and blocks until ctx ends.
func Run(ctx context.Context, opts Options) error {
	if len(opts.Addrs) == 0 && !opts.AutoCable {
		return errors.New("worker address is required (the address of this machine on a route to the main Ollama)")
	}
	for _, a := range opts.Addrs {
		ip := net.ParseIP(a)
		switch {
		case ip == nil:
			return fmt.Errorf("worker address %q is not an IP address", a)
		case ip.IsUnspecified():
			return errors.New("refusing to listen on all interfaces: the RPC server has no authentication, use the addresses of the routes to the main Ollama")
		case ip.IsMulticast():
			return fmt.Errorf("worker address %s is a multicast address, not an address of this machine", a)
		}
	}

	// The signals that ask the worker to stop end ctx instead of the
	// process, so the children are stopped below; before, SIGTERM ended
	// the worker at once and left its RPC server running.
	ctx, stopSignals := signalContext(ctx)
	defer stopSignals()
	ctx, cancel := context.WithCancel(ctx)

	hostname, _ := os.Hostname()
	w := newWorker(opts)
	// however Run ends, no RPC server and no runner outlives it
	defer func() {
		cancel()
		slog.Info("cluster worker stopping")
		w.stopRunners()
		w.stopChildren()
	}()
	w.status = cluster.WorkerStatus{
		Hostname:  hostname,
		Version:   version.Version,
		LlamaCpp:  cluster.LlamaCppVersion,
		StartedAt: time.Now(),
	}

	if w.blobs == nil {
		slog.Warn("native runners are off: "+noBlobDir, "error", "the user cache directory is unknown")
	}
	w.killLeftoverRunners()
	w.stopLeftoverRPC()

	srv := &http.Server{Handler: w.handler(), ReadHeaderTimeout: 5 * time.Second}
	listeners := map[string]net.Listener{}
	if err := w.syncListeners(srv, listeners, w.usableAddrs()); err != nil {
		for _, ln := range listeners {
			_ = ln.Close()
		}
		return fmt.Errorf("status server: %w", err)
	}
	go func() {
		<-ctx.Done()
		_ = srv.Close()
	}()

	slog.Info("cluster worker starting", "version", version.Version, "llama_cpp", cluster.LlamaCppVersion,
		"addrs", strings.Join(w.opts.Addrs, ","), "auto_cable", w.opts.AutoCable, "rpc_port", w.opts.RPCPort, "status_port", w.opts.StatusPort,
		"max_slots", w.opts.MaxSlots, "slot_idle", w.opts.SlotIdle, "max_runners", w.opts.MaxRunners, "blob_dir", w.opts.BlobDir)
	go w.listenLoop(ctx, srv, listeners)
	go w.reapLoop(ctx)
	go w.runnerLoop(ctx)
	return w.supervise(ctx)
}

// selfAssignedNet is the only network an address that is not in Addrs may be
// in: the worker never listens anywhere else.
var _, selfAssignedNet, _ = net.ParseCIDR(cluster.SelfAssignedNet)

// cableAddrs are the self-assigned addresses this machine has now, sorted;
// none without AutoCable. An address that is also in Addrs is left to Addrs.
func (w *Worker) cableAddrs() []string {
	if !w.opts.AutoCable {
		return nil
	}
	var addrs []string
	for _, a := range w.selfAssigned() {
		ip := net.ParseIP(a).To4()
		if ip == nil || !selfAssignedNet.Contains(ip) {
			continue
		}
		a = ip.String()
		fixed := slices.ContainsFunc(w.opts.Addrs, func(f string) bool { return ip.Equal(net.ParseIP(f)) })
		if !fixed && !slices.Contains(addrs, a) {
			addrs = append(addrs, a)
		}
	}
	slices.Sort(addrs)
	return addrs
}

// usableAddrs are the addresses the worker may serve on now, best first:
// those of Addrs that are on an interface of this machine that has a link (a
// cable address only while the cable is plugged), then, with AutoCable, the
// self-assigned ones. Nothing listens on an address outside this list.
func (w *Worker) usableAddrs() []string {
	local := w.localAddrs()
	var use []string
	for _, a := range w.opts.Addrs {
		want := net.ParseIP(a)
		for _, l := range local {
			if want.Equal(net.ParseIP(l)) {
				use = append(use, a)
				break
			}
		}
	}
	return append(use, w.cableAddrs()...)
}

// presentAddrs is usableAddrs as a set.
func (w *Worker) presentAddrs() map[string]bool {
	return addrSet(w.usableAddrs())
}

func addrSet(addrs []string) map[string]bool {
	set := make(map[string]bool, len(addrs))
	for _, a := range addrs {
		set[a] = true
	}
	return set
}

// bestAddr is the first of the usable addresses, or "".
func bestAddr(use []string) string {
	if len(use) == 0 {
		return ""
	}
	return use[0]
}

// noRoute says why the first RPC server waits.
func (w *Worker) noRoute() string {
	switch {
	case len(w.opts.Addrs) == 0:
		return "no route is up: this machine has no self-assigned address on a wired interface (cable unplugged?)"
	case w.opts.AutoCable:
		return fmt.Sprintf("no route is up: none of %s is assigned to an interface of this machine and it has no self-assigned address on a wired interface (cable unplugged?)", strings.Join(w.opts.Addrs, ", "))
	}
	return fmt.Sprintf("no route is up: none of %s is assigned to an interface of this machine (cable unplugged?)", strings.Join(w.opts.Addrs, ", "))
}

// syncListeners keeps one status listener on every usable address, closing
// those whose address went away (a self-assigned one does not come back: the
// next plug gives another), and records them in the status. It returns the
// errors of listeners that could not be opened.
func (w *Worker) syncListeners(srv *http.Server, listeners map[string]net.Listener, use []string) error {
	var errs []error
	for _, a := range use {
		if listeners[a] != nil {
			continue
		}
		ln, err := w.listen("tcp", net.JoinHostPort(a, strconv.Itoa(w.opts.StatusPort)))
		if err != nil {
			errs = append(errs, err)
			continue
		}
		listeners[a] = ln
		slog.Info("status server listening", "addr", ln.Addr().String())
		go func() {
			// closing the listener of an address that went away ends Serve too
			if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) && !errors.Is(err, net.ErrClosed) {
				slog.Error("status server stopped", "addr", a, "error", err)
			}
		}()
	}
	for a, ln := range listeners {
		if !slices.Contains(use, a) {
			_ = ln.Close()
			delete(listeners, a)
			slog.Info("route address went away, status server no longer listens there", "addr", a)
		}
	}
	addrs := make([]string, 0, len(listeners))
	for _, a := range use {
		if listeners[a] != nil {
			addrs = append(addrs, a)
		}
	}
	w.mu.Lock()
	w.status.Addrs = addrs
	w.mu.Unlock()
	return errors.Join(errs...)
}

// listenLoop follows the addresses of this machine as cables are plugged and
// networks come and go: the status server listens on those that are up, and
// an idle first RPC server moves to the best one.
func (w *Worker) listenLoop(ctx context.Context, srv *http.Server, listeners map[string]net.Listener) {
	t := time.NewTicker(w.poll)
	defer t.Stop()
	lastErr := ""
	for {
		select {
		case <-ctx.Done():
			for _, ln := range listeners {
				_ = ln.Close()
			}
			return
		case <-t.C:
		}
		use := w.usableAddrs()
		switch err := w.syncListeners(srv, listeners, use); {
		case err == nil:
			lastErr = ""
		case err.Error() != lastErr:
			lastErr = err.Error()
			slog.Warn("status server cannot listen", "error", err)
		}
		w.rehome(addrSet(use))
	}
}

// rehome gives up the models whose route is gone. A slot whose address has
// been missing for the grace lost the connection to its llama-server for
// good (the main Ollama cannot even close it), so its process stops and
// frees the memory of that model: the first slot starts again on the best
// present address, an extra slot ends. An idle RPC server is left alone
// wherever it listens: the next model moves it to the route it comes in on
// (acquire), and moving it earlier would only leave the worker without a
// running server for a moment, right when a model may ask for it.
func (w *Worker) rehome(present map[string]bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	now := w.now()
	for _, s := range w.slots {
		if s.cancel == nil || s.moving || s.stopping || s.addr == "" {
			continue
		}
		switch {
		case present[s.addr]:
			s.goneSince = time.Time{}
			continue
		case s.goneSince.IsZero():
			s.goneSince = now
			continue
		case now.Sub(s.goneSince) < w.goneGrace:
			continue
		}
		if st := w.slotState(s, now); st.Clients == 0 {
			continue
		}
		slog.Info("giving up the model of an rpc server, its route is gone", "slot", s.index, "addr", s.addr)
		s.goneSince = time.Time{}
		if s.index > 0 {
			s.stopping = true
		} else {
			// supervise starts it again on the best present address
			s.moving = true
		}
		s.cancel()
	}
}

// supervise keeps the first RPC server running on the best present address,
// restarting it with backoff when it fails. While no address is present it
// waits; a restart that moves it to another address is no failure.
func (w *Worker) supervise(ctx context.Context) error {
	w.mu.Lock()
	s := w.slots[0]
	w.mu.Unlock()
	backoff := 2 * time.Second
	// report gets the exit of the process started for an acquire's move
	var report chan error
	moved := false
	for {
		use := w.usableAddrs()
		w.mu.Lock()
		switch {
		case s.moved != nil:
			// an acquire set the address and waits for the process
			report, s.moved = s.moved, nil
		default:
			s.addr = bestAddr(use)
		}
		if s.addr == "" {
			w.status.LastError = w.noRoute()
			w.mu.Unlock()
			select {
			case <-ctx.Done():
				return nil
			case <-time.After(w.poll):
			}
			continue
		}
		pctx, cancel := context.WithCancel(ctx)
		s.cancel = cancel
		w.mu.Unlock()

		started := time.Now()
		// a move keeps the devices; listing them again only delays the model
		err := w.runOnce(pctx, s, !moved)
		cancel()
		if report != nil {
			report <- err
			report = nil
		}
		if ctx.Err() != nil {
			return nil
		}

		w.mu.Lock()
		s.cancel = nil
		moved = s.moving
		s.moving = false
		if !moved {
			w.status.Restarts++
			if err != nil {
				w.status.LastError = err.Error()
			}
		}
		w.mu.Unlock()
		if moved {
			continue
		}

		if time.Since(started) > time.Minute {
			backoff = 2 * time.Second
		}
		slog.Warn("rpc server exited, restarting", "error", err, "in", backoff)
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, 30*time.Second)
	}
}

// runOnce lists the devices, unless list is false, and runs the first RPC
// server until it exits.
func (w *Worker) runOnce(ctx context.Context, s *slot, list bool) error {
	if list {
		devices, err := w.devices(ctx)
		if err != nil {
			return err
		}
		if len(devices) == 0 {
			// llama-server --list-devices never prints the CPU, while
			// ggml-rpc-server serves it when no accelerator exists: a CPU-only
			// worker lends its system memory
			total, avail, ok := cluster.SystemMemory()
			if !ok {
				return errors.New("llama-server --list-devices found no GPU and the system memory cannot be read here; check the GPU driver, and in a container the GPU devices passed to it")
			}
			devices = []cluster.RemoteDevice{{Name: "CPU", Description: fmt.Sprintf("CPU, %d threads", runtime.NumCPU()), TotalMemory: total, FreeMemory: avail}}
		}
		markIntegrated(devices)
		w.mu.Lock()
		w.status.Devices = devices
		w.mu.Unlock()
	}
	return w.run(ctx, s)
}

func rpcLibDirs() []string {
	libDirs := []string{ml.LibOllamaPath}
	if dir := gpuLibDir(); dir != "" {
		libDirs = append(libDirs, dir)
	}
	return libDirs
}

// runServer runs the RPC server of a slot until it exits or ctx ends.
func (w *Worker) runServer(ctx context.Context, s *slot) error {
	exe, err := llm.FindLlamaCppBinary("ggml-rpc-server")
	if err != nil {
		return fmt.Errorf("this Ollama build has no RPC worker: %w", err)
	}
	libDirs := rpcLibDirs()

	w.mu.Lock()
	addr := s.addr
	w.mu.Unlock()
	args := []string{"-H", addr, "-p", strconv.Itoa(s.port)}
	if w.opts.Cache {
		args = append(args, "-c")
	}
	if w.opts.Threads > 0 {
		args = append(args, "-t", strconv.Itoa(w.opts.Threads))
	}

	// The RPC server prints with printf; line buffering keeps its log and
	// transport line timely when stdout is a pipe. Not on macOS: GNU stdbuf
	// there injects a library with DYLD_INSERT_LIBRARIES, which a signed
	// hardened-runtime server refuses, and the lines we parse go to stderr,
	// which is unbuffered anyway.
	name, cmdArgs := exe, args
	if runtime.GOOS != "darwin" {
		if stdbuf, err := exec.LookPath("stdbuf"); err == nil {
			name, cmdArgs = stdbuf, append([]string{"-oL", exe}, args...)
		}
	}
	cmd := exec.CommandContext(ctx, name, cmdArgs...)
	cmd.WaitDelay = 5 * time.Second
	llm.SetupLlamaServerCommandEnv(cmd, exe, libDirs, nil)

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout

	slog.Info("starting rpc server", "slot", s.index, "cmd", cmd.String(), "libs", libDirs)
	c, err := w.startChild(cmd)
	if err != nil {
		return err
	}

	lastLine := w.readOutput(stdout, s)
	err = w.waitChild(c)
	if err == nil {
		err = errors.New("rpc server exited")
	}
	if lastLine != "" {
		err = fmt.Errorf("%w: %s", err, lastLine)
	}
	return err
}

// readOutput forwards the RPC server output of a slot to the log and records
// the transport it reports. It returns the last non-empty line.
func (w *Worker) readOutput(r io.Reader, s *slot) (lastLine string) {
	prefix := ""
	if s.index > 0 {
		prefix = fmt.Sprintf("[slot %d] ", s.index)
	}
	var link linkState
	scanner := bufio.NewScanner(r)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.TrimSpace(line) != "" {
			lastLine = strings.TrimSpace(line)
		}
		fmt.Fprintln(os.Stderr, prefix+line)

		if key, value, ok := strings.Cut(line, ":"); ok && strings.TrimSpace(key) == "transport" {
			w.mu.Lock()
			w.status.Transport = strings.TrimSpace(value)
			s.servingSince = w.now()
			w.mu.Unlock()
		}
		switch strings.TrimSpace(line) {
		case "Accepted client connection":
			w.mu.Lock()
			s.accepted++
			w.mu.Unlock()
		case "Client connection closed":
			w.mu.Lock()
			s.closed++
			w.mu.Unlock()
		}
		if link.update(line) {
			w.mu.Lock()
			s.link = link.label
			if s.index == 0 {
				w.status.Link = link.label
			}
			w.mu.Unlock()
		}
	}
	// the output ends when the server exits
	w.mu.Lock()
	s.servingSince = time.Time{}
	s.accepted, s.closed = 0, 0
	w.mu.Unlock()
	return lastLine
}

// rdmaProbed matches the RPC server line printed when a client offers RDMA,
// from the Linux verbs transport or the Apple Thunderbolt one:
//
//	RDMA probed: dev=rocep1s0f0 gid=3 RoCEv2 qpn=4812 inline=316
//	RDMA(Apple/UC) probed: dev=rdma_en2 port=1 gid=1 qpn=37 lid=0 mtu=4096 ring=32 x 64 KiB
var rdmaProbed = regexp.MustCompile(`^RDMA(\(Apple/UC\))? probed: dev=(\S+)(?: port=\d+)? gid=\d+\s*(\S*)\s+qpn=`)

// rdmaActivated matches the line printed when the connection switched to RDMA:
//
//	RDMA activated: qpn=4812->4927 mtu=1024 rx_depth=24
//	RDMA(Apple/UC) activated: qpn=37->41 mtu=4096 rx_depth=32
var rdmaActivated = regexp.MustCompile(`^RDMA(?:\(Apple/UC\))? activated: .*\bmtu=(\d+)`)

// linkState follows the per-connection transport negotiation in the RPC
// server output. A connection starts on TCP and moves to RDMA only when the
// server prints "RDMA activated".
type linkState struct {
	dev, mode string
	label     string
}

// update reads one output line and reports whether the label changed.
func (l *linkState) update(line string) bool {
	line = strings.TrimSpace(line)
	before := l.label
	switch {
	case line == "Accepted client connection":
		l.dev, l.mode = "", ""
		l.label = "TCP"
	case rdmaProbed.MatchString(line):
		m := rdmaProbed.FindStringSubmatch(line)
		l.dev, l.mode = m[2], m[3]
		if m[1] != "" {
			l.mode = "Thunderbolt"
		}
	case rdmaActivated.MatchString(line):
		m := rdmaActivated.FindStringSubmatch(line)
		parts := []string{}
		if l.mode != "" {
			parts = append(parts, l.mode)
		}
		if l.dev != "" {
			parts = append(parts, l.dev)
		}
		parts = append(parts, "MTU "+m[1])
		l.label = "RDMA (" + strings.Join(parts, ", ") + ")"
	case strings.HasPrefix(line, "RDMA activate failed"):
		l.label = "TCP (RDMA activation failed)"
	case strings.Contains(line, "peer does not support RDMA"):
		l.label = "TCP (peer without RDMA)"
	}
	return l.label != before
}

// deviceLine matches llama-server --list-devices output:
//
//	CUDA0: NVIDIA GB10 (122502 MiB, 117431 MiB free)
var deviceLine = regexp.MustCompile(`^\s+(\S+):\s+(.+?)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB\s+free\)`)

// listDevices asks llama-server from the same build which devices the
// backends see; the RPC server exposes the same non-CPU devices. The CPU is
// never listed (see runOnce).
func listDevices(ctx context.Context, libDirs []string) ([]cluster.RemoteDevice, error) {
	exe, err := llm.FindLlamaServer()
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, exe, "--list-devices", "--offline")
	llm.SetupLlamaServerCommandEnv(cmd, exe, libDirs, nil)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("listing devices: %w: %s", err, lastNonEmpty(string(out)))
	}
	return parseDevices(string(out)), nil
}

func parseDevices(out string) []cluster.RemoteDevice {
	var devices []cluster.RemoteDevice
	for _, line := range strings.Split(out, "\n") {
		m := deviceLine.FindStringSubmatch(line)
		if m == nil || strings.HasPrefix(m[1], "BLAS") || strings.HasPrefix(m[1], "CPU") {
			continue
		}
		total, _ := strconv.ParseUint(m[3], 10, 64)
		free, _ := strconv.ParseUint(m[4], 10, 64)
		if total == 0 {
			continue
		}
		devices = append(devices, cluster.RemoteDevice{
			Name:        m[1],
			Description: m[2],
			TotalMemory: total << 20,
			FreeMemory:  free << 20,
		})
	}
	return devices
}

func lastNonEmpty(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	return strings.TrimSpace(lines[len(lines)-1])
}

// markIntegrated flags devices whose memory is the system memory (GB10,
// Apple silicon and other unified-memory GPUs, and a CPU device). Their free
// memory is read live from the system. Metal reports only its working set
// (about 70 % of the RAM), so it is recognised by name.
func markIntegrated(devices []cluster.RemoteDevice) {
	total, _, ok := cluster.SystemMemory()
	for i := range devices {
		d := devices[i].TotalMemory
		switch {
		case runtime.GOOS == "darwin" && strings.HasPrefix(devices[i].Name, "MTL"):
			devices[i].Integrated = true
		case strings.HasPrefix(devices[i].Name, "CPU"):
			devices[i].Integrated = true
		case ok && d > total*85/100 && d < total*115/100:
			devices[i].Integrated = true
		}
	}
}

func (w *Worker) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/status", func(rw http.ResponseWriter, r *http.Request) {
		rw.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(rw).Encode(w.snapshot())
	})
	mux.HandleFunc("POST /v1/slots/acquire", func(rw http.ResponseWriter, r *http.Request) {
		addr, err := w.requestAddr(r)
		if err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
		lease, err := w.acquire(r.Context(), addr)
		switch {
		case errors.Is(err, errNoSlot):
			http.Error(rw, err.Error(), http.StatusConflict)
			return
		case err != nil:
			http.Error(rw, err.Error(), http.StatusServiceUnavailable)
			return
		}
		rw.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(rw).Encode(lease)
	})
	mux.HandleFunc("POST /v1/slots/release", func(rw http.ResponseWriter, r *http.Request) {
		var req cluster.SlotRelease
		if err := json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&req); err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
		w.release(req.Endpoint)
		rw.WriteHeader(http.StatusNoContent)
	})
	w.runnerRoutes(mux)
	return hostGuard(mux)
}

// requestAddr returns the address of Addrs a request came in on: the RPC
// server it gets listens on the same route.
func (w *Worker) requestAddr(r *http.Request) (string, error) {
	local, _ := r.Context().Value(http.LocalAddrContextKey).(net.Addr)
	if local == nil {
		return "", errors.New("the address the request came in on is unknown")
	}
	host, _, err := net.SplitHostPort(local.String())
	if err != nil {
		return "", err
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return "", fmt.Errorf("the request came in on %s, which is not an IP address", host)
	}
	for _, a := range w.opts.Addrs {
		if ip.Equal(net.ParseIP(a)) {
			return a, nil
		}
	}
	// a self-assigned address counts only while this machine has it
	cable := w.cableAddrs()
	if slices.Contains(cable, ip.String()) {
		return ip.String(), nil
	}
	routes := strings.Join(append(slices.Clone(w.opts.Addrs), cable...), ", ")
	if routes == "" {
		routes = "it has no self-assigned address now"
	}
	return "", fmt.Errorf("the request came in on %s, which is not a route address of this worker (%s)", host, routes)
}

// endpoint is the RPC host:port of the slot, or "" while it has no address.
// w.mu must be held.
func (s *slot) endpoint() string {
	if s.addr == "" {
		return ""
	}
	return net.JoinHostPort(s.addr, strconv.Itoa(s.port))
}

// slotState checks the sockets of a slot and settles its reservation, which
// ends when its llama-server connects or the reservation runs out. w.mu must
// be held.
func (w *Worker) slotState(s *slot, now time.Time) cluster.SlotStatus {
	listening, clients := w.sockets(s.port)
	if clients > 0 || now.After(s.reservedUntil) {
		s.reservedUntil = time.Time{}
	}
	st := cluster.SlotStatus{
		Index:    s.index,
		Endpoint: s.endpoint(),
		Running:  listening && !s.stopping && !s.moving,
		Clients:  clients,
		Reserved: !s.reservedUntil.IsZero(),
		Link:     s.link,
	}
	if s.index > 0 && clients == 0 {
		st.IdleSince = s.idleSince
	}
	return st
}

// acquire reserves a free RPC server listening on addr, the address the
// request came in on, so the main Ollama reaches it over the same route: a
// free one there, else a free one moved there, else a new one while fewer
// than MaxSlots run. A slot with a client or a reservation is never touched.
func (w *Worker) acquire(ctx context.Context, addr string) (cluster.SlotLease, error) {
	w.mu.Lock()
	now := w.now()
	var other *slot
	for _, s := range w.slots {
		if !w.slotState(s, now).Free() {
			continue
		}
		if s.addr == addr {
			s.reservedUntil = now.Add(cluster.SlotLeaseTTL)
			s.idleSince = time.Time{}
			lease := cluster.SlotLease{Index: s.index, Endpoint: s.endpoint()}
			w.mu.Unlock()
			slog.Info("rpc slot reserved", "slot", s.index, "endpoint", lease.Endpoint)
			return lease, nil
		}
		if other == nil && s.cancel != nil {
			other = s
		}
	}

	if s := other; s != nil {
		// its process stops and one starts on addr: supervise does that for
		// the first slot, serveSlot for the others; it stays reserved meanwhile
		slog.Info("moving rpc slot", "slot", s.index, "from", s.addr, "to", addr)
		done := make(chan error, 1)
		s.addr = addr
		s.moving, s.moved = true, done
		s.reservedUntil = now.Add(cluster.SlotStartTimeout + cluster.SlotLeaseTTL)
		s.idleSince = time.Time{}
		s.cancel()
		w.mu.Unlock()
		return w.awaitSlot(ctx, s, done)
	}

	if len(w.slots) >= w.opts.MaxSlots {
		w.mu.Unlock()
		return cluster.SlotLease{}, errNoSlot
	}

	// the lowest unused index; the new slot stays reserved while it starts
	index := 0
	for _, s := range w.slots {
		if s.index == index {
			index++
		}
	}
	sctx, cancel := context.WithCancel(context.Background())
	s := &slot{index: index, port: w.ports[index], addr: addr, reservedUntil: now.Add(cluster.SlotStartTimeout + cluster.SlotLeaseTTL), cancel: cancel}
	w.slots = append(w.slots, s)
	slices.SortFunc(w.slots, func(a, b *slot) int { return a.index - b.index })
	w.mu.Unlock()

	done := make(chan error, 1)
	go w.serveSlot(sctx, s, done)
	slog.Info("starting rpc slot", "slot", index, "addr", addr, "port", s.port)
	return w.awaitSlot(ctx, s, done)
}

// serveSlot runs the RPC server of an extra slot until it is stopped or exits
// on its own; a process stopped for a move is followed by one on the new
// address. report gets the exit of the first process.
func (w *Worker) serveSlot(ctx context.Context, s *slot, report chan error) {
	for {
		err := w.run(ctx, s)
		if report != nil {
			report <- err
		}
		w.mu.Lock()
		s.cancel()
		next := s.moving && !s.stopping
		stopped := s.stopping
		report = s.moved
		s.moving, s.moved = false, nil
		if next {
			ctx, s.cancel = context.WithCancel(context.Background())
		} else {
			w.slots = slices.DeleteFunc(w.slots, func(o *slot) bool { return o == s })
		}
		w.mu.Unlock()
		if !next {
			if !stopped {
				slog.Warn("rpc slot exited", "slot", s.index, "port", s.port, "error", err)
			}
			return
		}
	}
}

// awaitSlot waits until the RPC server of s, started or moved for an
// acquire, listens and reserves it; done gets the exit of that server.
func (w *Worker) awaitSlot(ctx context.Context, s *slot, done chan error) (cluster.SlotLease, error) {
	deadline := time.NewTimer(cluster.SlotStartTimeout)
	defer deadline.Stop()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	for {
		w.mu.Lock()
		listening, _ := w.sockets(s.port)
		// while moving, the old process may still hold the port
		if listening && !s.moving {
			s.reservedUntil = w.now().Add(cluster.SlotLeaseTTL)
			lease := cluster.SlotLease{Index: s.index, Endpoint: s.endpoint()}
			w.mu.Unlock()
			slog.Info("rpc slot reserved", "slot", s.index, "endpoint", lease.Endpoint)
			return lease, nil
		}
		w.mu.Unlock()
		select {
		case err := <-done:
			if err == nil {
				err = errors.New("rpc server exited")
			}
			return cluster.SlotLease{}, fmt.Errorf("starting rpc slot %d: %w", s.index, err)
		case <-deadline.C:
			if s.index > 0 {
				w.mu.Lock()
				s.stopping = true
				s.cancel()
				w.mu.Unlock()
			}
			return cluster.SlotLease{}, fmt.Errorf("rpc slot %d did not listen on port %d within %s", s.index, s.port, cluster.SlotStartTimeout)
		case <-ctx.Done():
			// the slot goes on starting and serves the next request
			return cluster.SlotLease{}, ctx.Err()
		case <-tick.C:
		}
	}
}

// release ends the reservation of the slot at endpoint.
func (w *Worker) release(endpoint string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	for _, s := range w.slots {
		if endpoint != "" && s.endpoint() == endpoint && !s.reservedUntil.IsZero() {
			s.reservedUntil = time.Time{}
			slog.Info("rpc slot released", "slot", s.index, "endpoint", endpoint)
		}
	}
}

// reap stops extra slots that had neither a client nor a reservation for
// the slot idle time. The first slot always runs.
func (w *Worker) reap() {
	w.mu.Lock()
	defer w.mu.Unlock()
	now := w.now()
	for _, s := range w.slots {
		if s.index == 0 || s.stopping {
			continue
		}
		st := w.slotState(s, now)
		switch {
		case st.Clients > 0 || st.Reserved:
			s.idleSince = time.Time{}
		case s.idleSince.IsZero():
			s.idleSince = now
		case now.Sub(s.idleSince) >= w.opts.SlotIdle:
			slog.Info("stopping idle rpc slot", "slot", s.index, "port", s.port, "idle", now.Sub(s.idleSince).Round(time.Second))
			s.stopping = true
			s.cancel()
		}
	}
}

func (w *Worker) reapLoop(ctx context.Context) {
	t := time.NewTicker(15 * time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			w.mu.Lock()
			for _, s := range w.slots {
				s.stopping = true
				if s.cancel != nil {
					s.cancel()
				}
			}
			w.mu.Unlock()
			return
		case <-t.C:
			w.reap()
		}
	}
}

func (w *Worker) snapshot() cluster.WorkerStatus {
	w.mu.Lock()
	st := w.status
	st.Devices = slices.Clone(w.status.Devices)
	st.Addrs = slices.Clone(w.status.Addrs)
	now := w.now()
	st.MaxSlots = w.opts.MaxSlots
	st.FreeSlots = w.opts.MaxSlots - len(w.slots)
	st.Slots = nil
	for _, s := range w.slots {
		ss := w.slotState(s, now)
		if ss.Free() {
			st.FreeSlots++
		}
		if s.index == 0 {
			st.Endpoint = ss.Endpoint
			st.Running = ss.Running
			st.Clients = ss.Clients
		}
		st.Slots = append(st.Slots, ss)
	}
	st.Runners = w.runnerInfos()
	w.mu.Unlock()
	// the whole id is the key to a runner; the status is open to anyone
	// who reaches the port
	for i := range st.Runners {
		st.Runners[i].ID = publicRunnerID(st.Runners[i].ID)
	}
	if w.blobs != nil {
		st.Features = []string{cluster.FeatureRunners, cluster.FeatureSlotSave}
		st.BlobCacheBytes = w.blobs.size()
		st.BlobCacheDir = w.opts.BlobDir
	}

	if st.Running {
		st.LastError = ""
	}
	if _, avail, ok := cluster.SystemMemory(); ok {
		for i := range st.Devices {
			if st.Devices[i].Integrated {
				st.Devices[i].FreeMemory = min(avail, st.Devices[i].TotalMemory)
			}
		}
	}
	refreshDiscreteFree(st.Devices, cluster.DiscreteFree(context.Background()))
	st.GPU = cluster.ReadGPU(context.Background())
	return st
}

// refreshDiscreteFree sets the live free memory of discrete GPUs, matching
// the devices of a backend ("CUDA0", "CUDA1", ...) with the readings of its
// vendor tool by order. A backend whose device count differs keeps the
// startup values.
func refreshDiscreteFree(devices []cluster.RemoteDevice, free map[string][]uint64) {
	for prefix, values := range free {
		var idx []int
		for i, d := range devices {
			if !d.Integrated && strings.HasPrefix(d.Name, prefix) {
				idx = append(idx, i)
			}
		}
		if len(idx) != len(values) {
			continue
		}
		for n, i := range idx {
			devices[i].FreeMemory = min(values[n], devices[i].TotalMemory)
		}
	}
}

// gpuLibraries are the GPU backend directories of a Linux build, in the order
// discovery on the main node prefers them.
var gpuLibraries = []string{"cuda_v13", "cuda_v12", "rocm_v7_2", "rocm_v7_1", "vulkan", "cuda_jetpack6", "cuda_jetpack5"}

// gpuLibDir picks the GPU backend directory the RPC server should load:
// OLLAMA_LLM_LIBRARY if set, else the first present one of gpuLibraries.
// macOS builds link Metal statically and have none.
func gpuLibDir() string {
	if lib := os.Getenv("OLLAMA_LLM_LIBRARY"); lib != "" {
		return filepath.Join(ml.LibOllamaPath, lib)
	}
	for _, name := range gpuLibraries {
		dir := filepath.Join(ml.LibOllamaPath, name)
		if matches, _ := filepath.Glob(filepath.Join(dir, "libggml-*")); len(matches) > 0 {
			return dir
		}
	}
	return ""
}

// listenSettle is how long after its transport line an RPC server counts as
// listening when there is no /proc to look at: it binds the port right after
// printing that line, and exits with "Failed to create server socket" when
// that fails.
const listenSettle = 200 * time.Millisecond

// outputSockets reports the sockets of the slot on port from its own output:
// listening once the server printed its transport line a moment ago and still
// runs, and the clients it accepted and has not closed. An RPC server serves
// one client at a time, so this is exact. w.mu must be held.
func (w *Worker) outputSockets(port int) (listening bool, clients int) {
	for _, s := range w.slots {
		if s.port != port || s.servingSince.IsZero() {
			continue
		}
		clients = max(s.accepted-s.closed, 0)
		return clients > 0 || w.now().Sub(s.servingSince) >= listenSettle, clients
	}
	return false, 0
}

// rpcSockets reads /proc/net/tcp{,6} and reports whether the RPC port is
// listening and how many clients are connected to it. It reports false and 0
// where /proc is unavailable.
func rpcSockets(port int) (listening bool, clients int) {
	want := fmt.Sprintf(":%04X", port)
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		data, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		l, c := parseProcNetTCP(string(data), want)
		listening = listening || l
		clients += c
	}
	return listening, clients
}

func parseProcNetTCP(data, portSuffix string) (listening bool, established int) {
	lines := strings.Split(data, "\n")
	if len(lines) > 0 {
		lines = lines[1:]
	}
	for _, line := range lines {
		// sl local_address rem_address st ...; st 0A = LISTEN, 01 = ESTABLISHED
		fields := strings.Fields(line)
		if len(fields) < 4 || !strings.HasSuffix(fields[1], portSuffix) {
			continue
		}
		switch fields[3] {
		case "0A":
			listening = true
		case "01":
			established++
		}
	}
	return listening, established
}
