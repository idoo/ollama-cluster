package cluster

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/version"
)

// LlamaCppVersion is the llama.cpp release this binary was built against
// (the LLAMA_CPP_VERSION file). The main package sets it at startup.
var LlamaCppVersion string

// RemoteLibrary is the ml.DeviceInfo library of worker devices.
const RemoteLibrary = "RPC"

// WorkerStatus is what a worker reports on its status port.
type WorkerStatus struct {
	Hostname string `json:"hostname"`
	Version  string `json:"version"`
	LlamaCpp string `json:"llama_cpp"`

	// Endpoint is the RPC host:port of the first RPC server.
	Endpoint string `json:"endpoint"`

	// Addrs are the addresses of the worker's routes it listens on now: an
	// address is missing while its cable is unplugged or its network is off.
	Addrs []string `json:"addrs,omitempty"`

	// Running reports whether the RPC server process is up.
	Running bool `json:"running"`

	// Clients is the number of llama-server processes connected to the
	// first RPC server. An RPC server serves one client at a time.
	Clients int `json:"clients"`

	// MaxSlots is how many RPC servers the worker runs at most, so how many
	// models it serves at once. FreeSlots is how many more models it can take
	// now: idle RPC servers plus the ones it may still start. Slots are the
	// running RPC servers, the always running one first.
	MaxSlots  int          `json:"max_slots,omitempty"`
	FreeSlots int          `json:"free_slots"`
	Slots     []SlotStatus `json:"slots,omitempty"`

	// Transport is the RPC transport line printed by the server, e.g.
	// "TCP (RDMA auto-negotiate enabled)".
	Transport string `json:"transport,omitempty"`

	// Link is the transport the RPC server negotiated with the last
	// llama-server that connected, e.g. "RDMA (RoCEv2, rocep1s0f0, MTU 1024)"
	// or "TCP"; empty until a client connects. Transport only says what the
	// server can offer, since RDMA is negotiated per connection.
	Link string `json:"link,omitempty"`

	Devices []RemoteDevice `json:"devices"`

	// GPU is the GPU load of the worker machine (any process, not only RPC).
	GPU *GPUStats `json:"gpu,omitempty"`

	StartedAt time.Time `json:"started_at"`
	Restarts  int       `json:"restarts,omitempty"`
	LastError string    `json:"last_error,omitempty"`

	// Runners are the llama-server processes the worker runs itself for
	// models placed on it. Features names what the worker build can do
	// beyond RPC slots; an older worker sends none, and the main Ollama
	// then offloads to it through RPC as before.
	Runners  []RunnerInfo `json:"runners,omitempty"`
	Features []string     `json:"features,omitempty"`

	// BlobCacheBytes is the size of the complete model files the worker
	// keeps for its runners, BlobCacheDir where it keeps them.
	BlobCacheBytes int64  `json:"blob_cache_bytes,omitempty"`
	BlobCacheDir   string `json:"blob_cache_dir,omitempty"`
}

// HasFeature reports whether the worker build lists the feature.
func (st *WorkerStatus) HasFeature(name string) bool {
	return st != nil && slices.Contains(st.Features, name)
}

// SlotStatus is one RPC server of a worker.
type SlotStatus struct {
	Index    int    `json:"index"`
	Endpoint string `json:"endpoint"`
	Running  bool   `json:"running"`
	Clients  int    `json:"clients"`

	// Reserved is set while a llama-server that got the slot has not
	// connected yet.
	Reserved bool `json:"reserved,omitempty"`

	// IdleSince is when the last client of an extra slot left; the worker
	// stops the slot after the slot idle time.
	IdleSince time.Time `json:"idle_since,omitzero"`

	// Link is the transport negotiated with the last client of this slot.
	Link string `json:"link,omitempty"`
}

// Free reports whether the slot can take a model now.
func (s SlotStatus) Free() bool {
	return s.Running && s.Clients == 0 && !s.Reserved
}

// SlotsLabel says how many slots are in use, e.g. "1 of 3 slots used".
func (s *WorkerStatus) SlotsLabel() string {
	if s == nil || s.MaxSlots == 0 {
		return ""
	}
	return fmt.Sprintf("%d of %d slots used", s.MaxSlots-s.FreeSlots, s.MaxSlots)
}

// TransportLabel is the transport to show for the worker: the one negotiated
// with the last client, or what the server offers while none has connected.
func (s *WorkerStatus) TransportLabel() string {
	link := ""
	if s != nil {
		link = s.Link
		for _, sl := range s.Slots {
			if link == "" {
				link = sl.Link
			}
		}
	}
	switch {
	case s == nil:
		return ""
	case link != "":
		return link
	case s.Transport != "":
		return s.Transport + ", no client yet"
	}
	return ""
}

// RemoteDevice is a device exposed by a worker.
type RemoteDevice struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	TotalMemory uint64 `json:"total_memory"`
	FreeMemory  uint64 `json:"free_memory"`
	Integrated  bool   `json:"integrated,omitempty"`
}

// RouteState is what a check found about one route of a worker.
type RouteState struct {
	Route

	// Up reports whether this machine has LocalAddr on an interface now: an
	// unplugged cable or a network that is off takes the address away. A
	// route without LocalAddr counts as up.
	Up bool `json:"up"`

	// Used marks the route the check went over.
	Used bool `json:"used,omitempty"`

	// Error is why the worker did not answer on a route that was tried.
	Error string `json:"error,omitempty"`
}

// WorkerCheck is the result of checking one worker before using it.
type WorkerCheck struct {
	// Worker is the worker as reached over the route the check used
	// (Worker.Via): its Addr, LocalAddr and Kind are those of that route.
	Worker Worker        `json:"worker"`
	Status *WorkerStatus `json:"status,omitempty"`

	// Routes is what the check found on each route of the worker, best
	// first.
	Routes []RouteState `json:"routes,omitempty"`

	// Usable is true when the worker answers, runs the same build and its
	// RPC server is up.
	Usable bool `json:"usable"`

	// Busy is true when the worker cannot take another model: all its RPC
	// servers serve one.
	Busy bool `json:"busy"`

	// Problem is a one sentence explanation when the worker is not usable,
	// and Fix the command that repairs it.
	Problem string `json:"problem,omitempty"`
	Fix     string `json:"fix,omitempty"`
}

// DoctorFix is the Fix of a problem that has no single command: 'status'
// sends the reader to doctor, and doctor names the next step itself.
const DoctorFix = "ollama cluster doctor"

const probeTimeout = 1500 * time.Millisecond

var httpClient = &http.Client{
	Timeout: probeTimeout,
	Transport: &http.Transport{
		Proxy:             nil,
		DisableKeepAlives: true,
	},
}

// ProbeWorker fetches the status of a worker.
func ProbeWorker(ctx context.Context, w Worker) (*WorkerStatus, error) {
	ctx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://"+w.StatusAddr()+"/v1/status", nil)
	if err != nil {
		return nil, err
	}
	req.Host = workerHost
	resp, err := httpClient.Do(req)
	if err != nil {
		if localNetworkBlocked(runtime.GOOS, err) {
			return nil, &LocalNetworkError{Worker: w, Err: err}
		}
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("worker status: %s", resp.Status)
	}

	var st WorkerStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return nil, fmt.Errorf("worker status: %w", err)
	}
	return &st, nil
}

// localNetworkBlocked reports whether a failed connection is macOS Local
// Network privacy at work: the system refuses outgoing connections to LAN
// and link-local addresses from a process without that permission with
// "no route to host".
func localNetworkBlocked(goos string, err error) bool {
	return goos == "darwin" && errors.Is(err, syscall.EHOSTUNREACH)
}

// LocalNetworkError means macOS Local Network privacy blocks this process
// from the worker. Listening needs no permission, connecting out does, so it
// hits the main Ollama and the ollama cluster command, not the worker.
type LocalNetworkError struct {
	Worker Worker
	Err    error
}

func (e *LocalNetworkError) Error() string {
	return e.Problem() + " " + e.Fix()
}

func (e *LocalNetworkError) Unwrap() error { return e.Err }

// Problem is the one sentence explanation.
func (e *LocalNetworkError) Problem() string {
	return fmt.Sprintf("macOS Local Network privacy blocks this process from reaching worker %s at %s (%v).", e.Worker.Label(), e.Worker.Addr, e.Err)
}

// Fix lists the three ways around it.
func (e *LocalNetworkError) Fix() string {
	return fmt.Sprintf("Allow the program in System Settings > Privacy & Security > Local Network; "+
		"or run it from Terminal.app, over SSH or as a LaunchDaemon; "+
		"or run `sudo defaults write com.apple.network.local-network AllowedEthernetLocalNetworkAddresses -array \"%s/32\"` "+
		"(AllowedWiFiLocalNetworkAddresses on Wi-Fi, macOS 15.5 or later) and restart the Mac.", e.Worker.Addr)
}

// LinkedAddrs are the IP addresses of the interfaces of this machine that
// are up and have a link. macOS takes the address off an interface whose
// cable is unplugged; Linux keeps it, so there an interface without carrier
// is skipped. The main Ollama and the worker both tell from it which of
// their routes exist right now.
func LinkedAddrs() []string {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil
	}
	var addrs []string
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagRunning == 0 {
			continue
		}
		ifAddrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, a := range ifAddrs {
			if ipNet, ok := a.(*net.IPNet); ok {
				addrs = append(addrs, ipNet.IP.String())
			}
		}
	}
	return addrs
}

// localAddrs is LinkedAddrs; tests replace it.
var localAddrs = LinkedAddrs

// probe fetches the status of a worker over its first route. Tests replace
// it to tell the routes of one worker apart.
var probe = ProbeWorker

// routeUp reports whether this machine has the address of its end of the
// route now. A route without one cannot be told, so it counts as up.
func routeUp(r Route, local []string) bool {
	if r.LocalAddr == "" {
		return true
	}
	want := net.ParseIP(r.LocalAddr)
	return slices.ContainsFunc(local, func(a string) bool {
		ip := net.ParseIP(a)
		return ip != nil && ip.Equal(want)
	})
}

// RouteGoneGrace is how long a route may be missing before the model on it
// is given up, on both sides: a link that renegotiates is back sooner. A
// cable that is unplugged sends no reset, so neither side learns it from the
// connection. After the grace the worker stops the RPC server of the model
// and the main Ollama stops its runner, whose requests would otherwise hang
// until TCP gives up.
const RouteGoneGrace = 6 * time.Second

// EndpointUp reports whether the RPC endpoint is on a route that exists now:
// a worker has a route with that address and this machine has its end of it
// on an interface with a link. The endpoint of a self-assigned cable that
// was plugged in again with other addresses belongs to no route.
func EndpointUp(ep string) bool {
	host, _, err := net.SplitHostPort(ep)
	if err != nil {
		return false
	}
	cfg, err := LoadConfig()
	if err != nil {
		return true // cannot tell
	}
	local := localAddrs()
	for _, w := range cfg.Workers {
		for _, r := range w.Routes() {
			if r.Addr == host {
				return routeUp(r, local)
			}
		}
	}
	return false
}

// routeEndpoints are the RPC endpoints of the worker on all its routes.
func routeEndpoints(w Worker) []string {
	var eps []string
	for _, r := range w.Routes() {
		eps = append(eps, w.Via(r).Endpoint())
	}
	return eps
}

// routeHeadStart is how long a route has to answer before the next one is
// tried next to it. A cable answers within milliseconds; when its other end
// is down, the local network must not wait out the probe timeout, or the
// caller's deadline is gone before the route that works is asked.
var routeHeadStart = 250 * time.Millisecond

// CheckWorker probes a worker and decides whether this server can use it.
// It goes over the best route that is up: the cable while it is plugged, the
// local network while it is not.
func CheckWorker(ctx context.Context, w Worker) WorkerCheck {
	routes := w.Routes()
	local := localAddrs()
	states := make([]RouteState, len(routes))
	anyUp := false
	for i, r := range routes {
		states[i] = RouteState{Route: r, Up: routeUp(r, local)}
		anyUp = anyUp || states[i].Up
	}
	var try []int
	for i := range routes {
		// a container may not see the interfaces of its host, so when no
		// route looks up all of them are tried
		if !anyUp || states[i].Up {
			try = append(try, i)
		}
	}

	type answer struct {
		route int
		st    *WorkerStatus
		err   error
	}
	answers := make(chan answer, len(try))
	started, pending := 0, 0
	var headStart <-chan time.Time
	startNext := func() {
		i := try[started]
		started++
		pending++
		go func() {
			st, err := probe(ctx, w.Via(routes[i]))
			answers <- answer{i, st, err}
		}()
		headStart = nil
		if started < len(try) {
			headStart = time.After(routeHeadStart)
		}
	}

	var blocked *LocalNetworkError
	for started < len(try) || pending > 0 {
		if pending == 0 {
			startNext()
		}
		select {
		case a := <-answers:
			pending--
			if a.err == nil {
				// the first route that answers is used; the better ones that
				// are still silent had their head start
				states[a.route].Used = true
				for _, i := range try[:started] {
					if i != a.route && states[i].Error == "" {
						states[i].Error = fmt.Sprintf("no answer within %s", routeHeadStart)
						forgetFailedCable(w, routes[i])
					}
				}
				c := checkStatus(w.Via(routes[a.route]), a.st)
				c.Routes = states
				return c
			}
			err := a.err
			var lne *LocalNetworkError
			if errors.As(err, &lne) {
				if blocked == nil {
					blocked = lne
				}
				err = lne.Err
			}
			states[a.route].Error = err.Error()
			forgetFailedCable(w, routes[a.route])
			if started < len(try) {
				// a route that failed gives up the rest of its head start
				startNext()
			}
		case <-headStart:
			startNext()
		}
	}

	c := WorkerCheck{Worker: w.Via(routes[0]), Routes: states, Fix: DoctorFix}
	if blocked != nil {
		c.Problem, c.Fix = blocked.Problem(), blocked.Fix()
		return c
	}
	c.Problem = unreachableProblem(w, states)
	return c
}

// unreachableProblem says why no route of the worker answered: an unplugged
// cable for a cable route that was not tried, the error for each route that
// was.
func unreachableProblem(w Worker, states []RouteState) string {
	var parts []string
	hint := ""
	for _, s := range states {
		cable := s.Kind != RouteLAN
		switch {
		case s.Error != "":
			parts = append(parts, fmt.Sprintf("worker %s does not answer on %s (%s)", w.Label(), w.Via(s.Route).StatusAddr(), s.Error))
			if cable {
				hint = fmt.Sprintf(" Check that it is powered on and the %s is connected.", cableName(s.Route))
			} else if hint == "" {
				hint = " Check that it is powered on and on the same network as this machine."
			}
		case cable && s.SelfAssigned():
			// the addresses of this cable are new on every plug, so the
			// recorded one says nothing
			parts = append(parts, fmt.Sprintf("the USB-C cable to worker %s is not connected", w.Label()))
		case cable:
			parts = append(parts, fmt.Sprintf("the cable to worker %s is not connected (this machine has no address %s)", w.Label(), s.LocalAddr))
		default:
			parts = append(parts, fmt.Sprintf("this machine is not on the local network of worker %s (it has no address %s)", w.Label(), s.LocalAddr))
		}
	}
	return strings.Join(parts, "; ") + "." + hint
}

// cableName is how messages call the cable of a cable route: one with
// self-assigned addresses is the USB network link two Macs make of any
// USB-C cable.
func cableName(r Route) string {
	if r.SelfAssigned() {
		return "USB-C cable"
	}
	return "direct cable"
}

// forgetFailedCable drops the lookup that gave the self-assigned cable route
// r when the worker did not answer on it: the cable may have been plugged in
// again, and then both ends have other addresses. The next LoadConfig looks
// the worker up again.
func forgetFailedCable(w Worker, r Route) {
	if w.AutoCable && r.Kind != RouteLAN && r.SelfAssigned() {
		ForgetCable(w)
	}
}

// checkStatus decides whether a worker that answered can be used.
func checkStatus(w Worker, st *WorkerStatus) WorkerCheck {
	c := WorkerCheck{Worker: w, Status: st}
	switch {
	case st.LlamaCpp != LlamaCppVersion:
		c.Problem = fmt.Sprintf("worker %s runs llama.cpp %s, this Ollama needs %s.", w.Label(), st.LlamaCpp, LlamaCppVersion)
		c.Fix = "ollama cluster upgrade"
	case st.Version != version.Version:
		c.Problem = fmt.Sprintf("worker %s runs Ollama %s, this Ollama is %s.", w.Label(), st.Version, version.Version)
		c.Fix = "ollama cluster upgrade"
	case !st.Running:
		c.Problem = fmt.Sprintf("worker %s answers, but its RPC server is not running: %s", w.Label(), st.LastError)
		c.Fix = DoctorFix
	case len(st.Devices) == 0:
		c.Problem = fmt.Sprintf("worker %s reports no GPU.", w.Label())
		c.Fix = DoctorFix
	default:
		c.Usable = true
		c.Busy = st.busy()
	}
	return c
}

// CheckWorkers checks all active workers in parallel.
func CheckWorkers(ctx context.Context, cfg *Config) []WorkerCheck {
	workers := cfg.ActiveWorkers()
	checks := make([]WorkerCheck, len(workers))
	var wg sync.WaitGroup
	for i, w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			checks[i] = CheckWorker(ctx, w)
		}()
	}
	wg.Wait()
	return checks
}

// busy reports whether the worker has no RPC server left for a model.
func (st *WorkerStatus) busy() bool {
	if st.MaxSlots == 0 {
		// a worker without slots runs one RPC server
		return st.Clients > 0
	}
	return st.FreeSlots == 0
}

// RPCDeviceName is the name llama-server gives the n-th device of a worker
// in its logs, e.g. "RPC0[10.100.48.2:50052]".
func RPCDeviceName(endpoint string, n int) string {
	return fmt.Sprintf("RPC%d[%s]", n, endpoint)
}

// DeviceInfos turns a usable worker into scheduler devices. A busy worker is
// reported with no free memory so the scheduler does not give it another
// model; an RPC server blocks a second client until the first one
// disconnects. The device IDs name the first RPC server of the worker
// whichever slot a model gets, so the scheduler adds up the models of all
// slots on the same GPU.
func (c WorkerCheck) DeviceInfos() []ml.DeviceInfo {
	if !c.Usable || c.Status == nil {
		return nil
	}

	endpoint := c.Worker.Endpoint()
	devices := make([]ml.DeviceInfo, 0, len(c.Status.Devices))
	for i, d := range c.Status.Devices {
		free := d.FreeMemory
		if c.Busy {
			free = 0
		}
		devices = append(devices, ml.DeviceInfo{
			DeviceID: ml.DeviceID{
				ID:      fmt.Sprintf("%s/%d", endpoint, i),
				Library: RemoteLibrary,
			},
			Name:        RPCDeviceName(endpoint, i),
			Description: fmt.Sprintf("%s on %s", d.Description, c.Worker.Label()),
			TotalMemory: d.TotalMemory,
			FreeMemory:  free,
			LibraryPath: []string{ml.LibOllamaPath},
		})
	}
	return devices
}

var (
	stateMu   sync.Mutex
	lastState = map[string]string{}
)

// logTransition logs the state of the worker called label only when it
// changes, so the device refresh before every model load does not flood the
// log. The route in use is part of the state: a switch between the cable and
// the local network is logged once.
func logTransition(label string, c WorkerCheck) {
	endpoint := c.Worker.Endpoint()
	state := "usable|" + endpoint
	if !c.Usable {
		state = c.Problem
	} else if c.Busy {
		state = "busy|" + endpoint
	}

	stateMu.Lock()
	prev, seen := lastState[label]
	lastState[label] = state
	stateMu.Unlock()
	if seen && prev == state {
		return
	}

	switch {
	case !c.Usable:
		slog.Warn("cluster worker skipped, models load on this machine only", "worker", label, "problem", c.Problem, "fix", c.Fix)
	case c.Busy:
		slog.Info("cluster worker busy, all its RPC servers hold a model", "worker", label, "endpoint", endpoint)
	default:
		var total, free uint64
		for _, d := range c.Status.Devices {
			total += d.TotalMemory
			free += d.FreeMemory
		}
		slog.Info("cluster worker available"+fallbackNote(c), "worker", label, "endpoint", endpoint,
			"transport", c.Status.TransportLabel(), "total", format.HumanBytes2(total), "available", format.HumanBytes2(free))
	}
}

// fallbackNote says why a worker that has a cable was reached over the local
// network; it is empty when the check used the best route.
func fallbackNote(c WorkerCheck) string {
	if c.Worker.Kind != RouteLAN {
		return ""
	}
	for _, r := range c.Routes {
		switch {
		case r.Used || r.Kind == RouteLAN:
		case !r.Up:
			return ", reached over the local network: the " + strings.TrimPrefix(cableName(r.Route), "direct ") + " is not connected"
		default:
			return ", reached over the local network: it does not answer over the " + strings.TrimPrefix(cableName(r.Route), "direct ")
		}
	}
	return ""
}

// Devices returns the devices of all usable workers. It returns nothing when
// no cluster is configured.
func Devices(ctx context.Context) []ml.DeviceInfo {
	cfg, err := LoadConfig()
	if err != nil {
		slog.Warn("cluster configuration unreadable, workers ignored", "path", ConfigPath(), "error", err)
		return nil
	}
	if len(cfg.ActiveWorkers()) == 0 {
		return nil
	}

	var devices []ml.DeviceInfo
	workers := cfg.ActiveWorkers()
	for i, c := range cachedChecks(ctx, cfg) {
		logTransition(workers[i].Label(), c)
		devices = append(devices, c.DeviceInfos()...)
	}
	return devices
}

var (
	checkCacheMu sync.Mutex
	checkCache   = map[string]cachedCheck{}
)

type cachedCheck struct {
	check WorkerCheck
	at    time.Time

	// endpoints are the RPC endpoints of the worker on all its routes: a
	// model may have been loaded over another route than the check used.
	endpoints []string
}

// cachedChecks reuses recent worker checks: the scheduler refreshes devices
// before every load, and a powered-off worker would otherwise add a probe
// timeout to each of them. Failures are remembered longer than successes.
func cachedChecks(ctx context.Context, cfg *Config) []WorkerCheck {
	workers := cfg.ActiveWorkers()
	checks := make([]WorkerCheck, len(workers))
	var wg sync.WaitGroup
	for i, w := range workers {
		endpoints := routeEndpoints(w)
		key := strings.Join(endpoints, ",") + "|" + strconv.Itoa(w.statusPort())
		checkCacheMu.Lock()
		cached, ok := checkCache[key]
		checkCacheMu.Unlock()
		ttl := time.Second
		if ok && !cached.check.Usable {
			ttl = 10 * time.Second
		}
		if ok && time.Since(cached.at) < ttl {
			checks[i] = cached.check
			continue
		}

		wg.Add(1)
		go func() {
			defer wg.Done()
			c := checkAfterRelease(ctx, w)
			if !c.Usable && ctx.Err() != nil {
				// The caller ran out of time: the scheduler polls the
				// devices under a deadline while an unloaded model frees
				// its memory, and the last poll often starts as the
				// deadline passes. That says nothing about the worker;
				// remembered as a failure it would keep the next model
				// off the worker for 10 seconds. Keep what the last full
				// check found.
				if ok {
					c = cached.check
				}
				checks[i] = c
				return
			}
			checkCacheMu.Lock()
			checkCache[key] = cachedCheck{check: c, at: time.Now(), endpoints: endpoints}
			checkCacheMu.Unlock()
			checks[i] = c
		}()
	}
	wg.Wait()
	return checks
}

var (
	releasedMu sync.Mutex
	released   = map[string]time.Time{}
)

// releaseGrace is how long a worker may go on showing the client of a
// llama-server that has exited; the RPC server notices the closed connection
// a moment later.
const releaseGrace = 3 * time.Second

// Released records that a llama-server of this Ollama using these worker
// endpoints has exited, so the next check waits for the worker to drop the
// client instead of reporting it busy. Without it a model loaded right after
// another one unloads finds the worker busy and loads on this machine only.
func Released(endpoints []string) {
	if len(endpoints) == 0 {
		return
	}
	now := time.Now()
	releasedMu.Lock()
	// a release nothing waits for any more is dropped here: the endpoint of
	// a self-assigned cable that was unplugged belongs to no route, so no
	// check would settle it
	for ep, t := range released {
		if now.Sub(t) > releaseGrace {
			delete(released, ep)
		}
	}
	for _, ep := range endpoints {
		released[ep] = now
	}
	releasedMu.Unlock()

	checkCacheMu.Lock()
	for key, c := range checkCache {
		if slices.ContainsFunc(c.endpoints, func(ep string) bool { return slices.Contains(endpoints, ep) }) {
			delete(checkCache, key)
		}
	}
	checkCacheMu.Unlock()
}

// checkAfterRelease checks a worker; a worker still busy shortly after a
// llama-server of this Ollama released it is checked again for up to
// releaseGrace.
func checkAfterRelease(ctx context.Context, w Worker) WorkerCheck {
	// the model that exited used the route that was up when it loaded, so a
	// release on any route of the worker counts
	eps := routeEndpoints(w)
	c := CheckWorker(ctx, w)
	var at time.Time
	ok := false
	releasedMu.Lock()
	for _, ep := range eps {
		if t, has := released[ep]; has && (!ok || t.After(at)) {
			at, ok = t, true
		}
	}
	releasedMu.Unlock()
	if !ok {
		return c
	}
	deadline := at.Add(releaseGrace)
	for c.Usable && c.Busy && time.Now().Before(deadline) {
		select {
		case <-ctx.Done():
			return c
		case <-time.After(200 * time.Millisecond):
		}
		c = CheckWorker(ctx, w)
	}
	// the release is settled once the worker is free or the grace is over
	if !c.Busy || !time.Now().Before(deadline) {
		releasedMu.Lock()
		for _, ep := range eps {
			if t, has := released[ep]; has && !t.After(at) {
				delete(released, ep)
			}
		}
		releasedMu.Unlock()
	}
	return c
}

// selfAssignedEndpoint reports whether the RPC endpoint ep is on a
// self-assigned address, so on a cable whose addresses change with every
// plug.
func selfAssignedEndpoint(ep string) bool {
	host, _, err := net.SplitHostPort(ep)
	return err == nil && Route{Addr: host}.SelfAssigned()
}

// errEndpointGone is the error for an RPC endpoint no worker has now. A
// model planned over a self-assigned cable that was unplugged or plugged in
// again since names addresses the worker no longer has; the caller places
// the model again.
func errEndpointGone(ep string) error {
	if selfAssignedEndpoint(ep) {
		return fmt.Errorf("the cable route %s is gone: the USB-C cable was unplugged or plugged in again and has other addresses now", ep)
	}
	return fmt.Errorf("worker %s is no longer configured", ep)
}

// IsRemote reports whether a device is a worker device.
func IsRemote(d ml.DeviceInfo) bool {
	return d.Library == RemoteLibrary
}

// SplitDevices separates local devices from worker devices.
func SplitDevices(gpus []ml.DeviceInfo) (local, remote []ml.DeviceInfo) {
	for _, g := range gpus {
		if IsRemote(g) {
			remote = append(remote, g)
		} else {
			local = append(local, g)
		}
	}
	return local, remote
}

// Endpoints returns the unique worker endpoints used by a device list.
func Endpoints(gpus []ml.DeviceInfo) []string {
	var endpoints []string
	seen := map[string]bool{}
	for _, g := range gpus {
		if !IsRemote(g) {
			continue
		}
		ep := endpointOf(g.ID)
		if !seen[ep] {
			seen[ep] = true
			endpoints = append(endpoints, ep)
		}
	}
	return endpoints
}

func endpointOf(id string) string {
	for i := len(id) - 1; i >= 0; i-- {
		if id[i] == '/' {
			return id[:i]
		}
	}
	return id
}

// ErrWorkerBusy means all RPC servers of a worker serve other llama-servers.
var ErrWorkerBusy = errors.New("busy with other models, no free RPC slot")

// VerifyEndpoints re-checks the workers behind endpoints right before
// llama-server starts. It returns the reason when one of them can no longer
// take the model.
func VerifyEndpoints(ctx context.Context, endpoints []string) error {
	if len(endpoints) == 0 {
		return nil
	}
	cfg, err := LoadConfig()
	if err != nil {
		return err
	}

	for _, ep := range endpoints {
		// the endpoint names the route the model was planned on, so the
		// worker is checked over that route only
		w, ok := cfg.WorkerByEndpoint(ep)
		if !ok {
			return errEndpointGone(ep)
		}
		c := CheckWorker(ctx, w)
		label := w.Label()
		for _, cw := range cfg.ActiveWorkers() {
			if slices.Contains(routeEndpoints(cw), ep) {
				label = cw.Label()
			}
		}
		logTransition(label, c)
		if !c.Usable {
			return fmt.Errorf("%s Run: %s", c.Problem, c.Fix)
		}
		if c.Busy {
			return fmt.Errorf("worker %s: %w", w.Label(), ErrWorkerBusy)
		}
	}
	return nil
}

// LlamaDeviceNames returns the names llama-server registers for the worker
// devices among gpus, for --device. llama.cpp numbers RPC devices across all
// --rpc endpoints in their order (RPC0, RPC1, ...); "RPC0[host:port]" is only
// the name of the buffer type in its logs.
func LlamaDeviceNames(gpus []ml.DeviceInfo) []string {
	count := map[string]int{}
	for _, g := range gpus {
		if IsRemote(g) {
			ep := endpointOf(g.ID)
			count[ep] = max(count[ep], deviceIndex(g.ID)+1)
		}
	}
	offset := map[string]int{}
	n := 0
	for _, ep := range Endpoints(gpus) {
		offset[ep] = n
		n += count[ep]
	}
	var names []string
	for _, g := range gpus {
		if IsRemote(g) {
			names = append(names, fmt.Sprintf("RPC%d", offset[endpointOf(g.ID)]+deviceIndex(g.ID)))
		}
	}
	return names
}

// SlotDevices returns copies of gpus whose worker devices carry the names
// llama-server logs for them on the reserved slots (slots maps the first RPC
// endpoint of a worker to the reserved one): "RPC0[10.100.48.2:50054]". The
// device IDs stay those of the first RPC server.
func SlotDevices(gpus []ml.DeviceInfo, slots map[string]string) []ml.DeviceInfo {
	gpus = slices.Clone(gpus)
	for i, g := range gpus {
		if !IsRemote(g) {
			continue
		}
		ep := endpointOf(g.ID)
		if slot, ok := slots[ep]; ok {
			ep = slot
		}
		gpus[i].Name = RPCDeviceName(ep, deviceIndex(g.ID))
	}
	return gpus
}

func deviceIndex(id string) int {
	ep := endpointOf(id)
	if len(ep) >= len(id) {
		return 0
	}
	i, _ := strconv.Atoi(id[len(ep)+1:])
	return i
}
