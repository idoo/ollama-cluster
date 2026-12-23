package clustercmd

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/spf13/cobra"
	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/llm"
)

// `ollama cluster llama` stands in for llama-server for programs that start
// it themselves: it runs the server on the cluster worker when that is
// faster and the model fits there, and looks like a local llama-server on
// the address it was given. Its own command line and files never contain the
// name of llama-server, because callers wait while such a process exists.

// llamaArgs is a llama-server command line taken apart.
type llamaArgs struct {
	Model     string
	Adapters  []string // --lora files, in order
	Projector string
	Host      string
	Port      int
	SlotSave  bool
	Rest      []string // for the runner: what is neither taken nor dropped
	Original  []string // unchanged, for the llama-server here
}

// shimTaken are the flags the stand-in takes for itself, all with a value;
// shimDropped only concern the machine that runs the model (with whether
// they take a value), and the worker decides them for its own hardware.
var (
	shimTaken = map[string]bool{
		"-m": true, "--model": true, "--lora": true, "--mmproj": true,
		"--host": true, "--port": true, "--slot-save-path": true,
	}
	shimDropped = map[string]bool{
		"-ngl": true, "--gpu-layers": true, "--n-gpu-layers": true,
		"-t": true, "--threads": true, "-tb": true, "--threads-batch": true,
		"--mlock": false, "--device": true,
	}
)

func parseLlamaArgs(args []string) (llamaArgs, error) {
	p := llamaArgs{Host: "127.0.0.1", Port: 8080, Original: args}
	for i := 0; i < len(args); i++ {
		flag, value, inline := strings.Cut(args[i], "=")
		if !strings.HasPrefix(flag, "-") {
			inline = false
		}
		taken := shimTaken[flag]
		dropTakes, dropped := shimDropped[flag]
		if !taken && !dropped {
			p.Rest = append(p.Rest, args[i])
			continue
		}
		if (taken || dropTakes) && !inline {
			if i+1 >= len(args) {
				return p, fmt.Errorf("%s needs a value", flag)
			}
			i++
			value = args[i]
		}
		switch flag {
		case "-m", "--model":
			p.Model = value
		case "--lora":
			p.Adapters = append(p.Adapters, value)
		case "--mmproj":
			p.Projector = value
		case "--host":
			p.Host = value
		case "--port":
			port, err := strconv.Atoi(value)
			if err != nil || port < 0 || port > 65535 {
				return p, fmt.Errorf("--port %q is not a port", value)
			}
			p.Port = port
		case "--slot-save-path":
			p.SlotSave = true
		}
	}
	if p.Model == "" {
		return p, errors.New("no model: pass -m <file.gguf>")
	}
	return p, nil
}

// files are the model files of the command line, the model first.
func (p llamaArgs) files() []string {
	files := []string{p.Model}
	if p.Projector != "" {
		files = append(files, p.Projector)
	}
	return append(files, p.Adapters...)
}

func (p llamaArgs) addr() string {
	return net.JoinHostPort(p.Host, strconv.Itoa(p.Port))
}

// shimPlace is where the server runs and the sentence that says why.
type shimPlace struct {
	worker *cluster.WorkerCheck // nil: here
	reason string
}

func (pl shimPlace) line() string {
	if pl.worker != nil {
		return "running on the cluster worker " + pl.reason
	}
	return "running here: " + pl.reason
}

// minWorkerSpeedup is how much faster the worker must be to be worth the
// upload and the network between.
const minWorkerSpeedup = 1.15

// choosePlace decides where the model runs, from the checks of the
// configured workers, the speed comparison and the size of the files.
// With forced (--where worker) only what the worker cannot do without
// counts: the user chose the machine, and a model that does not fit fails
// to load there with the worker's own error.
func choosePlace(p llamaArgs, checks []cluster.WorkerCheck, ratio func(string) (float64, bool), fileBytes uint64, forced bool) shimPlace {
	here := func(format string, a ...any) shimPlace {
		return shimPlace{reason: fmt.Sprintf(format, a...)}
	}
	if len(checks) == 0 {
		return here("no cluster worker is configured (ollama cluster add)")
	}
	var usable []cluster.WorkerCheck
	var problems []string
	for _, c := range checks {
		if c.Usable && c.Status != nil {
			usable = append(usable, c)
			continue
		}
		problems = append(problems, checkProblem(c))
	}
	switch len(usable) {
	case 0:
		return here("%s", strings.Join(problems, "; "))
	case 1:
	default:
		return here("%d cluster workers are usable, and this stand-in runs a model on one worker only", len(usable))
	}
	c := usable[0]
	label := c.Worker.Label()
	if !c.Status.HasFeature(cluster.FeatureRunners) {
		return here("the build of worker %s cannot run models itself; update it", label)
	}
	if p.SlotSave && !c.Status.HasFeature(cluster.FeatureSlotSave) {
		return here("the build of worker %s cannot keep slot files; update it", label)
	}
	if err := cluster.RunnerArgAllowed(p.Rest); err != nil {
		return here("%v", err)
	}
	if forced {
		return shimPlace{worker: &c, reason: label + ": --where worker"}
	}
	r, ok := ratio(c.Worker.Name)
	if !ok {
		return here("worker %s was never compared with this machine ('ollama cluster bench')", label)
	}
	if r < minWorkerSpeedup {
		return here("worker %s generates only %.1f times as fast as this machine", label, r)
	}
	var free uint64
	for _, d := range c.Status.Devices {
		free += d.FreeMemory
	}
	need := fileBytes + fileBytes/10 + 1<<30
	if need > free {
		return here("the worker has %s free, the model needs about %s", humanBytes(free), humanBytes(need))
	}
	return shimPlace{worker: &c, reason: fmt.Sprintf("%s: it generates %.1f times as fast as this machine", label, r)}
}

// checkProblem says why a worker cannot be used, as 'ollama cluster
// status' and doctor do: the problem of its check and the fix.
func checkProblem(c cluster.WorkerCheck) string {
	problem := strings.TrimSuffix(strings.TrimSpace(c.Problem), ".")
	if problem == "" {
		problem = fmt.Sprintf("worker %s cannot be used now", c.Worker.Label())
	}
	if fix := strings.Join(strings.Fields(c.Fix), " "); fix != "" {
		problem += "; run '" + fix + "'"
	}
	return strings.Join(strings.Fields(problem), " ")
}

func llamaCmd() *cobra.Command {
	var where, local, install string
	cmd := &cobra.Command{
		Use:   "llama [flags] -- <llama.cpp server arguments>",
		Short: "Stand in for llama.cpp's server: run it on the worker when that is faster",
		RunE: func(cmd *cobra.Command, args []string) error {
			if install != "" {
				return installShim(install, where)
			}
			ctx, stop := signal.NotifyContext(cmd.Context(), syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
			defer stop()
			return runShim(ctx, shimOptions{where: where, local: local, args: args, stdout: os.Stdout, stderr: os.Stderr})
		},
	}
	cmd.Flags().StringVar(&where, "where", "", "auto, worker, here or both (default auto, or OLLAMA_CLUSTER_WHERE)")
	cmd.Flags().StringVar(&local, "local", "", "the llama.cpp server binary to run here (default OLLAMA_CLUSTER_LOCAL_LLAMA, else the one shipped with Ollama)")
	cmd.Flags().StringVar(&install, "install", "", "write an executable script at this path that runs this command with its arguments")
	return cmd
}

// installShim writes a script a program can take for the llama.cpp server.
func installShim(path, where string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if exe, err = filepath.EvalSymlinks(exe); err != nil {
		return err
	}
	script := shimScript(exe, where)
	if strings.Contains(script, "llama-server") {
		return fmt.Errorf("the path of this ollama (%s) names llama-server; callers waiting for such a process would wait forever", exe)
	}
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s; point the program at it instead of llama-server\n", path)
	return nil
}

func shimScript(exe, where string) string {
	quote := func(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }
	flags := ""
	if where != "" {
		flags = "--where " + quote(where) + " "
	}
	return "#!/bin/sh\nexec " + quote(exe) + " cluster llama " + flags + "-- \"$@\"\n"
}

type shimOptions struct {
	where  string
	local  string
	args   []string
	stdout io.Writer
	stderr io.Writer
}

// Tests replace these.
var (
	shimChecks = func(ctx context.Context) []cluster.WorkerCheck {
		cfg, err := cluster.LoadConfig()
		if err != nil || len(cfg.ActiveWorkers()) == 0 {
			return nil
		}
		return cluster.CheckWorkers(ctx, cfg)
	}
	shimRatio = cluster.WorkerSpeedRatio
	// shimExec replaces this process with the llama.cpp server here.
	shimExec = execLlama
	// shimPoll is how often the state of a loading runner is read.
	shimPoll = 250 * time.Millisecond
)

// errRunnerEnded is the exit of a runner that ended after it was ready;
// callers restart their server.
var errRunnerEnded = errors.New("the server on the cluster worker ended")

func runShim(ctx context.Context, o shimOptions) error {
	if o.where == "" {
		o.where = os.Getenv("OLLAMA_CLUSTER_WHERE")
	}
	if o.local == "" {
		o.local = os.Getenv("OLLAMA_CLUSTER_LOCAL_LLAMA")
	}
	p, err := parseLlamaArgs(o.args)
	if err != nil {
		return err
	}
	switch o.where {
	case "", "auto", "worker", "here", "both":
	default:
		return fmt.Errorf("--where %q: use auto, worker, here or both", o.where)
	}
	runHere := func(why string) error {
		fmt.Fprintln(o.stderr, "running here: "+why)
		return runLocal(o.local, p.Original)
	}
	if o.where == "here" {
		return runHere("--where here")
	}

	var total uint64
	for _, f := range p.files() {
		fi, err := os.Stat(f)
		if err != nil {
			return err
		}
		total += uint64(fi.Size())
	}
	checks := shimChecks(ctx)
	var hereBin string
	if o.where == "both" {
		bin, why := bothProblem(o, choosePlace(p, checks, shimRatio, total, true))
		if why != "" {
			fmt.Fprintln(o.stderr, "not running on both machines: "+why+"; choosing as with --where auto")
			o.where = "auto"
		}
		hereBin = bin
	}
	pl := choosePlace(p, checks, shimRatio, total, o.where == "worker" || o.where == "both")
	if pl.worker == nil {
		if o.where == "worker" {
			return errors.New("cannot run on the cluster worker: " + pl.reason)
		}
		return runHere(pl.reason)
	}
	if o.where == "both" {
		fmt.Fprintln(o.stderr, bothLine(pl.worker.Worker.Label()))
	} else {
		fmt.Fprintln(o.stderr, pl.line())
	}

	// The address answers from the first moment, so a caller polling
	// /health sees a server that is loading.
	ln, err := net.Listen("tcp", p.addr())
	if err != nil {
		return err
	}
	sh := &shim{args: p, worker: pl.worker.Worker, stdout: o.stdout, stderr: o.stderr,
		// a worker that keeps slot files also takes --alias
		alias: pl.worker.Status.HasFeature(cluster.FeatureSlotSave)}
	var both *bothState
	if o.where == "both" {
		// a worker whose calibration fails ends its run as one that did
		// not load
		sh.abort = make(chan error, 1)
		if both, err = startBoth(ctx, sh, hereBin, p, o); err != nil {
			fmt.Fprintf(o.stderr, "the server on this machine did not start (%v); going on with the worker alone\n", err)
		} else {
			sh.both = both
			// nothing of the server here outlives the stand-in
			defer both.here.stop()
		}
	}
	srv := &http.Server{Handler: sh, ReadHeaderTimeout: 10 * time.Second}
	go srv.Serve(ln)

	err = sh.run(ctx)
	if both != nil {
		switch {
		case err == nil, ctx.Err() != nil:
		case errors.Is(err, errRunnerEnded):
			// the server here goes on alone while it lives
			err = both.afterWorker(ctx, err)
		default:
			// the worker did not load the model: the fallback below runs
			// the server here on the caller's address instead
			both.here.stop()
		}
	}
	// The listener closes first, so the server here can take the address.
	srv.Close()
	switch {
	case err == nil, ctx.Err() != nil:
		return nil
	case !errors.Is(err, errRunnerEnded) && o.where != "worker":
		// The caller counts any exit while it waits for /health as a
		// failure, so the worker failing to load (out of memory, upload
		// broken) becomes a slower start here in this same process.
		return runHere(err.Error() + "; starting the server here instead")
	default:
		return err
	}
}

// runLocal runs the llama.cpp server here with the arguments unchanged.
func runLocal(bin string, args []string) error {
	if bin == "" {
		var err error
		if bin, err = llm.FindLlamaCppBinary("llama-server"); err != nil {
			return err
		}
	}
	return shimExec(bin, args)
}

// errLoadFailed marks a runner that did not get ready: the model can still
// run here.
var errLoadFailed = errors.New("the server on the cluster worker did not start")

// shim serves the caller's address and follows the runner on the worker.
type shim struct {
	args   llamaArgs
	worker cluster.Worker
	stdout io.Writer
	stderr io.Writer
	alias  bool // the worker accepts --alias
	both   *bothState

	proxy atomic.Pointer[httputil.ReverseProxy]
	conn  atomic.Pointer[workerConn] // set with proxy
	abort chan error                 // ends the runner as one that did not load; nil for none
}

// workerConn is how requests reach the runner.
type workerConn struct {
	base   string
	client *http.Client
}

// runnerArgs are the arguments for the runner. llama-server names its model
// (the id of /v1/models, "model" in answers, model_alias of /props) by the
// --model path as given unless --alias is set; on the worker that path is
// the blob's, so the caller's path becomes the alias and the names are those
// of a local server. A path with a comma is left alone: --alias splits on
// commas. /props model_path stays the worker's path.
func runnerArgs(p llamaArgs, alias bool) []string {
	if !alias || strings.Contains(p.Model, ",") {
		return p.Rest
	}
	for _, a := range p.Rest {
		if a == "-a" || a == "--alias" || strings.HasPrefix(a, "--alias=") {
			return p.Rest
		}
	}
	return append(slices.Clone(p.Rest), "--alias", p.Model)
}

const loadingBody = `{"error":{"message":"Loading model","type":"unavailable_error","code":503}}`

func (s *shim) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if s.both != nil {
		s.both.ServeHTTP(w, r)
		return
	}
	if p := s.proxy.Load(); p != nil {
		p.ServeHTTP(w, r)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusServiceUnavailable)
	io.WriteString(w, loadingBody)
}

// run uploads the files, starts the runner and follows it until ctx ends
// (nil), it fails to load (errLoadFailed) or it ends after it was ready.
func (s *shim) run(ctx context.Context) error {
	refs, err := s.upload(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return nil
		}
		return err
	}
	host, _ := os.Hostname()
	start := cluster.RunnerStart{
		Model:    filepath.Base(s.args.Model),
		Blob:     refs[s.args.Model],
		Args:     runnerArgs(s.args, s.alias),
		Head:     host,
		SlotSave: s.args.SlotSave,
	}
	if s.args.Projector != "" {
		start.Projector = []string{refs[s.args.Projector]}
	}
	for _, a := range s.args.Adapters {
		start.Adapters = append(start.Adapters, refs[a])
	}
	remote, err := cluster.StartRunner(ctx, s.worker, start)
	if err != nil {
		if ctx.Err() != nil {
			return nil
		}
		return fmt.Errorf("%w: %v", errLoadFailed, err)
	}
	stopRemote := func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = remote.Stop(stopCtx)
	}

	logCtx, stopLog := context.WithCancel(context.Background())
	logDone := make(chan struct{})
	go func() {
		defer close(logDone)
		followLog(logCtx, remote, s.stdout)
	}()
	// endLog lets the output of an ended runner arrive before this exits.
	endLog := func() {
		select {
		case <-logDone:
		case <-time.After(2 * time.Second):
		}
		stopLog()
	}

	transport := cluster.NewRunnerTransport(s.worker)
	defer transport.Close(nil)

	ready := false
	tick := shimPoll
	for {
		select {
		case e := <-s.abort:
			stopRemote()
			stopLog()
			return fmt.Errorf("%w: %v", errLoadFailed, e)
		case <-ctx.Done():
			stopRemote()
			stopLog()
			return nil
		case <-time.After(tick):
		}
		callCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
		var info cluster.RunnerInfo
		if ready {
			info, err = remote.Renew(callCtx)
		} else {
			info, err = remote.Get(callCtx)
			if err == nil {
				// a load of a big model takes longer than a lease
				_, err = remote.Renew(callCtx)
			}
		}
		cancel()
		if ctx.Err() != nil {
			continue
		}
		var ended string
		switch {
		case errors.Is(err, cluster.ErrRunnerGone):
			ended = "it is gone from the worker"
		case err != nil:
			fmt.Fprintln(s.stderr, "cluster worker:", err)
			continue
		case info.State == cluster.RunnerExited:
			ended = info.Exit
			if info.LastLine != "" {
				ended += ": " + info.LastLine
			}
		}
		if ended != "" {
			transport.Close(fmt.Errorf("%w (%s)", errRunnerEnded, ended))
			endLog()
			if !ready {
				return fmt.Errorf("%w (%s)", errLoadFailed, ended)
			}
			return fmt.Errorf("%w (%s)", errRunnerEnded, ended)
		}
		if !ready && info.State == cluster.RunnerReady {
			ready = true
			// renewals every quarter of the lease; tests poll faster
			tick = min(cluster.DefaultRunnerLease/4, shimPoll*20)
			s.conn.Store(&workerConn{base: remote.BaseURL(), client: &http.Client{Transport: transport}})
			s.proxy.Store(s.newProxy(remote, transport))
		}
	}
}

// followLog copies the runner's output as it comes, picking up where a
// broken connection left it.
func followLog(ctx context.Context, remote *cluster.RemoteRunner, out io.Writer) {
	var offset int64
	for {
		next, err := remote.Log(ctx, offset, out)
		offset = next
		if err == nil || errors.Is(err, cluster.ErrRunnerGone) || ctx.Err() != nil {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(500 * time.Millisecond):
		}
	}
}

func (s *shim) newProxy(remote *cluster.RemoteRunner, transport http.RoundTripper) *httputil.ReverseProxy {
	base := strings.TrimPrefix(remote.BaseURL(), "http://")
	host, prefix, _ := strings.Cut(base, "/")
	prefix = "/" + prefix
	return &httputil.ReverseProxy{
		Rewrite: func(r *httputil.ProxyRequest) {
			r.Out.URL.Scheme = "http"
			r.Out.URL.Host = host
			r.Out.Host = host
			r.Out.URL.Path = prefix + r.In.URL.Path
			r.Out.URL.RawPath = ""
		},
		Transport:     transport,
		FlushInterval: -1,
		ModifyResponse: func(resp *http.Response) error {
			if strings.TrimPrefix(resp.Request.URL.Path, prefix) != "/lora-adapters" || resp.StatusCode != http.StatusOK {
				return nil
			}
			body, err := io.ReadAll(resp.Body)
			resp.Body.Close()
			if err != nil {
				return err
			}
			body = rewriteAdapterPaths(body, s.args.Adapters)
			resp.Body = io.NopCloser(bytes.NewReader(body))
			resp.ContentLength = int64(len(body))
			resp.Header.Set("Content-Length", strconv.Itoa(len(body)))
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			msg, _ := json.Marshal(err.Error())
			fmt.Fprintf(w, `{"error":{"message":%s,"type":"server_error","code":502}}`, msg)
		},
	}
}

// rewriteAdapterPaths puts the caller's own adapter paths into a
// /lora-adapters answer, which names the files on the worker: callers match
// the list against the files they passed, by position. An answer that is
// not such a list passes unchanged.
func rewriteAdapterPaths(body []byte, local []string) []byte {
	var list []map[string]json.RawMessage
	if err := json.Unmarshal(body, &list); err != nil {
		return body
	}
	for i, a := range list {
		if _, ok := a["path"]; !ok || i >= len(local) {
			continue
		}
		a["path"], _ = json.Marshal(local[i])
	}
	out, err := json.Marshal(list)
	if err != nil {
		return body
	}
	return out
}

// uploadProgress reports the upload of a file above 1 GB per tenth.
func uploadProgress(w io.Writer, path, worker string) func(done, total int64) {
	step := int64(-1)
	return func(done, total int64) {
		if total < 1<<30 {
			return
		}
		if p := done * 100 / total; p/10 > step {
			step = p / 10
			fmt.Fprintf(w, "uploading %s to %s: %d%%\n", filepath.Base(path), worker, p)
		}
	}
}

// digestCachePath is where the digests of model files are kept; tests
// replace it.
var digestCachePath = func() (string, error) {
	dir, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "ollama-cluster", "digests.json"), nil
}

var digestMu sync.Mutex

// fileDigest is the blob ref of a file. Hashing a 28 GB model takes about
// a minute, so the digest is kept by path, size and modification time; a
// file of Ollama's store is named by its digest already.
func fileDigest(path string, log io.Writer) (string, error) {
	if ref, err := cluster.BlobRef(path); err == nil {
		return ref, nil
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return "", err
	}
	key := fmt.Sprintf("%s|%d|%d", abs, fi.Size(), fi.ModTime().UnixNano())

	cachePath, cacheErr := digestCachePath()
	if cacheErr == nil {
		digestMu.Lock()
		ref, ok := readDigestCache(cachePath)[key]
		digestMu.Unlock()
		if ok {
			return ref, nil
		}
	}

	if fi.Size() >= 1<<30 {
		fmt.Fprintf(log, "hashing %s (once; the digest is kept)\n", filepath.Base(abs))
	}
	f, err := os.Open(abs)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	ref := "sha256-" + hex.EncodeToString(h.Sum(nil))

	if cacheErr == nil {
		// files are hashed in parallel; only the cache file is shared
		digestMu.Lock()
		defer digestMu.Unlock()
		cache := readDigestCache(cachePath)
		// entries of files that changed since are dropped
		for k := range cache {
			if strings.HasPrefix(k, abs+"|") {
				delete(cache, k)
			}
		}
		cache[key] = ref
		if b, err := json.Marshal(cache); err == nil {
			if os.MkdirAll(filepath.Dir(cachePath), 0o755) == nil {
				tmp := cachePath + ".tmp"
				if os.WriteFile(tmp, b, 0o644) == nil {
					_ = os.Rename(tmp, cachePath)
				}
			}
		}
	}
	return ref, nil
}

func readDigestCache(path string) map[string]string {
	cache := map[string]string{}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &cache)
	}
	return cache
}

// uploadParallel is how many small files (adapters, projector) are hashed
// and sent at once: 408 adapters one after another wait on 408 round trips.
const uploadParallel = 8

// upload makes sure the worker has every file and returns the blob ref of
// each. The model goes alone, since it fills the link by itself; the rest
// go uploadParallel at a time.
func (s *shim) upload(ctx context.Context) (map[string]string, error) {
	files := s.args.files()
	refs := make([]string, len(files))
	send := func(ctx context.Context, i int) error {
		ref, err := fileDigest(files[i], s.stderr)
		if err != nil {
			return err
		}
		refs[i] = ref
		return cluster.EnsureBlob(ctx, s.worker, ref, files[i], uploadProgress(s.stderr, files[i], s.worker.Label()))
	}
	if err := send(ctx, 0); err != nil {
		return nil, err
	}
	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(uploadParallel)
	for i := 1; i < len(files); i++ {
		g.Go(func() error { return send(gctx, i) })
	}
	if err := g.Wait(); err != nil {
		return nil, err
	}
	byFile := make(map[string]string, len(files))
	for i, f := range files {
		byFile[f] = refs[i]
	}
	return byFile, nil
}
