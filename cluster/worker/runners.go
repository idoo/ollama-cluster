package worker

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/llm"
)

// A runner is a llama-server this worker runs itself for a model the main
// Ollama placed here. The main Ollama reaches it only through the status
// port (the proxy below): the runner listens on 127.0.0.1, so nothing else
// on the network talks to it. It lives as long as its lease is renewed.

const (
	// runnerLogKeep is how much of a runner's output is kept for the head.
	runnerLogKeep = 1 << 20
	// runnerLastLineMax bounds the line kept for the status.
	runnerLastLineMax = 4096
	// runnerHealthPoll is how often a starting runner is asked for its health.
	runnerHealthPoll = 250 * time.Millisecond
	// runnerExitedKeep is how long an exited runner stays listed, so the head
	// can read why it ended.
	runnerExitedKeep = 60 * time.Second
	// runnerStopWait is how long a stop waits for the process to end, so its
	// memory is free when the head gets the answer.
	runnerStopWait = 6 * time.Second
)

// runnerLog keeps the last runnerLogKeep bytes of a runner's output. start
// is the offset of the first byte kept, counted from the first byte the
// runner ever wrote, so a reader that fell behind knows what it missed.
type runnerLog struct {
	mu     sync.Mutex
	cond   *sync.Cond
	buf    []byte
	start  int64
	closed bool
	// line collects the current output line; last is the last non-empty one.
	line []byte
	last string
}

func newRunnerLog() *runnerLog {
	l := &runnerLog{}
	l.cond = sync.NewCond(&l.mu)
	return l
}

func (l *runnerLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.buf = append(l.buf, p...)
	if over := len(l.buf) - runnerLogKeep; over > 0 {
		l.buf = append(l.buf[:0], l.buf[over:]...)
		l.start += int64(over)
	}
	for _, b := range p {
		if b != '\n' {
			if len(l.line) < runnerLastLineMax {
				l.line = append(l.line, b)
			}
			continue
		}
		if s := strings.TrimSpace(string(l.line)); s != "" {
			l.last = s
		}
		l.line = l.line[:0]
	}
	l.cond.Broadcast()
	return len(p), nil
}

// close ends the log: followers get what is left and stop.
func (l *runnerLog) close() {
	l.mu.Lock()
	if s := strings.TrimSpace(string(l.line)); s != "" {
		l.last = s
	}
	l.line = nil
	l.closed = true
	l.cond.Broadcast()
	l.mu.Unlock()
}

func (l *runnerLog) lastLine() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.last
}

// clamp moves offset into what is kept.
func (l *runnerLog) clamp(offset int64) int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return min(max(offset, l.start), l.start+int64(len(l.buf)))
}

// next waits for output after offset and returns a copy of it with the
// offset of its first byte. done is true when the log ended and nothing is
// left, or ctx ended.
func (l *runnerLog) next(ctx context.Context, offset int64) (data []byte, first int64, done bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for {
		end := l.start + int64(len(l.buf))
		first = min(max(offset, l.start), end)
		if first < end {
			return bytes.Clone(l.buf[first-l.start:]), first, false
		}
		if l.closed || ctx.Err() != nil {
			return nil, first, true
		}
		l.cond.Wait()
	}
}

// wake makes waiting followers look at their context again.
func (l *runnerLog) wake() {
	l.mu.Lock()
	l.cond.Broadcast()
	l.mu.Unlock()
}

// runner is one llama-server of this worker. info, why and goneAt are
// guarded by Worker.mu.
type runner struct {
	info  cluster.RunnerInfo
	lease time.Duration
	log   *runnerLog

	// cancel stops the process; why, set before cancel, is what Exit says
	// then, instead of the signal that ended it.
	cancel context.CancelFunc
	why    string
	// release unpins the blobs of the runner in the cache.
	release []func()
	// done is closed when the process ended and the blobs are released.
	done chan struct{}
	// goneAt is when the exited runner leaves the list.
	goneAt time.Time
}

// runnerProc is what runLlama gets to start a llama-server.
type runnerProc struct {
	args []string
	env  map[string]string
	// out gets stdout and stderr.
	out io.Writer
	// started reports the process id once the process runs.
	started func(pid int)
}

// runLlamaServer runs llama-server from this build until it exits or ctx
// ends, with the libraries the RPC server uses.
func (w *Worker) runLlamaServer(ctx context.Context, p *runnerProc) error {
	exe, err := llm.FindLlamaCppBinary("llama-server")
	if err != nil {
		return fmt.Errorf("this Ollama build has no llama-server: %w", err)
	}
	libDirs := rpcLibDirs()
	cmd := exec.CommandContext(ctx, exe, p.args...)
	cmd.WaitDelay = 5 * time.Second
	llm.SetupLlamaServerCommandEnv(cmd, exe, libDirs, nil)
	if len(p.env) > 0 {
		if cmd.Env == nil {
			cmd.Env = os.Environ()
		}
		for k, v := range p.env {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	// the output also goes to the worker's own log, as that of the RPC
	// servers does
	out := io.MultiWriter(p.out, os.Stderr)
	cmd.Stdout = out
	cmd.Stderr = out

	slog.Info("starting runner", "cmd", cmd.String(), "libs", libDirs)
	c, err := w.startChild(cmd)
	if err != nil {
		return err
	}
	p.started(cmd.Process.Pid)
	return w.waitChild(c)
}

// freeLocalPort asks the system for a port nothing listens on. Another
// process may take it before llama-server binds it; the runner then exits
// and the head reads why.
func freeLocalPort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

func runnerError(rw http.ResponseWriter, code int, msg string) {
	rw.Header().Set("Content-Type", "application/json")
	rw.WriteHeader(code)
	_ = json.NewEncoder(rw).Encode(map[string]string{"error": msg})
}

func writeRunnerInfo(rw http.ResponseWriter, code int, info cluster.RunnerInfo) {
	rw.Header().Set("Content-Type", "application/json")
	rw.WriteHeader(code)
	_ = json.NewEncoder(rw).Encode(info)
}

// runnerRoutes adds the blob cache and the runners to the status server.
func (w *Worker) runnerRoutes(mux *http.ServeMux) {
	blob := func(serve func(http.ResponseWriter, *http.Request, string)) http.HandlerFunc {
		return func(rw http.ResponseWriter, r *http.Request) {
			ref, err := cluster.BlobRef(r.PathValue("ref"))
			if err != nil || ref != r.PathValue("ref") {
				http.Error(rw, fmt.Sprintf("not a blob ref: %q", r.PathValue("ref")), http.StatusBadRequest)
				return
			}
			serve(rw, r, ref)
		}
	}
	mux.HandleFunc("HEAD /v1/blobs/{ref}", w.needBlobs(func(rw http.ResponseWriter, r *http.Request) { blob(w.blobs.serveHead)(rw, r) }))
	mux.HandleFunc("PUT /v1/blobs/{ref}", w.needBlobs(func(rw http.ResponseWriter, r *http.Request) { blob(w.blobs.servePut)(rw, r) }))

	mux.HandleFunc("POST /v1/runners", w.needBlobs(needJSON(w.handleRunnerStart)))
	mux.HandleFunc("GET /v1/runners/{id}", func(rw http.ResponseWriter, r *http.Request) {
		info, ok := w.runnerInfo(r.PathValue("id"))
		if !ok {
			runnerError(rw, http.StatusNotFound, "no such runner")
			return
		}
		writeRunnerInfo(rw, http.StatusOK, info)
	})
	mux.HandleFunc("POST /v1/runners/{id}/renew", needJSON(func(rw http.ResponseWriter, r *http.Request) {
		rn := w.findRunner(r.PathValue("id"))
		if rn == nil {
			runnerError(rw, http.StatusNotFound, "no such runner")
			return
		}
		w.renewRunner(rn)
		info, _ := w.runnerInfo(rn.info.ID)
		writeRunnerInfo(rw, http.StatusOK, info)
	}))
	mux.HandleFunc("DELETE /v1/runners/{id}", func(rw http.ResponseWriter, r *http.Request) {
		if rn := w.findRunner(r.PathValue("id")); rn != nil {
			w.stopRunner(rn, "stopped")
			select {
			case <-rn.done:
			case <-time.After(runnerStopWait):
			case <-r.Context().Done():
			}
		}
		rw.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/runners/{id}/log", w.handleRunnerLog)
	mux.HandleFunc("/v1/runners/{id}/proxy/{path...}", w.handleRunnerProxy)
}

func (w *Worker) findRunner(id string) *runner {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.runners[id]
}

// infoLocked is the info of a runner with its last output line. w.mu must be
// held.
func (w *Worker) infoLocked(rn *runner) cluster.RunnerInfo {
	info := rn.info
	info.LastLine = rn.log.lastLine()
	return info
}

func (w *Worker) runnerInfo(id string) (cluster.RunnerInfo, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	rn := w.runners[id]
	if rn == nil {
		return cluster.RunnerInfo{}, false
	}
	return w.infoLocked(rn), true
}

// runnerInfos lists the runners, oldest first. w.mu must be held.
func (w *Worker) runnerInfos() []cluster.RunnerInfo {
	infos := make([]cluster.RunnerInfo, 0, len(w.runners))
	for _, rn := range w.runners {
		infos = append(infos, w.infoLocked(rn))
	}
	slices.SortFunc(infos, func(a, b cluster.RunnerInfo) int {
		if c := a.StartedAt.Compare(b.StartedAt); c != 0 {
			return c
		}
		return strings.Compare(a.ID, b.ID)
	})
	return infos
}

// renewRunner starts the lease of a running runner anew.
func (w *Worker) renewRunner(rn *runner) {
	w.mu.Lock()
	if rn.info.State != cluster.RunnerExited {
		rn.info.LeaseEnd = w.now().Add(rn.lease)
	}
	w.mu.Unlock()
}

// stopRunner ends the process of a runner; why is what its Exit says.
func (w *Worker) stopRunner(rn *runner, why string) {
	w.mu.Lock()
	if rn.info.State != cluster.RunnerExited && rn.why == "" {
		rn.why = why
		slog.Info("stopping runner", "id", rn.info.ID, "model", rn.info.Model, "why", why)
	}
	w.mu.Unlock()
	rn.cancel()
}

func (w *Worker) handleRunnerStart(rw http.ResponseWriter, r *http.Request) {
	var req cluster.RunnerStart
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		runnerError(rw, http.StatusBadRequest, err.Error())
		return
	}
	if err := cluster.RunnerArgAllowed(req.Args); err != nil {
		runnerError(rw, http.StatusBadRequest, err.Error())
		return
	}
	for k := range req.Env {
		if !cluster.RunnerEnvAllowed(k) {
			runnerError(rw, http.StatusBadRequest, fmt.Sprintf("environment variable %q is not allowed on a cluster worker", k))
			return
		}
	}

	// a caller may send a few hundred adapters; the cap only bounds the work of
	// one request
	if len(req.Adapters) > maxRunnerAdapters {
		runnerError(rw, http.StatusBadRequest, fmt.Sprintf("%d adapters, at most %d are allowed", len(req.Adapters), maxRunnerAdapters))
		return
	}

	// The files of the model, each with the flag that names it. Only blob
	// refs come from the network; the paths are those of the cache.
	type file struct{ flag, ref string }
	files := []file{{"--model", req.Blob}}
	for _, p := range req.Projector {
		files = append(files, file{"--mmproj", p})
	}
	if req.Draft != "" {
		files = append(files, file{"--spec-draft-model", req.Draft})
	}
	for _, a := range req.Adapters {
		files = append(files, file{"--lora", a})
	}
	for i := range files {
		ref, err := cluster.BlobRef(files[i].ref)
		if err != nil || ref != files[i].ref {
			runnerError(rw, http.StatusBadRequest, fmt.Sprintf("not a blob ref: %q", files[i].ref))
			return
		}
	}

	var release []func()
	releaseAll := func() {
		for _, f := range release {
			f()
		}
	}
	var fileArgs []string
	for _, f := range files {
		path, rel, ok := w.blobs.acquire(f.ref)
		if !ok {
			releaseAll()
			runnerError(rw, http.StatusNotFound, fmt.Sprintf("blob %s is not in the cache of the worker", f.ref))
			return
		}
		release = append(release, rel)
		fileArgs = append(fileArgs, f.flag, path)
	}

	port, err := freeLocalPort()
	if err != nil {
		releaseAll()
		runnerError(rw, http.StatusServiceUnavailable, "no free port: "+err.Error())
		return
	}
	var random [8]byte
	if _, err := rand.Read(random[:]); err != nil {
		releaseAll()
		runnerError(rw, http.StatusInternalServerError, err.Error())
		return
	}
	var slotArgs []string
	if req.SlotSave {
		dir, err := w.makeSlotDir()
		if err != nil {
			releaseAll()
			runnerError(rw, http.StatusServiceUnavailable, "no slot save directory: "+err.Error())
			return
		}
		// the directory goes with the runner, however it ends
		release = append(release, func() {
			if err := os.RemoveAll(dir); err != nil {
				slog.Warn("cannot remove the slot save directory of a runner", "dir", dir, "error", err)
			}
		})
		slotArgs = []string{"--slot-save-path", dir}
	}

	args := append([]string{}, fileArgs[:2]...)
	args = append(args, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "-ngl", "999")
	// The head sends these itself, and the worker adds them only when they
	// are missing, so they are not doubled on the command line. Only flags
	// that take no value are checked this way.
	for _, flag := range []string{"--no-webui", "--offline"} {
		if !slices.Contains(req.Args, flag) {
			args = append(args, flag)
		}
	}
	args = append(args, fileArgs[2:]...)
	args = append(args, slotArgs...)
	args = append(args, req.Args...)

	// a runner whose head is gone must not hold the memory for long; the
	// seconds are clamped before they become a duration, which could overflow
	lease := time.Duration(min(req.LeaseSeconds, int(maxRunnerLease/time.Second))) * time.Second
	if lease <= 0 {
		lease = cluster.DefaultRunnerLease
	}
	ctx, cancel := context.WithCancel(context.Background())
	rn := &runner{lease: lease, log: newRunnerLog(), cancel: cancel, release: release, done: make(chan struct{})}

	w.mu.Lock()
	running := 0
	for _, o := range w.runners {
		if o.info.State != cluster.RunnerExited {
			running++
		}
	}
	if running >= w.opts.MaxRunners {
		w.mu.Unlock()
		cancel()
		releaseAll()
		runnerError(rw, http.StatusServiceUnavailable, fmt.Sprintf("the worker runs %d models already, its limit; stop one or start the worker with a higher --max-runners", running))
		return
	}
	w.runnerSeq++
	now := w.now()
	rn.info = cluster.RunnerInfo{
		ID:        fmt.Sprintf("r%d-%x", w.runnerSeq, random),
		Model:     req.Model,
		Blob:      req.Blob,
		State:     cluster.RunnerStarting,
		Port:      port,
		StartedAt: now,
		LeaseEnd:  now.Add(lease),
		Head:      req.Head,
	}
	w.runners[rn.info.ID] = rn
	info := rn.info
	w.mu.Unlock()

	slog.Info("runner starting", "id", info.ID, "model", info.Model, "port", port, "head", info.Head, "lease", lease)
	go w.superviseRunner(ctx, rn, &runnerProc{args: args, env: req.Env})
	writeRunnerInfo(rw, http.StatusCreated, info)
}

// superviseRunner runs the process of a runner once and records how it
// ended. It is never started again: the head decides what to do then.
func (w *Worker) superviseRunner(ctx context.Context, rn *runner, p *runnerProc) {
	p.out = rn.log
	p.started = func(pid int) {
		w.mu.Lock()
		rn.info.PID = pid
		w.mu.Unlock()
		w.recordRunnerPids()
	}
	go w.awaitRunnerHealth(ctx, rn)

	err := w.runLlama(ctx, p)
	rn.cancel()
	rn.log.close()
	for _, release := range rn.release {
		release()
	}

	w.mu.Lock()
	switch {
	case rn.why != "":
		rn.info.Exit = rn.why
	case err != nil:
		rn.info.Exit = err.Error()
	default:
		rn.info.Exit = "exited"
	}
	rn.info.State = cluster.RunnerExited
	rn.goneAt = w.now().Add(runnerExitedKeep)
	info := w.infoLocked(rn)
	w.mu.Unlock()
	slog.Info("runner ended", "id", info.ID, "model", info.Model, "exit", info.Exit, "last_line", info.LastLine)
	w.recordRunnerPids()
	close(rn.done)
}

// awaitRunnerHealth asks a starting runner for its health until it answers
// 200, which llama-server does once the model is loaded.
func (w *Worker) awaitRunnerHealth(ctx context.Context, rn *runner) {
	client := &http.Client{Transport: w.runnerTransport, Timeout: 2 * time.Second}
	url := fmt.Sprintf("http://127.0.0.1:%d/health", rn.info.Port)
	t := time.NewTicker(runnerHealthPoll)
	defer t.Stop()
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return
		}
		if resp, err := client.Do(req); err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				w.mu.Lock()
				if rn.info.State == cluster.RunnerStarting {
					rn.info.State = cluster.RunnerReady
				}
				w.mu.Unlock()
				slog.Info("runner ready", "id", rn.info.ID, "model", rn.info.Model)
				return
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

// handleRunnerLog sends the output of a runner from the asked offset and
// follows it until the runner exits or the client goes away.
func (w *Worker) handleRunnerLog(rw http.ResponseWriter, r *http.Request) {
	rn := w.findRunner(r.PathValue("id"))
	if rn == nil {
		runnerError(rw, http.StatusNotFound, "no such runner")
		return
	}
	var offset int64
	if s := r.URL.Query().Get("offset"); s != "" {
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil || n < 0 {
			runnerError(rw, http.StatusBadRequest, fmt.Sprintf("bad offset %q", s))
			return
		}
		offset = n
	}
	offset = rn.log.clamp(offset)
	rw.Header().Set(cluster.RunnerLogOffsetHeader, strconv.FormatInt(offset, 10))
	rw.Header().Set("Content-Type", "text/plain; charset=utf-8")
	rw.WriteHeader(http.StatusOK)
	flush := func() {}
	if f, ok := rw.(http.Flusher); ok {
		flush = f.Flush
	}
	flush()

	// a follower waits on the log, not on the request: wake it when the
	// client goes away
	stop := context.AfterFunc(r.Context(), rn.log.wake)
	defer stop()
	for {
		data, first, done := rn.log.next(r.Context(), offset)
		if done {
			return
		}
		if _, err := rw.Write(data); err != nil {
			return
		}
		flush()
		offset = first + int64(len(data))
	}
}

// handleRunnerProxy passes a request of the head to the llama-server of a
// runner. A request that moves bytes keeps the lease: a long generation
// must not lose its runner because the head's renewals were late. One that
// moves nothing does not, so a connection held open without traffic cannot
// keep a runner alive after its head is gone.
func (w *Worker) handleRunnerProxy(rw http.ResponseWriter, r *http.Request) {
	rn := w.findRunner(r.PathValue("id"))
	if rn == nil {
		runnerError(rw, http.StatusNotFound, "no such runner")
		return
	}
	w.mu.Lock()
	state, port := rn.info.State, rn.info.Port
	w.mu.Unlock()
	if state != cluster.RunnerReady {
		runnerError(rw, http.StatusServiceUnavailable, "the runner is "+state)
		return
	}

	var moved atomic.Int64
	if r.Body != nil && r.Body != http.NoBody {
		r.Body = &countingBody{ReadCloser: r.Body, n: &moved}
	}
	rw = &countingWriter{ResponseWriter: rw, n: &moved}

	w.renewRunner(rn)
	stop := make(chan struct{})
	go func() {
		t := time.NewTicker(rn.lease / 4)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				if moved.Swap(0) > 0 {
					w.renewRunner(rn)
				}
			}
		}
	}()
	defer func() {
		close(stop)
		w.renewRunner(rn)
	}()

	host := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	path := "/" + r.PathValue("path")
	proxy := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.Out.URL.Scheme = "http"
			pr.Out.URL.Host = host
			pr.Out.URL.Path = path
			pr.Out.URL.RawPath = ""
			pr.Out.Host = host
		},
		Transport: w.runnerTransport,
		// tokens go out as they come
		FlushInterval: -1,
		ErrorHandler: func(rw http.ResponseWriter, r *http.Request, err error) {
			if errors.Is(err, context.Canceled) {
				return
			}
			runnerError(rw, http.StatusBadGateway, "runner: "+err.Error())
		},
	}
	proxy.ServeHTTP(rw, r)
}

// reapRunners stops the runners whose lease ran out (their head is gone or
// cannot reach this worker any more) and forgets those that exited a while
// ago.
func (w *Worker) reapRunners() {
	var expired []*runner
	w.mu.Lock()
	now := w.now()
	for id, rn := range w.runners {
		switch {
		case rn.info.State == cluster.RunnerExited:
			if !now.Before(rn.goneAt) {
				delete(w.runners, id)
			}
		case now.After(rn.info.LeaseEnd):
			expired = append(expired, rn)
		}
	}
	w.mu.Unlock()
	for _, rn := range expired {
		w.stopRunner(rn, "lease ran out")
	}
}

// runnerLoop checks the leases every second until ctx ends. It has its own
// ticker: a lease is much shorter than the idle time of an RPC slot.
func (w *Worker) runnerLoop(ctx context.Context) {
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			w.reapRunners()
		}
	}
}

// stopRunners ends every runner and waits for the processes, so none
// outlives the worker.
func (w *Worker) stopRunners() {
	w.mu.Lock()
	all := make([]*runner, 0, len(w.runners))
	for _, rn := range w.runners {
		all = append(all, rn)
	}
	w.mu.Unlock()
	for _, rn := range all {
		w.stopRunner(rn, "worker stopped")
	}
	deadline := time.After(runnerStopWait)
	for _, rn := range all {
		select {
		case <-rn.done:
		case <-deadline:
			return
		}
	}
}
