package clustercmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/llm"
)

// --where both runs the caller's server on the worker (the runner, as with
// --where worker) and on this machine (the llama-server of this package on
// a private port) at once. Generation requests go to one of them, chosen by
// the router; requests that change the state of the server (adapter scales,
// erasing a slot) go to both, so either can take the next request; the rest
// goes to the worker, as with --where worker.

// Sides of the router.
const (
	sideWorker = 0
	sideHere   = 1
)

// bothGeneration are the requests that generate: each goes to one side.
var bothGeneration = map[string]bool{
	"/completion": true, "/completions": true, "/v1/completions": true,
	"/chat/completions": true, "/v1/chat/completions": true,
	"/infill": true, "/embedding": true, "/embeddings": true, "/v1/embeddings": true,
}

// Tests replace these.
var (
	hereBinary      = func() (string, error) { return llm.FindLlamaCppBinary("llama-server") }
	startHereServer = startHereProcess
)

// bothProblem says why the model cannot run on both machines; empty when it
// can. pl is the choice of --where worker.
func bothProblem(o shimOptions, pl shimPlace) (bin, why string) {
	switch {
	case runtime.GOOS == "windows":
		return "", "it is not available on Windows"
	case o.local != "":
		return "", "--local or OLLAMA_CLUSTER_LOCAL_LLAMA names another server binary, and both machines must run the same llama.cpp build"
	case pl.worker == nil:
		return "", pl.reason
	case cluster.LlamaCppVersion == "":
		return "", "this build does not know its llama.cpp version"
	case pl.worker.Status.LlamaCpp != cluster.LlamaCppVersion:
		return "", fmt.Sprintf("worker %s runs llama.cpp %s, this machine %s", pl.worker.Worker.Label(), pl.worker.Status.LlamaCpp, cluster.LlamaCppVersion)
	}
	bin, err := hereBinary()
	if err != nil {
		return "", err.Error()
	}
	return bin, ""
}

// parallelSlots is the -np of the caller's arguments: the slots each side
// has. llama-server's default is 4.
func parallelSlots(args []string) int {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "-np" || args[i] == "--parallel" {
			if n, err := strconv.Atoi(args[i+1]); err == nil && n > 0 {
				return n
			}
		}
	}
	return 4
}

// hereServer is the llama-server of this machine with --where both.
type hereServer struct {
	url  string
	done chan struct{} // closed when the process ended
	err  error         // why it ended, once done is closed
	stop func()        // ends it and waits
}

// hereWatch runs the server ("$@") with a watcher next to it in the same
// process group: when the stand-in ($PPID) is gone, killed outright with no
// chance to stop anything, the watcher ends the group, so no server with
// the model loaded outlives it (the owner's scripts wait while one
// exists). The watcher ignores SIGTERM, so a stop of the group by the
// stand-in does not end it before the server; its descriptors are closed so
// that waiting for the shell does not wait for it. The shell's status is
// the server's.
const hereWatch = `"$@" & c=$!
(
  trap '' TERM
  while kill -0 "$PPID" 2>/dev/null && kill -0 "$c" 2>/dev/null; do sleep 1; done
  kill -0 "$c" 2>/dev/null || exit 0
  kill -TERM -$$ 2>/dev/null
  i=0
  while [ $i -lt 25 ] && kill -0 "$c" 2>/dev/null; do sleep 0.2; i=$((i+1)); done
  kill -KILL -$$ 2>/dev/null
) >/dev/null 2>&1 </dev/null &
wait "$c"`

// startHereProcess starts the server here on a private port, in its own
// process group with hereWatch, so that nothing of it outlives the stand-in
// however that ends. Its output goes to out with each line marked as this
// machine's.
func startHereProcess(bin string, args []string, out io.Writer) (*hereServer, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	port := ln.Addr().(*net.TCPAddr).Port
	ln.Close()
	pw := &prefixWriter{w: out, prefix: "here: "}
	cmd := exec.Command("/bin/sh", append([]string{"-c", hereWatch, "sh", bin}, hereArgs(args, port)...)...)
	cmd.Stdout, cmd.Stderr = pw, pw
	setProcessGroup(cmd)
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	h := &hereServer{url: "http://127.0.0.1:" + strconv.Itoa(port), done: make(chan struct{})}
	// reaped is set once the shell was waited for: from then on its pid, and
	// with it the group's number once the group is empty, may belong to
	// another program, so only the goroutine below signals the group, right
	// after the wait, and stop only waits for it.
	var (
		mu     sync.Mutex
		reaped bool
	)
	cleared := make(chan struct{})
	go func() {
		err := cmd.Wait()
		mu.Lock()
		reaped = true
		mu.Unlock()
		h.err = err
		pw.Flush()
		close(h.done)
		// what is left of the group (a server still shutting down, what it
		// started, the watcher) gets 5 s
		if processGroupAlive(cmd) {
			signalProcessGroup(cmd, syscall.SIGTERM)
			deadline := time.Now().Add(5 * time.Second)
			for processGroupAlive(cmd) && time.Now().Before(deadline) {
				time.Sleep(50 * time.Millisecond)
			}
			if processGroupAlive(cmd) {
				signalProcessGroup(cmd, syscall.SIGKILL)
			}
		}
		close(cleared)
	}()
	signalRunning := func(sig syscall.Signal) {
		mu.Lock()
		defer mu.Unlock()
		if !reaped {
			signalProcessGroup(cmd, sig)
		}
	}
	var once sync.Once
	h.stop = func() {
		once.Do(func() {
			// the shell ends with the server; a server that does not end
			// in 5 s is killed with its group
			signalRunning(syscall.SIGTERM)
			select {
			case <-h.done:
			case <-time.After(5 * time.Second):
				signalRunning(syscall.SIGKILL)
			}
			<-cleared
		})
	}
	return h, nil
}

// hereArgs are the caller's arguments with the private address instead of
// the caller's, which the stand-in answers on.
func hereArgs(args []string, port int) []string {
	var out []string
	for i := 0; i < len(args); i++ {
		flag, _, inline := strings.Cut(args[i], "=")
		if flag == "--host" || flag == "--port" {
			if !inline {
				i++
			}
			continue
		}
		out = append(out, args[i])
	}
	return append(out, "--host", "127.0.0.1", "--port", strconv.Itoa(port))
}

// prefixWriter writes whole lines, each with a prefix.
type prefixWriter struct {
	mu     sync.Mutex
	w      io.Writer
	prefix string
	buf    []byte
}

func (p *prefixWriter) Write(b []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.buf = append(p.buf, b...)
	for {
		i := bytes.IndexByte(p.buf, '\n')
		if i < 0 {
			break
		}
		if _, err := io.WriteString(p.w, p.prefix+string(p.buf[:i+1])); err != nil {
			return len(b), err
		}
		p.buf = p.buf[i+1:]
	}
	return len(b), nil
}

// Flush writes a last line without its newline.
func (p *prefixWriter) Flush() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.buf) > 0 {
		io.WriteString(p.w, p.prefix+string(p.buf)+"\n")
		p.buf = nil
	}
}

// bothState serves the caller's address with both sides.
type bothState struct {
	sh     *shim
	router *router
	here   *hereServer
	client *http.Client // to the server here
	proxy  *httputil.ReverseProxy
	stderr io.Writer

	hereReady  atomic.Bool
	hereOut    atomic.Bool   // did not start or ended
	workerOut  atomic.Bool   // ended after it was ready
	hereEnded  chan struct{} // closed with hereOut
	calibrated atomic.Bool   // both sides calibrated or given up
	stateCalls sync.RWMutex  // a state call holds it, so no request is routed meanwhile
}

func newBothState(sh *shim, here *hereServer, slots int, stderr io.Writer) *bothState {
	target, _ := url.Parse(here.url)
	b := &bothState{
		sh:     sh,
		here:   here,
		client: &http.Client{Transport: &http.Transport{Proxy: nil}},
		router: newRouter(time.Now, slots, func(line string) { fmt.Fprintln(stderr, line) },
			&routeSide{name: "the cluster worker " + sh.worker.Label(), slots: slots},
			&routeSide{name: "this machine", slots: slots}),
		stderr:    stderr,
		hereEnded: make(chan struct{}),
	}
	b.proxy = httputil.NewSingleHostReverseProxy(target)
	b.proxy.FlushInterval = -1
	b.proxy.Transport = b.client.Transport
	return b
}

// watchHere follows the server here: ready when /health answers 200, out
// when it ends before or after.
func (b *bothState) watchHere(ctx context.Context) {
	tick := time.NewTicker(shimPoll)
	defer tick.Stop()
	for !b.hereReady.Load() {
		select {
		case <-ctx.Done():
			return
		case <-b.here.done:
			b.hereGone(fmt.Sprintf("the server on this machine did not start (%v); going on with the worker alone", b.here.err))
			return
		case <-tick.C:
		}
		req, _ := http.NewRequestWithContext(ctx, http.MethodGet, b.here.url+"/health", nil)
		if resp, err := b.client.Do(req); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				b.hereReady.Store(true)
			}
		}
	}
	select {
	case <-ctx.Done():
	case <-b.here.done:
		b.hereGone(fmt.Sprintf("the server on this machine ended (%v)", b.here.err))
	}
}

func (b *bothState) hereGone(line string) {
	if b.hereOut.Swap(true) {
		return
	}
	b.router.markDead(sideHere)
	fmt.Fprintln(b.stderr, line)
	close(b.hereEnded)
}

// workerGone takes the worker's side out, once: the stand-in notices the
// end of the worker's server by an answer of the worker's proxy or by the
// renewal, whichever comes first.
func (b *bothState) workerGone(why string) {
	if b.workerOut.Swap(true) {
		return
	}
	b.router.markDead(sideWorker)
	fmt.Fprintf(b.stderr, "the server on the cluster worker ended (%s); going on with this machine alone\n", why)
}

// takeHereOut takes this machine out for good after a state call that the
// worker took and this machine did not: its state differs from the
// worker's, so it gets no more requests and its server is stopped, which
// unloads the model here.
func (b *bothState) takeHereOut(why string) {
	b.hereGone(fmt.Sprintf("the server on this machine did not take a change of state that the worker took (%s); going on with the worker alone", why))
	go b.here.stop()
}

// ready reports whether requests can be served: both sides started or gave
// up, and one of them is up.
func (b *bothState) ready() bool {
	workerUp := b.sh.proxy.Load() != nil && !b.workerOut.Load()
	hereUp := b.hereReady.Load() && !b.hereOut.Load()
	hereSettled := b.hereReady.Load() || b.hereOut.Load()
	workerSettled := b.sh.proxy.Load() != nil || b.workerOut.Load()
	return hereSettled && workerSettled && b.calibrated.Load() && (workerUp || hereUp)
}

func (b *bothState) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !b.ready() {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, loadingBody)
		return
	}
	path := r.URL.Path
	switch {
	case r.Method == http.MethodPost && bothGeneration[path]:
		b.generate(w, r)
	case r.Method == http.MethodPost && strings.HasPrefix(path, "/slots/"):
		if a := r.URL.Query().Get("action"); a == "save" || a == "restore" {
			writeError(w, http.StatusNotImplemented, "a slot file lives on one machine, and with --where both a slot may run on either; slot save and restore need one machine (--where worker or --where here)")
			return
		}
		b.stateCall(w, r)
	case r.Method == http.MethodPost && path == "/lora-adapters":
		b.stateCall(w, r)
	case !b.workerOut.Load():
		b.sh.proxy.Load().ServeHTTP(w, r)
	default:
		b.proxy.ServeHTTP(w, r)
	}
}

func writeError(w http.ResponseWriter, code int, msg string) {
	body, _ := json.Marshal(map[string]any{"error": map[string]any{"code": code, "message": msg, "type": "server_error"}})
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	w.Write(body)
}

// endpoint is where a side's server answers.
func (b *bothState) endpoint(side int) (string, *http.Client) {
	if side == sideWorker {
		c := b.sh.conn.Load()
		return c.base, c.client
	}
	return b.here.url, b.client
}

// send passes the caller's request to one side.
func (b *bothState) send(ctx context.Context, side int, r *http.Request, body []byte) (*http.Response, error) {
	base, client := b.endpoint(side)
	u := base + r.URL.Path
	if r.URL.RawQuery != "" {
		u += "?" + r.URL.RawQuery
	}
	req, err := http.NewRequestWithContext(ctx, r.Method, u, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header = r.Header.Clone()
	req.Header.Del("Host")
	req.ContentLength = int64(len(body))
	return client.Do(req)
}

// sideOut reports whether a side's server is gone, after a request to it
// failed.
func (b *bothState) sideOut(side int) bool {
	if side == sideWorker {
		return b.workerOut.Load()
	}
	select {
	case <-b.here.done:
		return true
	default:
		return b.hereOut.Load()
	}
}

// generate sends a generation request to the side the router picks. A side
// that fails before answering anything is left out and the request goes to
// the other one; so does a request the worker's proxy answers with 502 or
// 503, which is how it says that the server behind it ended. A side that
// fails in the middle of an answer aborts the caller's connection, so the
// caller does not take a cut answer for a whole one.
func (b *bothState) generate(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return
	}
	exclude := -1
	for {
		b.stateCalls.RLock()
		t, err := b.router.acquire(r.Context(), exclude)
		b.stateCalls.RUnlock()
		if err != nil {
			if r.Context().Err() == nil {
				writeError(w, http.StatusServiceUnavailable, err.Error())
			}
			return
		}
		resp, err := b.send(r.Context(), t.side, r, body)
		if err == nil && t.side == sideWorker && exclude < 0 && !b.router.dead(sideHere) &&
			(resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusServiceUnavailable) {
			data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<10))
			resp.Body.Close()
			b.router.release(t, 0)
			b.workerGone(fmt.Sprintf("it answered %d: %s", resp.StatusCode, strings.TrimSpace(string(data))))
			exclude = sideWorker
			continue
		}
		if err != nil {
			b.router.release(t, 0)
			if r.Context().Err() != nil {
				return
			}
			if t.side == sideHere && b.sideOut(sideHere) {
				b.hereGone(fmt.Sprintf("the server on this machine ended (%v)", b.here.err))
			}
			if exclude >= 0 || b.router.dead(1-t.side) {
				writeError(w, http.StatusBadGateway, err.Error())
				return
			}
			exclude = t.side
			continue
		}
		tokens, err := relay(w, resp)
		b.router.release(t, tokens)
		if err != nil && r.Context().Err() == nil {
			panic(http.ErrAbortHandler)
		}
		return
	}
}

// relay copies an answer to the caller as it comes and returns the number
// of tokens it generated, 0 for none, and the error that cut the answer
// short on its side, nil for a whole one.
func relay(w http.ResponseWriter, resp *http.Response) (int, error) {
	defer resp.Body.Close()
	for k, v := range resp.Header {
		w.Header()[k] = v
	}
	w.WriteHeader(resp.StatusCode)
	flusher, _ := w.(http.Flusher)
	const keep = 64 << 10
	var tail []byte
	buf := make([]byte, 32<<10)
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return 0, nil
			}
			if flusher != nil {
				flusher.Flush()
			}
			tail = append(tail, buf[:n]...)
			if len(tail) > 2*keep {
				tail = append(tail[:0], tail[len(tail)-keep:]...)
			}
		}
		if err != nil {
			if err != io.EOF {
				return 0, err
			}
			break
		}
	}
	if resp.StatusCode != http.StatusOK {
		return 0, nil
	}
	return answerTokens(tail), nil
}

// answerSpeed is the generation speed of one stream in an answer, from
// llama-server's timings; 0 without them.
func answerSpeed(tail []byte) float64 {
	var tm struct {
		PredictedPerSecond float64 `json:"predicted_per_second"`
	}
	if lastObject(tail, `"timings"`, &tm) {
		return tm.PredictedPerSecond
	}
	return 0
}

// answerTokens is the number of tokens an answer generated: llama-server's
// timings (in the last chunk of a stream), else the usage the OpenAI-style
// endpoints report.
func answerTokens(tail []byte) int {
	var tm struct {
		PredictedN int `json:"predicted_n"`
	}
	if lastObject(tail, `"timings"`, &tm) && tm.PredictedN > 0 {
		return tm.PredictedN
	}
	if i := bytes.LastIndex(tail, []byte(`"completion_tokens"`)); i >= 0 {
		rest := bytes.TrimLeft(tail[i+len(`"completion_tokens"`):], " \t\r\n:")
		end := bytes.IndexFunc(rest, func(r rune) bool { return r < '0' || r > '9' })
		if end > 0 {
			if n, err := strconv.Atoi(string(rest[:end])); err == nil {
				return n
			}
		}
	}
	return 0
}

// lastObject decodes the value after the last occurrence of key in tail.
func lastObject(tail []byte, key string, v any) bool {
	i := bytes.LastIndex(tail, []byte(key))
	if i < 0 {
		return false
	}
	rest := bytes.TrimLeft(tail[i+len(key):], " \t\r\n:")
	return json.NewDecoder(bytes.NewReader(rest)).Decode(v) == nil
}

// stateCall sends a request that changes the server's state to both sides,
// the worker first, while no generation request is routed, and answers
// with the worker's answer. A call the worker refuses is not sent to this
// machine, so nothing changed anywhere; a call the worker took and this
// machine did not, or may not have, takes this machine out, so the sides
// that serve never differ.
func (b *bothState) stateCall(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return
	}
	b.stateCalls.Lock()
	defer b.stateCalls.Unlock()
	type answer struct {
		status int
		header http.Header
		body   []byte
	}
	call := func(side int) (answer, error) {
		resp, err := b.send(r.Context(), side, r, body)
		if err != nil {
			return answer{}, err
		}
		data, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			return answer{}, err
		}
		if side == sideWorker && r.URL.Path == "/lora-adapters" && resp.StatusCode == http.StatusOK {
			data = rewriteAdapterPaths(data, b.sh.args.Adapters)
		}
		return answer{resp.StatusCode, resp.Header, data}, nil
	}
	ok := func(a answer) bool { return a.status >= 200 && a.status <= 299 }
	var pick answer
	switch workerDead, hereDead := b.router.dead(sideWorker), b.router.dead(sideHere); {
	case workerDead && hereDead:
		writeError(w, http.StatusServiceUnavailable, errNoSide.Error())
		return
	case workerDead || hereDead:
		side := sideWorker
		if workerDead {
			side = sideHere
		}
		if pick, err = call(side); err != nil {
			if r.Context().Err() == nil {
				writeError(w, http.StatusBadGateway, err.Error())
			}
			return
		}
	default:
		if pick, err = call(sideWorker); err != nil {
			if r.Context().Err() == nil {
				writeError(w, http.StatusBadGateway, err.Error())
			}
			return
		}
		if !ok(pick) {
			break
		}
		if r.Context().Err() != nil {
			b.takeHereOut("the caller gave up before it reached this machine")
			return
		}
		switch a, err := call(sideHere); {
		case err != nil && r.Context().Err() != nil:
			b.takeHereOut("the caller gave up while this machine worked on it")
			return
		case err != nil:
			b.takeHereOut(err.Error())
		case !ok(a):
			b.takeHereOut(fmt.Sprintf("%d: %s", a.status, strings.TrimSpace(string(a.body))))
		}
	}
	for k, v := range pick.header {
		w.Header()[k] = v
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(pick.body)))
	w.WriteHeader(pick.status)
	w.Write(pick.body)
}

// waitHereAlone serves with the server here alone after the worker's runner
// ended; it returns when that ends too (an error) or ctx ends (nil).
func (b *bothState) waitHereAlone(ctx context.Context) error {
	// the server here may still be loading
	for !b.hereReady.Load() && !b.hereOut.Load() {
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(shimPoll):
		}
	}
	select {
	case <-ctx.Done():
		return nil
	case <-b.hereEnded:
		return errNoSide
	}
}

// afterWorker is the end of runShim with --where both, after the worker's
// run returned err.
func (b *bothState) afterWorker(ctx context.Context, err error) error {
	if err == nil || ctx.Err() != nil {
		return nil
	}
	if !errors.Is(err, errRunnerEnded) {
		return err
	}
	if b.hereOut.Load() {
		return err
	}
	b.workerGone(strings.TrimPrefix(err.Error(), errRunnerEnded.Error()+" "))
	if e := b.waitHereAlone(ctx); e != nil {
		// errRunnerEnded stays in it: the stand-in exits as after a
		// worker-only run that ended
		return fmt.Errorf("%w; %v", err, e)
	}
	return nil
}

// bothLine is the line on stderr that says where it runs.
func bothLine(label string) string {
	return "running on this machine and on the cluster worker " + label + ": --where both (experimental); requests start on the faster machine, the other one gets a share when the total is higher with it"
}

// startBoth starts the server here next to the worker's; nil and the
// reason when it cannot.
func startBoth(ctx context.Context, sh *shim, bin string, p llamaArgs, o shimOptions) (*bothState, error) {
	here, err := startHereServer(bin, p.Original, o.stdout)
	if err != nil {
		return nil, err
	}
	b := newBothState(sh, here, parallelSlots(p.Rest), o.stderr)
	go b.watchHere(ctx)
	go b.calibrate(ctx)
	return b, nil
}

// calibrationBody is a request of the calibration: about 40 tokens of
// prompt with the stream's number in it, so answers differ, 48 tokens of
// answer, nothing from the prompt cache.
func calibrationBody(i int) []byte {
	body, _ := json.Marshal(map[string]any{
		"prompt":       fmt.Sprintf("This is calibration stream number %d. Write a short story about a lighthouse keeper who counts the ships that pass at night, in plain words and short sentences.", i),
		"n_predict":    48,
		"cache_prompt": false,
	})
	return body
}

// calibrationRequest sends one request of the calibration and returns the
// speed of its stream.
func calibrationRequest(ctx context.Context, client *http.Client, base string, i int) (float64, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/completion", bytes.NewReader(calibrationBody(i)))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(data)))
	}
	speed := answerSpeed(data)
	if speed <= 0 {
		return 0, errors.New("the answer has no timings")
	}
	return speed, nil
}

// calibrateSide measures a side's total at each level: that many requests
// at once, the total being the sum of their streams' speeds.
func (b *bothState) calibrateSide(ctx context.Context, side int, levels []int) ([]float64, error) {
	base, client := b.endpoint(side)
	totals := make([]float64, len(levels))
	for li, k := range levels {
		var (
			wg    sync.WaitGroup
			mu    sync.Mutex
			total float64
			first error
		)
		for i := range k {
			wg.Go(func() {
				speed, err := calibrationRequest(ctx, client, base, i)
				mu.Lock()
				defer mu.Unlock()
				if err != nil && first == nil {
					first = err
				}
				total += speed
			})
		}
		wg.Wait()
		if first != nil {
			return nil, fmt.Errorf("%d at once: %w", k, first)
		}
		totals[li] = total
	}
	return totals, nil
}

// calibrate measures both sides at the same time once both servers are up,
// before /health says ok. A side whose calibration fails is handled as one
// that did not start.
func (b *bothState) calibrate(ctx context.Context) {
	for {
		workerSettled := b.sh.conn.Load() != nil || b.workerOut.Load()
		if workerSettled && (b.hereReady.Load() || b.hereOut.Load()) {
			break
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(shimPoll):
		}
	}
	levels := calibrationLevels(b.router.sides[sideWorker].slots)
	type result struct {
		totals []float64
		err    error
		run    bool
	}
	var results [2]result
	var wg sync.WaitGroup
	if b.sh.conn.Load() != nil && !b.workerOut.Load() {
		results[sideWorker].run = true
		wg.Go(func() {
			results[sideWorker].totals, results[sideWorker].err = b.calibrateSide(ctx, sideWorker, levels)
		})
	}
	if b.hereReady.Load() && !b.hereOut.Load() {
		results[sideHere].run = true
		wg.Go(func() {
			results[sideHere].totals, results[sideHere].err = b.calibrateSide(ctx, sideHere, levels)
		})
	}
	wg.Wait()
	if ctx.Err() != nil {
		return
	}
	names := [2]string{"the cluster worker " + b.sh.worker.Label(), "this machine"}
	var top [2]float64
	for side, res := range results {
		switch {
		case !res.run:
		case res.err != nil && side == sideHere:
			b.hereGone(fmt.Sprintf("the server on this machine failed its calibration (%v); going on with the worker alone", res.err))
		case res.err != nil:
			b.router.markDead(sideWorker)
			b.sh.abort <- fmt.Errorf("its calibration failed: %v", res.err)
		default:
			top[side] = res.totals[len(res.totals)-1]
			fmt.Fprintln(b.stderr, calibrationLine(names[side], levels, res.totals))
		}
	}
	// the faster machine starts alone; the router gives the other one
	// requests only while the real total shows it pays
	if top[sideHere] > top[sideWorker] {
		b.router.setFaster(sideHere)
	}
	b.calibrated.Store(true)
}

// calibrationLine is the line on stderr with a side's calibration.
func calibrationLine(name string, levels []int, totals []float64) string {
	var ks, ts []string
	for i, k := range levels {
		ks = append(ks, strconv.Itoa(k))
		ts = append(ts, strconv.FormatFloat(totals[i], 'f', 0, 64))
	}
	return fmt.Sprintf("%s generates %s tok/s in total with %s requests at once", name, strings.Join(ts, " / "), strings.Join(ks, " / "))
}
