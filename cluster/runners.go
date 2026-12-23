package cluster

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// A worker with the runners feature runs llama-server itself for a model
// placed on it, and the main Ollama talks to it through the status port. The
// model files go to the worker's blob cache first, by digest; a runner names
// only blobs, never paths, because the status port takes requests from the
// network.

const (
	FeatureRunners        = "runners"
	FeatureSlotSave       = "slot-save" // the worker honours RunnerStart.SlotSave
	RunnerStarting        = "starting"
	RunnerReady           = "ready"
	RunnerExited          = "exited"
	DefaultRunnerLease    = 20 * time.Second // the head renews every quarter of it
	RunnerProxyPrefix     = "/v1/runners/"   // + id + "/proxy" + llama-server path
	BlobOffsetHeader      = "Upload-Offset"
	RunnerLogOffsetHeader = "Runner-Log-Offset" // response header of GET .../log: the offset of the first byte sent
)

// HEAD /v1/blobs/{ref}  -> 200 + Content-Length (complete) | 206 + Upload-Offset: n (partial) | 404
// PUT  /v1/blobs/{ref}  request headers: Upload-Offset: n (bytes the worker already has), Content-Length: the rest
//
//	-> 201 complete, digest verified | 409 {"offset": n} offset mismatch | 422 digest mismatch (partial dropped) | 507 not enough disk after eviction
type BlobOffset struct {
	Offset int64 `json:"offset"`
}

type RunnerStart struct {
	Model        string            `json:"model"`               // display name, for status only
	Blob         string            `json:"blob"`                // "sha256-<hex>" of the main GGUF
	Projector    []string          `json:"projector,omitempty"` // blob refs, passed as --mmproj
	Draft        string            `json:"draft,omitempty"`     // blob ref, passed as --spec-draft-model
	Adapters     []string          `json:"adapters,omitempty"`  // blob refs, passed as --lora
	Args         []string          `json:"args"`                // llama-server args; must pass RunnerArgAllowed
	Env          map[string]string `json:"env,omitempty"`       // keys must pass RunnerEnvAllowed
	LeaseSeconds int               `json:"lease_seconds"`       // 0 = DefaultRunnerLease
	Head         string            `json:"head"`                // hostname of the head, for status only
	// SlotSave gives the runner a private directory of the worker as
	// --slot-save-path, removed when the runner ends: llama-server refuses
	// slot erase, save and restore without one.
	SlotSave bool `json:"slot_save,omitempty"`
}

type RunnerInfo struct {
	ID        string    `json:"id"` // "r<seq>-<16 hex random>": unguessable, it is the only key to the proxy
	Model     string    `json:"model"`
	Blob      string    `json:"blob"`
	State     string    `json:"state"` // RunnerStarting | RunnerReady | RunnerExited
	PID       int       `json:"pid"`   // on the worker
	Port      int       `json:"port"`  // on 127.0.0.1 of the worker, informational
	StartedAt time.Time `json:"started_at"`
	LeaseEnd  time.Time `json:"lease_end"`
	Head      string    `json:"head,omitempty"`
	LastLine  string    `json:"last_line,omitempty"` // last output line, e.g. the load error
	Exit      string    `json:"exit,omitempty"`      // why it ended: "exit status 1", "lease ran out", "stopped"
}

// POST   /v1/runners               RunnerStart -> 201 RunnerInfo (state starting) | 400 arg/env/blob ref refused | 404 a blob is not in the cache
// GET    /v1/runners/{id}          -> 200 RunnerInfo | 404
// POST   /v1/runners/{id}/renew    -> 200 RunnerInfo | 404
// DELETE /v1/runners/{id}          -> 204, also for an unknown id
// GET    /v1/runners/{id}/log?offset=N -> 200, header Runner-Log-Offset, body: output from max(N, oldest kept) on, followed until exit | 404
// ANY    /v1/runners/{id}/proxy/{path...} -> reverse proxy to http://127.0.0.1:<port>/{path} | 404 unknown id | 503 not ready yet or exited

// BlobRef normalises "sha256:<hex>" or "sha256-<hex>" (or a path whose base
// name is one) to "sha256-<hex>"; an error for anything else.
func BlobRef(digestOrPath string) (string, error) {
	base := filepath.Base(digestOrPath)
	hex, ok := strings.CutPrefix(base, "sha256-")
	if !ok {
		hex, ok = strings.CutPrefix(base, "sha256:")
	}
	if !ok || len(hex) != 64 || strings.Trim(hex, "0123456789abcdef") != "" {
		return "", fmt.Errorf("not a sha256 blob: %q", digestOrPath)
	}
	return "sha256-" + hex, nil
}

// runnerArgs are the llama-server flags a runner may get, each with whether
// it takes a value. The value is skipped whatever it looks like, so a chat
// template starting with "--" is not read as a flag. Everything not here is
// refused: flags that name a file or an address on the worker (the model
// files come only from blob refs, the worker picks host and port) and flags
// whose effect is about the head's machine (devices, threads, fit).
var runnerArgs = map[string]bool{
	"-c": true, "--ctx-size": true,
	"-np": true, "--parallel": true,
	"--kv-unified": false,
	"--cache-ram":  true,
	"--jinja":      false, "--no-jinja": false,
	"--chat-template":    true,
	"--reasoning-format": true,
	"--reasoning-budget": true,
	"--cache-type-k":     true,
	"--cache-type-v":     true,
	"-fa":                true, "--flash-attn": true,
	"-b": true, "--batch-size": true,
	"-ub": true, "--ubatch-size": true,
	"--embedding": false, "--embeddings": false,
	"--pooling":       true,
	"--rerank":        false,
	"--context-shift": false, "--no-context-shift": false,
	"--keep": true,
	"-n":     true, "--n-predict": true,
	"--image-min-tokens": true,
	"--image-max-tokens": true,
	"--mmproj-offload":   false, "--no-mmproj-offload": false,
	"--spec-type":                      true,
	"--spec-draft-n-max":               true,
	"--spec-draft-n-min":               true,
	"--spec-draft-p-min":               true,
	"--spec-draft-backend-sampling":    false,
	"--no-spec-draft-backend-sampling": false,
	"-ngld":                            true,
	"--verbosity":                      true, "-lv": true,
	// the head asks for these log settings so that it can parse the memory
	// lines of the runner's output as it does for a local llama-server
	"--log-verbosity":     true,
	"--no-log-prefix":     false,
	"--no-log-timestamps": false,
	"--no-warmup":         false,
	"--swa-full":          false,
	"--override-kv":       true,
	"--no-webui":          false,
	"--offline":           false,
	// the head sends "--load-mode none" when the model asks not to use mmap
	"--load-mode": true,
	// sampling defaults and server switches a program that starts
	// llama-server itself passes; none names a file, an address or a device.
	// POST /props of --props only answers success in this llama.cpp, and
	// POST /lora-adapters of --lora-init-without-apply sets the scales of
	// the adapters loaded at start by id, never a path.
	"--seed": true, "-s": true,
	"--temp":                    true,
	"--top-k":                   true,
	"--top-p":                   true,
	"--min-p":                   true,
	"--repeat-penalty":          true,
	"--repeat-last-n":           true,
	"--presence-penalty":        true,
	"--frequency-penalty":       true,
	"--lora-init-without-apply": false,
	"--metrics":                 false,
	"--slots":                   false, "--no-slots": false,
	"--props": false,
	"-cb":     false, "--cont-batching": false,
	"-nocb": false, "--no-cont-batching": false,
	"--timeout": true, "-to": true,
	"--alias": true, "-a": true,
	"--threads-http": true,
}

// RunnerArgAllowed returns nil when every flag is on the allowlist; the
// error names the first refused flag.
func RunnerArgAllowed(args []string) error {
	for i := 0; i < len(args); i++ {
		a := args[i]
		value, ok := runnerArgs[a]
		if !ok {
			return fmt.Errorf("llama-server argument %q is not allowed on a cluster worker", a)
		}
		if value {
			if i+1 >= len(args) {
				return fmt.Errorf("llama-server argument %q needs a value", a)
			}
			i++
		}
	}
	return nil
}

// RunnerEnvAllowed reports whether a runner may get the environment
// variable; only the media marker, which must match what the head puts into
// prompts.
func RunnerEnvAllowed(key string) bool {
	return key == "LLAMA_MEDIA_MARKER"
}

var ErrRunnerGone = errors.New("the runner on the cluster worker is gone")

// RemoteRunner is a runner the head started on a worker.
type RemoteRunner struct {
	Worker Worker
	Info   RunnerInfo
}

// workerHost is the Host header of every request to the status port of a
// worker. The worker refuses names it does not know, so that a web page
// cannot reach the port through a DNS name of its own; this one it knows,
// whatever address the worker is configured by.
const workerHost = "cluster-worker"

// runnerHost is the host of every runner URL; RouteTransport ignores it.
const runnerHost = "http://" + workerHost

// WorkerHasRunners reports whether the worker runs models itself. The
// environment OLLAMA_CLUSTER_NATIVE=0 turns it off, for comparing with RPC
// and as a way out when a native runner misbehaves.
func WorkerHasRunners(ctx context.Context, w Worker) bool {
	if os.Getenv("OLLAMA_CLUSTER_NATIVE") == "0" {
		return false
	}
	return CheckWorker(ctx, w).Status.HasFeature(FeatureRunners)
}

// WorkerHasBlob reports whether the worker holds the whole blob ref with size
// bytes, without sending anything; false when it cannot tell within ctx.
func WorkerHasBlob(ctx context.Context, w Worker, ref string, size int64) bool {
	ref, err := BlobRef(ref)
	if err != nil {
		return false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodHead, runnerHost+"/v1/blobs/"+ref, nil)
	if err != nil {
		return false
	}
	resp, err := runnerClient(w).Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK && resp.ContentLength == size
}

// EnsureBlob makes sure the worker has the file at path as blob ref,
// uploading what it lacks. An upload that broke off resumes from what the
// worker kept when it is called again.
func EnsureBlob(ctx context.Context, w Worker, ref, path string, progress func(done, total int64)) error {
	ref, err := BlobRef(ref)
	if err != nil {
		return err
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return err
	}
	size := fi.Size()
	client := runnerClient(w)
	u := runnerHost + "/v1/blobs/" + ref

	headCtx, cancel := context.WithTimeout(ctx, blobHeadTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(headCtx, http.MethodHead, u, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("worker %s: checking model file %s: %w", w.Label(), ref, err)
	}
	resp.Body.Close()
	var offset int64
	switch resp.StatusCode {
	case http.StatusOK:
		if resp.ContentLength == size {
			if progress != nil {
				progress(size, size)
			}
			return nil
		}
		return fmt.Errorf("worker %s: model file %s has %d bytes there, %d here", w.Label(), ref, resp.ContentLength, size)
	case http.StatusPartialContent:
		offset, err = strconv.ParseInt(resp.Header.Get(BlobOffsetHeader), 10, 64)
		if err != nil || offset < 0 || offset > size {
			return fmt.Errorf("worker %s: model file %s: bad %s %q", w.Label(), ref, BlobOffsetHeader, resp.Header.Get(BlobOffsetHeader))
		}
	case http.StatusNotFound:
	default:
		return fmt.Errorf("worker %s: checking model file %s: %s", w.Label(), ref, resp.Status)
	}

	for attempt := 0; ; attempt++ {
		next, err := putBlob(ctx, client, w, u, ref, f, offset, size, progress)
		if err == nil {
			return nil
		}
		// another upload of the same file moved on, or the worker dropped a
		// partial: start once more from where it says it is
		if next < 0 || attempt > 0 {
			return err
		}
		offset = next
	}
}

// putBlob sends the file from offset on. It returns the offset the worker
// asks for on 409, else -1.
func putBlob(ctx context.Context, client *http.Client, w Worker, u, ref string, f *os.File, offset, size int64, progress func(done, total int64)) (int64, error) {
	// A route that silently drops packets leaves the upload waiting until
	// TCP gives up, which takes many minutes: a watchdog ends it once the
	// worker took no byte for blobStallTimeout. What arrived stays on the
	// worker and the next try resumes from there.
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	stallAfter := blobStallTimeout
	var last atomic.Int64
	last.Store(time.Now().UnixNano())
	watched := make(chan struct{})
	defer close(watched)
	go func() {
		tick := time.NewTicker(stallAfter / 4)
		defer tick.Stop()
		for {
			select {
			case <-watched:
				return
			case <-tick.C:
				if time.Since(time.Unix(0, last.Load())) > stallAfter {
					cancel(errBlobStalled)
					return
				}
			}
		}
	}()

	var body io.Reader = http.NoBody
	if size > offset {
		body = &progressReader{r: io.NewSectionReader(f, offset, size-offset), done: offset, total: size, progress: progress, last: &last}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, u, body)
	if err != nil {
		return -1, err
	}
	req.ContentLength = size - offset
	req.Header.Set(BlobOffsetHeader, strconv.FormatInt(offset, 10))
	resp, err := client.Do(req)
	if err != nil {
		if errors.Is(context.Cause(ctx), errBlobStalled) {
			err = fmt.Errorf("%w: the worker took no byte for %s", errBlobStalled, stallAfter)
		}
		return -1, fmt.Errorf("worker %s: uploading model file %s: %w", w.Label(), ref, err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusCreated, http.StatusOK:
		return -1, nil
	case http.StatusConflict:
		var o BlobOffset
		if err := json.NewDecoder(resp.Body).Decode(&o); err != nil || o.Offset < 0 || o.Offset > size {
			return -1, fmt.Errorf("worker %s: uploading model file %s: %s", w.Label(), ref, resp.Status)
		}
		return o.Offset, fmt.Errorf("worker %s: uploading model file %s: the worker has %d bytes, not %d", w.Label(), ref, o.Offset, offset)
	case http.StatusUnprocessableEntity:
		return -1, fmt.Errorf("worker %s: model file %s arrived damaged (digest mismatch)", w.Label(), ref)
	case http.StatusInsufficientStorage:
		return -1, fmt.Errorf("worker %s: no disk space for model file %s: %s: %w", w.Label(), ref, answerText(resp), ErrWorkerBusy)
	default:
		return -1, fmt.Errorf("worker %s: uploading model file %s: %s", w.Label(), ref, answerText(resp))
	}
}

// progressReader reports the bytes of an upload as they are read.
type progressReader struct {
	r           io.Reader
	done, total int64
	progress    func(done, total int64)
	last        *atomic.Int64 // UnixNano of the last byte read, for the stall watchdog
}

func (p *progressReader) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	p.done += int64(n)
	if n > 0 {
		p.last.Store(time.Now().UnixNano())
		if p.progress != nil {
			p.progress(p.done, p.total)
		}
	}
	return n, err
}

// The worker answers these at once; a route that drops packets would
// otherwise hold the load until TCP gives up. Tests shorten them.
var (
	blobHeadTimeout    = 10 * time.Second
	runnerStartTimeout = 10 * time.Second
	blobStallTimeout   = 30 * time.Second
)

var errBlobStalled = errors.New("the upload stalled")

// answerText is the status and the start of the body of an answer, which
// for a refused runner says which argument or blob.
func answerText(resp *http.Response) string {
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
	if s := strings.TrimSpace(string(b)); s != "" {
		return resp.Status + ": " + s
	}
	return resp.Status
}

// StartRunner starts llama-server on the worker. The runner answers on
// BaseURL once its state is ready.
func StartRunner(ctx context.Context, w Worker, req RunnerStart) (*RemoteRunner, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, runnerStartTimeout)
	defer cancel()
	info, err := runnerCall(ctx, w, http.MethodPost, "/v1/runners", body, "starting the runner", http.StatusCreated)
	if err != nil {
		return nil, err
	}
	return &RemoteRunner{Worker: w, Info: info}, nil
}

// Renew extends the lease of the runner; ErrRunnerGone when the worker no
// longer has it.
func (r *RemoteRunner) Renew(ctx context.Context) (RunnerInfo, error) {
	return runnerCall(ctx, r.Worker, http.MethodPost, RunnerProxyPrefix+r.Info.ID+"/renew", nil, "renewing the runner", http.StatusOK)
}

// Get reads the state of the runner; ErrRunnerGone when the worker no
// longer has it.
func (r *RemoteRunner) Get(ctx context.Context) (RunnerInfo, error) {
	return runnerCall(ctx, r.Worker, http.MethodGet, RunnerProxyPrefix+r.Info.ID, nil, "reading the runner", http.StatusOK)
}

// Stop ends the runner. A runner the worker no longer has counts as stopped.
func (r *RemoteRunner) Stop(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, runnerHost+RunnerProxyPrefix+r.Info.ID, nil)
	if err != nil {
		return err
	}
	resp, err := runnerClient(r.Worker).Do(req)
	if err != nil {
		return fmt.Errorf("worker %s: stopping the runner: %w", r.Worker.Label(), err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusNoContent, http.StatusOK, http.StatusNotFound:
		return nil
	default:
		return fmt.Errorf("worker %s: stopping the runner: %s", r.Worker.Label(), answerText(resp))
	}
}

// BaseURL is where the runner's llama-server API is; append its paths. The
// host is ignored by RouteTransport.
func (r *RemoteRunner) BaseURL() string {
	return runnerHost + RunnerProxyPrefix + r.Info.ID + "/proxy"
}

// Log copies the runner's output from offset into out and follows it until
// the runner exits (nil), ctx ends or the connection breaks (error). next is
// the offset to resume from.
func (r *RemoteRunner) Log(ctx context.Context, offset int64, out io.Writer) (next int64, err error) {
	u := runnerHost + RunnerProxyPrefix + r.Info.ID + "/log?offset=" + url.QueryEscape(strconv.FormatInt(offset, 10))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return offset, err
	}
	resp, err := runnerClient(r.Worker).Do(req)
	if err != nil {
		return offset, fmt.Errorf("worker %s: reading the runner output: %w", r.Worker.Label(), err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
	case http.StatusNotFound:
		return offset, ErrRunnerGone
	default:
		return offset, fmt.Errorf("worker %s: reading the runner output: %s", r.Worker.Label(), answerText(resp))
	}
	// the worker keeps only the end of the output, so it may start later
	// than asked
	start := offset
	if h := resp.Header.Get(RunnerLogOffsetHeader); h != "" {
		if start, err = strconv.ParseInt(h, 10, 64); err != nil {
			return offset, fmt.Errorf("worker %s: reading the runner output: bad %s %q", r.Worker.Label(), RunnerLogOffsetHeader, h)
		}
	}
	n, err := io.Copy(out, resp.Body)
	if err != nil {
		return start + n, fmt.Errorf("worker %s: reading the runner output: %w", r.Worker.Label(), err)
	}
	return start + n, nil
}

// runnerCall sends one runner request and decodes the RunnerInfo of the
// answer with status want; 404 is ErrRunnerGone.
func runnerCall(ctx context.Context, w Worker, method, path string, body []byte, what string, want int) (RunnerInfo, error) {
	var info RunnerInfo
	var rd io.Reader
	if body != nil {
		rd = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, runnerHost+path, rd)
	if err != nil {
		return info, err
	}
	if method == http.MethodPost {
		// the worker takes commands only as JSON, also those without a body
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := runnerClient(w).Do(req)
	if err != nil {
		return info, fmt.Errorf("worker %s: %s: %w", w.Label(), what, err)
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == want:
	case resp.StatusCode == http.StatusNotFound && path != "/v1/runners":
		// a start answered 404 names a blob the cache lacks, which the
		// default case reports with the answer's text
		return info, ErrRunnerGone
	default:
		return info, fmt.Errorf("worker %s: %s: %s", w.Label(), what, answerText(resp))
	}
	if err := json.NewDecoder(resp.Body).Decode(&info); err != nil {
		return info, fmt.Errorf("worker %s: %s: %w", w.Label(), what, err)
	}
	return info, nil
}

var (
	runnerClientsMu sync.Mutex
	runnerClients   = map[string]*http.Client{}
)

// runnerClient is the client for a worker's runner endpoints. It is kept
// per worker so the lease renewals reuse a connection.
func runnerClient(w Worker) *http.Client {
	key := w.Name + "|" + w.Addr + "|" + strconv.Itoa(w.statusPort())
	runnerClientsMu.Lock()
	defer runnerClientsMu.Unlock()
	c, ok := runnerClients[key]
	if !ok {
		c = &http.Client{Transport: RouteTransport(w)}
		runnerClients[key] = c
	}
	return c
}

// RouteTransport dials the status port of the worker over the route that is
// up at each new connection (cable first, then the local network), whatever
// host the URL names.
func RouteTransport(w Worker) http.RoundTripper {
	return routeTransport(func(ctx context.Context) (net.Conn, error) {
		return dialWorker(ctx, w)
	})
}

func routeTransport(dial func(ctx context.Context) (net.Conn, error)) *http.Transport {
	return &http.Transport{
		Proxy: nil,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dial(ctx)
		},
		IdleConnTimeout: 5 * time.Second,
	}
}

// RunnerTransport is RouteTransport for the requests to one runner. When
// the runner ends here (stopped, its lease lost, the worker unreachable),
// Close cuts every connection it made, so a request waiting on a route that
// silently drops packets fails at once with the reason instead of when TCP
// gives up.
type RunnerTransport struct {
	base   *http.Transport
	mu     sync.Mutex
	conns  map[*runnerConn]struct{}
	reason error
}

// NewRunnerTransport returns a RunnerTransport to the worker.
func NewRunnerTransport(w Worker) *RunnerTransport {
	t := &RunnerTransport{conns: map[*runnerConn]struct{}{}}
	t.base = routeTransport(func(ctx context.Context) (net.Conn, error) {
		c, err := dialWorker(ctx, w)
		if err != nil {
			return nil, err
		}
		t.mu.Lock()
		defer t.mu.Unlock()
		if t.reason != nil {
			c.Close()
			return nil, t.reason
		}
		rc := &runnerConn{Conn: c, t: t}
		t.conns[rc] = struct{}{}
		return rc, nil
	})
	return t
}

func (t *RunnerTransport) closedReason() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.reason
}

func (t *RunnerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if r := t.closedReason(); r != nil {
		return nil, r
	}
	resp, err := t.base.RoundTrip(req)
	if err != nil {
		if r := t.closedReason(); r != nil {
			return nil, r
		}
		return nil, err
	}
	resp.Body = &runnerBody{ReadCloser: resp.Body, t: t}
	return resp, nil
}

// Close cuts all connections, idle and in use, and fails every request
// from now on with reason (ErrRunnerGone when nil). The first reason stays.
func (t *RunnerTransport) Close(reason error) {
	if reason == nil {
		reason = ErrRunnerGone
	}
	t.mu.Lock()
	if t.reason == nil {
		t.reason = reason
	}
	conns := t.conns
	t.conns = map[*runnerConn]struct{}{}
	t.mu.Unlock()
	for c := range conns {
		c.Conn.Close()
	}
	t.base.CloseIdleConnections()
}

// runnerConn leaves the set of its transport when it closes.
type runnerConn struct {
	net.Conn
	t *RunnerTransport
}

func (c *runnerConn) Close() error {
	c.t.mu.Lock()
	delete(c.t.conns, c)
	c.t.mu.Unlock()
	return c.Conn.Close()
}

// runnerBody gives a response cut by Close the runner's reason as its error.
type runnerBody struct {
	io.ReadCloser
	t *RunnerTransport
}

func (b *runnerBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err != nil && err != io.EOF {
		if r := b.t.closedReason(); r != nil {
			return n, r
		}
	}
	return n, err
}

// routeDial connects to one route; tests replace it.
var routeDial = func(ctx context.Context, network, addr string) (net.Conn, error) {
	return (&net.Dialer{Timeout: probeTimeout}).DialContext(ctx, network, addr)
}

// routeConfigLoad reads the configuration for RouteTransport; tests replace
// it.
var routeConfigLoad = LoadConfig

// routeConfigTTL is how long RouteTransport reuses the configuration it
// read. Reading it looks up the self-assigned cable, which is too slow for
// every connection, while a cable plugged in again has new addresses.
const routeConfigTTL = 2 * time.Second

var (
	routeConfigMu sync.Mutex
	routeConfig   *Config
	routeConfigAt time.Time
)

// currentWorker is w as the configuration describes it now, so with the
// cable found by name at this moment. A worker the configuration does not
// list (or a configuration that cannot be read) is used as given.
func currentWorker(w Worker) Worker {
	routeConfigMu.Lock()
	if routeConfigAt.IsZero() || time.Since(routeConfigAt) > routeConfigTTL {
		cfg, err := routeConfigLoad()
		if err != nil {
			cfg = nil
		}
		routeConfig, routeConfigAt = cfg, time.Now()
	}
	cfg := routeConfig
	routeConfigMu.Unlock()
	if cfg == nil {
		return w
	}
	for _, c := range cfg.ActiveWorkers() {
		if c.statusPort() != w.statusPort() {
			continue
		}
		if w.Name != "" && c.Name == w.Name {
			return c
		}
		// the worker may be given as reached over one of its routes
		if w.Name == "" {
			for _, r := range c.Routes() {
				if r.Addr == w.Addr {
					return c
				}
			}
		}
	}
	return w
}

// dialWorker connects to the status port of the worker over the first route
// that answers, trying the routes that are up best first; each has
// routeHeadStart before the next one is tried next to it, as in CheckWorker.
func dialWorker(ctx context.Context, w Worker) (net.Conn, error) {
	cur := currentWorker(w)
	routes := cur.Routes()
	local := localAddrs()
	var try []Route
	for _, r := range routes {
		if routeUp(r, local) {
			try = append(try, r)
		}
	}
	if len(try) == 0 {
		// a container may not see the interfaces of its host
		try = routes
	}
	if len(try) == 0 {
		return nil, fmt.Errorf("worker %s: no route", cur.Label())
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	type dialed struct {
		conn net.Conn
		addr string
		err  error
	}
	results := make(chan dialed, len(try))
	started, pending := 0, 0
	var headStart <-chan time.Time
	startNext := func() {
		addr := cur.Via(try[started]).StatusAddr()
		started++
		pending++
		go func() {
			c, err := routeDial(ctx, "tcp", addr)
			results <- dialed{c, addr, err}
		}()
		headStart = nil
		if started < len(try) {
			headStart = time.After(routeHeadStart)
		}
	}

	var errs []error
	for started < len(try) || pending > 0 {
		if pending == 0 {
			startNext()
		}
		select {
		case d := <-results:
			pending--
			if d.err == nil {
				// the dials still running are cancelled; one that connects
				// anyway is closed
				go func(n int) {
					for range n {
						if late := <-results; late.conn != nil {
							late.conn.Close()
						}
					}
				}(pending)
				return d.conn, nil
			}
			errs = append(errs, fmt.Errorf("%s: %w", d.addr, d.err))
			if started < len(try) {
				// a route that failed gives up the rest of its head start
				startNext()
			}
		case <-headStart:
			startNext()
		}
	}
	return nil, fmt.Errorf("worker %s: no route answered: %w", cur.Label(), errors.Join(errs...))
}
