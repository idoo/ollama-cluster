package cluster

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestRunnerArgAllowed(t *testing.T) {
	ok := [][]string{
		strings.Fields("-c 4096 -np 4 --jinja --flash-attn on -b 512 -ub 512 --cache-type-k f16 --spec-type draft-simple --spec-draft-n-max 16"),
		strings.Fields("--no-webui --offline -c 8192 -np 16 --kv-unified --cache-ram 0 --log-verbosity 4 --no-log-prefix --no-log-timestamps"),
		strings.Fields("--no-jinja --chat-template chatml --context-shift --keep 4 --embedding --pooling mean --no-mmproj-offload --image-min-tokens 1024"),
		strings.Fields("--spec-draft-backend-sampling -ngld 999 --load-mode none --override-kv a.b=int:1"),
		// a value is never read as a flag
		{"--chat-template", "--model"},
		{"--override-kv", "--host=0.0.0.0"},
		nil,
	}
	for _, args := range ok {
		if err := RunnerArgAllowed(args); err != nil {
			t.Errorf("%q: %v", args, err)
		}
	}

	refused := []string{"-m", "--model", "--mmproj", "--lora", "--spec-draft-model", "-md", "--model-draft", "--host", "--port", "--rpc", "--device", "--fit", "--fit-target", "-t", "--threads", "--log-file", "--slot-save-path", "--chat-template-file", "--grammar-file", "--api-key-file", "--ssl-key-file", "-ngl", "--split-mode", "--main-gpu", "--chat-template=x", "/etc/passwd"}
	for _, flag := range refused {
		err := RunnerArgAllowed([]string{"-c", "4096", flag, "x"})
		if err == nil || !strings.Contains(err.Error(), strconv.Quote(flag)) {
			t.Errorf("%s: got %v, want it refused by name", flag, err)
		}
	}
	// after a flag without a value the next word is a flag again
	if err := RunnerArgAllowed([]string{"--jinja", "--model", "x"}); err == nil {
		t.Error("--model after --jinja was allowed")
	}
	if err := RunnerArgAllowed([]string{"--chat-template", "x", "--model", "y"}); err == nil || !strings.Contains(err.Error(), `"--model"`) {
		t.Errorf("--model after a value: %v", err)
	}
	if err := RunnerArgAllowed([]string{"-c"}); err == nil {
		t.Error("-c without a value was allowed")
	}
}

func TestRunnerEnvAllowed(t *testing.T) {
	if !RunnerEnvAllowed("LLAMA_MEDIA_MARKER") {
		t.Error("media marker refused")
	}
	for _, k := range []string{"LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "PATH", ""} {
		if RunnerEnvAllowed(k) {
			t.Errorf("%q allowed", k)
		}
	}
}

func TestBlobRef(t *testing.T) {
	hex := strings.Repeat("ab12", 16)
	want := "sha256-" + hex
	for _, in := range []string{"sha256:" + hex, "sha256-" + hex, "/Users/x/.ollama/models/blobs/sha256-" + hex} {
		got, err := BlobRef(in)
		if err != nil || got != want {
			t.Errorf("BlobRef(%q) = %q, %v", in, got, err)
		}
	}
	for _, in := range []string{"", "sha256-" + hex[:63], "sha256-" + strings.ToUpper(hex), "md5-" + hex, "../sha256-" + hex + "x"} {
		if got, err := BlobRef(in); err == nil {
			t.Errorf("BlobRef(%q) = %q, want an error", in, got)
		}
	}
}

// fakeRunnerRoutes sends every connection of RouteTransport to srv and records the
// route addresses dialled. Addresses in down fail to connect.
func fakeRunnerRoutes(t *testing.T, srv *httptest.Server, local []string, down ...string) *[]string {
	t.Helper()
	var mu sync.Mutex
	var dialed []string
	oldDial, oldLoad, oldLocal := routeDial, routeConfigLoad, localAddrs
	routeDial = func(ctx context.Context, network, addr string) (net.Conn, error) {
		mu.Lock()
		dialed = append(dialed, addr)
		mu.Unlock()
		for _, d := range down {
			if strings.HasPrefix(addr, d+":") {
				return nil, errors.New("connection refused")
			}
		}
		var d net.Dialer
		return d.DialContext(ctx, network, srv.Listener.Addr().String())
	}
	routeConfigLoad = func() (*Config, error) { return nil, os.ErrNotExist }
	localAddrs = func() []string { return local }
	routeConfigMu.Lock()
	routeConfig, routeConfigAt = nil, time.Time{}
	routeConfigMu.Unlock()
	t.Cleanup(func() {
		routeDial, routeConfigLoad, localAddrs = oldDial, oldLoad, oldLocal
		routeConfigMu.Lock()
		routeConfig, routeConfigAt = nil, time.Time{}
		routeConfigMu.Unlock()
	})
	return &dialed
}

func testWorker(name string) Worker {
	return Worker{
		Name: name, Addr: "10.0.0.1", LocalAddr: "10.0.0.2", Kind: RouteDirect,
		LAN: &Route{Kind: RouteLAN, Addr: "192.168.1.5", LocalAddr: "192.168.1.6"},
	}
}

func TestRouteTransportSecondRoute(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "ok")
	}))
	defer srv.Close()
	w := testWorker("rt-down")

	get := func() {
		t.Helper()
		resp, err := (&http.Client{Transport: RouteTransport(w)}).Get("http://cluster-worker/x")
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
	}

	// the cable's end is missing here: only the local network is dialled
	dialed := fakeRunnerRoutes(t, srv, []string{"192.168.1.6"})
	get()
	if want := []string{"192.168.1.5:50053"}; fmt.Sprint(*dialed) != fmt.Sprint(want) {
		t.Errorf("dialed %v, want %v", *dialed, want)
	}

	// both routes look up but the cable does not answer
	dialed = fakeRunnerRoutes(t, srv, []string{"10.0.0.2", "192.168.1.6"}, "10.0.0.1")
	get()
	if want := []string{"10.0.0.1:50053", "192.168.1.5:50053"}; fmt.Sprint(*dialed) != fmt.Sprint(want) {
		t.Errorf("dialed %v, want %v", *dialed, want)
	}
}

func TestRouteTransportHeadStart(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	defer srv.Close()
	fakeRunnerRoutes(t, srv, []string{"10.0.0.2", "192.168.1.6"})
	old := routeHeadStart
	routeHeadStart = 20 * time.Millisecond
	t.Cleanup(func() { routeHeadStart = old })
	fake := routeDial
	routeDial = func(ctx context.Context, network, addr string) (net.Conn, error) {
		if strings.HasPrefix(addr, "10.0.0.1:") {
			// a cable whose other end is down: no answer at all
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return fake(ctx, network, addr)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	conn, err := dialWorker(ctx, testWorker("rt-slow"))
	if err != nil {
		t.Fatal(err)
	}
	conn.Close()
}

// blobServer is a worker blob cache in memory that cuts the connection of
// the first upload after cut bytes.
type blobServer struct {
	mu      sync.Mutex
	data    []byte
	size    int64
	cut     int64
	puts    []string // Upload-Offset of each PUT
	conflct int64    // answer the next PUT with 409 and this offset, when >= 0
	// stall makes the cut upload stop reading until release is closed, as
	// a route that drops packets does; hangHead leaves HEAD unanswered.
	// The server notices a closed connection only once the body is read, so
	// a stalled upload is released by the test.
	stall    bool
	release  chan struct{}
	hangHead bool
}

func (b *blobServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b.mu.Lock()
	defer b.mu.Unlock()
	switch r.Method {
	case http.MethodHead:
		if b.hangHead {
			b.mu.Unlock()
			<-r.Context().Done()
			b.mu.Lock()
			return
		}
		switch {
		case len(b.data) == 0:
			w.WriteHeader(http.StatusNotFound)
		case int64(len(b.data)) == b.size:
			w.Header().Set("Content-Length", strconv.Itoa(len(b.data)))
			w.WriteHeader(http.StatusOK)
		default:
			w.Header().Set(BlobOffsetHeader, strconv.Itoa(len(b.data)))
			w.WriteHeader(http.StatusPartialContent)
		}
	case http.MethodPut:
		b.puts = append(b.puts, r.Header.Get(BlobOffsetHeader))
		if b.conflct >= 0 {
			w.WriteHeader(http.StatusConflict)
			fmt.Fprintf(w, `{"offset":%d}`, b.conflct)
			b.conflct = -1
			return
		}
		if off, _ := strconv.Atoi(r.Header.Get(BlobOffsetHeader)); off != len(b.data) {
			w.WriteHeader(http.StatusConflict)
			fmt.Fprintf(w, `{"offset":%d}`, len(b.data))
			return
		}
		if r.ContentLength != b.size-int64(len(b.data)) {
			http.Error(w, "bad length", http.StatusBadRequest)
			return
		}
		if b.cut > 0 {
			part, _ := io.ReadAll(io.LimitReader(r.Body, b.cut))
			b.data = append(b.data, part...)
			b.cut = 0
			if b.stall {
				b.mu.Unlock()
				<-b.release
				b.mu.Lock()
				return
			}
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close()
			}
			return
		}
		rest, err := io.ReadAll(r.Body)
		if err != nil {
			return
		}
		b.data = append(b.data, rest...)
		w.WriteHeader(http.StatusCreated)
	}
}

func writeBlobFile(t *testing.T, size int) (string, []byte) {
	t.Helper()
	content := bytes.Repeat([]byte("0123456789abcdef"), size/16)
	path := filepath.Join(t.TempDir(), "sha256-"+strings.Repeat("0", 64))
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
	return path, content
}

func TestEnsureBlobResumes(t *testing.T) {
	path, content := writeBlobFile(t, 3<<20)
	bs := &blobServer{size: int64(len(content)), cut: 1 << 20, conflct: -1}
	srv := httptest.NewServer(bs)
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	w := testWorker("blob-resume")
	ctx := context.Background()

	if err := EnsureBlob(ctx, w, path, path, nil); err == nil {
		t.Fatal("the cut upload reported success")
	}
	var last [2]int64
	if err := EnsureBlob(ctx, w, path, path, func(done, total int64) { last = [2]int64{done, total} }); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(bs.data, content) {
		t.Fatalf("worker has %d bytes, want the file's %d", len(bs.data), len(content))
	}
	if want := []string{"0", "1048576"}; fmt.Sprint(bs.puts) != fmt.Sprint(want) {
		t.Errorf("PUT offsets %v, want %v", bs.puts, want)
	}
	if last != [2]int64{int64(len(content)), int64(len(content))} {
		t.Errorf("last progress %v", last)
	}
	// complete: nothing more is sent
	if err := EnsureBlob(ctx, w, path, path, nil); err != nil || len(bs.puts) != 2 {
		t.Errorf("complete blob: %v, %d PUTs", err, len(bs.puts))
	}
}

func TestEnsureBlobHeadTimeout(t *testing.T) {
	path, _ := writeBlobFile(t, 1024)
	bs := &blobServer{size: 1024, conflct: -1, hangHead: true}
	srv := httptest.NewServer(bs)
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	old := blobHeadTimeout
	blobHeadTimeout = 100 * time.Millisecond
	t.Cleanup(func() { blobHeadTimeout = old })
	begin := time.Now()
	err := EnsureBlob(context.Background(), testWorker("blob-head-hang"), path, path, nil)
	if err == nil || time.Since(begin) > time.Second {
		t.Fatalf("hanging HEAD: %v after %s", err, time.Since(begin))
	}
}

func TestEnsureBlobStallResumes(t *testing.T) {
	path, content := writeBlobFile(t, 3<<20)
	bs := &blobServer{size: int64(len(content)), cut: 1 << 20, conflct: -1, stall: true, release: make(chan struct{})}
	srv := httptest.NewServer(bs)
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	old := blobStallTimeout
	blobStallTimeout = 200 * time.Millisecond
	t.Cleanup(func() { blobStallTimeout = old })
	w := testWorker("blob-stall")
	release := sync.OnceFunc(func() { close(bs.release) })
	defer release()

	begin := time.Now()
	err := EnsureBlob(context.Background(), w, path, path, nil)
	if !errors.Is(err, errBlobStalled) || !strings.Contains(err.Error(), "stalled") {
		t.Fatalf("stalled upload: %v", err)
	}
	if time.Since(begin) > 2*time.Second {
		t.Errorf("stall noticed after %s", time.Since(begin))
	}
	release()
	if err := EnsureBlob(context.Background(), w, path, path, nil); err != nil {
		t.Fatal(err)
	}
	bs.mu.Lock()
	defer bs.mu.Unlock()
	if !bytes.Equal(bs.data, content) || len(bs.puts) != 2 || bs.puts[1] != "1048576" {
		t.Errorf("resume: %d bytes, PUT offsets %v", len(bs.data), bs.puts)
	}
}

func TestRunnerTransportCloseCutsRequests(t *testing.T) {
	arrived := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		arrived <- struct{}{}
		<-r.Context().Done()
	}))
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	rt := NewRunnerTransport(testWorker("rt-close"))
	errc := make(chan error, 1)
	go func() {
		_, err := (&http.Client{Transport: rt}).Get("http://cluster-worker/completion")
		errc <- err
	}()
	<-arrived
	reason := errors.New("lease ran out")
	rt.Close(reason)
	select {
	case err := <-errc:
		if !errors.Is(err, reason) {
			t.Errorf("got %v, want %v", err, reason)
		}
	case <-time.After(time.Second):
		t.Fatal("the request still waits after Close")
	}
}

func TestEnsureBlobConflictRetriesOnce(t *testing.T) {
	path, content := writeBlobFile(t, 64<<10)
	bs := &blobServer{size: int64(len(content)), conflct: 0}
	srv := httptest.NewServer(bs)
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	if err := EnsureBlob(context.Background(), testWorker("blob-409"), path, path, nil); err != nil {
		t.Fatal(err)
	}
	if len(bs.puts) != 2 || !bytes.Equal(bs.data, content) {
		t.Errorf("%d PUTs, %d bytes", len(bs.puts), len(bs.data))
	}
}

func TestRunnerLogResumeOffset(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/runners/r1-x/log" || r.URL.Query().Get("offset") != "40" {
			http.NotFound(w, r)
			return
		}
		// the worker kept only the output from 100 on
		w.Header().Set(RunnerLogOffsetHeader, "100")
		io.WriteString(w, "load_tensors: done\n")
	}))
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	r := &RemoteRunner{Worker: testWorker("log"), Info: RunnerInfo{ID: "r1-x"}}
	var out bytes.Buffer
	next, err := r.Log(context.Background(), 40, &out)
	if err != nil {
		t.Fatal(err)
	}
	if next != 100+int64(len("load_tensors: done\n")) || out.String() != "load_tensors: done\n" {
		t.Errorf("next %d, out %q", next, out.String())
	}
	r.Info.ID = "gone"
	if _, err := r.Log(context.Background(), 0, &out); !errors.Is(err, ErrRunnerGone) {
		t.Errorf("unknown runner: %v", err)
	}
}

func TestRunnerClientCalls(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method + " " + r.URL.Path {
		case "POST /v1/runners":
			w.WriteHeader(http.StatusCreated)
			io.WriteString(w, `{"id":"r1-ab","state":"starting"}`)
		case "POST /v1/runners/r1-ab/renew", "GET /v1/runners/r1-ab":
			io.WriteString(w, `{"id":"r1-ab","state":"ready"}`)
		case "DELETE /v1/runners/r1-ab", "DELETE /v1/runners/old":
			w.WriteHeader(http.StatusNoContent)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	fakeRunnerRoutes(t, srv, nil)
	ctx := context.Background()
	r, err := StartRunner(ctx, testWorker("calls"), RunnerStart{Blob: "sha256-x"})
	if err != nil || r.Info.ID != "r1-ab" || r.Info.State != RunnerStarting {
		t.Fatalf("start: %+v, %v", r, err)
	}
	if got := r.BaseURL(); got != "http://cluster-worker/v1/runners/r1-ab/proxy" {
		t.Errorf("BaseURL %s", got)
	}
	if info, err := r.Renew(ctx); err != nil || info.State != RunnerReady {
		t.Errorf("renew: %+v, %v", info, err)
	}
	if info, err := r.Get(ctx); err != nil || info.State != RunnerReady {
		t.Errorf("get: %+v, %v", info, err)
	}
	if err := r.Stop(ctx); err != nil {
		t.Errorf("stop: %v", err)
	}
	gone := &RemoteRunner{Worker: r.Worker, Info: RunnerInfo{ID: "old"}}
	if _, err := gone.Renew(ctx); !errors.Is(err, ErrRunnerGone) {
		t.Errorf("renew of an unknown runner: %v", err)
	}
	if _, err := gone.Get(ctx); !errors.Is(err, ErrRunnerGone) {
		t.Errorf("get of an unknown runner: %v", err)
	}
	if err := gone.Stop(ctx); err != nil {
		t.Errorf("stop of an unknown runner: %v", err)
	}
}

func TestWorkerHasRunners(t *testing.T) {
	old := probe
	t.Cleanup(func() { probe = old })
	features := []string{FeatureRunners}
	probes := 0
	probe = func(ctx context.Context, w Worker) (*WorkerStatus, error) {
		probes++
		return &WorkerStatus{Features: features}, nil
	}
	w := Worker{Name: "feat", Addr: "10.0.0.1"}
	if !WorkerHasRunners(context.Background(), w) {
		t.Error("worker with the feature: false")
	}
	features = nil
	if WorkerHasRunners(context.Background(), w) {
		t.Error("old worker: true")
	}
	t.Setenv("OLLAMA_CLUSTER_NATIVE", "0")
	features = []string{FeatureRunners}
	probes = 0
	if WorkerHasRunners(context.Background(), w) || probes != 0 {
		t.Errorf("OLLAMA_CLUSTER_NATIVE=0: still native or probed (%d)", probes)
	}
}
