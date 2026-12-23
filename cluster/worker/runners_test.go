package worker

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

// fakeLlama stands in for llama-server: it serves HTTP on the port the
// worker chose, writes some output and runs until it is stopped or told to
// exit.
type fakeLlama struct {
	mu      sync.Mutex
	healthy bool
	args    [][]string
	// exit ends every running fake with the error sent.
	exit chan error
	// chunks and gap shape the answer of /stream.
	chunks int
	gap    time.Duration
}

func (f *fakeLlama) setHealthy(v bool) {
	f.mu.Lock()
	f.healthy = v
	f.mu.Unlock()
}

func (f *fakeLlama) run(ctx context.Context, p *runnerProc) error {
	f.mu.Lock()
	f.args = append(f.args, slices.Clone(p.args))
	f.mu.Unlock()
	i := slices.Index(p.args, "--port")
	if i < 0 {
		return errors.New("no --port")
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(rw http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		ok := f.healthy
		f.mu.Unlock()
		if !ok {
			rw.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		rw.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/stream", func(rw http.ResponseWriter, r *http.Request) {
		fl := rw.(http.Flusher)
		for n := range f.chunks {
			if n > 0 {
				time.Sleep(f.gap)
			}
			fmt.Fprintf(rw, "chunk%d\n", n)
			fl.Flush()
		}
	})
	mux.HandleFunc("/hang", func(rw http.ResponseWriter, r *http.Request) {
		// a request that moves no bytes until the client or the runner ends
		<-r.Context().Done()
	})
	mux.HandleFunc("/", func(rw http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(rw, "%s %s?%s", r.Method, r.URL.Path, r.URL.RawQuery)
	})
	srv := &http.Server{Addr: "127.0.0.1:" + p.args[i+1], Handler: mux}
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	p.started(4242)
	fmt.Fprintln(p.out, "load_tensors: loading model")
	fmt.Fprint(p.out, "main: server is listening\n")
	defer srv.Close()
	select {
	case <-ctx.Done():
		return errors.New("signal: killed")
	case err := <-f.exit:
		return err
	case err := <-errc:
		return err
	}
}

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeClock) get() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) add(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

// runnerWorker is a worker with a fake llama-server, a fake clock and one
// blob in its cache, served over HTTP.
func runnerWorker(t *testing.T) (*Worker, *fakeLlama, *fakeClock, *httptest.Server, string) {
	t.Helper()
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	fake := &fakeLlama{healthy: true, exit: make(chan error, 1), chunks: 3, gap: 100 * time.Millisecond}
	w.runLlama = fake.run
	clock := &fakeClock{now: time.Date(2026, 11, 22, 10, 0, 0, 0, time.UTC)}
	w.now = clock.get
	srv := httptest.NewServer(w.handler())
	t.Cleanup(func() {
		srv.Close()
		w.stopRunners()
	})

	data := []byte("GGUF fake model")
	ref := blobOf(data)
	req, _ := http.NewRequest(http.MethodPut, srv.URL+"/v1/blobs/"+ref, bytes.NewReader(data))
	req.Header.Set(cluster.BlobOffsetHeader, "0")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("seeding blob: %s", resp.Status)
	}
	return w, fake, clock, srv, ref
}

func startRunner(t *testing.T, srv *httptest.Server, req cluster.RunnerStart) (int, cluster.RunnerInfo, string) {
	t.Helper()
	body, _ := json.Marshal(req)
	resp, err := http.Post(srv.URL+"/v1/runners", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var info cluster.RunnerInfo
	if resp.StatusCode == http.StatusCreated {
		if err := json.Unmarshal(raw, &info); err != nil {
			t.Fatal(err)
		}
	}
	return resp.StatusCode, info, string(raw)
}

func getRunner(t *testing.T, srv *httptest.Server, id string) (int, cluster.RunnerInfo) {
	t.Helper()
	resp, err := http.Get(srv.URL + "/v1/runners/" + id)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var info cluster.RunnerInfo
	_ = json.NewDecoder(resp.Body).Decode(&info)
	return resp.StatusCode, info
}

func waitRunner(t *testing.T, srv *httptest.Server, id, state string) cluster.RunnerInfo {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		code, info := getRunner(t, srv, id)
		if code == http.StatusOK && info.State == state {
			return info
		}
		if time.Now().After(deadline) {
			t.Fatalf("runner %s: want state %s, have %d %+v", id, state, code, info)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func deleteRunner(t *testing.T, srv *httptest.Server, id string) int {
	t.Helper()
	req, _ := http.NewRequest(http.MethodDelete, srv.URL+"/v1/runners/"+id, nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	return resp.StatusCode
}

func TestRunnerStartRefusals(t *testing.T) {
	_, _, _, srv, ref := runnerWorker(t)
	missing := "sha256-" + strings.Repeat("0", 64)
	cases := []struct {
		name string
		req  cluster.RunnerStart
		code int
		says string
	}{
		{"arg", cluster.RunnerStart{Blob: ref, Args: []string{"--model", "/etc/passwd"}}, http.StatusBadRequest, "--model"},
		{"env", cluster.RunnerStart{Blob: ref, Env: map[string]string{"DYLD_INSERT_LIBRARIES": "x"}}, http.StatusBadRequest, "DYLD_INSERT_LIBRARIES"},
		{"ref", cluster.RunnerStart{Blob: "../../etc/passwd"}, http.StatusBadRequest, "blob ref"},
		{"path as ref", cluster.RunnerStart{Blob: "/tmp/" + ref}, http.StatusBadRequest, "blob ref"},
		{"missing blob", cluster.RunnerStart{Blob: missing}, http.StatusNotFound, missing},
		{"missing projector", cluster.RunnerStart{Blob: ref, Projector: []string{missing}}, http.StatusNotFound, missing},
	}
	for _, c := range cases {
		code, _, body := startRunner(t, srv, c.req)
		if code != c.code || !strings.Contains(body, c.says) {
			t.Errorf("%s: got %d %q, want %d naming %q", c.name, code, body, c.code, c.says)
		}
	}
}

func TestRunnerReadyOnHealth(t *testing.T) {
	_, fake, _, srv, ref := runnerWorker(t)
	fake.setHealthy(false)
	code, info, body := startRunner(t, srv, cluster.RunnerStart{Model: "m", Blob: ref, Projector: []string{ref}, Args: []string{"-c", "4096", "--offline"}, Head: "head"})
	if code != http.StatusCreated || info.State != cluster.RunnerStarting || !strings.HasPrefix(info.ID, "r1-") || len(info.ID) != len("r1-")+16 {
		t.Fatalf("start: %d %q %+v", code, body, info)
	}
	time.Sleep(400 * time.Millisecond)
	if _, got := getRunner(t, srv, info.ID); got.State != cluster.RunnerStarting {
		t.Fatalf("ready before its health answered: %+v", got)
	}
	resp, err := http.Get(srv.URL + "/v1/runners/" + info.ID + "/proxy/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("proxy while starting: %s, want 503", resp.Status)
	}
	fake.setHealthy(true)
	got := waitRunner(t, srv, info.ID, cluster.RunnerReady)
	if got.PID != 4242 || got.LastLine != "main: server is listening" || got.Head != "head" {
		t.Errorf("info: %+v", got)
	}

	fake.mu.Lock()
	args := fake.args[0]
	fake.mu.Unlock()
	joined := strings.Join(args, " ")
	for flag, want := range map[string]int{"--no-webui": 1, "--offline": 1, "-ngl": 1, "--host": 1, "--port": 1} {
		if n := strings.Count(" "+joined+" ", " "+flag+" "); n != want {
			t.Errorf("args %q have %s %d times, want %d", joined, flag, n, want)
		}
	}
	for _, want := range []string{"--model ", "--host 127.0.0.1", "--no-webui", "--offline", "-ngl 999", "--mmproj ", "-c 4096"} {
		if !strings.Contains(joined, want) {
			t.Errorf("args %q lack %q", joined, want)
		}
	}
}

func TestRunnerLeaseRunsOut(t *testing.T) {
	w, _, clock, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, LeaseSeconds: 10})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)

	// renewals keep it past several leases
	for range 3 {
		clock.add(8 * time.Second)
		resp, err := http.Post(srv.URL+"/v1/runners/"+info.ID+"/renew", "application/json", nil)
		if err != nil {
			t.Fatal(err)
		}
		var renewed cluster.RunnerInfo
		_ = json.NewDecoder(resp.Body).Decode(&renewed)
		resp.Body.Close()
		if !renewed.LeaseEnd.Equal(clock.get().Add(10 * time.Second)) {
			t.Fatalf("renew: lease end %v, want %v", renewed.LeaseEnd, clock.get().Add(10*time.Second))
		}
		w.reapRunners()
	}
	if _, got := getRunner(t, srv, info.ID); got.State != cluster.RunnerReady {
		t.Fatalf("renewed runner stopped: %+v", got)
	}

	clock.add(11 * time.Second)
	w.reapRunners()
	got := waitRunner(t, srv, info.ID, cluster.RunnerExited)
	if got.Exit != "lease ran out" {
		t.Errorf("exit %q, want lease ran out", got.Exit)
	}

	// it stays listed for a while so the head can read why, then goes
	clock.add(runnerExitedKeep)
	w.reapRunners()
	if code, _ := getRunner(t, srv, info.ID); code != http.StatusNotFound {
		t.Errorf("exited runner still listed: %d", code)
	}
	resp, _ := http.Post(srv.URL+"/v1/runners/"+info.ID+"/renew", "application/json", nil)
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("renew of a gone runner: %s", resp.Status)
	}
}

func TestRunnerProxyStreamsUnbuffered(t *testing.T) {
	_, _, _, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)
	base := srv.URL + cluster.RunnerProxyPrefix + info.ID + "/proxy"

	resp, err := http.Post(base+"/v1/chat/completions?x=1", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "POST /v1/chat/completions?x=1" {
		t.Errorf("proxied as %q", body)
	}

	start := time.Now()
	resp, err = http.Get(base + "/stream")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	buf := make([]byte, 64)
	n, err := resp.Body.Read(buf)
	if err != nil || string(buf[:n]) != "chunk0\n" {
		t.Fatalf("first read %q %v", buf[:n], err)
	}
	if d := time.Since(start); d > 150*time.Millisecond {
		t.Errorf("first chunk after %s, want within 150ms", d)
	}
	rest, _ := io.ReadAll(resp.Body)
	if string(rest) != "chunk1\nchunk2\n" {
		t.Errorf("rest %q", rest)
	}

	resp, _ = http.Get(srv.URL + cluster.RunnerProxyPrefix + "r9-0000000000000000/proxy/health")
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("unknown runner: %s", resp.Status)
	}
}

func TestRunnerStreamOutlivesLease(t *testing.T) {
	w, fake, _, srv, ref := runnerWorker(t)
	// real time here: the lease of the stream is renewed by a ticker
	w.now = time.Now
	fake.chunks, fake.gap = 8, 200*time.Millisecond
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, LeaseSeconds: 1})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		t := time.NewTicker(50 * time.Millisecond)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				w.reapRunners()
			}
		}
	}()

	resp, err := http.Get(srv.URL + cluster.RunnerProxyPrefix + info.ID + "/proxy/stream")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if strings.Count(string(body), "chunk") != 8 {
		t.Fatalf("stream of 1.4s with a 1s lease broke off: %q", body)
	}
	if _, got := getRunner(t, srv, info.ID); got.State != cluster.RunnerReady {
		t.Errorf("runner after the stream: %+v", got)
	}
}

func TestRunnerLogFollowsUntilExit(t *testing.T) {
	_, fake, _, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)

	resp, err := http.Get(srv.URL + "/v1/runners/" + info.ID + "/log?offset=5")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if got := resp.Header.Get(cluster.RunnerLogOffsetHeader); got != "5" {
		t.Errorf("offset header %q, want 5", got)
	}
	want := "load_tensors: loading model\nmain: server is listening\n"[5:]
	buf := make([]byte, len(want))
	if _, err := io.ReadFull(resp.Body, buf); err != nil || string(buf) != want {
		t.Fatalf("log %q %v, want %q", buf, err, want)
	}

	done := make(chan []byte)
	go func() {
		rest, _ := io.ReadAll(resp.Body)
		done <- rest
	}()
	select {
	case rest := <-done:
		t.Fatalf("log ended while the runner runs: %q", rest)
	case <-time.After(200 * time.Millisecond):
	}
	fake.exit <- errors.New("exit status 1")
	select {
	case rest := <-done:
		if len(rest) != 0 {
			t.Errorf("more output: %q", rest)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("log follow did not end when the runner exited")
	}
	if got := waitRunner(t, srv, info.ID, cluster.RunnerExited); got.Exit != "exit status 1" {
		t.Errorf("exit %q", got.Exit)
	}

	// an offset before what is kept starts at the oldest byte
	resp2, err := http.Get(srv.URL + "/v1/runners/" + info.ID + "/log")
	if err != nil {
		t.Fatal(err)
	}
	all, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.Header.Get(cluster.RunnerLogOffsetHeader) != "0" || !strings.HasPrefix(string(all), "load_tensors") {
		t.Errorf("log of the exited runner: %q %q", resp2.Header.Get(cluster.RunnerLogOffsetHeader), all)
	}
}

func TestRunnerLogRingKeepsTail(t *testing.T) {
	l := newRunnerLog()
	chunk := bytes.Repeat([]byte("x"), 1000)
	for range runnerLogKeep/1000 + 10 {
		_, _ = l.Write(chunk)
	}
	_, _ = l.Write([]byte("\nlast line\n"))
	l.close()
	data, first, _ := l.next(context.Background(), 0)
	end := first + int64(len(data))
	if len(data) != runnerLogKeep || end != int64((runnerLogKeep/1000+10)*1000+len("\nlast line\n")) {
		t.Errorf("kept %d bytes from %d to %d", len(data), first, end)
	}
	if l.lastLine() != "last line" {
		t.Errorf("last line %q", l.lastLine())
	}
}

func TestRunnerDeleteStopsAndIsIdempotent(t *testing.T) {
	w, _, _, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)
	if code := deleteRunner(t, srv, info.ID); code != http.StatusNoContent {
		t.Fatalf("delete: %d", code)
	}
	// the answer comes once the process ended
	if _, got := getRunner(t, srv, info.ID); got.State != cluster.RunnerExited || got.Exit != "stopped" {
		t.Errorf("after delete: %+v", got)
	}
	if code := deleteRunner(t, srv, info.ID); code != http.StatusNoContent {
		t.Errorf("second delete: %d", code)
	}
	if code := deleteRunner(t, srv, "r7-unknown"); code != http.StatusNoContent {
		t.Errorf("delete of unknown: %d", code)
	}
	// the blob was released: the cache may evict it again
	_, release, ok := w.blobs.acquire(ref)
	if !ok {
		t.Fatal("blob gone")
	}
	release()
}

func TestRunnerStatusListsRunners(t *testing.T) {
	_, _, clock, srv, ref := runnerWorker(t)
	_, first, _ := startRunner(t, srv, cluster.RunnerStart{Model: "a", Blob: ref})
	clock.add(time.Second)
	_, second, _ := startRunner(t, srv, cluster.RunnerStart{Model: "b", Blob: ref})
	waitRunner(t, srv, second.ID, cluster.RunnerReady)

	resp, err := http.Get(srv.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var st cluster.WorkerStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	if !st.HasFeature(cluster.FeatureRunners) {
		t.Errorf("features %v", st.Features)
	}
	if len(st.Runners) != 2 || st.Runners[0].ID != "r1" || st.Runners[1].ID != "r2" || publicRunnerID(first.ID) != "r1" {
		t.Errorf("runners %+v", st.Runners)
	}
	if st.BlobCacheBytes != int64(len("GGUF fake model")) || st.BlobCacheDir == "" {
		t.Errorf("blob cache %d %q", st.BlobCacheBytes, st.BlobCacheDir)
	}

	// the status hides the key, the full id still reaches the runner
	resp2, err := http.Get(srv.URL + cluster.RunnerProxyPrefix + second.ID + "/proxy/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK || string(body) != "GET /v1/models?" {
		t.Errorf("proxy with the full id: %s %q", resp2.Status, body)
	}
	resp3, _ := http.Get(srv.URL + cluster.RunnerProxyPrefix + "r2/proxy/v1/models")
	resp3.Body.Close()
	if resp3.StatusCode != http.StatusNotFound {
		t.Errorf("proxy with the status id: %s, want 404", resp3.Status)
	}
}
