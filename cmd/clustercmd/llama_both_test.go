//go:build !windows

package clustercmd

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

// fakeHere is the llama-server of this machine for --where both.
type fakeHere struct {
	mu       sync.Mutex
	calls    []string
	ready    bool
	block    chan struct{} // when set, POST /lora-adapters waits for it
	failNext bool          // the next completion breaks off and the process ends
	noTimes  bool          // answers carry no timings, so calibration fails
	speed    int           // tokens per second of a stream; 0: 20
	cut      int           // the next cut completions break off after a few chunks
	state    int           // when set, the status of POST /lora-adapters
	hold     chan struct{} // when set, completions wait for a value or its close
	running  int           // completions under way
	most     int           // most completions under way at once
	stopped  bool
	server   *hereServer
	ended    sync.Once
}

func (f *fakeHere) called() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

func (f *fakeHere) end(err error) {
	f.ended.Do(func() {
		f.server.err = err
		close(f.server.done)
	})
}

func (f *fakeHere) handler(w http.ResponseWriter, r *http.Request) {
	call := r.Method + " " + r.URL.Path
	if r.URL.RawQuery != "" {
		call += "?" + r.URL.RawQuery
	}
	f.mu.Lock()
	f.calls = append(f.calls, call)
	ready, block, fail, noTimes, speed, state, hold := f.ready, f.block, f.failNext, f.noTimes, f.speed, f.state, f.hold
	if speed == 0 {
		speed = 20
	}
	cut := r.URL.Path == "/completion" && f.cut > 0
	if r.URL.Path == "/completion" {
		f.failNext = false
		if cut {
			f.cut--
		}
	}
	f.mu.Unlock()
	io.Copy(io.Discard, r.Body)
	if r.URL.Path == "/completion" && hold != nil {
		f.mu.Lock()
		f.running++
		f.most = max(f.most, f.running)
		f.mu.Unlock()
		select {
		case <-hold:
		case <-r.Context().Done():
		}
		f.mu.Lock()
		f.running--
		f.mu.Unlock()
	}
	switch {
	case r.URL.Path == "/health":
		if !ready {
			w.WriteHeader(http.StatusServiceUnavailable)
			io.WriteString(w, loadingBody)
			return
		}
		io.WriteString(w, `{"status":"ok"}`)
	case r.URL.Path == "/lora-adapters" && r.Method == http.MethodPost && state != 0:
		http.Error(w, `{"error":"here refuses"}`, state)
	case r.URL.Path == "/lora-adapters":
		if r.Method == http.MethodPost && block != nil {
			<-block
		}
		io.WriteString(w, `[{"id":0,"scale":0.5,"path":"here"}]`)
	case strings.HasPrefix(r.URL.Path, "/slots/"):
		io.WriteString(w, `{"id_slot":0}`)
	case r.URL.Path == "/completion" && fail:
		conn, _, _ := w.(http.Hijacker).Hijack()
		f.end(errors.New("signal: killed"))
		conn.Close()
	case cut:
		// the server breaks off in the middle of a stream
		w.Header().Set("Content-Type", "text/event-stream")
		for _, chunk := range []string{"data: one\n\n", "data: two\n\n"} {
			io.WriteString(w, chunk)
			w.(http.Flusher).Flush()
		}
		panic(http.ErrAbortHandler)
	case r.URL.Path == "/completion" && noTimes:
		io.WriteString(w, `{"content":"here"}`)
	case r.URL.Path == "/completion":
		fmt.Fprintf(w, `{"content":"here","timings":{"predicted_n":10,"predicted_per_second":%d}}`, speed)
	default:
		http.Error(w, "here: "+r.URL.Path, http.StatusNotFound)
	}
}

// workerGate holds the worker's completions until released and counts how
// many run at once.
type workerGate struct {
	mu      sync.Mutex
	hold    chan struct{}
	running int
	most    int
}

func (g *workerGate) hook(w http.ResponseWriter, r *http.Request, path string) bool {
	if path != "completion" {
		return false
	}
	io.Copy(io.Discard, r.Body)
	g.mu.Lock()
	g.running++
	g.most = max(g.most, g.running)
	g.mu.Unlock()
	select {
	case <-g.hold:
	case <-r.Context().Done():
	}
	g.mu.Lock()
	g.running--
	g.mu.Unlock()
	io.WriteString(w, `{"content":"worker","timings":{"predicted_n":10,"predicted_per_second":50}}`)
	return true
}

func (g *workerGate) counts() (running, most int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.running, g.most
}

func (f *fakeHere) counts() (running, most int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.running, f.most
}

func (h *shimHarness) setWorkerHook(hook func(w http.ResponseWriter, r *http.Request, path string) bool) {
	h.fake.mu.Lock()
	h.fake.proxyHook = hook
	h.fake.mu.Unlock()
}

// waitFor polls cond until it holds.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(shimTestWait)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("never: %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// startBothShim runs the stand-in with --where both against the fake
// worker and a fake server here.
func startBothShim(t *testing.T, here *fakeHere) *shimHarness {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(here.handler))
	t.Cleanup(srv.Close)
	here.server = &hereServer{url: srv.URL, done: make(chan struct{})}
	here.server.stop = func() {
		here.mu.Lock()
		here.stopped = true
		here.mu.Unlock()
		here.end(errors.New("stopped"))
	}
	oldVersion, oldBin, oldStart := cluster.LlamaCppVersion, hereBinary, startHereServer
	cluster.LlamaCppVersion = "b-test"
	hereBinary = func() (string, error) { return "/fake/server", nil }
	startHereServer = func(bin string, args []string, out io.Writer) (*hereServer, error) {
		return here.server, nil
	}
	t.Cleanup(func() { cluster.LlamaCppVersion, hereBinary, startHereServer = oldVersion, oldBin, oldStart })
	h := startShimWith(t, 2, "both", []string{cluster.FeatureRunners, cluster.FeatureSlotSave})
	// the worker's completions answer at once
	close(h.fake.sse)
	return h
}

func (h *shimHarness) post(t *testing.T, path, body string) (int, string) {
	t.Helper()
	resp, err := http.Post(h.addr+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b)
}

func (h *shimHarness) waitStderr(t *testing.T, text string) {
	t.Helper()
	deadline := time.Now().Add(shimTestWait)
	for !strings.Contains(h.stderr.String(), text) {
		if time.Now().After(deadline) {
			t.Fatalf("stderr never said %q: %s", text, h.stderr.String())
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func countCalls(calls []string, prefix string) int {
	n := 0
	for _, c := range calls {
		if strings.HasPrefix(c, prefix) {
			n++
		}
	}
	return n
}

func (h *shimHarness) stop(t *testing.T) {
	t.Helper()
	h.cancel()
	select {
	case err := <-h.done:
		if err != nil {
			t.Errorf("exit after a signal: %v", err)
		}
	case <-time.After(shimTestWait):
		t.Fatal("no exit after the signal")
	}
}

func TestBothServesFromBoth(t *testing.T) {
	here := &fakeHere{}
	h := startBothShim(t, here)
	h.waitHealth(t, http.StatusServiceUnavailable)
	h.fake.set(cluster.RunnerReady, "")
	// the worker is ready, this machine not yet: still loading
	time.Sleep(10 * shimPoll)
	if code, _ := h.get(t, "/health"); code != http.StatusServiceUnavailable {
		t.Errorf("ready before the server here: %d", code)
	}
	here.mu.Lock()
	here.ready = true
	here.mu.Unlock()
	h.waitHealth(t, http.StatusOK)
	s := h.stderr.String()
	if !strings.Contains(s, "running on this machine and on the cluster worker work: --where both") ||
		!strings.Contains(s, "the cluster worker work generates 50 / 100 tok/s in total with 1 / 2 requests at once") ||
		!strings.Contains(s, "this machine generates 20 / 40 tok/s in total with 1 / 2 requests at once") {
		t.Errorf("stderr %q", s)
	}

	// state goes to both; the caller sees the worker's answer, with its
	// own adapter paths
	code, body := h.post(t, "/lora-adapters", `[{"id":0,"scale":0.5},{"id":1,"scale":0.25}]`)
	var list []struct{ Path string }
	json.Unmarshal([]byte(body), &list)
	if code != 200 || len(list) != 2 || filepath.Base(list[1].Path) != "adapter-001.gguf" {
		t.Errorf("POST /lora-adapters: %d %s", code, body)
	}
	if code, _ := h.post(t, "/slots/1?action=erase", `{}`); code != 200 {
		t.Errorf("erase: %d", code)
	}
	for _, calls := range [][]string{h.fake.called(), here.called()} {
		if countCalls(calls, "POST /lora-adapters") != 1 || countCalls(calls, "POST /slots/1?action=erase") != 1 {
			t.Errorf("state did not reach both sides: %q", calls)
		}
	}
	if code, body := h.post(t, "/slots/1?action=save", `{"filename":"x"}`); code != http.StatusNotImplemented || !strings.Contains(body, "one machine") {
		t.Errorf("save: %d %s", code, body)
	}
	if countCalls(h.fake.called(), "POST /slots/1?action=save")+countCalls(here.called(), "POST /slots/1?action=save") != 0 {
		t.Error("save was passed on")
	}

	// everything else goes to the worker
	h.get(t, "/props")
	if countCalls(h.fake.called(), "GET /props") != 1 || countCalls(here.called(), "GET /props") != 0 {
		t.Errorf("GET /props: worker %q, here %q", h.fake.called(), here.called())
	}

	// generation goes to one side each; with both sides held, the slots of
	// both fill and no side runs more than its 2 slots at once
	gate := &workerGate{hold: make(chan struct{})}
	h.setWorkerHook(gate.hook)
	here.mu.Lock()
	here.hold = make(chan struct{})
	here.mu.Unlock()
	before := countCalls(h.fake.called(), "POST /completion") + countCalls(here.called(), "POST /completion")
	var wg sync.WaitGroup
	for range 6 {
		wg.Go(func() {
			if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 {
				t.Errorf("completion: %d %s", code, body)
			}
		})
	}
	waitFor(t, "both sides run 2", func() bool {
		w, _ := gate.counts()
		r, _ := here.counts()
		return w == 2 && r == 2
	})
	time.Sleep(100 * time.Millisecond)
	close(gate.hold)
	here.mu.Lock()
	close(here.hold)
	here.mu.Unlock()
	wg.Wait()
	workerServed := countCalls(h.fake.called(), "POST /completion")
	hereServed := countCalls(here.called(), "POST /completion")
	if n := workerServed + hereServed - before; n != 6 {
		t.Errorf("%d completions reached the sides, want 6", n)
	}
	_, workerMost := gate.counts()
	_, hereMost := here.counts()
	if workerMost != 2 || hereMost != 2 {
		t.Errorf("most at once: worker %d, here %d; want 2 each", workerMost, hereMost)
	}

	h.stop(t)
	here.mu.Lock()
	stopped := here.stopped
	here.mu.Unlock()
	h.fake.mu.Lock()
	deletes := h.fake.deletes
	h.fake.mu.Unlock()
	if !stopped || deletes != 1 {
		t.Errorf("after the signal: server here stopped %v, runner deletes %d", stopped, deletes)
	}
}

// A state call reaches both sides before the next generation request is
// routed.
func TestBothStateBeforeGeneration(t *testing.T) {
	here := &fakeHere{ready: true, block: make(chan struct{})}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)

	stateDone := make(chan struct{})
	go func() {
		defer close(stateDone)
		h.post(t, "/lora-adapters", `[{"id":0,"scale":0.5}]`)
	}()
	for countCalls(here.called(), "POST /lora-adapters") == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	calibration := countCalls(h.fake.called(), "POST /completion") + countCalls(here.called(), "POST /completion")
	genDone := make(chan struct{})
	go func() {
		defer close(genDone)
		h.post(t, "/completion", `{"prompt":"x"}`)
	}()
	time.Sleep(200 * time.Millisecond)
	if n := countCalls(h.fake.called(), "POST /completion") + countCalls(here.called(), "POST /completion") - calibration; n != 0 {
		t.Errorf("a completion was routed while the state call was under way")
	}
	close(here.block)
	<-stateDone
	<-genDone
	for _, calls := range [][]string{h.fake.called(), here.called()} {
		i := slices.Index(calls, "POST /lora-adapters")
		if i < 0 || countCalls(calls[i:], "POST /completion")+countCalls(calls[:i], "POST /completion") == 0 {
			t.Errorf("order %q", calls)
		}
	}
	if n := countCalls(h.fake.called(), "POST /completion") + countCalls(here.called(), "POST /completion") - calibration; n != 1 {
		t.Errorf("%d completions after the state call, want 1", n)
	}
	h.stop(t)
}

// The worker's runner ends after it was ready: this machine goes on alone.
func TestBothWorkerEndsHereGoesOn(t *testing.T) {
	here := &fakeHere{ready: true}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	h.fake.set(cluster.RunnerExited, "ggml_metal: Compute error")
	h.waitStderr(t, "going on with this machine alone")
	before := countCalls(here.called(), "POST /completion")
	for range 3 {
		if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 || !strings.Contains(body, "here") {
			t.Errorf("completion after the worker ended: %d %s", code, body)
		}
	}
	if got := countCalls(here.called(), "POST /completion") - before; got != 3 {
		t.Errorf("%d completions here, want 3", got)
	}
	if code, _ := h.get(t, "/health"); code != 200 {
		t.Errorf("health after the worker ended: %d", code)
	}
	h.stop(t)
}

// The server here does not load (this machine is out of memory): the worker
// serves alone.
func TestBothHereFailsToLoad(t *testing.T) {
	here := &fakeHere{}
	h := startBothShim(t, here)
	here.end(errors.New("exit status 1"))
	h.waitStderr(t, "the server on this machine did not start (exit status 1); going on with the worker alone")
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	for range 3 {
		if code, _ := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 {
			t.Errorf("completion: %d", code)
		}
	}
	if n := countCalls(here.called(), "POST /completion"); n != 0 {
		t.Errorf("%d completions went to the server that did not start", n)
	}
	h.stop(t)
}

// A side that dies under a request that passed nothing to the caller yet:
// the request goes to the other side, later ones too.
func TestBothSideDiesMidRequest(t *testing.T) {
	// this machine calibrates faster, so it gets the first request
	here := &fakeHere{ready: true, speed: 500}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	here.mu.Lock()
	here.failNext = true
	here.mu.Unlock()
	hereBefore, workerBefore := countCalls(here.called(), "POST /completion"), countCalls(h.fake.called(), "POST /completion")
	code, body := h.post(t, "/completion", `{"prompt":"x"}`)
	if code != 200 || !strings.Contains(body, `"content":"worker"`) {
		t.Errorf("completion was not taken over by the worker: %d %s", code, body)
	}
	if countCalls(here.called(), "POST /completion")-hereBefore != 1 || countCalls(h.fake.called(), "POST /completion")-workerBefore != 1 {
		t.Errorf("here %q, worker %q", here.called(), h.fake.called())
	}
	h.waitStderr(t, "the server on this machine ended")
	h.post(t, "/completion", `{"prompt":"x"}`)
	if countCalls(here.called(), "POST /completion")-hereBefore != 1 {
		t.Error("a request went to the side that died")
	}
	h.stop(t)
}

// The server here answers without timings, so its calibration fails: the
// worker serves alone.
func TestBothCalibrationFailsHere(t *testing.T) {
	here := &fakeHere{ready: true, noTimes: true}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	h.waitStderr(t, "the server on this machine failed its calibration (1 at once: the answer has no timings); going on with the worker alone")
	before := countCalls(here.called(), "POST /completion")
	for range 3 {
		h.post(t, "/completion", `{"prompt":"x"}`)
	}
	if countCalls(here.called(), "POST /completion") != before {
		t.Error("a request went to the side whose calibration failed")
	}
	h.stop(t)
}

// Another llama.cpp build on the worker: one line says why, then the choice
// is made as with --where auto.
func TestBothNeedsTheSameBuild(t *testing.T) {
	old := harnessWorkerLlama
	harnessWorkerLlama = "b-other"
	t.Cleanup(func() { harnessWorkerLlama = old })
	h := startBothShim(t, &fakeHere{ready: true})
	h.waitStderr(t, "not running on both machines: worker work runs llama.cpp b-other, this machine b-test; choosing as with --where auto")
	h.waitStderr(t, "running on the cluster worker work: it generates 3.1 times as fast as this machine")
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	h.stop(t)
}

func TestBothArgs(t *testing.T) {
	got := hereArgs([]string{"-m", "x", "--host", "0.0.0.0", "--port=9", "-np", "8"}, 4100)
	if want := []string{"-m", "x", "-np", "8", "--host", "127.0.0.1", "--port", "4100"}; !slices.Equal(got, want) {
		t.Errorf("hereArgs %q", got)
	}
	if parallelSlots([]string{"-c", "1", "-np", "16"}) != 16 || parallelSlots(nil) != 4 {
		t.Error("parallelSlots")
	}
	var out strings.Builder
	pw := &prefixWriter{w: &out, prefix: "here: "}
	fmt.Fprint(pw, "a\nb")
	fmt.Fprint(pw, "c\n")
	pw.Flush()
	if out.String() != "here: a\nhere: bc\n" {
		t.Errorf("prefixed %q", out.String())
	}
	if s := answerSpeed([]byte(`data: {"timings":{"predicted_n":5,"predicted_per_second":42.5}}`)); s != 42.5 {
		t.Errorf("timings %v", s)
	}
	if n := answerTokens([]byte(`data: {"timings":{"predicted_n":5,"predicted_per_second":42.5}}`)); n != 5 {
		t.Errorf("tokens from timings %v", n)
	}
	if n := answerTokens([]byte(`{"usage":{"completion_tokens":30,"prompt_tokens":4}}`)); n != 30 {
		t.Errorf("tokens from usage %v", n)
	}
}

// The server here runs in its own process group: stopping it ends what it
// started too, and its output is marked as this machine's.
func TestBothHereProcessStops(t *testing.T) {
	dir := t.TempDir()
	pidFile := filepath.Join(dir, "child")
	argsFile := filepath.Join(dir, "args")
	bin := filepath.Join(dir, "fake-server")
	os.WriteFile(bin, []byte("#!/bin/sh\necho \"$@\" > '"+argsFile+"'\necho loading\nsleep 300 &\necho $! > '"+pidFile+"'\nwait\n"), 0o755)
	var out lockedBuffer
	h, err := startHereProcess(bin, []string{"-m", "x.gguf", "--port", "8080"}, &out)
	if err != nil {
		t.Fatal(err)
	}
	var child int
	deadline := time.Now().Add(shimTestWait)
	for child == 0 {
		if b, err := os.ReadFile(pidFile); err == nil {
			child, _ = strconv.Atoi(strings.TrimSpace(string(b)))
		}
		if time.Now().After(deadline) {
			t.Fatal("the fake server did not start its child")
		}
		time.Sleep(10 * time.Millisecond)
	}
	h.stop()
	select {
	case <-h.done:
	default:
		t.Fatal("stop returned before the server ended")
	}
	time.Sleep(50 * time.Millisecond)
	if syscall.Kill(child, 0) == nil {
		syscall.Kill(child, syscall.SIGKILL)
		t.Error("a process the server started outlived it")
	}
	args, _ := os.ReadFile(argsFile)
	if !strings.Contains(string(args), "-m x.gguf --host 127.0.0.1 --port ") || strings.Contains(string(args), "8080") {
		t.Errorf("args %q", args)
	}
	if !strings.Contains(out.String(), "here: loading\n") {
		t.Errorf("output %q", out.String())
	}
}

// TestBothHelperStandIn is a stand-in process for TestBothHereOutlivesNothing: it
// starts the server here and waits to be killed.
func TestBothHelperStandIn(t *testing.T) {
	bin := os.Getenv("OC_HELPER_SERVER")
	if bin == "" {
		t.Skip("run by TestBothHereOutlivesNothing")
	}
	if _, err := startHereProcess(bin, []string{"-m", "x.gguf"}, io.Discard); err != nil {
		t.Fatal(err)
	}
	fmt.Printf("started\n")
	select {}
}

// A stand-in killed outright, with no chance to stop the server here,
// leaves nothing of it behind.
func TestBothHereOutlivesNothing(t *testing.T) {
	for _, sig := range []syscall.Signal{syscall.SIGKILL, syscall.SIGTERM} {
		dir := t.TempDir()
		pidFile := filepath.Join(dir, "pid")
		bin := filepath.Join(dir, "fake-server")
		os.WriteFile(bin, []byte("#!/bin/sh\necho $$ > '"+pidFile+"'\nsleep 300 &\nwait\n"), 0o755)
		cmd := exec.Command(os.Args[0], "-test.run=^TestBothHelperStandIn$")
		cmd.Env = append(os.Environ(), "OC_HELPER_SERVER="+bin)
		out, _ := cmd.StdoutPipe()
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		line, _ := bufio.NewReader(out).ReadString('\n')
		if line != "started\n" {
			cmd.Process.Kill()
			t.Fatalf("helper said %q", line)
		}
		var server int
		deadline := time.Now().Add(shimTestWait)
		for server == 0 {
			if b, err := os.ReadFile(pidFile); err == nil {
				server, _ = strconv.Atoi(strings.TrimSpace(string(b)))
			}
			if time.Now().After(deadline) {
				t.Fatal("the fake server did not start")
			}
			time.Sleep(10 * time.Millisecond)
		}
		group, err := syscall.Getpgid(server)
		if err != nil {
			t.Fatal(err)
		}
		cmd.Process.Signal(sig)
		cmd.Wait()
		killed := time.Now()
		for syscall.Kill(-group, 0) == nil {
			if time.Since(killed) > 3*time.Second {
				syscall.Kill(-group, syscall.SIGKILL)
				t.Fatalf("%v: the server here is still running 3 s after the stand-in died", sig)
			}
			time.Sleep(50 * time.Millisecond)
		}
		t.Logf("%v: nothing left of the server here after %s", sig, time.Since(killed).Round(10*time.Millisecond))
	}
}

// A server here that ended on its own is not signalled again: stop only
// waits for what is left of its group.
func TestBothHereProcessEndsAlone(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "fake-server")
	os.WriteFile(bin, []byte("#!/bin/sh\nexit 3\n"), 0o755)
	h, err := startHereProcess(bin, nil, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-h.done:
	case <-time.After(shimTestWait):
		t.Fatal("the server did not end")
	}
	if h.err == nil {
		t.Error("no exit status")
	}
	stopped := make(chan struct{})
	go func() {
		h.stop()
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(3 * time.Second):
		t.Fatal("stop of a server that ended did not return")
	}
}

// The worker's runner ends under requests: its proxy answers 502 for the
// ones in flight and 503 for later ones. They are served here, the worker
// gets no more, and the end is said once.
func TestBothWorkerAnswers502Then503(t *testing.T) {
	here := &fakeHere{ready: true}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	var mu sync.Mutex
	arrived := 0
	second := make(chan struct{})
	h.setWorkerHook(func(w http.ResponseWriter, r *http.Request, path string) bool {
		if path != "completion" {
			return false
		}
		io.Copy(io.Discard, r.Body)
		mu.Lock()
		arrived++
		n := arrived
		mu.Unlock()
		if n == 1 {
			select {
			case <-second:
			case <-time.After(time.Second):
			}
			http.Error(w, `{"error":"runner: EOF"}`, http.StatusBadGateway)
			return true
		}
		if n == 2 {
			close(second)
		}
		http.Error(w, `{"error":"the runner is exited"}`, http.StatusServiceUnavailable)
		return true
	})
	var wg sync.WaitGroup
	for range 2 {
		wg.Go(func() {
			if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 || !strings.Contains(body, `"content":"here"`) {
				t.Errorf("completion while the worker ended: %d %s", code, body)
			}
		})
	}
	wg.Wait()
	for range 3 {
		if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 || !strings.Contains(body, `"content":"here"`) {
			t.Errorf("completion after the worker ended: %d %s", code, body)
		}
	}
	mu.Lock()
	n := arrived
	mu.Unlock()
	if n != 2 {
		t.Errorf("%d completions reached the worker, want the 2 in flight", n)
	}
	// the renewal notices the end later and says nothing more
	h.fake.set(cluster.RunnerExited, "ggml_metal: Compute error")
	time.Sleep(time.Second)
	if c := strings.Count(h.stderr.String(), "going on with this machine alone"); c != 1 {
		t.Errorf("the end of the worker was said %d times: %s", c, h.stderr.String())
	}
	h.stop(t)
}

// A side that breaks off in the middle of a streamed answer aborts the
// caller's connection, and its slot is free again.
func TestBothSideCutMidStream(t *testing.T) {
	// this machine calibrates faster, so it gets the requests
	here := &fakeHere{ready: true, speed: 500}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	here.mu.Lock()
	here.cut = 3
	here.mu.Unlock()
	before := countCalls(here.called(), "POST /completion")
	// three in a row: with 2 slots, a count not released sends the third
	// to the worker
	for i := range 3 {
		resp, err := http.Post(h.addr+"/completion", "application/json", strings.NewReader(`{"prompt":"x","stream":true}`))
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err == nil {
			t.Errorf("cut %d: the stream ended cleanly: %d %q", i, resp.StatusCode, body)
		}
		if !strings.Contains(string(body), "data: one") {
			t.Errorf("cut %d: the first chunk did not reach the caller: %q", i, body)
		}
	}
	if n := countCalls(here.called(), "POST /completion") - before; n != 3 {
		t.Errorf("%d cut requests reached this machine, want 3", n)
	}
	if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 || !strings.Contains(body, `"content":"here"`) {
		t.Errorf("completion after the cuts: %d %s", code, body)
	}
	h.stop(t)
}

// A state call the worker refuses does not reach this machine.
func TestBothStateWorkerRefuses(t *testing.T) {
	here := &fakeHere{ready: true}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	h.setWorkerHook(func(w http.ResponseWriter, r *http.Request, path string) bool {
		if r.Method != http.MethodPost || path != "lora-adapters" {
			return false
		}
		http.Error(w, `{"error":"bad scale"}`, http.StatusBadRequest)
		return true
	})
	if code, body := h.post(t, "/lora-adapters", `[{"id":0,"scale":9}]`); code != http.StatusBadRequest || !strings.Contains(body, "bad scale") {
		t.Errorf("POST /lora-adapters: %d %s", code, body)
	}
	if n := countCalls(here.called(), "POST /lora-adapters"); n != 0 {
		t.Errorf("this machine got the call the worker refused: %q", here.called())
	}
	if strings.Contains(h.stderr.String(), "going on with") {
		t.Errorf("a side was taken out: %s", h.stderr.String())
	}
	h.stop(t)
}

// A state call the worker took and this machine did not: the caller gets
// the worker's answer, this machine is out and its server stopped.
func TestBothStateHereFails(t *testing.T) {
	here := &fakeHere{ready: true, state: http.StatusInternalServerError}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	code, body := h.post(t, "/lora-adapters", `[{"id":0,"scale":0.5},{"id":1,"scale":0.25}]`)
	var list []struct{ Path string }
	json.Unmarshal([]byte(body), &list)
	if code != 200 || len(list) != 2 || filepath.Base(list[1].Path) != "adapter-001.gguf" {
		t.Errorf("POST /lora-adapters: %d %s", code, body)
	}
	h.waitStderr(t, "the server on this machine did not take a change of state that the worker took (500: ")
	waitFor(t, "the server here stopped", func() bool {
		here.mu.Lock()
		defer here.mu.Unlock()
		return here.stopped
	})
	before := countCalls(here.called(), "POST /completion")
	for range 3 {
		if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 || !strings.Contains(body, `"content":"worker"`) {
			t.Errorf("completion: %d %s", code, body)
		}
	}
	if n := countCalls(here.called(), "POST /completion") - before; n != 0 {
		t.Errorf("%d completions went to the machine that was taken out", n)
	}
	h.stop(t)
}

// With both sides full a request waits for a slot; a waiting request whose
// caller gives up leaves the queue, and the one behind it is served.
func TestBothWaitsForSlot(t *testing.T) {
	here := &fakeHere{ready: true}
	h := startBothShim(t, here)
	h.fake.set(cluster.RunnerReady, "")
	h.waitHealth(t, http.StatusOK)
	gate := &workerGate{hold: make(chan struct{})}
	h.setWorkerHook(gate.hook)
	hold := make(chan struct{})
	here.mu.Lock()
	here.hold = hold
	here.mu.Unlock()
	total := func() int {
		return countCalls(h.fake.called(), "POST /completion") + countCalls(here.called(), "POST /completion")
	}
	results := make(chan string, 8)
	post := func() {
		resp, err := http.Post(h.addr+"/completion", "application/json", strings.NewReader(`{"prompt":"x"}`))
		if err != nil {
			results <- err.Error()
			return
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		results <- fmt.Sprint(resp.StatusCode, " ", string(b))
	}
	for range 4 {
		go post()
	}
	waitFor(t, "both sides run 2", func() bool {
		w, _ := gate.counts()
		r, _ := here.counts()
		return w == 2 && r == 2
	})
	// first in the queue: a caller that gives up
	ctx, cancel := context.WithCancel(context.Background())
	gaveUp := make(chan error, 1)
	go func() {
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, h.addr+"/completion", strings.NewReader(`{"prompt":"x"}`))
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			resp.Body.Close()
		}
		gaveUp <- err
	}()
	time.Sleep(100 * time.Millisecond)
	// behind it: one that waits
	go post()
	time.Sleep(100 * time.Millisecond)
	calls := total()
	cancel()
	if err := <-gaveUp; err == nil {
		t.Error("the request whose caller gave up was answered")
	}
	time.Sleep(50 * time.Millisecond)
	if total() != calls {
		t.Errorf("a request was routed while every slot was busy")
	}
	// one slot frees here: the waiting request takes it
	hold <- struct{}{}
	if r := <-results; !strings.HasPrefix(r, "200 ") {
		t.Errorf("released completion: %s", r)
	}
	waitFor(t, "the waiting request is served", func() bool { return total() == calls+1 })
	close(gate.hold)
	close(hold)
	for range 4 {
		if r := <-results; !strings.HasPrefix(r, "200 ") {
			t.Errorf("completion: %s", r)
		}
	}
	if total() != calls+1 {
		t.Errorf("the request whose caller gave up was routed after all")
	}
	if code, body := h.post(t, "/completion", `{"prompt":"x"}`); code != 200 {
		t.Errorf("completion after the queue emptied: %d %s", code, body)
	}
	h.stop(t)
}
