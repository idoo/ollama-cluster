package clustercmd

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/spf13/pflag"

	"github.com/ollama/ollama/cluster"
)

// shimTestWait bounds waits on the stand-in: the machine running the tests
// may be loaded far beyond what the stand-in needs, so it is generous and
// a passing test does not wait for it.
const shimTestWait = 60 * time.Second

func TestParseLlamaArgs(t *testing.T) {
	args := strings.Fields("--model /m/model.gguf --lora /a/1.gguf --lora /a/2.gguf --host 127.0.0.1 --port 9123 --no-webui --jinja -c 4096 -ngl 999 -fa on -np 4 --slot-save-path /tmp/s -t 8 -tb 8 --mlock --device MTL0 --mmproj /m/proj.gguf")
	p, err := parseLlamaArgs(args)
	if err != nil {
		t.Fatal(err)
	}
	if p.Model != "/m/model.gguf" || !slices.Equal(p.Adapters, []string{"/a/1.gguf", "/a/2.gguf"}) || p.Projector != "/m/proj.gguf" {
		t.Errorf("files: %+v", p)
	}
	if p.addr() != "127.0.0.1:9123" || !p.SlotSave {
		t.Errorf("addr %s slot save %v", p.addr(), p.SlotSave)
	}
	if want := strings.Fields("--no-webui --jinja -c 4096 -fa on -np 4"); !slices.Equal(p.Rest, want) {
		t.Errorf("rest %q, want %q", p.Rest, want)
	}
	if !slices.Equal(p.Original, args) {
		t.Error("original arguments changed")
	}
	if err := cluster.RunnerArgAllowed(p.Rest); err != nil {
		t.Errorf("the caller's arguments refused: %v", err)
	}

	p, err = parseLlamaArgs([]string{"-m", "x.gguf", "--port=8090"})
	if err != nil || p.Port != 8090 || p.Host != "127.0.0.1" {
		t.Errorf("inline port: %+v %v", p, err)
	}
	for _, bad := range [][]string{{"-c", "8"}, {"-m"}, {"-m", "x", "--port", "http"}} {
		if _, err := parseLlamaArgs(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	// a flag the worker does not take stays in Rest, which keeps the run here
	p, _ = parseLlamaArgs([]string{"-m", "x", "--log-file", "/tmp/l"})
	if err := cluster.RunnerArgAllowed(p.Rest); err == nil {
		t.Error("--log-file allowed for the worker")
	}
}

func usableCheck(features ...string) cluster.WorkerCheck {
	return cluster.WorkerCheck{
		Worker: cluster.Worker{Name: "work"},
		Usable: true,
		Status: &cluster.WorkerStatus{Features: features, Devices: []cluster.RemoteDevice{{Name: "MTL0", FreeMemory: 40 << 30}}},
	}
}

func TestChoosePlace(t *testing.T) {
	ratio := func(r float64, ok bool) func(string) (float64, bool) {
		return func(string) (float64, bool) { return r, ok }
	}
	plain := llamaArgs{Model: "m", Rest: []string{"-c", "4096"}}
	slots := plain
	slots.SlotSave = true
	refused := plain
	refused.Rest = []string{"--log-file", "x"}
	all := usableCheck(cluster.FeatureRunners, cluster.FeatureSlotSave)
	tests := []struct {
		name   string
		args   llamaArgs
		checks []cluster.WorkerCheck
		ratio  func(string) (float64, bool)
		bytes  uint64
		worker bool
		want   string
	}{
		{"worker", plain, []cluster.WorkerCheck{all}, ratio(3.1, true), 10 << 30, true, "running on the cluster worker work: it generates 3.1 times as fast as this machine"},
		{"none", plain, nil, ratio(3, true), 1, false, "no cluster worker"},
		{"two", plain, []cluster.WorkerCheck{all, all}, ratio(3, true), 1, false, "2 cluster workers"},
		{"unusable", plain, []cluster.WorkerCheck{{Worker: cluster.Worker{Name: "work"}}}, ratio(3, true), 1, false, "worker work cannot be used now"},
		{"none configured", plain, nil, ratio(3, true), 1, false, "no cluster worker is configured (ollama cluster add)"},
		{"old build", plain, []cluster.WorkerCheck{usableCheck()}, ratio(3, true), 1, false, "cannot run models"},
		{"no slot save", slots, []cluster.WorkerCheck{usableCheck(cluster.FeatureRunners)}, ratio(3, true), 1, false, "slot files"},
		{"slot save", slots, []cluster.WorkerCheck{all}, ratio(3, true), 1, true, ""},
		{"refused flag", refused, []cluster.WorkerCheck{all}, ratio(3, true), 1, false, `"--log-file"`},
		{"never compared", plain, []cluster.WorkerCheck{all}, ratio(0, false), 1, false, "never compared"},
		{"not faster", plain, []cluster.WorkerCheck{all}, ratio(1.1, true), 1, false, "only 1.1 times"},
		{"too big", plain, []cluster.WorkerCheck{all}, ratio(3, true), 37 << 30, false, "the worker has 42.9 GB free, the model needs about"},
	}
	for _, tt := range tests {
		pl := choosePlace(tt.args, tt.checks, tt.ratio, tt.bytes, false)
		if (pl.worker != nil) != tt.worker || !strings.Contains(pl.line(), tt.want) {
			t.Errorf("%s: %q (worker %v)", tt.name, pl.line(), pl.worker != nil)
		}
		if !tt.worker && !strings.HasPrefix(pl.line(), "running here: ") {
			t.Errorf("%s: %q", tt.name, pl.line())
		}
	}
}

// --where worker asks only what the worker cannot do without: no speed
// comparison, no memory estimate.
func TestChoosePlaceWhereWorker(t *testing.T) {
	small := usableCheck(cluster.FeatureRunners)
	small.Status.Devices[0].FreeMemory = 1 << 30
	never := func(string) (float64, bool) { return 0, false }
	p := llamaArgs{Model: "m", Rest: []string{"-c", "4096"}}
	pl := choosePlace(p, []cluster.WorkerCheck{small}, never, 30<<30, true)
	if pl.worker == nil || pl.line() != "running on the cluster worker work: --where worker" {
		t.Errorf("forced: %q", pl.line())
	}
	if pl := choosePlace(p, []cluster.WorkerCheck{small}, never, 30<<30, false); pl.worker != nil {
		t.Errorf("auto ran on a worker never compared: %q", pl.line())
	}
	// what the worker cannot do without still counts
	slots := p
	slots.SlotSave = true
	if pl := choosePlace(slots, []cluster.WorkerCheck{small}, never, 1, true); pl.worker != nil {
		t.Errorf("forced without slot-save: %q", pl.line())
	}
	refused := p
	refused.Rest = []string{"--log-file", "x"}
	if pl := choosePlace(refused, []cluster.WorkerCheck{small}, never, 1, true); pl.worker != nil {
		t.Errorf("forced with a refused flag: %q", pl.line())
	}
	if pl := choosePlace(p, []cluster.WorkerCheck{usableCheck()}, never, 1, true); pl.worker != nil {
		t.Errorf("forced on an old build: %q", pl.line())
	}
}

// An unusable worker is explained as status and doctor explain it, from
// the check of a fake worker's status port.
func TestChoosePlaceExplainsWorker(t *testing.T) {
	t.Setenv("OLLAMA_CLUSTER_CONFIG", filepath.Join(t.TempDir(), "cluster.json"))
	answer := func(st cluster.WorkerStatus) cluster.Worker {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			json.NewEncoder(w).Encode(st)
		}))
		t.Cleanup(srv.Close)
		return cluster.Worker{Name: "work", Addr: "127.0.0.1", StatusPort: srv.Listener.Addr().(*net.TCPAddr).Port}
	}
	devices := []cluster.RemoteDevice{{Name: "MTL0", FreeMemory: 40 << 30}}
	ratio := func(string) (float64, bool) { return 3, true }
	p := llamaArgs{Model: "m"}
	place := func(w cluster.Worker) string {
		return choosePlace(p, []cluster.WorkerCheck{cluster.CheckWorker(context.Background(), w)}, ratio, 1, false).line()
	}

	other := answer(cluster.WorkerStatus{Version: "0.0.2-other-build", LlamaCpp: cluster.LlamaCppVersion, Running: true, Devices: devices})
	if got := place(other); !strings.HasPrefix(got, "running here: worker work runs Ollama 0.0.2-other-build, this Ollama is ") || !strings.HasSuffix(got, "; run 'ollama cluster upgrade'") {
		t.Errorf("another build: %q", got)
	}
	llama := answer(cluster.WorkerStatus{LlamaCpp: "b0-other", Running: true, Devices: devices})
	if got := place(llama); !strings.Contains(got, "worker work runs llama.cpp b0-other") || !strings.Contains(got, "ollama cluster upgrade") {
		t.Errorf("another llama.cpp: %q", got)
	}
	gone := cluster.Worker{Name: "work", Addr: "127.0.0.1", StatusPort: freePort(t)}
	if got := place(gone); !strings.HasPrefix(got, "running here: ") || !strings.Contains(got, "work") || strings.Contains(got, "no cluster worker is usable") {
		t.Errorf("not answering: %q", got)
	}
}

func useDigestCache(t *testing.T) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "digests.json")
	old := digestCachePath
	digestCachePath = func() (string, error) { return path, nil }
	t.Cleanup(func() { digestCachePath = old })
}

func sha(b string) string {
	h := sha256.Sum256([]byte(b))
	return "sha256-" + hex.EncodeToString(h[:])
}

func TestFileDigestCache(t *testing.T) {
	useDigestCache(t)
	f := filepath.Join(t.TempDir(), "model.gguf")
	os.WriteFile(f, []byte("first"), 0o644)
	stamp := time.Now().Add(-time.Hour).Truncate(time.Second)
	os.Chtimes(f, stamp, stamp)
	if ref, err := fileDigest(f, io.Discard); err != nil || ref != sha("first") {
		t.Fatalf("%s %v", ref, err)
	}
	// same size and time: the kept digest, no hashing
	os.WriteFile(f, []byte("other"), 0o644)
	os.Chtimes(f, stamp, stamp)
	if ref, _ := fileDigest(f, io.Discard); ref != sha("first") {
		t.Errorf("hashed again although nothing changed: %s", ref)
	}
	// a new modification time hashes again
	os.Chtimes(f, stamp.Add(time.Minute), stamp.Add(time.Minute))
	if ref, _ := fileDigest(f, io.Discard); ref != sha("other") {
		t.Errorf("changed file kept its old digest: %s", ref)
	}
	// a file of Ollama's store is named by its digest
	store := filepath.Join(t.TempDir(), sha("x"))
	os.WriteFile(store, []byte("not x"), 0o644)
	if ref, _ := fileDigest(store, io.Discard); ref != sha("x") {
		t.Errorf("store file: %s", ref)
	}
}

func TestRewriteAdapterPaths(t *testing.T) {
	var local []string
	var list []map[string]any
	for i := range 400 {
		local = append(local, fmt.Sprintf("/data/adapters/a%03d.gguf", i))
		list = append(list, map[string]any{"id": i, "scale": 0.5, "path": "/worker/blobs/" + sha(strconv.Itoa(i))})
	}
	body, _ := json.Marshal(list)
	var got []struct {
		ID    int     `json:"id"`
		Scale float64 `json:"scale"`
		Path  string  `json:"path"`
	}
	if err := json.Unmarshal(rewriteAdapterPaths(body, local), &got); err != nil {
		t.Fatal(err)
	}
	if len(got) != 400 {
		t.Fatalf("%d adapters", len(got))
	}
	for i, a := range got {
		if a.ID != i || a.Path != local[i] || a.Scale != 0.5 {
			t.Fatalf("adapter %d: %+v", i, a)
		}
	}
	if string(rewriteAdapterPaths([]byte(`{"error":"x"}`), local)) != `{"error":"x"}` {
		t.Error("an error answer changed")
	}
}

// fakeRunnerWorker speaks the runner API of a worker's status port.
type fakeRunnerWorker struct {
	mu      sync.Mutex
	blobs   map[string]bool
	start   *cluster.RunnerStart
	state   string
	last    string
	deletes int
	sse     chan struct{} // releases the second event of /completion
	calls   []string      // requests to the runner's server, "METHOD /path?query"
	// proxyHook, when set, sees each request to the runner's server first
	// (path without its leading slash) and answers it when it returns true
	proxyHook func(w http.ResponseWriter, r *http.Request, path string) bool
}

func (f *fakeRunnerWorker) called() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

func (f *fakeRunnerWorker) set(state, last string) {
	f.mu.Lock()
	f.state, f.last = state, last
	f.mu.Unlock()
}

func (f *fakeRunnerWorker) handler(t *testing.T) http.Handler {
	mux := http.NewServeMux()
	info := func() cluster.RunnerInfo {
		f.mu.Lock()
		defer f.mu.Unlock()
		return cluster.RunnerInfo{ID: "r1-0123456789abcdef", State: f.state, LastLine: f.last, Exit: map[bool]string{true: "exit status 1"}[f.state == cluster.RunnerExited]}
	}
	mux.HandleFunc("HEAD /v1/blobs/{ref}", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	})
	mux.HandleFunc("PUT /v1/blobs/{ref}", func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		f.mu.Lock()
		f.blobs[r.PathValue("ref")] = true
		f.mu.Unlock()
		w.WriteHeader(http.StatusCreated)
	})
	mux.HandleFunc("POST /v1/runners", func(w http.ResponseWriter, r *http.Request) {
		var st cluster.RunnerStart
		json.NewDecoder(r.Body).Decode(&st)
		f.mu.Lock()
		f.start = &st
		f.mu.Unlock()
		w.WriteHeader(http.StatusCreated)
		json.NewEncoder(w).Encode(info())
	})
	mux.HandleFunc("GET /v1/runners/{id}", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(info())
	})
	mux.HandleFunc("POST /v1/runners/{id}/renew", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(info())
	})
	mux.HandleFunc("DELETE /v1/runners/{id}", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.deletes++
		f.mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /v1/runners/{id}/log", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(cluster.RunnerLogOffsetHeader, r.URL.Query().Get("offset"))
		io.WriteString(w, "load_tensors: loading model\n")
	})
	mux.HandleFunc("/v1/runners/{id}/proxy/{path...}", func(w http.ResponseWriter, r *http.Request) {
		call := r.Method + " /" + r.PathValue("path")
		if r.URL.RawQuery != "" {
			call += "?" + r.URL.RawQuery
		}
		f.mu.Lock()
		f.calls = append(f.calls, call)
		hook := f.proxyHook
		f.mu.Unlock()
		if hook != nil && hook(w, r, r.PathValue("path")) {
			return
		}
		if strings.HasPrefix(r.PathValue("path"), "slots/") {
			io.WriteString(w, `{"id_slot":0}`)
			return
		}
		switch "/" + r.PathValue("path") {
		case "/health":
			io.WriteString(w, `{"status":"ok"}`)
		case "/lora-adapters":
			f.mu.Lock()
			adapters := f.start.Adapters
			f.mu.Unlock()
			var list []map[string]any
			for i, a := range adapters {
				list = append(list, map[string]any{"id": i, "scale": 1, "path": "/blobs/" + a})
			}
			json.NewEncoder(w).Encode(list)
		case "/completion":
			body, _ := io.ReadAll(r.Body)
			if !strings.Contains(string(body), `"stream":true`) {
				io.WriteString(w, `{"content":"worker","timings":{"predicted_n":10,"predicted_per_second":50}}`)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: one\n\n")
			w.(http.Flusher).Flush()
			<-f.sse
			io.WriteString(w, "data: two\n\n")
		default:
			http.Error(w, `{"error":{"code":500,"message":"Compute error"}}`, http.StatusInternalServerError)
		}
	})
	return mux
}

// shimHarness runs runShim against a fake worker on a free port.
type shimHarness struct {
	fake   *fakeRunnerWorker
	addr   string
	dir    string
	args   []string
	stderr *lockedBuffer
	done   chan error
	cancel context.CancelFunc
}

type lockedBuffer struct {
	mu sync.Mutex
	b  strings.Builder
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lockedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

func freePort(t *testing.T) int {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

// The runner names the model by the caller's --model path, as a local
// server does, unless the caller named it or the worker cannot take --alias.
func TestShimModelAlias(t *testing.T) {
	startArgs := func(h *shimHarness) []string {
		t.Helper()
		deadline := time.Now().Add(shimTestWait)
		for {
			h.fake.mu.Lock()
			st := h.fake.start
			h.fake.mu.Unlock()
			if st != nil {
				h.cancel()
				<-h.done
				return st.Args
			}
			if time.Now().After(deadline) {
				t.Fatalf("no start; stderr %s", h.stderr.String())
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	h := startShim(t, 0, "auto")
	args := startArgs(h)
	if i := slices.Index(args, "--alias"); i < 0 || i+1 >= len(args) || args[i+1] != filepath.Join(h.dir, "model.gguf") {
		t.Errorf("alias not the --model path: %q", args)
	}
	h = startShimWith(t, 0, "auto", []string{cluster.FeatureRunners, cluster.FeatureSlotSave}, "-a", "mine")
	if args := startArgs(h); slices.Contains(args, "--alias") || !slices.Contains(args, "mine") {
		t.Errorf("caller's alias: %q", args)
	}
	h = startShimWith(t, 0, "auto", []string{cluster.FeatureRunners})
	if args := startArgs(h); slices.Contains(args, "--alias") {
		t.Errorf("alias for a worker that does not take it: %q", args)
	}
}

func startShim(t *testing.T, adapters int, where string) *shimHarness {
	return startShimWith(t, adapters, where, []string{cluster.FeatureRunners, cluster.FeatureSlotSave})
}

// The worker's speed against this machine and its llama.cpp build (empty:
// this machine's) for startShimWith; tests of --where both change them.
var (
	harnessRatio       = 3.1
	harnessWorkerLlama = ""
)

// startShimWith runs the stand-in against a worker with these features,
// with --extra arguments; --slot-save-path only for a worker with slot-save.
func startShimWith(t *testing.T, adapters int, where string, features []string, extra ...string) *shimHarness {
	t.Helper()
	t.Setenv("OLLAMA_CLUSTER_CONFIG", filepath.Join(t.TempDir(), "cluster.json"))
	useDigestCache(t)
	fake := &fakeRunnerWorker{blobs: map[string]bool{}, state: cluster.RunnerStarting, sse: make(chan struct{})}
	srv := httptest.NewServer(fake.handler(t))
	t.Cleanup(srv.Close)
	statusPort := srv.Listener.Addr().(*net.TCPAddr).Port
	w := cluster.Worker{Name: "work", Addr: "127.0.0.1", StatusPort: statusPort}

	oldChecks, oldRatio, oldPoll := shimChecks, shimRatio, shimPoll
	workerLlama := harnessWorkerLlama
	if workerLlama == "" {
		workerLlama = cluster.LlamaCppVersion
	}
	ratio := harnessRatio
	shimChecks = func(context.Context) []cluster.WorkerCheck {
		c := usableCheck(features...)
		c.Worker = w
		c.Status.LlamaCpp = workerLlama
		return []cluster.WorkerCheck{c}
	}
	shimRatio = func(string) (float64, bool) { return ratio, true }
	shimPoll = 20 * time.Millisecond
	t.Cleanup(func() { shimChecks, shimRatio, shimPoll = oldChecks, oldRatio, oldPoll })

	dir := t.TempDir()
	model := filepath.Join(dir, "model.gguf")
	os.WriteFile(model, []byte("model bytes"), 0o644)
	port := freePort(t)
	args := []string{"--model", model}
	for i := range adapters {
		a := filepath.Join(dir, fmt.Sprintf("adapter-%03d.gguf", i))
		os.WriteFile(a, []byte("adapter "+strconv.Itoa(i)), 0o644)
		args = append(args, "--lora", a)
	}
	args = append(args, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "--no-webui", "--jinja", "-c", "4096", "-ngl", "999", "-fa", "on", "-np", "2")
	if slices.Contains(features, cluster.FeatureSlotSave) {
		args = append(args, "--slot-save-path", filepath.Join(dir, "slots"))
	}
	args = append(args, extra...)

	ctx, cancel := context.WithCancel(context.Background())
	h := &shimHarness{fake: fake, addr: "http://127.0.0.1:" + strconv.Itoa(port), dir: dir, args: args, stderr: &lockedBuffer{}, done: make(chan error, 1), cancel: cancel}
	t.Cleanup(cancel)
	go func() {
		h.done <- runShim(ctx, shimOptions{where: where, args: args, stdout: io.Discard, stderr: h.stderr})
	}()
	return h
}

// get polls until the address answers.
func (h *shimHarness) get(t *testing.T, path string) (int, string) {
	t.Helper()
	deadline := time.Now().Add(shimTestWait)
	for {
		resp, err := http.Get(h.addr + path)
		if err == nil {
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			return resp.StatusCode, string(b)
		}
		if time.Now().After(deadline) {
			t.Fatalf("GET %s: %v", path, err)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func (h *shimHarness) waitHealth(t *testing.T, code int) string {
	t.Helper()
	deadline := time.Now().Add(shimTestWait)
	for {
		got, body := h.get(t, "/health")
		if got == code {
			return body
		}
		if time.Now().After(deadline) {
			t.Fatalf("/health stays %d %s; stderr %s", got, body, h.stderr.String())
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestShimProxiesToWorker(t *testing.T) {
	h := startShim(t, 400, "auto")
	if body := h.waitHealth(t, http.StatusServiceUnavailable); body != loadingBody {
		t.Errorf("loading body %s", body)
	}
	if code, _ := h.get(t, "/completion"); code != http.StatusServiceUnavailable {
		t.Errorf("completion while loading: %d", code)
	}
	h.fake.set(cluster.RunnerReady, "")
	if body := h.waitHealth(t, http.StatusOK); body != `{"status":"ok"}` {
		t.Errorf("ready body %s", body)
	}
	if !strings.Contains(h.stderr.String(), "running on the cluster worker work: it generates 3.1 times as fast as this machine") {
		t.Errorf("stderr %q", h.stderr.String())
	}

	h.fake.mu.Lock()
	start := *h.fake.start
	h.fake.mu.Unlock()
	if len(start.Adapters) != 400 || !start.SlotSave || slices.Contains(start.Args, "-ngl") || slices.Contains(start.Args, "--slot-save-path") {
		t.Errorf("start: %d adapters, slot save %v, args %q", len(start.Adapters), start.SlotSave, start.Args)
	}
	for i, a := range start.Adapters {
		if a != sha("adapter "+strconv.Itoa(i)) {
			t.Fatalf("adapter %d out of order", i)
		}
	}

	_, body := h.get(t, "/lora-adapters")
	var list []struct {
		ID   int    `json:"id"`
		Path string `json:"path"`
	}
	json.Unmarshal([]byte(body), &list)
	if len(list) != 400 {
		t.Fatalf("%d adapters listed", len(list))
	}
	for i, a := range list {
		if a.ID != i || filepath.Base(a.Path) != fmt.Sprintf("adapter-%03d.gguf", i) {
			t.Fatalf("listed adapter %d: %+v", i, a)
		}
	}

	// errors pass through with their status and body
	if code, body := h.get(t, "/tokenize"); code != 500 || !strings.Contains(body, "Compute error") {
		t.Errorf("error answer %d %s", code, body)
	}

	// SSE: the first event arrives before the worker sends the second
	resp, err := http.Post(h.addr+"/completion", "application/json", strings.NewReader(`{"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	r := bufio.NewReader(resp.Body)
	first := make(chan string, 1)
	go func() {
		line, _ := r.ReadString('\n')
		first <- line
	}()
	select {
	case line := <-first:
		if line != "data: one\n" {
			t.Errorf("first event %q", line)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the first event was held back")
	}
	close(h.fake.sse)
	rest, _ := io.ReadAll(r)
	resp.Body.Close()
	if !strings.Contains(string(rest), "data: two") {
		t.Errorf("rest %q", rest)
	}

	// a signal stops the runner on the worker and exits 0
	h.cancel()
	select {
	case err := <-h.done:
		if err != nil {
			t.Errorf("exit after a signal: %v", err)
		}
	case <-time.After(shimTestWait):
		t.Fatal("no exit after the signal")
	}
	h.fake.mu.Lock()
	deletes := h.fake.deletes
	h.fake.mu.Unlock()
	if deletes != 1 {
		t.Errorf("deletes = %d", deletes)
	}
}

func TestShimFallsBackHere(t *testing.T) {
	record := filepath.Join(t.TempDir(), "args")
	bin := filepath.Join(t.TempDir(), "fake-server")
	os.WriteFile(bin, []byte("#!/bin/sh\nfor a in \"$@\"; do echo \"$a\"; done > '"+record+"'\n"), 0o755)
	var freeBefore error
	old := shimExec
	shimExec = func(path string, args []string) error {
		return exec.Command(path, args...).Run()
	}
	t.Cleanup(func() { shimExec = old })
	t.Setenv("OLLAMA_CLUSTER_LOCAL_LLAMA", bin)

	h := startShim(t, 2, "auto")
	shimExec = func(path string, args []string) error {
		// the address is free again for the server here
		ln, err := net.Listen("tcp", strings.TrimPrefix(h.addr, "http://"))
		if err == nil {
			ln.Close()
		}
		freeBefore = err
		return exec.Command(path, args...).Run()
	}
	h.waitHealth(t, http.StatusServiceUnavailable)
	h.fake.set(cluster.RunnerExited, "ggml_metal: Insufficient Memory")
	select {
	case err := <-h.done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(shimTestWait):
		t.Fatal("no fallback")
	}
	if freeBefore != nil {
		t.Errorf("address still taken at the fallback: %v", freeBefore)
	}
	b, _ := os.ReadFile(record)
	if got := strings.Fields(string(b)); !slices.Equal(got, h.args) {
		t.Errorf("local server got %q, want %q", got, h.args)
	}
	if s := h.stderr.String(); !strings.Contains(s, "Insufficient Memory") || !strings.Contains(s, "starting the server here instead") {
		t.Errorf("stderr %q", s)
	}
}

func TestShimInstallScript(t *testing.T) {
	dir := t.TempDir()
	record := filepath.Join(dir, "args")
	exe := filepath.Join(dir, "it's ollama")
	os.WriteFile(exe, []byte("#!/bin/sh\nfor a in \"$@\"; do echo \"$a\"; done > '"+record+"'\n"), 0o755)
	for _, tt := range []struct {
		where string
		want  []string
	}{
		{"", []string{"cluster", "llama", "--", "-m", "a b.gguf", "--port", "1"}},
		{"both", []string{"cluster", "llama", "--where", "both", "--", "-m", "a b.gguf", "--port", "1"}},
	} {
		script := shimScript(exe, tt.where)
		if strings.Contains(script, "llama-server") {
			t.Errorf("script names llama-server: %s", script)
		}
		path := filepath.Join(dir, "server")
		os.WriteFile(path, []byte(script), 0o755)
		if err := exec.Command(path, "-m", "a b.gguf", "--port", "1").Run(); err != nil {
			t.Fatal(err)
		}
		b, _ := os.ReadFile(record)
		if got := strings.Split(strings.TrimSpace(string(b)), "\n"); !slices.Equal(got, tt.want) {
			t.Errorf("exec'd with %q, want %q", got, tt.want)
		}
	}
}

// The owner's scripts wait while a process with llama-server in its command
// line exists: nothing of this command may bring the name in.
func TestShimNamesNoLlamaServer(t *testing.T) {
	cmd := llamaCmd()
	text := cmd.Use + " " + cmd.Short
	cmd.Flags().VisitAll(func(f *pflag.Flag) {
		text += " " + f.Name + " " + f.Shorthand + " " + f.DefValue + " " + f.Usage
	})
	if strings.Contains(text, "llama-server") {
		t.Errorf("flags name llama-server: %s", text)
	}
}
