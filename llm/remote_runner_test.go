package llm

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/ml"
)

// blobFile writes content under the store name of its digest, as a pulled
// model lies in the models directory.
func blobFile(t *testing.T, dir, content string) (path, ref string) {
	t.Helper()
	sum := sha256.Sum256([]byte(content))
	ref = "sha256-" + hex.EncodeToString(sum[:])
	path = filepath.Join(dir, ref)
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path, ref
}

func TestBuildRunnerStart(t *testing.T) {
	t.Setenv("OLLAMA_FLASH_ATTENTION", "")
	dir := t.TempDir()
	model, modelRef := blobFile(t, dir, "main model")
	proj, projRef := blobFile(t, dir, "projector")
	draft, draftRef := blobFile(t, dir, "draft")
	adapter, adapterRef := blobFile(t, dir, "adapter")
	embed, embedRef := blobFile(t, dir, "embedding")

	// a model behind a symlink is the blob it points at
	link := filepath.Join(t.TempDir(), "vision.gguf")
	if err := os.Symlink(model, link); err != nil {
		t.Fatal(err)
	}
	// a file that is not a store blob gets the ref of its content
	plain := filepath.Join(dir, "plain.gguf")
	if err := os.WriteFile(plain, []byte("plain model"), 0o644); err != nil {
		t.Fatal(err)
	}
	plainSum := sha256.Sum256([]byte("plain model"))
	plainRef := "sha256-" + hex.EncodeToString(plainSum[:])

	mmap := false
	mainGPU := 1
	tests := []struct {
		name   string
		launch llamaServerLaunchConfig
		want   cluster.RunnerStart
		files  map[string]string
		args   []string
	}{
		{
			name: "plain",
			launch: llamaServerLaunchConfig{
				modelPath:   plain,
				opts:        api.Options{Runner: api.Runner{NumCtx: 4096, NumGPU: -1, NumBatch: 512, NumThread: 6, MainGPU: &mainGPU}, NumKeep: 24},
				numParallel: 2,
				kvCacheType: "q8_0",
				config:      LlamaServerConfig{ContextShift: true, DisableJinja: true},
				extraEnvs:   map[string]string{"LLAMA_MEDIA_MARKER": "<m>", "CUDA_VISIBLE_DEVICES": "0"},
			},
			want:  cluster.RunnerStart{Model: "plain.gguf", Blob: plainRef, Env: map[string]string{"LLAMA_MEDIA_MARKER": "<m>"}},
			files: map[string]string{plainRef: plain},
			args:  []string{"--no-webui", "--offline", "-c", "8192", "-np", "2", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--no-jinja", "--chat-template", "chatml", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "auto", "-b", "512", "-ub", "512", "--context-shift", "--keep", "24"},
		},
		{
			name: "projector",
			launch: llamaServerLaunchConfig{
				modelPath:   link,
				modelArch:   "gemma3",
				projectors:  []string{proj},
				opts:        api.Options{Runner: api.Runner{NumCtx: 8192, NumGPU: 0, UseMMap: &mmap}},
				numParallel: 1,
				config:      LlamaServerConfig{ContextShift: true},
			},
			want:  cluster.RunnerStart{Model: "vision.gguf", Blob: modelRef, Projector: []string{projRef}},
			files: map[string]string{modelRef: model, projRef: proj},
			args:  []string{"--no-webui", "--offline", "-c", "8192", "-np", "1", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--no-mmproj-offload", "--load-mode", "none", "--flash-attn", "auto", "--context-shift"},
		},
		{
			name: "draft",
			launch: llamaServerLaunchConfig{
				modelPath:   model,
				draftType:   draftTypeMTP,
				adapters:    []string{adapter},
				opts:        api.Options{Runner: api.Runner{NumCtx: 2048, NumGPU: 99, DraftNumPredict: 4}},
				numParallel: 1,
				decision:    true,
				config:      LlamaServerConfig{DraftModelPath: draft},
			},
			want:  cluster.RunnerStart{Model: modelRef, Blob: modelRef, Draft: draftRef, Adapters: []string{adapterRef}},
			files: map[string]string{modelRef: model, draftRef: draft, adapterRef: adapter},
			args:  []string{"--no-webui", "--offline", "-c", "2048", "-np", "16", "--kv-unified", "--cache-ram", "0", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-backend-sampling", "--flash-attn", "auto"},
		},
		{
			name: "embedding",
			launch: llamaServerLaunchConfig{
				modelPath:   embed,
				opts:        api.Options{Runner: api.Runner{NumCtx: 512, NumGPU: -1, NumBatch: 256}},
				numParallel: 4,
				embedding:   true,
			},
			want:  cluster.RunnerStart{Model: embedRef, Blob: embedRef},
			files: map[string]string{embedRef: embed},
			args:  []string{"--no-webui", "--offline", "-c", "2048", "-np", "4", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--flash-attn", "auto", "--embedding", "-b", "256", "-ub", "256"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, files, err := buildRunnerStart(tt.launch)
			if err != nil {
				t.Fatal(err)
			}
			if err := cluster.RunnerArgAllowed(got.Args); err != nil {
				t.Fatalf("args refused: %v: %q", err, got.Args)
			}
			for _, flag := range []string{"--model", "-m", "--mmproj", "--spec-draft-model", "--lora", "-ngl", "--split-mode", "--main-gpu", "-t", "--threads", "--port", "--host"} {
				if slices.Contains(got.Args, flag) {
					t.Errorf("args contain %s: %q", flag, got.Args)
				}
			}
			if !slices.Equal(got.Args, tt.args) {
				t.Errorf("args\n got: %q\nwant: %q", got.Args, tt.args)
			}
			if got.Model != tt.want.Model || got.Blob != tt.want.Blob || got.Draft != tt.want.Draft ||
				!slices.Equal(got.Projector, tt.want.Projector) || !slices.Equal(got.Adapters, tt.want.Adapters) {
				t.Errorf("start = %+v, want %+v", got, tt.want)
			}
			if len(got.Env) != len(tt.want.Env) || got.Env["LLAMA_MEDIA_MARKER"] != tt.want.Env["LLAMA_MEDIA_MARKER"] {
				t.Errorf("env = %v, want %v", got.Env, tt.want.Env)
			}
			if len(files) != len(tt.files) {
				t.Errorf("files = %v, want %v", files, tt.files)
			}
			for ref, path := range tt.files {
				want, _ := filepath.EvalSymlinks(path)
				if files[ref] != want {
					t.Errorf("files[%s] = %q, want %q", ref, files[ref], want)
				}
			}
			if host, _ := os.Hostname(); got.Head != host || got.LeaseSeconds <= 0 {
				t.Errorf("head %q lease %d", got.Head, got.LeaseSeconds)
			}
		})
	}
}

func TestNativeWorkerNil(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	cfg := `{"workers":[{"name":"w","addr":"10.9.8.7"},{"name":"v","addr":"10.9.8.6"}]}`
	if err := os.WriteFile(cfgPath, []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	remote := func(ep string) ml.DeviceInfo {
		var d ml.DeviceInfo
		d.Library = cluster.RemoteLibrary
		d.ID = ep + "/0"
		return d
	}
	var local ml.DeviceInfo
	local.Library = "Metal"
	local.ID = "0"
	yes := true

	if w := nativeWorker(nil, api.Options{}); w != nil {
		t.Errorf("no devices: %v", w)
	}
	if w := nativeWorker([]ml.DeviceInfo{local, remote("10.9.8.7:50052")}, api.Options{}); w != nil {
		t.Errorf("split with this machine: %v", w)
	}
	if w := nativeWorker([]ml.DeviceInfo{remote("10.9.8.7:50052"), remote("10.9.8.6:50052")}, api.Options{}); w != nil {
		t.Errorf("two workers: %v", w)
	}
	tensor := api.Options{Runner: api.Runner{ClusterTensor: &yes}}
	if w := nativeWorker([]ml.DeviceInfo{remote("10.9.8.7:50052")}, tensor); w != nil {
		t.Errorf("tensor: %v", w)
	}
	if w := nativeWorker([]ml.DeviceInfo{remote("10.1.1.1:50052")}, api.Options{}); w != nil {
		t.Errorf("unknown worker: %v", w)
	}
	t.Setenv("OLLAMA_CLUSTER_NATIVE", "0")
	if w := nativeWorker([]ml.DeviceInfo{remote("10.9.8.7:50052")}, api.Options{}); w != nil {
		t.Errorf("native off: %v", w)
	}
	// the endpoint of a reserved RPC server has its own port on the same host
	if w, ok := workerOfEndpoint(mustLoadConfig(t), "10.9.8.7:41000"); !ok || w.Name != "w" {
		t.Errorf("reserved endpoint: %v %v", w, ok)
	}
}

func mustLoadConfig(t *testing.T) *cluster.Config {
	t.Helper()
	cfg, err := cluster.LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// fakeWorker serves the runner endpoints of a worker's status port.
type fakeWorker struct {
	mu      sync.Mutex
	blobs   map[string][]byte
	start   *cluster.RunnerStart
	gone    bool
	deletes int
	renews  int
	proxied []string
	ended   *cluster.RunnerInfo // what GET of a gone runner answers; nil = 404

	// blockProxy makes proxied requests hang until the client leaves, as on
	// a route that drops packets; putStarted, when set, makes uploads do the
	// same and is closed as the first one arrives.
	blockProxy bool
	putStarted chan struct{}
}

func (f *fakeWorker) handler() http.Handler {
	mux := http.NewServeMux()
	info := func(id string) cluster.RunnerInfo {
		return cluster.RunnerInfo{ID: id, State: cluster.RunnerReady, LastLine: "load failed: out of memory"}
	}
	mux.HandleFunc("HEAD /v1/blobs/{ref}", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		b, ok := f.blobs[r.PathValue("ref")]
		f.mu.Unlock()
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(b)))
	})
	mux.HandleFunc("PUT /v1/blobs/{ref}", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		started := f.putStarted
		f.putStarted = nil
		f.mu.Unlock()
		if started != nil {
			// the server notices the client leaving only once the body is
			// read
			_, _ = io.Copy(io.Discard, r.Body)
			close(started)
			<-r.Context().Done()
			return
		}
		b, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.blobs[r.PathValue("ref")] = b
		f.mu.Unlock()
		w.WriteHeader(http.StatusCreated)
	})
	mux.HandleFunc("POST /v1/runners", func(w http.ResponseWriter, r *http.Request) {
		var st cluster.RunnerStart
		if err := json.NewDecoder(r.Body).Decode(&st); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		f.mu.Lock()
		f.start = &st
		f.mu.Unlock()
		w.WriteHeader(http.StatusCreated)
		_ = json.NewEncoder(w).Encode(cluster.RunnerInfo{ID: "r1-0123456789abcdef", State: cluster.RunnerStarting})
	})
	mux.HandleFunc("GET /v1/runners/{id}", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		ended := f.ended
		f.mu.Unlock()
		if ended == nil {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(ended)
	})
	mux.HandleFunc("POST /v1/runners/{id}/renew", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.renews++
		gone := f.gone
		f.mu.Unlock()
		if gone {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(info(r.PathValue("id")))
	})
	mux.HandleFunc("GET /v1/runners/{id}/log", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(cluster.RunnerLogOffsetHeader, r.URL.Query().Get("offset"))
		_, _ = io.WriteString(w, "load_tensors: offloaded 33/33 layers to GPU\n")
	})
	mux.HandleFunc("DELETE /v1/runners/{id}", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.deletes++
		f.mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/v1/runners/{id}/proxy/{path...}", func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		f.proxied = append(f.proxied, r.URL.Path)
		block := f.blockProxy
		f.mu.Unlock()
		if block {
			_, _ = io.Copy(io.Discard, r.Body)
			<-r.Context().Done()
			return
		}
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	return mux
}

// startFakeRemote starts a native runner against a fake worker with a short
// lease.
func startFakeRemote(t *testing.T) (*llamaServerRunner, *fakeWorker, string) {
	t.Helper()
	fake := &fakeWorker{blobs: map[string][]byte{}}
	s, ref := fakeRemoteRunner(t, fake)
	if err := s.startRemote(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.stopRemote)
	return s, fake, ref
}

// fakeRemoteRunner is a runner whose model goes to the fake worker, not
// started yet.
func fakeRemoteRunner(t *testing.T, fake *fakeWorker) (*llamaServerRunner, string) {
	t.Helper()
	t.Setenv("OLLAMA_CLUSTER_CONFIG", filepath.Join(t.TempDir(), "cluster.json"))
	old := remoteRunnerLease
	remoteRunnerLease = time.Second
	t.Cleanup(func() { remoteRunnerLease = old })

	srv := httptest.NewServer(fake.handler())
	t.Cleanup(srv.Close)
	_, portText, _ := net.SplitHostPort(srv.Listener.Addr().String())
	port, _ := strconv.Atoi(portText)
	worker := cluster.Worker{Name: "t", Addr: "127.0.0.1", StatusPort: port}

	model, ref := blobFile(t, t.TempDir(), "remote model bytes")
	status := NewStatusWriter(io.Discard)
	memWriter := &memoryParsingWriter{inner: status}
	s := &llamaServerRunner{
		status:           status,
		output:           memWriter,
		vramByDevice:     map[string]uint64{},
		systemFreeAtLoad: map[string]uint64{},
		launch: llamaServerLaunchConfig{
			modelPath:   model,
			opts:        api.Options{Runner: api.Runner{NumCtx: 2048, NumGPU: -1}},
			numParallel: 1,
			config:      LlamaServerConfig{ModelName: "qwen3:8b"},
			extraEnvs:   map[string]string{"LLAMA_MEDIA_MARKER": "<m>"},
			native:      &worker,
		},
	}
	memWriter.runner = s
	return s, ref
}

// A request waiting on a runner that ended here (lease lost, worker
// unreachable, stopped) fails at once with why, not when TCP gives up.
func TestRemoteRunnerEndCutsRequests(t *testing.T) {
	s, fake, _ := startFakeRemote(t)
	fake.mu.Lock()
	fake.blockProxy = true
	fake.mu.Unlock()
	errc := make(chan error, 1)
	go func() {
		resp, err := s.httpClient().Post(s.url("/completion"), "application/json", strings.NewReader("{}"))
		if err == nil {
			resp.Body.Close()
		}
		errc <- err
	}()
	for deadline := time.Now().Add(2 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		fake.mu.Lock()
		n := len(fake.proxied)
		fake.mu.Unlock()
		if n > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the completion did not reach the worker")
		}
	}
	reason := errors.New("cluster worker t unreachable")
	s.remoteRun.finish(reason)
	select {
	case err := <-errc:
		if !errors.Is(err, reason) {
			t.Errorf("completion failed with %v, want %v", err, reason)
		}
	case <-time.After(time.Second):
		t.Fatal("the completion still waits after the runner ended")
	}
	if _, err := s.httpClient().Get(s.url("/health")); !errors.Is(err, reason) {
		t.Errorf("request after the end: %v", err)
	}
}

// Closing a runner whose model is still uploading stops the upload.
func TestRemoteRunnerCloseStopsUpload(t *testing.T) {
	started := make(chan struct{})
	fake := &fakeWorker{blobs: map[string][]byte{}, putStarted: started}
	s, _ := fakeRemoteRunner(t, fake)
	errc := make(chan error, 1)
	go func() { errc <- s.startRemote() }()
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("the upload did not start")
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-errc:
		if err == nil || !strings.Contains(err.Error(), "context canceled") {
			t.Errorf("startRemote = %v, want it canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("the upload goes on after Close")
	}
	if s.remote != nil {
		t.Error("a runner was started after Close")
	}
}

func TestRemoteRunnerLifecycle(t *testing.T) {
	s, fake, ref := startFakeRemote(t)

	fake.mu.Lock()
	uploaded := string(fake.blobs[ref])
	start := fake.start
	fake.mu.Unlock()
	if uploaded != "remote model bytes" {
		t.Errorf("uploaded %q", uploaded)
	}
	if start == nil || start.Blob != ref || start.Model != "qwen3:8b" || start.Env["LLAMA_MEDIA_MARKER"] != "<m>" {
		t.Fatalf("start = %+v", start)
	}
	if !s.ClusterNative() || s.GetPort() != 0 || s.HasExited() {
		t.Errorf("native %v port %d exited %v", s.ClusterNative(), s.GetPort(), s.HasExited())
	}

	resp, err := s.httpClient().Get(s.url("/health"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	fake.mu.Lock()
	proxied := slices.Clone(fake.proxied)
	fake.mu.Unlock()
	if !slices.Equal(proxied, []string{"/v1/runners/r1-0123456789abcdef/proxy/health"}) {
		t.Errorf("proxied %q", proxied)
	}

	deadline := time.Now().Add(2 * time.Second)
	for {
		s.memoryMu.RLock()
		layers := s.gpuLayers
		s.memoryMu.RUnlock()
		if layers == 33 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("log line did not reach the output writer: %d layers", layers)
		}
		time.Sleep(10 * time.Millisecond)
	}

	// the worker lost the runner: one renew interval later it has exited here
	fake.mu.Lock()
	fake.gone = true
	fake.mu.Unlock()
	deadline = time.Now().Add(remoteRunnerLease/4 + 500*time.Millisecond)
	for !s.HasExited() {
		if time.Now().After(deadline) {
			t.Fatal("runner did not exit after the renew answered 404")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if s.doneErr == nil || !strings.Contains(s.doneErr.Error(), "lease ran out or the worker was restarted") {
		t.Errorf("doneErr = %v", s.doneErr)
	}
	if (&llamaServerRunner{}).ClusterNative() {
		t.Error("a runner never started remotely is native")
	}
}

// A runner that dies while loading fails the load with its llama-server
// error, as a local process does with its last output.
func TestRemoteRunnerExitedWhileLoading(t *testing.T) {
	s, fake, _ := startFakeRemote(t)
	fake.mu.Lock()
	fake.gone = true
	fake.ended = &cluster.RunnerInfo{ID: "r1-0123456789abcdef", State: cluster.RunnerExited, Exit: "exit status 1", LastLine: "failed to load model"}
	fake.mu.Unlock()
	deadline := time.Now().Add(remoteRunnerLease/4 + 500*time.Millisecond)
	for !s.HasExited() {
		if time.Now().After(deadline) {
			t.Fatal("runner did not exit")
		}
		time.Sleep(10 * time.Millisecond)
	}
	err := s.WaitUntilRunning(t.Context())
	if err == nil || !strings.Contains(err.Error(), "failed to load model") || !strings.Contains(err.Error(), "cluster worker t") {
		t.Errorf("WaitUntilRunning = %v", err)
	}
}

func TestRemoteRunnerStop(t *testing.T) {
	s, fake, _ := startFakeRemote(t)
	s.stopRemote()
	if !s.HasExited() {
		t.Error("not exited after stop")
	}
	fake.mu.Lock()
	deletes, renews := fake.deletes, fake.renews
	fake.mu.Unlock()
	if deletes != 1 {
		t.Errorf("deletes = %d, want 1", deletes)
	}
	time.Sleep(remoteRunnerLease / 2)
	fake.mu.Lock()
	after := fake.renews
	fake.mu.Unlock()
	if after != renews {
		t.Errorf("renewed after stop: %d -> %d", renews, after)
	}
}
