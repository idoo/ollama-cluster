package clustercmd

import (
	"bytes"
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
)

// compareOllama is a main Ollama with one usable worker. A model loads on
// this machine when the request forbids splitting, otherwise whole on the
// worker (the rule 'worker'), or on this machine when workerFails is set.
type compareOllama struct {
	mu          sync.Mutex
	models      []api.ListModelResponse
	rules       map[string]string
	loaded      string
	remote      bool
	workerFails bool
	generated   []string
}

func (f *compareOllama) serve(t *testing.T) *mainOllama {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		defer f.mu.Unlock()
		switch r.URL.Path {
		case "/api/version":
			_ = json.NewEncoder(w).Encode(map[string]string{"version": "0.0.0"})
		case "/api/tags":
			_ = json.NewEncoder(w).Encode(api.ListResponse{Models: f.models})
		case "/api/ps":
			var ps api.ProcessResponse
			if f.loaded != "" {
				ps.Models = []api.ProcessModelResponse{{Name: f.loaded}}
			}
			_ = json.NewEncoder(w).Encode(ps)
		case "/api/cluster/config":
			var cfg cluster.Config
			_ = json.NewDecoder(r.Body).Decode(&cfg)
			f.rules = maps.Clone(cfg.Models)
		case "/api/cluster/status":
			st := cluster.StatusResponse{
				Config:  cluster.Config{Models: maps.Clone(f.rules)},
				Workers: []cluster.WorkerCheck{{Worker: cluster.Worker{Name: "m5", Addr: "10.0.0.2"}, Usable: true}},
			}
			if f.loaded != "" {
				st.Loaded = []cluster.LoadedModel{{Model: f.loaded, Context: 4096, Devices: []cluster.DeviceMemory{{Name: "gpu", Remote: f.remote, Size: 1 << 28}}}}
			}
			_ = json.NewEncoder(w).Encode(st)
		case "/api/generate":
			var req struct {
				Model     string         `json:"model"`
				KeepAlive any            `json:"keep_alive"`
				Options   map[string]any `json:"options"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.KeepAlive == float64(0) {
				f.loaded = ""
				return
			}
			f.generated = append(f.generated, req.Model)
			split, forbidden := req.Options["cluster_split"]
			f.loaded = req.Model
			f.remote = !(forbidden && split == false) && !f.workerFails
			// this machine 32 tok/s, the worker 96: three times as fast
			d := 2 * time.Second
			if f.remote {
				d = d / 3
			}
			_ = json.NewEncoder(w).Encode(api.GenerateResponse{Metrics: api.Metrics{
				PromptEvalCount: 128, PromptEvalDuration: d / 8,
				EvalCount: 64, EvalDuration: d,
			}})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return &mainOllama{api: &apiClient{base: srv.URL, http: srv.Client()}}
}

func gguf(name string, size int64) api.ListModelResponse {
	return api.ListModelResponse{Name: name, Size: size, Details: api.ModelDetails{Format: "gguf", Family: "qwen2"}}
}

func speedsDir(t *testing.T) {
	t.Helper()
	t.Setenv("OLLAMA_CLUSTER_CONFIG", filepath.Join(t.TempDir(), "cluster.json"))
}

func TestAddComparesSpeedWithSmallestModel(t *testing.T) {
	speedsDir(t)
	f := &compareOllama{
		rules: map[string]string{"other": cluster.PlaceHere},
		models: []api.ListModelResponse{
			gguf("big:8b", 5<<30),
			{Name: "mlx-model", Size: 100 << 20, Details: api.ModelDetails{Format: "safetensors"}},
			{Name: "nomic-text:v1", Size: 200 << 20, Details: api.ModelDetails{Format: "gguf", Family: "nomic-bert"}},
			gguf("llama3.2:1b", 1300<<20),
			gguf("qwen2.5:0.5b", 400<<20),
		},
	}
	m := f.serve(t)
	var out bytes.Buffer
	if !compareSpeedsAfterAdd(context.Background(), m, &out) {
		t.Fatalf("not compared:\n%s", out.String())
	}
	want := "- comparing the speed of the two machines with qwen2.5:0.5b ...\n" +
		"- worker m5 generates 3.0 times as fast as this machine; models without a rule now go to the faster machine that has room\n"
	if out.String() != want {
		t.Fatalf("output\n%s\nwant\n%s", out.String(), want)
	}
	if r, ok := cluster.WorkerSpeedRatio("m5"); !ok || r < 2.99 || r > 3.01 {
		t.Fatalf("ratio %v %v, want 3", r, ok)
	}
	if len(f.generated) != 8 {
		t.Fatalf("%d generate requests, want 8 (pp and tg, cold and warm, on two placements)", len(f.generated))
	}
	if f.loaded != "" || !maps.Equal(f.rules, map[string]string{"other": cluster.PlaceHere}) {
		t.Fatalf("left behind: loaded %q, rules %v", f.loaded, f.rules)
	}
}

func TestAddComparisonWithoutSuitableModel(t *testing.T) {
	speedsDir(t)
	f := &compareOllama{models: []api.ListModelResponse{
		gguf("big:8b", 5<<30),
		{Name: "mlx-model", Size: 100 << 20, Details: api.ModelDetails{Format: "safetensors"}},
	}}
	var out bytes.Buffer
	if compareSpeedsAfterAdd(context.Background(), f.serve(t), &out) {
		t.Fatal("compared without a suitable model")
	}
	want := "- the two machines were not compared: no idle local GGUF model of at most 2.5 GB; run ollama cluster bench <model> --only here,worker\n"
	if out.String() != want || len(f.generated) != 0 {
		t.Fatalf("output %q, %d generate requests", out.String(), len(f.generated))
	}
}

func TestAddComparisonOllamaDown(t *testing.T) {
	speedsDir(t)
	srv := httptest.NewServer(http.NotFoundHandler())
	m := &mainOllama{api: &apiClient{base: srv.URL, http: srv.Client()}}
	srv.Close()
	var out bytes.Buffer
	if compareSpeedsAfterAdd(context.Background(), m, &out) {
		t.Fatal("compared without Ollama")
	}
	if want := "- the two machines were not compared: Ollama does not answer; run ollama cluster bench <model> --only here,worker\n"; out.String() != want {
		t.Fatalf("output %q", out.String())
	}
}

func TestAddComparisonFailureRestores(t *testing.T) {
	speedsDir(t)
	f := &compareOllama{workerFails: true, rules: map[string]string{}, models: []api.ListModelResponse{gguf("qwen2.5:0.5b", 400<<20)}}
	var out bytes.Buffer
	if compareSpeedsAfterAdd(context.Background(), f.serve(t), &out) {
		t.Fatalf("compared although the worker never ran the model:\n%s", out.String())
	}
	got := out.String()
	if !strings.Contains(got, "- the two machines were not compared: the model loaded on this machine only") ||
		!strings.HasSuffix(got, "; run ollama cluster bench qwen2.5:0.5b --only here,worker\n") {
		t.Fatalf("output %q", got)
	}
	if f.loaded != "" || len(f.rules) != 0 {
		t.Fatalf("left behind: loaded %q, rules %v", f.loaded, f.rules)
	}
	if _, ok := cluster.WorkerSpeedRatio("m5"); ok {
		t.Fatal("a failed comparison was saved")
	}
}

func TestAddHasNoBenchFlag(t *testing.T) {
	f := addCmd().Flags().Lookup("no-bench")
	if f == nil || f.DefValue != "false" {
		t.Fatalf("--no-bench: %+v", f)
	}
}

func TestDoctorSpeedCheck(t *testing.T) {
	speedsDir(t)
	one := []cluster.WorkerCheck{{Worker: cluster.Worker{Name: "m5"}, Usable: true}, {Worker: cluster.Worker{Name: "old"}}}
	if _, ok := speedCheck(append(one, cluster.WorkerCheck{Worker: cluster.Worker{Name: "b"}, Usable: true}), time.Now()); ok {
		t.Fatal("a row with two usable workers")
	}
	if _, ok := speedCheck(nil, time.Now()); ok {
		t.Fatal("a row without a worker")
	}

	row, ok := speedCheck(one, time.Now())
	want := speedRow{value: "worker m5 never compared with this machine", why: "Models without a rule stay on this machine even if the worker is faster.", fix: "ollama cluster bench <model> --only here,worker"}
	if !ok || row != want {
		t.Fatalf("never compared: %+v", row)
	}

	if err := cluster.RecordSpeeds("m5", "llama3.1:8b", cluster.Speed{Gen: 30}, cluster.Speed{Gen: 92}); err != nil {
		t.Fatal(err)
	}
	row, _ = speedCheck(one, time.Now().Add(2*time.Hour))
	if row != (speedRow{ok: true, value: "worker m5 3.1x this machine (2 h ago)"}) {
		t.Fatalf("compared: %+v", row)
	}

	old := time.Now().Add(-40 * 24 * time.Hour).UTC().Format(time.RFC3339)
	stale := `{"workers":{"m5":[{"model":"m","here":{"gen":30},"there":{"gen":90},"time":"` + old + `"}]}}`
	if err := os.WriteFile(filepath.Join(filepath.Dir(os.Getenv("OLLAMA_CLUSTER_CONFIG")), "speeds.json"), []byte(stale), 0o600); err != nil {
		t.Fatal(err)
	}
	row, _ = speedCheck(one, time.Now())
	if row.ok || row.value != "worker m5 last compared 40 days ago" || row.fix != speedCompareCmd {
		t.Fatalf("stale: %+v", row)
	}
}
