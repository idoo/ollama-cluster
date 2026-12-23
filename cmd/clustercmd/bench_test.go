package clustercmd

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

func TestMeanStd(t *testing.T) {
	mean, std := meanStd([]float64{10, 12, 14})
	if mean != 12 || std != 2 {
		t.Fatalf("meanStd = %v ± %v, want 12 ± 2", mean, std)
	}
	if formatRate([]float64{816.58}) != "816.58" || formatRate(nil) != "-" {
		t.Fatal("formatRate of one sample or none")
	}
	if got := formatRate([]float64{10, 12, 14}); got != "12.00 ± 2.00" {
		t.Fatalf("formatRate = %q", got)
	}
}

func TestPPPromptIsNewAndAdjusts(t *testing.T) {
	b := &bencher{ppTokens: 512}
	first, second := b.ppPrompt(), b.ppPrompt()
	if first[:8] == second[:8] {
		t.Fatal("each pp prompt must start differently, or the runner reuses the cached prefix")
	}
	if n := strings.Count(first, " the"); n != 504 {
		t.Fatalf("first prompt has %d words, want 504", n)
	}
	// the model counted 509 tokens: three more words next time
	b.reps += b.ppTokens - 509
	if n := strings.Count(b.ppPrompt(), " the"); n != 507 {
		t.Fatalf("adjusted prompt has %d words, want 507", n)
	}
}

func TestPrintBench(t *testing.T) {
	runs := []benchRun{
		{label: "this machine, cold", cold: true, load: 3 * time.Second, pp: []float64{800}, tg: []float64{12}, ppTokens: 512, tgTokens: 128, local: 1 << 30, context: 4096},
		{label: "this machine, warm", pp: []float64{810, 820, 830}, tg: []float64{12, 12.5, 13}, ppTokens: 510, tgTokens: 90, local: 1 << 30, context: 4096},
		{label: "two machines, cold", err: errors.New("worker busy\nmore")},
	}
	var out bytes.Buffer
	printBench(&out, 512, 128, 3, runs)
	got := out.String()
	for _, want := range []string{"pp512 t/s", "tg128 t/s", "820.00 ± 10.00", "12.50 ± 0.50", "worker busy", "the prompt had 510 tokens", "stopped after 90 tokens"} {
		if !strings.Contains(got, want) {
			t.Errorf("output lacks %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "more") {
		t.Errorf("only the first line of an error is printed:\n%s", got)
	}

	res := benchJSON("m", "hw", "b1", 512, 128, runs)
	if r := res.Runs[1]; r.Samples != 3 || r.PromptTPS != 820 || r.GenStd != 0.5 || r.PromptTok != 510 {
		t.Fatalf("JSON run %+v", r)
	}
}

func TestBenchSpeedsRecorded(t *testing.T) {
	t.Setenv("OLLAMA_CLUSTER_CONFIG", filepath.Join(t.TempDir(), "cluster.json"))
	here := benchRun{mode: modeHere, pp: []float64{470, 490}, tg: []float64{29, 31}, local: 1 << 30}
	worker := benchRun{mode: modeWorker, pp: []float64{1100}, tg: []float64{90, 94}, remote: 1 << 30}
	runs := []benchRun{
		{mode: modeHere, cold: true, tg: []float64{5}, local: 1 << 30},
		here,
		{mode: modeWorker, cold: true, tg: []float64{500}, remote: 1 << 30},
		worker,
	}

	// without one of the two nothing is compared; a split worker run is not
	// the worker alone
	for _, partial := range [][]benchRun{runs[:2], runs[2:], {here, {mode: modeWorker, tg: []float64{60}, local: 1 << 29, remote: 1 << 29}}} {
		if line, err := recordBenchSpeeds("w1", "llama3.1:8b", partial); line != "" || err != nil {
			t.Fatalf("recorded from %+v: %q", partial, line)
		}
	}
	if line, _ := recordBenchSpeeds("", "llama3.1:8b", runs); line != "" {
		t.Fatalf("recorded without knowing the worker: %q", line)
	}
	if got := workerSpeedLine("w1", time.Now()); got != "speed: not compared with this machine yet (ollama cluster bench <model> --only here,worker)" {
		t.Fatalf("status before a comparison: %q", got)
	}

	line, err := recordBenchSpeeds("w1", "llama3.1:8b", runs)
	if err != nil {
		t.Fatal(err)
	}
	if line != "worker w1 generates 3.1 times as fast as this machine; models without a rule now go to the faster machine that has room" {
		t.Fatalf("line %q", line)
	}
	cs := cluster.SpeedComparisons("w1")
	if len(cs) != 1 || cs[0].Here != (cluster.Speed{Gen: 30, Prompt: 480}) || cs[0].There != (cluster.Speed{Gen: 92, Prompt: 1100}) {
		t.Fatalf("recorded %+v, want the warm means", cs)
	}
	got := workerSpeedLine("w1", cs[0].Time.Add(2*time.Hour+10*time.Minute))
	if want := "speed: 3.1x this machine (llama3.1:8b: 92 against 30 tok/s, 2 h ago)"; got != want {
		t.Fatalf("status %q, want %q", got, want)
	}

	// a comparison older than 30 days no longer counts
	old := time.Now().Add(-40 * 24 * time.Hour).UTC().Format(time.RFC3339)
	stale := `{"workers":{"w2":[{"model":"m","here":{"gen":30},"there":{"gen":90},"time":"` + old + `"}]}}`
	if err := os.WriteFile(filepath.Join(filepath.Dir(os.Getenv("OLLAMA_CLUSTER_CONFIG")), "speeds.json"), []byte(stale), 0o600); err != nil {
		t.Fatal(err)
	}
	got = workerSpeedLine("w2", time.Now())
	if want := "speed: compared with this machine 40 days ago, too long ago to count (ollama cluster bench <model> --only here,worker)"; got != want {
		t.Fatalf("status of a stale comparison %q, want %q", got, want)
	}
}

func TestBenchWorkerName(t *testing.T) {
	usable := func(name string, ok bool) cluster.WorkerCheck {
		return cluster.WorkerCheck{Worker: cluster.Worker{Name: name}, Usable: ok}
	}
	if got := benchWorkerName(&cluster.StatusResponse{Workers: []cluster.WorkerCheck{usable("a", false), usable("b", true)}}); got != "b" {
		t.Fatalf("one usable worker: %q", got)
	}
	if got := benchWorkerName(&cluster.StatusResponse{Workers: []cluster.WorkerCheck{usable("a", true), usable("b", true)}}); got != "" {
		t.Fatalf("two usable workers: %q", got)
	}
}

func TestMachinesLabel(t *testing.T) {
	cases := []struct {
		here    string
		workers [][2]string
		want    string
	}{
		{"Apple M1 Max", nil, "Apple M1 Max"},
		{"", nil, "this machine"},
		{"NVIDIA GB10", [][2]string{{"gx10-bf3f", "NVIDIA GB10"}}, "2 x NVIDIA GB10 (this machine + gx10-bf3f)"},
		{"Apple M1 Max", [][2]string{{"work", "Apple M5 Max"}}, "Apple M1 Max (this machine) + Apple M5 Max (work)"},
		{"Apple M1 Max", [][2]string{{"work", ""}}, "this machine: Apple M1 Max, work: unknown"},
		{"", [][2]string{{"work", "Apple M5 Max"}}, "this machine: unknown, work: Apple M5 Max"},
	}
	for _, c := range cases {
		if got := machinesLabel(c.here, c.workers); got != c.want {
			t.Errorf("machinesLabel(%q, %v) = %q, want %q", c.here, c.workers, got, c.want)
		}
	}
	st := &cluster.WorkerStatus{Devices: []cluster.RemoteDevice{{Name: "CPU", Description: "CPU, 8 threads"}, {Name: "MTL0", Description: "Apple M5 Max"}}}
	if got := workerGPU(st); got != "Apple M5 Max" {
		t.Fatalf("workerGPU = %q", got)
	}
	if workerGPU(nil) != "" {
		t.Fatal("workerGPU without a status")
	}
}
