package server

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func TestSelectClusterPlacement(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 80 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 80 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 120 * format.GigaByte, FreeMemory: 110 * format.GigaByte}}
	opts := api.DefaultOptions()

	countRemote := func(gpus []ml.DeviceInfo) int {
		_, r := cluster.SplitDevices(gpus)
		return len(r)
	}

	// fits here: stays local
	gpus, _ := selectClusterPlacement("m", sys, local, remote, 30*format.GigaByte, 0, opts)
	if countRemote(gpus) != 0 {
		t.Fatalf("small model must stay local: %v", gpus)
	}

	// does not fit: split
	gpus, launch := selectClusterPlacement("m", sys, local, remote, 140*format.GigaByte, 0, opts)
	if countRemote(gpus) != 1 || len(gpus) != 2 || launch.MainGPU != nil {
		t.Fatalf("large model must be split: %v", gpus)
	}

	// fits once other models are unloaded: stays local
	gpus, _ = selectClusterPlacement("m", sys, local, remote, 100*format.GigaByte, 40*format.GigaByte, opts)
	if countRemote(gpus) != 0 {
		t.Fatalf("model fitting after eviction must stay local: %v", gpus)
	}

	// forced split and forced local
	yes, no := true, false
	opts.ClusterSplit = &yes
	if gpus, _ = selectClusterPlacement("m", sys, local, remote, 1*format.GigaByte, 0, opts); countRemote(gpus) != 1 {
		t.Fatalf("cluster_split=true must split: %v", gpus)
	}
	opts.ClusterSplit = &no
	if gpus, _ = selectClusterPlacement("m", sys, local, remote, 140*format.GigaByte, 0, opts); countRemote(gpus) != 0 {
		t.Fatalf("cluster_split=false must stay local: %v", gpus)
	}

	// busy worker (no free memory): stays local
	opts.ClusterSplit = nil
	busy := []ml.DeviceInfo{remote[0]}
	busy[0].FreeMemory = 0
	if gpus, _ = selectClusterPlacement("m", sys, local, busy, 140*format.GigaByte, 0, opts); countRemote(gpus) != 0 {
		t.Fatalf("busy worker must not be used: %v", gpus)
	}
}

func TestSelectClusterPlacementPolicy(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 100 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 120 * format.GigaByte, FreeMemory: 110 * format.GigaByte}}
	opts := api.DefaultOptions()
	save := func(c cluster.Config) {
		t.Helper()
		if err := c.SaveFile(cfgPath); err != nil {
			t.Fatal(err)
		}
	}
	margin := func(gpus []ml.DeviceInfo) uint64 {
		for _, g := range gpus {
			if !cluster.IsRemote(g) {
				return g.ClusterFitMargin
			}
		}
		return 0
	}
	count := func(gpus []ml.DeviceInfo) (int, int) {
		l, r := cluster.SplitDevices(gpus)
		return len(l), len(r)
	}

	// keep 40 GB free here: a 70 GB model no longer fits and is split with
	// the margin (the worker is not configured, so its speed and runner are
	// unknown and the placement is as before)
	save(cluster.Config{KeepFreeHere: 40 * format.GigaByte})
	gpus, _ := selectClusterPlacement("m", sys, local, remote, 70*format.GigaByte, 0, opts)
	if l, r := count(gpus); l != 1 || r != 1 || margin(gpus) != 40*format.GigaByte {
		t.Fatalf("keep free here: %d local, %d remote, margin %d", l, r, margin(gpus))
	}
	gpus, _ = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, opts)
	if l, r := count(gpus); l != 1 || r != 0 || margin(gpus) != 40*format.GigaByte {
		t.Fatalf("small model stays here with the margin: %d local, %d remote, margin %d", l, r, margin(gpus))
	}

	// worker-first from 30 GB
	save(cluster.Config{Policy: cluster.PolicyWorkerFirst, WorkerFirstFrom: 30 * format.GigaByte})
	if gpus, _ = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, opts); !slices.Equal([]int{1, 0}, []int{len(gpus), countRemoteDevices(gpus)}) {
		t.Fatalf("small model must stay here: %v", gpus)
	}
	gpus, _ = selectClusterPlacement("m", sys, local, remote, 60*format.GigaByte, 0, opts)
	if l, r := count(gpus); l != 0 || r != 1 {
		t.Fatalf("model fitting on the worker must go there only: %d local, %d remote", l, r)
	}
	gpus, _ = selectClusterPlacement("m", sys, local, remote, 150*format.GigaByte, 0, opts)
	// the worker takes 109 GB, here keeps the rest plus a tenth of the model
	want := 100*format.GigaByte - (150*format.GigaByte - (110*format.GigaByte - 1024*format.MebiByte) + 15*format.GigaByte)
	if l, r := count(gpus); l != 1 || r != 1 || margin(gpus) != uint64(want) {
		t.Fatalf("too large for the worker: %d local, %d remote, margin %d want %d", l, r, margin(gpus), want)
	}

	// model rules win; a busy worker sends the model here
	save(cluster.Config{Policy: cluster.PolicyWorkerFirst, Models: map[string]string{"pinned": cluster.PlaceHere, "tiny": cluster.PlaceWorker}})
	if gpus, _ = selectClusterPlacement("pinned:latest", sys, local, remote, 60*format.GigaByte, 0, opts); countRemoteDevices(gpus) != 0 {
		t.Fatalf("rule here: %v", gpus)
	}
	if gpus, _ = selectClusterPlacement("tiny", sys, local, remote, 1*format.GigaByte, 0, opts); len(gpus) != 1 || countRemoteDevices(gpus) != 1 {
		t.Fatalf("rule worker: %v", gpus)
	}
	busy := []ml.DeviceInfo{remote[0]}
	busy[0].FreeMemory = 0
	if gpus, _ = selectClusterPlacement("tiny", sys, local, busy, 1*format.GigaByte, 0, opts); countRemoteDevices(gpus) != 0 {
		t.Fatalf("busy worker: %v", gpus)
	}
}

// A model with the rule worker that fits there goes to one worker alone,
// which runs it itself; across two workers no single process can hold it,
// so it is split through RPC as before.
func TestSelectClusterPlacementNativeOneWorker(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	cfg := cluster.Config{Models: map[string]string{"tiny": cluster.PlaceWorker}}
	if err := cfg.SaveFile(cfgPath); err != nil {
		t.Fatal(err)
	}
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 100 * format.GigaByte}}
	a := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	b := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.49.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.49.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	opts := api.DefaultOptions()

	gpus, _ := selectClusterPlacement("tiny", sys, local, []ml.DeviceInfo{a}, 10*format.GigaByte, 0, opts)
	if l, r := cluster.SplitDevices(gpus); len(l) != 0 || len(r) != 1 {
		t.Fatalf("one worker: %d local, %d remote, want only the worker", len(l), len(r))
	}
	gpus, _ = selectClusterPlacement("tiny", sys, local, []ml.DeviceInfo{a, b}, 10*format.GigaByte, 0, opts)
	if l, r := cluster.SplitDevices(gpus); len(l) != 1 || len(r) != 2 {
		t.Fatalf("two workers: %d local, %d remote, want the split of today", len(l), len(r))
	}
}

// nativeLlm is a runner the worker runs itself.
type nativeLlm struct{ *mockLlm }

func (nativeLlm) ClusterNative() bool { return true }

func TestWatchWorkerFallbackNative(t *testing.T) {
	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}}
	s := &Scheduler{}
	opts := api.DefaultOptions()
	r := &runnerRef{llama: nativeLlm{&mockLlm{}}, pid: -1, modelKey: "big", Options: &opts}
	s.watchWorkerFallback(r, []ml.DeviceInfo{worker})
	if r.fellBack || r.stopWatch != nil {
		t.Fatal("a model the worker runs itself was taken for a fallback")
	}
}

func countRemoteDevices(gpus []ml.DeviceInfo) int {
	_, r := cluster.SplitDevices(gpus)
	return len(r)
}

func TestSelectClusterPlacementBoth(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	cfg := cluster.Config{Models: map[string]string{"m": cluster.PlaceBoth}}
	if err := cfg.SaveFile(cfgPath); err != nil {
		t.Fatal(err)
	}
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 100 * format.GigaByte}}
	a := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	b := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.49.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.49.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	both := func(o api.Options) bool { return o.ClusterBoth != nil && *o.ClusterBoth }

	gpus, launch := selectClusterPlacement("m", sys, local, []ml.DeviceInfo{a}, 20*format.GigaByte, 0, api.DefaultOptions())
	if l, r := cluster.SplitDevices(gpus); len(l) != 1 || len(r) != 1 || !both(launch) {
		t.Fatalf("fits on both: %d local, %d remote, both %v", len(l), len(r), both(launch))
	}
	// short of memory here, room on the worker: the worker alone, on a
	// runner of its own, also when the request asked for both
	shortSys := sys
	shortSys.FreeMemory = 30 * format.GigaByte
	shortLocal := slices.Clone(local)
	shortLocal[0].FreeMemory = 30 * format.GigaByte
	yes := true
	forced := api.DefaultOptions()
	forced.ClusterBoth = &yes
	for _, o := range []api.Options{api.DefaultOptions(), forced} {
		gpus, launch = selectClusterPlacement("m", shortSys, shortLocal, []ml.DeviceInfo{a}, 40*format.GigaByte, 0, o)
		if l, r := cluster.SplitDevices(gpus); len(l) != 0 || len(r) != 1 || launch.ClusterBoth != nil {
			t.Fatalf("too large here, fits the worker: %d local, %d remote, both %v", len(l), len(r), launch.ClusterBoth)
		}
	}
	// does not fit on the worker: as auto, it fits here
	if gpus, launch = selectClusterPlacement("m", sys, local, []ml.DeviceInfo{a}, 70*format.GigaByte, 0, api.DefaultOptions()); len(gpus) != 1 || countRemoteDevices(gpus) != 0 || both(launch) {
		t.Fatalf("too large for the worker: %v %v", gpus, both(launch))
	}
	// does not fit here: as auto, split
	if gpus, launch = selectClusterPlacement("m", sys, local, []ml.DeviceInfo{a}, 140*format.GigaByte, 0, api.DefaultOptions()); countRemoteDevices(gpus) != 1 || len(gpus) != 2 || both(launch) {
		t.Fatalf("too large here: %v %v", gpus, both(launch))
	}
	// two workers: as auto, it fits here
	if gpus, launch = selectClusterPlacement("m", sys, local, []ml.DeviceInfo{a, b}, 20*format.GigaByte, 0, api.DefaultOptions()); countRemoteDevices(gpus) != 0 || both(launch) {
		t.Fatalf("two workers: %v %v", gpus, both(launch))
	}
	// the request forbids it: as auto
	no := false
	opts := api.DefaultOptions()
	opts.ClusterBoth = &no
	if gpus, launch = selectClusterPlacement("m", sys, local, []ml.DeviceInfo{a}, 20*format.GigaByte, 0, opts); countRemoteDevices(gpus) != 0 || both(launch) {
		t.Fatalf("cluster_both=false: %v %v", gpus, both(launch))
	}
}

// bothLlm is a runner that holds the model on both machines at once.
type bothLlm struct{ *mockLlm }

func (bothLlm) ClusterBoth() bool { return true }

func TestWatchWorkerFallbackBoth(t *testing.T) {
	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}}
	local := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}}
	opts := api.DefaultOptions()
	r := &runnerRef{llama: bothLlm{&mockLlm{}}, pid: -1, modelKey: "m", Options: &opts}
	(&Scheduler{}).watchWorkerFallback(r, []ml.DeviceInfo{local, worker})
	if r.fellBack || r.stopWatch != nil {
		t.Fatal("a model on both machines was taken for a fallback")
	}
}

func TestWithFitMarginSharesAcrossDevices(t *testing.T) {
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, FreeMemory: 30 * format.GigaByte},
		{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, FreeMemory: 10 * format.GigaByte},
		{DeviceID: ml.DeviceID{ID: "w/0", Library: cluster.RemoteLibrary}, FreeMemory: 100 * format.GigaByte},
	}
	got := withFitMargin(gpus, 8*format.GigaByte)
	if got[0].ClusterFitMargin != 6*format.GigaByte || got[1].ClusterFitMargin != 2*format.GigaByte || got[2].ClusterFitMargin != 0 {
		t.Fatalf("margins %d %d %d", got[0].ClusterFitMargin, got[1].ClusterFitMargin, got[2].ClusterFitMargin)
	}
	if gpus[0].ClusterFitMargin != 0 {
		t.Fatal("input devices changed")
	}
}

func TestWorkerRuleUnknownSize(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	if err := (&cluster.Config{Models: map[string]string{"m": cluster.PlaceWorker}}).SaveFile(cfgPath); err != nil {
		t.Fatal(err)
	}
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", TotalMemory: 120 * format.GigaByte, FreeMemory: 100 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, TotalMemory: 120 * format.GigaByte, FreeMemory: 110 * format.GigaByte}}
	gpus, _ := selectClusterPlacement("m", sys, local, remote, 0, 0, api.DefaultOptions())
	if !workersOnly(gpus) {
		t.Fatalf("unknown size with a worker rule must go to the worker: %v", gpus)
	}
}

// A model with the rule 'here' that does not fit here: the error must name
// the rule, not a worker without free slots (the worker is free).
func TestClusterFitErrorHereRule(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	cfg := &cluster.Config{
		Workers: []cluster.Worker{{Name: "w", Addr: "10.100.48.2"}},
		Models:  map[string]string{"m": cluster.PlaceHere},
	}
	if err := cfg.SaveFile(cfgPath); err != nil {
		t.Fatal(err)
	}
	sys := ml.SystemInfo{TotalMemory: 64 * format.GigaByte, FreeMemory: 3 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "Metal"}, Name: "MTL0", Integrated: true, TotalMemory: 56 * format.GigaByte, FreeMemory: 3 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, TotalMemory: 56 * format.GigaByte, FreeMemory: 24 * format.GigaByte}}

	err := clusterFitError("m", sys, append(slices.Clone(local), remote...), local, 5*format.GigaByte, 0, api.DefaultOptions())
	if err == nil || !strings.Contains(err.Error(), "its rule keeps it on this machine") || strings.Contains(err.Error(), "RPC slot") {
		t.Fatalf("rule here: %v", err)
	}
	// without the rule the worker devices were left out because it is full
	err = clusterFitError("other", sys, append(slices.Clone(local), remote...), local, 5*format.GigaByte, 0, api.DefaultOptions())
	if err == nil || !strings.Contains(err.Error(), "no free RPC slot") {
		t.Fatalf("no rule: %v", err)
	}
}

func TestSelectClusterPlacementTensor(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 100 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 100 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 120 * format.GigaByte, FreeMemory: 110 * format.GigaByte}}
	worker := cluster.Worker{Name: "w", Addr: "10.100.48.2", LocalAddr: "10.100.48.1"}
	save := func(c cluster.Config) {
		t.Helper()
		if err := c.SaveFile(cfgPath); err != nil {
			t.Fatal(err)
		}
	}
	tensor := func(opts api.Options) bool { return opts.ClusterTensor != nil && *opts.ClusterTensor }
	yes, no := true, false

	// tensor on: a model that fits here still runs across both machines
	save(cluster.Config{Workers: []cluster.Worker{worker}, Tensor: true})
	gpus, launch := selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, api.DefaultOptions())
	if len(gpus) != 2 || !tensor(launch) {
		t.Fatalf("tensor on must use both machines with tensor parallelism: %v %v", gpus, launch.ClusterTensor)
	}

	// a rule of the model wins over tensor on
	save(cluster.Config{Workers: []cluster.Worker{worker}, Tensor: true, Models: map[string]string{"m": cluster.PlaceHere}})
	if gpus, launch = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, api.DefaultOptions()); len(gpus) != 1 || tensor(launch) {
		t.Fatalf("rule here must win over tensor on: %v", gpus)
	}

	// cluster_tensor=false: the policy decides (auto: fits, so here)
	save(cluster.Config{Workers: []cluster.Worker{worker}, Tensor: true})
	opts := api.DefaultOptions()
	opts.ClusterTensor = &no
	if gpus, launch = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, opts); len(gpus) != 1 || tensor(launch) {
		t.Fatalf("cluster_tensor=false must follow the policy: %v", gpus)
	}

	// tensor off, rule tensor for the model
	save(cluster.Config{Workers: []cluster.Worker{worker}, Models: map[string]string{"m": cluster.PlaceTensor}})
	if gpus, launch = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, api.DefaultOptions()); len(gpus) != 2 || !tensor(launch) {
		t.Fatalf("rule tensor must use tensor parallelism: %v", gpus)
	}

	// cluster_tensor=true forces it without any setting
	save(cluster.Config{Workers: []cluster.Worker{worker}})
	opts = api.DefaultOptions()
	opts.ClusterTensor = &yes
	if gpus, launch = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, opts); len(gpus) != 2 || !tensor(launch) {
		t.Fatalf("cluster_tensor=true must use tensor parallelism: %v", gpus)
	}

	// half does not fit on the worker: split by layers as the policy says
	save(cluster.Config{Workers: []cluster.Worker{worker}, Tensor: true})
	small := []ml.DeviceInfo{remote[0]}
	small[0].FreeMemory = 60 * format.GigaByte
	if gpus, launch = selectClusterPlacement("m", sys, local, small, 140*format.GigaByte, 0, api.DefaultOptions()); len(gpus) != 2 || tensor(launch) {
		t.Fatalf("model whose half does not fit the worker must be split by layers: %v %v", gpus, launch.ClusterTensor)
	}

	// busy worker: here
	busy := []ml.DeviceInfo{remote[0]}
	busy[0].FreeMemory = 0
	if gpus, launch = selectClusterPlacement("m", sys, local, busy, 20*format.GigaByte, 0, api.DefaultOptions()); len(gpus) != 1 || tensor(launch) {
		t.Fatalf("busy worker: model must stay here: %v", gpus)
	}

	// no local_addr for the worker: no tensor parallelism
	save(cluster.Config{Workers: []cluster.Worker{{Name: "w", Addr: "10.100.48.2"}}, Tensor: true})
	if _, launch = selectClusterPlacement("m", sys, local, remote, 20*format.GigaByte, 0, api.DefaultOptions()); tensor(launch) {
		t.Fatal("tensor parallelism needs local_addr")
	}
}

func TestWatchWorkerFallback(t *testing.T) {
	delay, ready := workerRetryDelay, workersReady
	t.Cleanup(func() { workerRetryDelay, workersReady = delay, ready })
	workerRetryDelay = 10 * time.Millisecond

	var checks, readyAfter atomic.Int32
	readyAfter.Store(3)
	var checked []string
	workersReady = func(_ context.Context, endpoints []string) bool {
		checked = endpoints
		return checks.Add(1) >= readyAfter.Load()
	}

	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}}
	local := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}}
	s := &Scheduler{}
	newRunner := func() *runnerRef {
		opts := api.DefaultOptions()
		r := &runnerRef{llama: &mockLlm{}, pid: -1, modelKey: "big", Options: &opts}
		r.model.Store(&Model{ShortName: "big"})
		return r
	}
	req := &LlmRequest{model: &Model{}, opts: api.DefaultOptions()}

	// placed here only: nothing to watch
	r := newRunner()
	s.watchWorkerFallback(r, []ml.DeviceInfo{local})
	if r.fellBack || r.stopWatch != nil {
		t.Fatal("a model placed on this machine was taken for a fallback")
	}

	// placed with the worker, loaded without a slot of it
	r = newRunner()
	s.watchWorkerFallback(r, []ml.DeviceInfo{local, worker})
	if !r.fellBack {
		t.Fatal("fallback not noticed")
	}
	if r.needsReload(t.Context(), req) {
		t.Fatal("reload asked for before the worker is back")
	}
	deadline := time.Now().Add(5 * time.Second)
	for !r.workerBack.Load() {
		if time.Now().After(deadline) {
			t.Fatal("the worker coming back was not noticed")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if want := []string{"10.100.48.2:50052"}; !slices.Equal(checked, want) {
		t.Fatalf("checked workers %v, want %v", checked, want)
	}
	if !r.needsReload(t.Context(), req) {
		t.Fatal("no reload once the worker is back")
	}
	r.unload()

	// the next fallback in a row waits longer; an unloaded model stops the checks
	if n := s.workerFallbacks["big"]; n != 1 {
		t.Fatalf("fallbacks in a row = %d, want 1", n)
	}
	readyAfter.Store(1 << 30)
	r = newRunner()
	s.watchWorkerFallback(r, []ml.DeviceInfo{worker})
	if n := s.workerFallbacks["big"]; n != 2 {
		t.Fatalf("fallbacks in a row = %d, want 2", n)
	}
	time.Sleep(50 * time.Millisecond)
	r.unload()
	before := checks.Load()
	time.Sleep(50 * time.Millisecond)
	if after := checks.Load(); after != before {
		t.Fatalf("workers still checked after the model unloaded: %d more checks", after-before)
	}
	if r.workerBack.Load() {
		t.Fatal("unloaded model asked for a reload")
	}
}

// Under the default policy with one worker the whole model goes to the
// faster machine with room, else the other one, else here after unloading,
// else it is split with the faster machine filled first.
func TestSelectClusterPlacementAutoSpeed(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	ratio, known := 0.0, false
	old := workerSpeedRatio
	workerSpeedRatio = func(name string) (float64, bool) {
		if name != "w" {
			t.Errorf("speed asked for worker %q", name)
		}
		return ratio, known
	}
	runs, hasFile := true, false
	oldRuns, oldHas := workerRunsModels, workerHasModel
	workerRunsModels = func(cluster.Worker) bool { return runs }
	workerHasModel = func(_ cluster.Worker, path string) bool {
		if path != "/models/m" {
			t.Errorf("file asked for %q", path)
		}
		return hasFile
	}
	t.Cleanup(func() { workerSpeedRatio, workerRunsModels, workerHasModel = old, oldRuns, oldHas })
	speed := func(r float64, ok bool) { ratio, known = r, ok }

	worker := cluster.Worker{
		Name: "w", Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect,
		LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.14", LocalAddr: "192.168.1.10"},
	}
	save := func(c cluster.Config) {
		t.Helper()
		c.Workers = []cluster.Worker{worker}
		if err := c.SaveFile(cfgPath); err != nil {
			t.Fatal(err)
		}
	}
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 40 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 40 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}}
	full := slices.Clone(remote)
	full[0].FreeMemory = 10 * format.GigaByte
	other := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.49.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.49.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	opts := api.DefaultOptions()
	place := func(remote []ml.DeviceInfo, size, reclaim uint64, o api.Options) ([]ml.DeviceInfo, api.Options) {
		return selectClusterPlacementFor("m", "/models/m", sys, local, remote, size*format.GigaByte, reclaim*format.GigaByte, o)
	}
	type want struct{ local, remote int }
	got := func(gpus []ml.DeviceInfo) want {
		l, r := cluster.SplitDevices(gpus)
		return want{len(l), len(r)}
	}
	here, onWorker, split := want{1, 0}, want{0, 1}, want{1, 1}
	margin := func(gpus []ml.DeviceInfo) uint64 {
		for _, g := range gpus {
			if !cluster.IsRemote(g) {
				return g.ClusterFitMargin
			}
		}
		return 0
	}
	save(cluster.Config{})

	for _, c := range []struct {
		name          string
		ratio         float64
		known         bool
		remote        []ml.DeviceInfo
		size, reclaim uint64
		want          want
	}{
		{"worker faster, room on both", 3, true, remote, 20, 0, onWorker},
		{"worker faster but full", 3, true, full, 20, 0, here},
		{"worker faster, full, room here only after unloading", 3, true, full, 45, 20, here},
		{"worker faster, fits neither", 3, true, remote, 100, 0, split},
		{"worker slower", 0.5, true, remote, 20, 0, here},
		{"worker slower, no room here without unloading", 0.5, true, remote, 50, 20, onWorker},
		{"ratio unknown", 0, false, remote, 20, 0, here},
		{"ratio unknown, room here after unloading", 0, false, remote, 50, 20, here},
		{"ratio unknown, fits only the worker", 0, false, remote, 50, 0, onWorker},
		{"ratio unknown, fits neither", 0, false, remote, 100, 0, split},
		{"ratio 1.1 stays here", 1.1, true, remote, 20, 0, here},
		{"two workers", 3, true, []ml.DeviceInfo{remote[0], other}, 20, 0, here},
	} {
		speed(c.ratio, c.known)
		gpus, launch := place(c.remote, c.size, c.reclaim, opts)
		if g := got(gpus); g != c.want && !(c.want == split && g.local == 1 && g.remote >= 1) {
			t.Errorf("%s: %+v, want %+v", c.name, g, c.want)
		}
		if launch.ClusterBoth != nil || launch.ClusterTensor != nil {
			t.Errorf("%s: both %v tensor %v", c.name, launch.ClusterBoth, launch.ClusterTensor)
		}
	}

	// split of a model that fits on neither alone (70 GB against 36 here and
	// 54 there): the faster machine is filled first; the worker filled first
	// leaves memory free here, this machine filled first does not
	speed(3, true)
	if gpus, _ := place(remote, 70, 0, opts); got(gpus) != split || margin(gpus) == 0 {
		t.Errorf("faster worker must be filled first: %+v margin %d", got(gpus), margin(gpus))
	}
	speed(0, false)
	if gpus, _ := place(remote, 70, 0, opts); got(gpus) != split || margin(gpus) != 0 {
		t.Errorf("this machine must be filled first: %+v margin %d", got(gpus), margin(gpus))
	}

	// memory kept free here counts as taken: a slower worker gets the model,
	// and a model that stays here keeps the margin
	save(cluster.Config{KeepFreeHere: 30 * format.GigaByte})
	speed(0.5, true)
	if gpus, _ := place(remote, 20, 0, opts); got(gpus) != onWorker {
		t.Errorf("keep free here, slower worker: %+v", got(gpus))
	}
	save(cluster.Config{KeepFreeHere: 10 * format.GigaByte})
	if gpus, _ := place(remote, 20, 0, opts); got(gpus) != here || margin(gpus) != 10*format.GigaByte {
		t.Errorf("keep free here, stays here: %+v margin %d", got(gpus), margin(gpus))
	}

	// explicit rules, policies and options keep their meaning with a faster worker
	speed(3, true)
	tensorOn := func(o api.Options) bool { return o.ClusterTensor != nil && *o.ClusterTensor }
	bothOn := func(o api.Options) bool { return o.ClusterBoth != nil && *o.ClusterBoth }
	for _, c := range []struct {
		cfg   cluster.Config
		size  uint64
		want  want
		check func(api.Options) bool
	}{
		{cluster.Config{Models: map[string]string{"m": cluster.PlaceHere}}, 20, here, nil},
		{cluster.Config{Models: map[string]string{"m": cluster.PlaceSplit}}, 20, split, nil},
		{cluster.Config{Models: map[string]string{"m": cluster.PlaceWorker}}, 20, onWorker, nil},
		{cluster.Config{Models: map[string]string{"m": cluster.PlaceTensor}}, 20, split, tensorOn},
		{cluster.Config{Models: map[string]string{"m": cluster.PlaceBoth}}, 20, split, bothOn},
		{cluster.Config{Policy: cluster.PolicySpread}, 20, split, nil},
		{cluster.Config{Policy: cluster.PolicyWorkerFirst, WorkerFirstFrom: 30 * format.GigaByte}, 20, here, nil},
	} {
		save(c.cfg)
		gpus, launch := place(remote, c.size, 0, opts)
		if got(gpus) != c.want || (c.check != nil && !c.check(launch)) {
			t.Errorf("%+v: %+v, want %+v", c.cfg, got(gpus), c.want)
		}
	}
	save(cluster.Config{})
	yes, no := true, false
	o := api.DefaultOptions()
	o.ClusterSplit = &no
	if gpus, _ := place(remote, 20, 0, o); got(gpus) != here {
		t.Errorf("cluster_split=false: %+v", got(gpus))
	}
	o.ClusterSplit = &yes
	if gpus, _ := place(remote, 20, 0, o); got(gpus) != split {
		t.Errorf("cluster_split=true: %+v", got(gpus))
	}
	o = api.DefaultOptions()
	o.NumGPU = 0
	if gpus, _ := place(remote, 20, 0, o); got(gpus).remote != 0 {
		t.Errorf("num_gpu=0: %+v", got(gpus))
	}

	// a worker build without runners, or with them turned off: as before
	save(cluster.Config{})
	speed(3, true)
	runs = false
	if gpus, _ := place(remote, 20, 0, opts); got(gpus) != here {
		t.Errorf("no native runner, fits here: %+v", got(gpus))
	}
	speed(0, false)
	if gpus, _ := place(remote, 50, 0, opts); got(gpus) != split {
		t.Errorf("no native runner, fits only the worker: %+v", got(gpus))
	}
	runs = true

	// over the local network (another port: a reserved RPC server) the file
	// would have to travel first: here, unless the worker has it already
	lan := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "192.168.1.14:50060/0", Library: cluster.RemoteLibrary}, Name: "RPC0[192.168.1.14:50060]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}}
	speed(3, true)
	if gpus, _ := place(lan, 20, 0, opts); got(gpus) != here {
		t.Errorf("local network, file not there: %+v", got(gpus))
	}
	hasFile = true
	if gpus, _ := place(lan, 20, 0, opts); got(gpus) != onWorker {
		t.Errorf("local network, file there: %+v", got(gpus))
	}
	// a model that cannot be here at all goes over the network anyway
	hasFile = false
	speed(0, false)
	if gpus, _ := place(lan, 50, 0, opts); got(gpus) != onWorker {
		t.Errorf("local network, fits only the worker: %+v", got(gpus))
	}
}

func TestWorkerOfEndpoint(t *testing.T) {
	cfg := &cluster.Config{Workers: []cluster.Worker{{
		Name: "w", Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect,
		LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.14", LocalAddr: "192.168.1.10"},
	}}}
	for ep, kind := range map[string]string{
		"10.100.48.2:50052":  cluster.RouteDirect,
		"10.100.48.2:50061":  cluster.RouteDirect,
		"192.168.1.14:50052": cluster.RouteLAN,
		"192.168.1.14:50060": cluster.RouteLAN,
	} {
		w, ok := workerOfEndpoint(cfg, ep)
		if !ok || w.Name != "w" || w.Kind != kind {
			t.Errorf("%s: %+v %v, want w over %s", ep, w, ok, kind)
		}
	}
	if _, ok := workerOfEndpoint(cfg, "10.0.0.9:50052"); ok {
		t.Error("an unknown host was taken for the worker")
	}
}

// A model auto placed whole on a faster worker whose start there fails is
// loaded here by the same request when it fits here, and auto keeps it off
// that worker for a while; a model that does not fit here, or one with the
// rule worker, fails with the worker's error.
func TestAutoWorkerStartFallsBack(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	oldRatio, oldRuns, oldNow := workerSpeedRatio, workerRunsModels, clusterNow
	workerSpeedRatio = func(string) (float64, bool) { return 3, true }
	workerRunsModels = func(cluster.Worker) bool { return true }
	now := time.Now()
	clusterNow = func() time.Time { return now }
	t.Cleanup(func() {
		workerSpeedRatio, workerRunsModels, clusterNow = oldRatio, oldRuns, oldNow
		workerAvoidMu.Lock()
		workerAvoid = map[string]time.Time{}
		workerAvoidMu.Unlock()
	})
	save := func(models map[string]string) {
		t.Helper()
		c := cluster.Config{Models: models, Workers: []cluster.Worker{{Name: "w", Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect}}}
		if err := c.SaveFile(cfgPath); err != nil {
			t.Fatal(err)
		}
	}
	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	localDev := func(free uint64) ml.DeviceInfo {
		return ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: free}
	}
	workerErr := errors.New("worker w: uploading model file: connection reset")

	// run loads one request; failCreate makes the start on the worker fail
	// when the server is made, else the worker's Load fails. It returns the
	// placements tried (true: worker only) and the outcome of the request.
	run := func(t *testing.T, freeHere uint64, failCreate bool) ([]bool, *runnerRef, error) {
		t.Helper()
		workerAvoidMu.Lock()
		workerAvoid = map[string]time.Time{}
		workerAvoidMu.Unlock()
		ctx, done := context.WithTimeout(t.Context(), 2*time.Second)
		defer done()
		s := InitScheduler(ctx)
		scenario := newScenarioRequest(t, ctx, "m", 10, nil, map[ml.DeviceID]uint64{})
		scenario.req.model.ShortName = "m"
		var tried []bool
		s.newServerFn = func(_ ml.SystemInfo, gpus []ml.DeviceInfo, model string, _ *gguf.Model, _ []string, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
			onWorker := workersOnly(gpus)
			tried = append(tried, onWorker)
			if onWorker {
				if failCreate {
					return nil, workerErr
				}
				return &mockLlm{modelPath: model, loadErr: workerErr}, nil
			}
			scenario.srv.modelPath = model
			return scenario.srv, nil
		}
		sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: freeHere}
		s.load(scenario.req, sys, []ml.DeviceInfo{localDev(freeHere), worker}, false)
		select {
		case r := <-scenario.req.successCh:
			return tried, r, nil
		case err := <-scenario.req.errCh:
			return tried, nil, err
		case <-ctx.Done():
			t.Fatal("no answer to the request")
		}
		return nil, nil, nil
	}
	avoided := func() bool {
		_, ok := workerAvoidedUntil("m", cluster.Worker{Name: "w"})
		return ok
	}

	save(nil)
	for _, failCreate := range []bool{true, false} {
		tried, r, err := run(t, 40*format.GigaByte, failCreate)
		if err != nil || r == nil || !slices.Equal(tried, []bool{true, false}) {
			t.Fatalf("fits here (fail at create %v): tried %v, err %v", failCreate, tried, err)
		}
		if !avoided() {
			t.Fatal("the worker is not kept off after its start failed")
		}
	}

	// while kept off, auto places the model here; after the time, by speed again
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 40 * format.GigaByte}
	local := []ml.DeviceInfo{localDev(40 * format.GigaByte)}
	if gpus, _ := selectClusterPlacement("m", sys, local, []ml.DeviceInfo{worker}, 20*format.GigaByte, 0, api.DefaultOptions()); workersOnly(gpus) {
		t.Fatalf("kept-off worker chosen again: %v", gpus)
	}
	now = now.Add(workerAvoidTime)
	if gpus, _ := selectClusterPlacement("m", sys, local, []ml.DeviceInfo{worker}, 20*format.GigaByte, 0, api.DefaultOptions()); !workersOnly(gpus) {
		t.Fatalf("worker not chosen again after %v: %v", workerAvoidTime, gpus)
	}

	// no room here: the request fails with the worker's error
	tried, _, err := run(t, 0, true)
	if !errors.Is(err, workerErr) && (err == nil || !strings.Contains(err.Error(), workerErr.Error())) {
		t.Fatalf("no room here: tried %v, err %v", tried, err)
	}
	if !slices.Equal(tried, []bool{true}) {
		t.Fatalf("no room here: tried %v", tried)
	}

	// the rule worker: the user's choice, the error is shown
	save(map[string]string{"m": cluster.PlaceWorker})
	tried, _, err = run(t, 40*format.GigaByte, false)
	if err == nil || !slices.Equal(tried, []bool{true}) || avoided() {
		t.Fatalf("rule worker: tried %v, err %v, kept off %v", tried, err, avoided())
	}
}

// exitedLlm is a native runner on the worker that has ended.
type exitedLlm struct{ *mockLlm }

func (exitedLlm) HasExited() bool     { return true }
func (exitedLlm) ClusterNative() bool { return true }

// A runner of a model auto placed whole on the worker that ends on its own
// while the worker is reachable keeps the worker off for the model: the next
// placement is here. One that this Ollama unloaded (expiry) does not.
func TestAutoWorkerRunnerEndedKeepsWorkerOff(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	c := cluster.Config{Workers: []cluster.Worker{{Name: "w", Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect}}}
	if err := c.SaveFile(cfgPath); err != nil {
		t.Fatal(err)
	}
	oldRatio, oldRuns, oldReach := workerSpeedRatio, workerRunsModels, workerReachable
	workerSpeedRatio = func(string) (float64, bool) { return 3, true }
	workerRunsModels = func(cluster.Worker) bool { return true }
	reachable := true
	workerReachable = func(cluster.Worker) bool { return reachable }
	reset := func() {
		workerAvoidMu.Lock()
		workerAvoid = map[string]time.Time{}
		workerAvoidMu.Unlock()
	}
	t.Cleanup(func() {
		workerSpeedRatio, workerRunsModels, workerReachable = oldRatio, oldRuns, oldReach
		reset()
	})

	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 64 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 40 * format.GigaByte}}
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 40 * format.GigaByte}
	onWorker := func() bool {
		gpus, _ := selectClusterPlacement("m", sys, local, []ml.DeviceInfo{worker}, 20*format.GigaByte, 0, api.DefaultOptions())
		return workersOnly(gpus)
	}
	if !onWorker() {
		t.Fatal("the faster worker is not chosen to begin with")
	}

	// load records the worker of a native runner auto placed there
	ctx, done := context.WithTimeout(t.Context(), 2*time.Second)
	defer done()
	s := InitScheduler(ctx)
	scenario := newScenarioRequest(t, ctx, "m", 10, nil, map[ml.DeviceID]uint64{})
	scenario.req.model.ShortName = "m"
	s.newServerFn = func(_ ml.SystemInfo, gpus []ml.DeviceInfo, model string, _ *gguf.Model, _ []string, _ []string, _ api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
		if !workersOnly(gpus) {
			t.Errorf("loaded here: %v", gpus)
		}
		scenario.srv.modelPath = model
		return nativeLlm{scenario.srv}, nil
	}
	s.load(scenario.req, sys, append(slices.Clone(local), worker), false)
	var r *runnerRef
	select {
	case r = <-scenario.req.successCh:
	case err := <-scenario.req.errCh:
		t.Fatal(err)
	}
	if r.autoWorker == nil || r.autoWorker.Name != "w" {
		t.Fatalf("auto worker not recorded: %+v", r.autoWorker)
	}

	// the runner ends on its own, the worker answers: here next time
	ended := &mockLlm{pingResp: errors.New("llama-server on cluster worker w: exited: out of memory")}
	r.llama = exitedLlm{ended}
	req := &LlmRequest{model: r.model.Load(), opts: *r.Options}
	if reason := r.reloadReason(t.Context(), req); reason == "" {
		t.Fatal("an ended runner is reused")
	}
	if onWorker() {
		t.Fatal("the worker of a runner that ended on its own is chosen again")
	}

	// the worker is not reachable: its check keeps it out, no block here
	reset()
	reachable = false
	if r.reloadReason(t.Context(), req); !onWorker() {
		t.Fatal("an unreachable worker was blocked")
	}
	reachable = true

	// unloaded by expiry: the worker stays the choice
	reset()
	r.refMu.Lock()
	r.unload()
	r.refMu.Unlock()
	r.reloadReason(t.Context(), req)
	if !onWorker() {
		t.Fatal("an unloaded runner kept the worker off")
	}
}
