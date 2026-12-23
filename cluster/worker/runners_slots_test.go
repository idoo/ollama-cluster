package worker

import (
	"encoding/json"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

// slotDirOf is the --slot-save-path of the last runner the fake started.
func slotDirOf(t *testing.T, fake *fakeLlama) string {
	t.Helper()
	fake.mu.Lock()
	defer fake.mu.Unlock()
	args := fake.args[len(fake.args)-1]
	i := slices.Index(args, "--slot-save-path")
	if i < 0 {
		return ""
	}
	return args[i+1]
}

func TestRunnerSlotSaveDirectory(t *testing.T) {
	w, fake, clock, srv, ref := runnerWorker(t)
	ends := []struct {
		name string
		end  func(id string)
	}{
		{"stopped", func(id string) { deleteRunner(t, srv, id) }},
		{"exited", func(id string) {
			fake.exit <- nil
			waitRunner(t, srv, id, cluster.RunnerExited)
		}},
		{"lease ran out", func(id string) {
			clock.add(cluster.DefaultRunnerLease + 1)
			w.reapRunners()
			waitRunner(t, srv, id, cluster.RunnerExited)
		}},
		{"worker stopped", func(string) { w.stopRunners() }},
	}
	for _, e := range ends {
		_, info, body := startRunner(t, srv, cluster.RunnerStart{Blob: ref, SlotSave: true})
		waitRunner(t, srv, info.ID, cluster.RunnerReady)
		dir := slotDirOf(t, fake)
		if dir == "" {
			t.Fatalf("%s: no --slot-save-path (%s)", e.name, body)
		}
		if parent := filepath.Join(w.opts.BlobDir, slotSaveDir); filepath.Dir(dir) != parent {
			t.Errorf("%s: slot dir %s is not under %s", e.name, dir, parent)
		}
		fi, err := os.Stat(dir)
		if err != nil || !fi.IsDir() || fi.Mode().Perm() != 0o700 {
			t.Fatalf("%s: slot dir %v %v", e.name, fi, err)
		}
		// a file llama-server saved there goes with the directory
		if err := os.WriteFile(filepath.Join(dir, "slot0.bin"), []byte("kv"), 0o600); err != nil {
			t.Fatal(err)
		}
		e.end(info.ID)
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			t.Errorf("%s: slot dir left behind: %v", e.name, err)
		}
	}

	// without SlotSave there is no such flag, and the head cannot pass one
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)
	if dir := slotDirOf(t, fake); dir != "" {
		t.Errorf("slot dir without SlotSave: %s", dir)
	}
	code, _, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, Args: []string{"--slot-save-path", "/tmp"}})
	if code != http.StatusBadRequest {
		t.Errorf("--slot-save-path from the head: %d, want 400", code)
	}

	resp, err := http.Get(srv.URL + "/v1/status")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var st cluster.WorkerStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatal(err)
	}
	if !st.HasFeature(cluster.FeatureSlotSave) || !st.HasFeature(cluster.FeatureRunners) {
		t.Errorf("features %v", st.Features)
	}
}

func TestRunnerLeftoverSlotDirsRemoved(t *testing.T) {
	dir := t.TempDir()
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: dir})
	left := filepath.Join(dir, slotSaveDir, "runner-123")
	if err := os.MkdirAll(left, 0o700); err != nil {
		t.Fatal(err)
	}
	w.killLeftoverRunners()
	if _, err := os.Stat(filepath.Join(dir, slotSaveDir)); !os.IsNotExist(err) {
		t.Errorf("leftover slot dirs kept: %v", err)
	}
}

func TestRunnerManyAdapters(t *testing.T) {
	w, fake, _, srv, ref := runnerWorker(t)
	// 400 distinct adapter blobs
	var adapters []string
	for i := range 400 {
		data := []byte("adapter " + strings.Repeat("x", i))
		r := blobOf(data)
		if err := os.WriteFile(filepath.Join(w.opts.BlobDir, r), data, 0o644); err != nil {
			t.Fatal(err)
		}
		adapters = append(adapters, r)
	}
	code, info, body := startRunner(t, srv, cluster.RunnerStart{Blob: ref, Adapters: adapters, SlotSave: true,
		Args: []string{"--lora-init-without-apply", "-np", "8", "--slots", "--metrics", "--temp", "0.7", "-s", "42", "-cb", "--alias", "m", "--threads-http", "4", "-to", "600", "--props"}})
	if code != http.StatusCreated {
		t.Fatalf("400 adapters: %d %s", code, body)
	}
	waitRunner(t, srv, info.ID, cluster.RunnerReady)
	fake.mu.Lock()
	args := fake.args[len(fake.args)-1]
	fake.mu.Unlock()
	n := 0
	for i, a := range args {
		if a == "--lora" {
			n++
			if !strings.HasPrefix(args[i+1], w.opts.BlobDir) {
				t.Errorf("adapter path %s outside the cache", args[i+1])
			}
		}
	}
	if n != 400 {
		t.Errorf("%d --lora flags, want 400", n)
	}

	too := make([]string, maxRunnerAdapters+1)
	for i := range too {
		too[i] = ref
	}
	if code, _, body := startRunner(t, srv, cluster.RunnerStart{Blob: ref, Adapters: too}); code != http.StatusBadRequest || !strings.Contains(body, "4096") {
		t.Errorf("%d adapters: %d %s", len(too), code, body)
	}
}

// TestRunnerNoLeftovers checks that the blob directory holds only blobs and
// the pid file after runners came and went.
func TestRunnerNoLeftovers(t *testing.T) {
	w, _, _, srv, ref := runnerWorker(t)
	for range 3 {
		_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, SlotSave: true})
		waitRunner(t, srv, info.ID, cluster.RunnerReady)
		deleteRunner(t, srv, info.ID)
	}
	_ = filepath.WalkDir(filepath.Join(w.opts.BlobDir, slotSaveDir), func(path string, d fs.DirEntry, err error) error {
		if err == nil && path != filepath.Join(w.opts.BlobDir, slotSaveDir) {
			t.Errorf("left behind: %s", path)
		}
		return nil
	})
}
