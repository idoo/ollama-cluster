package worker

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

func TestRunnerLeaseClamped(t *testing.T) {
	_, _, clock, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, LeaseSeconds: 365 * 24 * 3600})
	if want := clock.get().Add(maxRunnerLease); !info.LeaseEnd.Equal(want) {
		t.Errorf("lease end %v, want %v", info.LeaseEnd, want)
	}
	_, info, _ = startRunner(t, srv, cluster.RunnerStart{Blob: ref, LeaseSeconds: -5})
	if want := clock.get().Add(cluster.DefaultRunnerLease); !info.LeaseEnd.Equal(want) {
		t.Errorf("negative lease: end %v, want %v", info.LeaseEnd, want)
	}
}

func TestRunnerLimit(t *testing.T) {
	_, _, _, srv, ref := runnerWorker(t)
	var ids []string
	for range defaultMaxRunners {
		code, info, body := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
		if code != http.StatusCreated {
			t.Fatalf("start: %d %s", code, body)
		}
		ids = append(ids, info.ID)
	}
	code, _, body := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	if code != http.StatusServiceUnavailable || !strings.Contains(body, "runs 4 models") || !strings.Contains(body, "--max-runners") {
		t.Fatalf("fifth runner: %d %s", code, body)
	}
	// an exited runner no longer counts
	deleteRunner(t, srv, ids[0])
	if code, _, body := startRunner(t, srv, cluster.RunnerStart{Blob: ref}); code != http.StatusCreated {
		t.Errorf("start after a stop: %d %s", code, body)
	}
}

func TestRunnerHostAndContentType(t *testing.T) {
	_, _, _, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	for host, want := range map[string]int{
		"evil.example":       http.StatusForbidden,
		"evil.example:11435": http.StatusForbidden,
		"localhost":          http.StatusForbidden,
		"cluster-worker":     http.StatusOK,
		"10.0.0.2:11435":     http.StatusOK,
		"[::1]:11435":        http.StatusOK,
	} {
		req, _ := http.NewRequest(http.MethodGet, srv.URL+"/v1/status", nil)
		req.Host = host
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Errorf("Host %q: %s, want %d", host, resp.Status, want)
		}
	}

	for _, ct := range []string{"", "text/plain", "application/x-www-form-urlencoded"} {
		req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/runners/"+info.ID+"/renew", nil)
		if ct != "" {
			req.Header.Set("Content-Type", ct)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusUnsupportedMediaType {
			t.Errorf("renew with %q: %s, want 415", ct, resp.Status)
		}
	}
	resp, err := http.Post(srv.URL+"/v1/runners", "text/plain", strings.NewReader(`{"blob":"`+ref+`"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnsupportedMediaType {
		t.Errorf("start as text/plain: %s, want 415", resp.Status)
	}
}

func TestRunnerIdleProxyLosesLease(t *testing.T) {
	w, fake, clock, srv, ref := runnerWorker(t)
	fake.chunks, fake.gap = 30, 100*time.Millisecond
	_, idle, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, LeaseSeconds: 1})
	_, busy, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref, LeaseSeconds: 1})
	waitRunner(t, srv, idle.ID, cluster.RunnerReady)
	waitRunner(t, srv, busy.ID, cluster.RunnerReady)

	idleDone := make(chan struct{})
	go func() {
		defer close(idleDone)
		resp, err := http.Get(srv.URL + cluster.RunnerProxyPrefix + idle.ID + "/proxy/hang")
		if err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()
	busyDone := make(chan string, 1)
	go func() {
		resp, err := http.Get(srv.URL + cluster.RunnerProxyPrefix + busy.ID + "/proxy/stream")
		if err != nil {
			busyDone <- err.Error()
			return
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		busyDone <- string(b)
	}()

	// the renewal ticks every 250 ms of real time; the fake clock moves 300
	// ms at every 400 ms, so only a runner renewed while bytes move keeps up
	for range 6 {
		time.Sleep(400 * time.Millisecond)
		clock.add(300 * time.Millisecond)
		w.reapRunners()
	}
	got := waitRunner(t, srv, idle.ID, cluster.RunnerExited)
	if got.Exit != "lease ran out" {
		t.Errorf("idle runner exit %q", got.Exit)
	}
	if _, b := getRunner(t, srv, busy.ID); b.State != cluster.RunnerReady {
		t.Errorf("streaming runner lost its lease: %+v", b)
	}
	select {
	case <-idleDone:
	case <-time.After(3 * time.Second):
		t.Error("idle proxied request did not end with its runner")
	}
	if b := <-busyDone; strings.Count(b, "chunk") != 30 {
		t.Errorf("stream broke off: %q", b)
	}
}

func TestRunnerLeftoverPidsKilled(t *testing.T) {
	dir := t.TempDir()
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: dir})
	exe := "/opt/ollama/lib/llama-server"
	model := " --model " + filepath.Join(dir, "sha256-"+strings.Repeat("a", 64))
	cmds := map[int]string{
		101: exe + model + " --host 127.0.0.1 --port 4000",
		102: "/usr/bin/vim notes.txt",                           // the pid was reused
		103: exe + " --model /elsewhere/sha256-abc --port 4001", // not a model of this cache
		104: "/tmp/llama-server" + model,                        // not the bundled binary
	}
	w.procCommand = func(pid int) (string, bool) { c, ok := cmds[pid]; return c, ok }
	w.llamaExe = func() (string, error) { return exe, nil }
	var killed []int
	w.killProc = func(pid int) error { killed = append(killed, pid); return nil }
	if err := os.WriteFile(filepath.Join(dir, runnerPidFile), []byte("101\n102\n103\n104\n105\njunk\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	w.killLeftoverRunners()
	if !slices.Equal(killed, []int{101}) {
		t.Errorf("killed %v, want [101]", killed)
	}
	if _, err := os.Stat(filepath.Join(dir, runnerPidFile)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("pid file not cleared: %v", err)
	}
}

func TestRunnerPidFileFollowsRunners(t *testing.T) {
	w, _, _, srv, ref := runnerWorker(t)
	_, info, _ := startRunner(t, srv, cluster.RunnerStart{Blob: ref})
	waitRunner(t, srv, info.ID, cluster.RunnerReady)
	path := filepath.Join(w.opts.BlobDir, runnerPidFile)
	if b, _ := os.ReadFile(path); string(b) != "4242\n" {
		t.Errorf("pid file while running: %q", b)
	}
	deleteRunner(t, srv, info.ID)
	if b, _ := os.ReadFile(path); string(b) != "" {
		t.Errorf("pid file after stop: %q", b)
	}
}

func TestRunnerNoBlobDir(t *testing.T) {
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	// what newWorker leaves when the user cache directory is unknown
	w.blobs = nil
	srv := httptest.NewServer(w.handler())
	defer srv.Close()
	code, _, body := startRunner(t, srv, cluster.RunnerStart{Blob: "sha256-" + strings.Repeat("0", 64)})
	if code != http.StatusServiceUnavailable || !strings.Contains(body, "--blob-dir") {
		t.Errorf("start without a blob directory: %d %s", code, body)
	}
	if st := w.snapshot(); st.HasFeature(cluster.FeatureRunners) {
		t.Errorf("runners feature without a blob directory")
	}
}
