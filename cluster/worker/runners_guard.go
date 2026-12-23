package worker

import (
	"errors"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/cluster"
)

const (
	// maxRunnerLease bounds the lease a head may ask for: a runner whose
	// head is gone must not hold the memory of its model for long.
	maxRunnerLease = 5 * time.Minute
	// defaultMaxRunners is how many runners may run at once by default.
	defaultMaxRunners = 4
	// runnerPidFile, in the blob directory, lists the processes of the
	// runners, so a worker that was killed can end them when it starts
	// again.
	runnerPidFile = "runners.pid"
	// noBlobDir is the answer of the runner endpoints when the worker has
	// no place for model files.
	noBlobDir = "no blob directory: start the worker with --blob-dir"
	// maxRunnerAdapters bounds the LoRA adapters of one runner; a program
	// that starts llama-server itself sends a few hundred.
	maxRunnerAdapters = 4096
	// slotSaveDir, in the blob directory, holds a private directory per
	// runner that asked for slot saving. It is no blob name, so the cache
	// neither counts nor evicts it.
	slotSaveDir = "slot-save"
)

// makeSlotDir makes a directory only this user can enter for the slot
// files of one runner. llama-server accepts only plain file names there
// (no separator, no "..", see fs_validate_filename), so slot save and
// restore stay inside it.
func (w *Worker) makeSlotDir() (string, error) {
	parent := filepath.Join(w.opts.BlobDir, slotSaveDir)
	if err := os.MkdirAll(parent, 0o700); err != nil {
		return "", err
	}
	if err := os.Chmod(parent, 0o700); err != nil {
		return "", err
	}
	// MkdirTemp makes it with mode 0700
	return os.MkdirTemp(parent, "runner-")
}

// hostGuard refuses requests whose Host is neither an IP address nor the
// name the head uses. The status port has no authentication; a web page
// in a browser on the network could otherwise reach it through a DNS name
// it controls that resolves to this machine (DNS rebinding).
func hostGuard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		host := r.Host
		if h, _, err := net.SplitHostPort(host); err == nil {
			host = h
		}
		host = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
		if host != "cluster-worker" && net.ParseIP(host) == nil {
			http.Error(rw, "the cluster worker answers only requests addressed to an IP address", http.StatusForbidden)
			return
		}
		next.ServeHTTP(rw, r)
	})
}

// needJSON refuses a request that is not JSON. A browser sends a cross-site
// form or a simple fetch without a preflight only with other content
// types, so this keeps web pages from starting or renewing runners.
func needJSON(next http.HandlerFunc) http.HandlerFunc {
	return func(rw http.ResponseWriter, r *http.Request) {
		mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
		if err != nil || mt != "application/json" {
			runnerError(rw, http.StatusUnsupportedMediaType, "the request must be application/json")
			return
		}
		next(rw, r)
	}
}

// needBlobs answers 503 while the worker has no blob directory.
func (w *Worker) needBlobs(next http.HandlerFunc) http.HandlerFunc {
	return func(rw http.ResponseWriter, r *http.Request) {
		if w.blobs == nil {
			runnerError(rw, http.StatusServiceUnavailable, noBlobDir)
			return
		}
		next(rw, r)
	}
}

// publicRunnerID is the part of a runner id the status may show. The whole
// id is the only key to a runner, and the status is open to anyone who
// reaches the port.
func publicRunnerID(id string) string {
	seq, _, _ := strings.Cut(id, "-")
	return seq
}

// countingBody and countingWriter count the bytes of a proxied request in
// both directions; only a request that moves bytes keeps the lease.
type countingBody struct {
	io.ReadCloser
	n *atomic.Int64
}

func (b *countingBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.n.Add(int64(n))
	return n, err
}

type countingWriter struct {
	http.ResponseWriter
	n *atomic.Int64
}

func (c *countingWriter) Write(p []byte) (int, error) {
	n, err := c.ResponseWriter.Write(p)
	c.n.Add(int64(n))
	return n, err
}

// Flush keeps streaming: the reverse proxy flushes every chunk.
func (c *countingWriter) Flush() {
	if f, ok := c.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (c *countingWriter) Unwrap() http.ResponseWriter { return c.ResponseWriter }

// recordRunnerPids writes the processes of the running runners to the pid
// file, replacing it whole so a crash mid-write leaves the old list.
func (w *Worker) recordRunnerPids() {
	if w.opts.BlobDir == "" {
		return
	}
	w.pidMu.Lock()
	defer w.pidMu.Unlock()
	w.mu.Lock()
	var pids []int
	for _, rn := range w.runners {
		if rn.info.PID > 0 && rn.info.State != cluster.RunnerExited {
			pids = append(pids, rn.info.PID)
		}
	}
	w.mu.Unlock()
	slices.Sort(pids)
	var b strings.Builder
	for _, pid := range pids {
		b.WriteString(strconv.Itoa(pid))
		b.WriteByte('\n')
	}
	path := filepath.Join(w.opts.BlobDir, runnerPidFile)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(b.String()), 0o644); err != nil {
		slog.Warn("cannot record runner processes", "error", err)
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		slog.Warn("cannot record runner processes", "error", err)
	}
}

// killLeftoverRunners ends the runners a previous worker left behind when
// it was killed, then clears the list. A pid may have been reused by now,
// so only a process that still is the bundled llama-server on a model of
// this blob directory is killed.
func (w *Worker) killLeftoverRunners() {
	if w.opts.BlobDir == "" {
		return
	}
	// the slot files of runners a killed worker left are of no use: no
	// runner of this worker runs yet
	defer func() {
		if err := os.RemoveAll(filepath.Join(w.opts.BlobDir, slotSaveDir)); err != nil {
			slog.Warn("cannot remove leftover slot save directories", "error", err)
		}
	}()
	path := filepath.Join(w.opts.BlobDir, runnerPidFile)
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return
	}
	if err != nil {
		slog.Warn("cannot read leftover runner processes", "error", err)
		return
	}
	exe, exeErr := w.llamaExe()
	model := " --model " + filepath.Clean(w.opts.BlobDir) + string(filepath.Separator)
	for _, line := range strings.Split(string(data), "\n") {
		pid, err := strconv.Atoi(strings.TrimSpace(line))
		if err != nil || pid <= 0 || exeErr != nil {
			continue
		}
		cmdline, ok := w.procCommand(pid)
		if !ok || !strings.HasPrefix(cmdline, exe+" ") || !strings.Contains(cmdline, model) {
			continue
		}
		slog.Info("ending a runner left by a previous worker", "pid", pid)
		if err := w.killProc(pid); err != nil {
			slog.Warn("cannot end a leftover runner", "pid", pid, "error", err)
		}
	}
	if err := os.Remove(path); err != nil {
		slog.Warn("cannot clear leftover runner processes", "error", err)
	}
}

func killProcess(pid int) error {
	p, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return p.Kill()
}
