package llm

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/ml"
)

// A model placed on one cluster worker whose build has runners does not go
// through llama.cpp's RPC offload: the worker starts llama-server itself
// (a native runner) and this machine talks to it through the worker's status
// port. The runner here keeps the same shape as for a local process: done is
// closed when the remote llama-server is gone, and its output is copied into
// the writer a local process writes to.

// remoteRunnerLease is the lease asked of the worker; tests shorten it.
var remoteRunnerLease = cluster.DefaultRunnerLease

// remoteLogRetry is the pause before the output of a runner is read again
// after the connection broke.
const remoteLogRetry = 500 * time.Millisecond

// nativeWorkerProbe bounds the question to the worker whether it has runners.
const nativeWorkerProbe = 3 * time.Second

// remoteRun is what ends with one start of a native runner.
type remoteRun struct {
	cancel context.CancelFunc
	finish func(error)
}

// remoteStart holds the cancel of a native runner's upload and start while
// it runs, so that closing the runner stops a long upload.
type remoteStart struct {
	mu     sync.Mutex
	cancel context.CancelFunc
}

// remoteStartContext is the context of one start; done ends it.
func (s *llamaServerRunner) remoteStartContext() (ctx context.Context, done func()) {
	ctx, cancel := context.WithCancel(context.Background())
	s.remoteStarting.mu.Lock()
	s.remoteStarting.cancel = cancel
	s.remoteStarting.mu.Unlock()
	return ctx, func() {
		s.remoteStarting.mu.Lock()
		s.remoteStarting.cancel = nil
		s.remoteStarting.mu.Unlock()
		cancel()
	}
}

// cancelRemoteStart interrupts a start of a native runner in progress.
func (s *llamaServerRunner) cancelRemoteStart() {
	s.remoteStarting.mu.Lock()
	defer s.remoteStarting.mu.Unlock()
	if s.remoteStarting.cancel != nil {
		s.remoteStarting.cancel()
	}
}

// nativeWorker returns the worker to start a native runner on, or nil when
// the model has to run from this machine: some device is local, the devices
// belong to more than one worker, the placement asked for tensor parallelism
// (which needs both machines in one llama-server) or the worker's build has
// no runners.
func nativeWorker(gpus []ml.DeviceInfo, opts api.Options) *cluster.Worker {
	if len(gpus) == 0 || clusterTensor(opts) {
		return nil
	}
	if local, _ := cluster.SplitDevices(gpus); len(local) > 0 {
		return nil
	}
	cfg, err := cluster.LoadConfig()
	if err != nil || cfg == nil {
		return nil
	}
	// A worker with several RPC servers has one endpoint per server, all on
	// the same host.
	var worker *cluster.Worker
	for _, ep := range cluster.Endpoints(gpus) {
		w, ok := workerOfEndpoint(cfg, ep)
		if !ok {
			return nil
		}
		if worker != nil && (worker.Name != w.Name || worker.Addr != w.Addr) {
			return nil
		}
		worker = &w
	}
	if worker == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), nativeWorkerProbe)
	defer cancel()
	if !cluster.WorkerHasRunners(ctx, *worker) {
		return nil
	}
	return worker
}

// workerOfEndpoint is the configured worker behind an RPC endpoint. The
// endpoint of a reserved RPC server has another port than the configured
// one, so the host alone decides when the whole endpoint is not known.
func workerOfEndpoint(cfg *cluster.Config, ep string) (cluster.Worker, bool) {
	if w, ok := cfg.WorkerByEndpoint(ep); ok {
		return w, true
	}
	host, _, err := net.SplitHostPort(ep)
	if err != nil {
		return cluster.Worker{}, false
	}
	for _, w := range cfg.ActiveWorkers() {
		for _, r := range w.Routes() {
			if r.Addr == host {
				return w.Via(r), true
			}
		}
	}
	return cluster.Worker{}, false
}

// splitShardName matches a file of a model split into several GGUF files.
var splitShardName = regexp.MustCompile(`-\d{5}-of-\d{5}\.gguf$`)

// runnerBlob returns the blob ref of a model file and the path to upload.
// Models of the store are blobs named by their digest, possibly behind a
// symlink to another disk; any other file is hashed.
func runnerBlob(path string) (ref, file string, err error) {
	if splitShardName.MatchString(filepath.Base(path)) {
		return "", "", fmt.Errorf("%s is one file of a split model, which a cluster worker cannot run itself", path)
	}
	file, err = filepath.EvalSymlinks(path)
	if err != nil {
		return "", "", err
	}
	if ref, err := cluster.BlobRef(file); err == nil {
		return ref, file, nil
	}
	f, err := os.Open(file)
	if err != nil {
		return "", "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", "", err
	}
	return "sha256-" + hex.EncodeToString(h.Sum(nil)), file, nil
}

// buildRunnerStart turns the launch into the request for a native runner and
// the files the worker needs, by blob ref. The arguments are those of a local
// start without what belongs to this machine: file paths become blob refs,
// and the layer, device and thread choices are left to the worker's
// llama-server, which sees its own hardware.
func buildRunnerStart(launch llamaServerLaunchConfig) (cluster.RunnerStart, map[string]string, error) {
	var start cluster.RunnerStart
	files := map[string]string{}
	blob := func(path string) (string, error) {
		ref, file, err := runnerBlob(path)
		if err != nil {
			return "", fmt.Errorf("model file for the cluster worker: %w", err)
		}
		files[ref] = file
		return ref, nil
	}

	pure := llamaServerArgs(launch)
	args := make([]string, 0, len(pure))
	for i := 0; i < len(pure); i++ {
		a := pure[i]
		switch a {
		case "--model", "-m", "--mmproj", "--spec-draft-model", "--lora":
			if i+1 >= len(pure) {
				return start, nil, fmt.Errorf("llama-server argument %q has no value", a)
			}
			i++
			ref, err := blob(pure[i])
			if err != nil {
				return start, nil, err
			}
			switch a {
			case "--model", "-m":
				start.Blob = ref
			case "--mmproj":
				start.Projector = append(start.Projector, ref)
			case "--spec-draft-model":
				start.Draft = ref
			case "--lora":
				start.Adapters = append(start.Adapters, ref)
			}
		case "-ngl", "--gpu-layers", "--n-gpu-layers", "--split-mode", "--main-gpu", "-t", "--threads":
			i++
		default:
			args = append(args, a)
		}
	}
	if start.Blob == "" {
		return start, nil, errors.New("no model file for the cluster worker")
	}
	if err := cluster.RunnerArgAllowed(args); err != nil {
		return start, nil, err
	}
	start.Args = args

	// The marker is the only part of the environment that is about the model
	// and not about this machine: the prompts sent later carry it.
	if marker, ok := launch.extraEnvsForStart()["LLAMA_MEDIA_MARKER"]; ok && marker != "" {
		start.Env = map[string]string{"LLAMA_MEDIA_MARKER": marker}
	}
	// the worker's status shows the runner under the name the person pulled
	start.Model = launch.config.ModelName
	if start.Model == "" {
		start.Model = filepath.Base(launch.modelPath)
	}
	start.Head, _ = os.Hostname()
	start.LeaseSeconds = int((remoteRunnerLease + time.Second - 1) / time.Second)
	return start, files, nil
}

// startRemote uploads the model files the worker lacks, starts the runner
// there and follows it: its output goes to the writer a local llama-server
// writes to, and its lease is renewed for as long as this runner lives.
func (s *llamaServerRunner) startRemote() error {
	startCtx, startDone := s.remoteStartContext()
	defer startDone()
	worker := *s.launch.native
	start, files, err := buildRunnerStart(s.launch)
	if err != nil {
		return err
	}

	// The upload is part of the load: it counts as activity, so a big model
	// on a slow link is not given up as a stalled load.
	s.loadStart = time.Now()
	s.startLoadTracking(s.loadStart)

	refs := make([]string, 0, len(files))
	for ref := range files {
		refs = append(refs, ref)
	}
	slices.Sort(refs)
	for _, ref := range refs {
		step := int64(-1)
		progress := func(done, total int64) {
			// every callback is activity, so a long upload is not taken for
			// a stalled load
			s.noteLoadActivity(time.Now())
			if total <= 0 {
				return
			}
			// one line per tenth of the file, and the end
			if p := done * 100 / total; p/10 > step {
				step = p / 10
				slog.Info(fmt.Sprintf("uploading model to %s: %d%%", worker.Label(), p), "file", ref)
			}
		}
		// a file the worker has already answers without progress callbacks
		s.noteLoadActivity(time.Now())
		if err := cluster.EnsureBlob(startCtx, worker, ref, files[ref], progress); err != nil {
			return err
		}
	}
	s.noteLoadActivity(time.Now())

	remote, err := cluster.StartRunner(startCtx, worker, start)
	if err != nil {
		return err
	}
	if err := startCtx.Err(); err != nil {
		// closed while the worker was starting it: nothing here will stop
		// it, so it is stopped now instead of when its lease runs out
		stopCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_ = remote.Stop(stopCtx)
		cancel()
		return err
	}
	slog.Info("started llama-server on cluster worker", "worker", worker.Label(), "runner", remote.Info.ID, "model", start.Model)

	done := make(chan struct{})
	s.remote = remote
	s.baseURL = remote.BaseURL()
	// Its own transport, so that when the runner ends every request to it
	// fails at once, also one waiting on a route that drops packets.
	transport := cluster.NewRunnerTransport(worker)
	s.client = &http.Client{Transport: transport}
	s.port = 0
	s.cmd = nil
	s.done = done
	s.doneErr = nil

	ctx, cancel := context.WithCancel(context.Background())
	var once sync.Once
	// finish marks the runner exited, as the reaper of a local process does:
	// the error is set before done is closed.
	finish := func(err error) {
		once.Do(func() {
			s.doneErr = err
			close(done)
			cancel()
			transport.Close(err)
		})
	}
	s.remoteRun = &remoteRun{cancel: cancel, finish: finish}

	go s.followRemoteLog(ctx, remote)
	go s.renewRemote(ctx, remote, time.Duration(start.LeaseSeconds)*time.Second, finish)
	return nil
}

// followRemoteLog copies the output of the runner into the writer that
// parses memory, layers and load activity, picking up where it broke off.
func (s *llamaServerRunner) followRemoteLog(ctx context.Context, remote *cluster.RemoteRunner) {
	var offset int64
	for {
		next, err := remote.Log(ctx, offset, s.output)
		offset = next
		if err == nil || errors.Is(err, cluster.ErrRunnerGone) || ctx.Err() != nil {
			return
		}
		slog.Debug("reading the output of the runner on the cluster worker", "worker", remote.Worker.Label(), "error", err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(remoteLogRetry):
		}
	}
}

// renewRemote keeps the lease of the runner alive every quarter of it and
// ends the runner here when the worker no longer has it or cannot be reached.
// The worker ends a runner whose lease ran out by itself, so a head that
// crashed leaves nothing behind.
func (s *llamaServerRunner) renewRemote(ctx context.Context, remote *cluster.RemoteRunner, lease time.Duration, finish func(error)) {
	interval := lease / 4
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	label := remote.Worker.Label()
	var failingSince time.Time
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
		callCtx, cancel := context.WithTimeout(ctx, max(interval, time.Second))
		info, err := remote.Renew(callCtx)
		cancel()
		if ctx.Err() != nil {
			return
		}
		switch {
		case errors.Is(err, cluster.ErrRunnerGone):
			// the worker forgets a runner some time after it ended; while it
			// still has the entry it says why
			getCtx, cancel := context.WithTimeout(ctx, max(interval, time.Second))
			info, err := remote.Get(getCtx)
			cancel()
			if err != nil {
				finish(fmt.Errorf("the runner on cluster worker %s ended (its lease ran out or the worker was restarted)", label))
			} else {
				finish(s.remoteExited(label, info))
			}
			return
		case err != nil:
			// a cable plugged in again or a route that changed takes a few
			// seconds to come back
			if failingSince.IsZero() {
				failingSince = time.Now()
			}
			slog.Warn("renewing the runner on the cluster worker", "worker", label, "error", err)
			if time.Since(failingSince) < 2*cluster.RouteGoneGrace {
				continue
			}
			finish(fmt.Errorf("cluster worker %s unreachable", label))
			stopCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = remote.Stop(stopCtx)
			cancel()
			return
		case info.State == cluster.RunnerExited:
			finish(s.remoteExited(label, info))
			return
		default:
			failingSince = time.Time{}
		}
	}
}

// remoteExited is the error of a runner the worker reports as ended. Its last
// output line is the llama-server error, e.g. why the model did not load. It
// becomes the last error of the status writer when the copied output did not
// set one, so the load fails with the same message as a local llama-server
// that died while loading.
func (s *llamaServerRunner) remoteExited(label string, info cluster.RunnerInfo) error {
	why := info.Exit
	if why == "" {
		why = "exited"
	}
	if info.LastLine == "" {
		return fmt.Errorf("llama-server on cluster worker %s: %s", label, why)
	}
	if s.status != nil {
		last := s.status.LastError()
		if last == "" {
			s.status.SetLastError(info.LastLine)
		}
		if last == "" || strings.Contains(last, info.LastLine) {
			return fmt.Errorf("llama-server on cluster worker %s: %s", label, why)
		}
	}
	return fmt.Errorf("llama-server on cluster worker %s: %s: %s", label, why, info.LastLine)
}

// stopRemote ends the runner on the worker and everything that follows it
// here. A stop that does not reach the worker is only logged: the lease is
// no longer renewed, so the worker ends the runner itself.
func (s *llamaServerRunner) stopRemote() {
	if s.remote == nil {
		return
	}
	run := s.remoteRun
	if run != nil {
		// the renewals stop first, so that none arrives after the stop
		run.cancel()
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := s.remote.Stop(ctx); err != nil {
		slog.Warn("stopping the runner on the cluster worker", "worker", s.remote.Worker.Label(), "error", err)
	}
	if run != nil {
		run.finish(nil)
	}
}

// ClusterNative reports whether the model runs in a llama-server the cluster
// worker started itself, not in one of this machine.
func (s *llamaServerRunner) ClusterNative() bool {
	return s.remote != nil
}
