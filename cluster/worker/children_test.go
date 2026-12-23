//go:build !windows

package worker

import (
	"context"
	"errors"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"syscall"
	"testing"
	"time"
)

// TestHelperChild is the child process of the tests below, run as this
// test binary: it listens on a port when asked, ignores SIGTERM when asked
// and otherwise sleeps.
func TestHelperChild(t *testing.T) {
	if os.Getenv("WORKER_TEST_CHILD") == "" {
		t.Skip("only run as a child of the process tests")
	}
	if os.Getenv("WORKER_TEST_IGNORE_TERM") != "" {
		signal.Ignore(syscall.SIGTERM)
	}
	if port := os.Getenv("WORKER_TEST_LISTEN"); port != "" {
		ln, err := net.Listen("tcp", "127.0.0.1:"+port)
		if err != nil {
			os.Exit(3)
		}
		defer ln.Close()
	}
	time.Sleep(time.Minute)
	os.Exit(0)
}

func helperCmd(ctx context.Context, env ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestHelperChild$")
	cmd.Env = append(os.Environ(), append([]string{"WORKER_TEST_CHILD=1"}, env...)...)
	return cmd
}

// alive reports whether a process exists that is not a zombie of ours.
func alive(pid int) bool {
	return syscall.Kill(pid, 0) == nil
}

// startHelper starts a helper child through the worker and waits for it in
// the background, as the RPC and runner code does.
func startHelper(t *testing.T, w *Worker, ctx context.Context, env ...string) (*child, chan error) {
	t.Helper()
	c, err := w.startChild(helperCmd(ctx, env...))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = killGroup(c.cmd.Process) })
	done := make(chan error, 1)
	go func() { done <- w.waitChild(c) }()
	return c, done
}

func freePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

func TestChildrenStopWhenWorkerStops(t *testing.T) {
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	w.childStop = 300 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	polite, politeDone := startHelper(t, w, ctx)
	stubborn, stubbornDone := startHelper(t, w, ctx, "WORKER_TEST_IGNORE_TERM=1")
	time.Sleep(200 * time.Millisecond) // the children set up their signals

	start := time.Now()
	w.stopChildren()
	for name, done := range map[string]chan error{"polite": politeDone, "stubborn": stubbornDone} {
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Errorf("%s child still runs", name)
		}
	}
	if alive(polite.cmd.Process.Pid) || alive(stubborn.cmd.Process.Pid) {
		t.Error("a child outlived the worker")
	}
	if d := time.Since(start); d > 3*time.Second {
		t.Errorf("stopping took %s", d)
	}
	// a child that would start now (a signal during a start) is refused
	if _, err := w.startChild(helperCmd(ctx)); !errors.Is(err, errStopping) {
		t.Errorf("start after stop: %v", err)
	}
}

func TestChildrenStopWithContext(t *testing.T) {
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	ctx, cancel := context.WithCancel(context.Background())
	c, done := startHelper(t, w, ctx)
	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("child still runs after its context ended")
	}
	if alive(c.cmd.Process.Pid) {
		t.Error("child alive")
	}
}

func TestChildrenStopOnSIGTERM(t *testing.T) {
	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	w.childStop = 300 * time.Millisecond
	ctx, stop := signalContext(context.Background())
	defer stop()
	stopped := make(chan struct{})
	go func() {
		<-ctx.Done()
		w.stopRunners()
		w.stopChildren()
		close(stopped)
	}()
	c, done := startHelper(t, w, ctx)
	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Fatal("SIGTERM did not stop the worker's children")
	}
	<-done
	if alive(c.cmd.Process.Pid) {
		t.Error("child outlived SIGTERM")
	}
	// a start racing with the signal is refused, never left running
	if _, err := w.startChild(helperCmd(context.Background())); !errors.Is(err, errStopping) {
		t.Errorf("start after SIGTERM: %v", err)
	}
}

func TestLeftoverRPCServerStopped(t *testing.T) {
	port := freePort(t)
	// an earlier worker's RPC server, now an orphan on the port
	orphan := helperCmd(context.Background(), "WORKER_TEST_LISTEN="+strconv.Itoa(port))
	if err := orphan.Start(); err != nil {
		t.Fatal(err)
	}
	reaped := make(chan struct{})
	go func() { _ = orphan.Wait(); close(reaped) }()
	t.Cleanup(func() { _ = orphan.Process.Kill(); <-reaped })
	waitListening(t, port)

	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	w.ports = []int{port}
	w.rpcExe = func() (string, error) { return os.Args[0], nil }
	w.stopLeftoverRPC()
	select {
	case <-reaped:
	case <-time.After(5 * time.Second):
		t.Fatal("leftover rpc server not stopped")
	}
	if _, ok := w.portListener(port); ok {
		t.Error("port still taken")
	}
}

func TestForeignListenerKept(t *testing.T) {
	port := freePort(t)
	other := helperCmd(context.Background(), "WORKER_TEST_LISTEN="+strconv.Itoa(port))
	if err := other.Start(); err != nil {
		t.Fatal(err)
	}
	reaped := make(chan struct{})
	go func() { _ = other.Wait(); close(reaped) }()
	defer func() {
		_ = other.Process.Kill()
		<-reaped
		if alive(other.Process.Pid) {
			t.Error("helper left behind")
		}
	}()
	waitListening(t, port)

	w := newWorker(Options{Addrs: []string{"10.0.0.2"}, BlobDir: t.TempDir()})
	w.ports = []int{port}
	w.rpcExe = func() (string, error) { return "/opt/ollama/lib/ggml-rpc-server", nil }
	w.stopLeftoverRPC()
	select {
	case <-reaped:
		t.Fatal("a foreign process on the port was stopped")
	case <-time.After(300 * time.Millisecond):
	}
}

func waitListening(t *testing.T, port int) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); time.Now().Before(end); time.Sleep(50 * time.Millisecond) {
		if conn, err := net.Dial("tcp", "127.0.0.1:"+strconv.Itoa(port)); err == nil {
			conn.Close()
			return
		}
	}
	t.Fatalf("nothing listens on %d", port)
}
