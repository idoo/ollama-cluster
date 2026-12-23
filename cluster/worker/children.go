package worker

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

// The worker starts RPC servers and llama-servers. None may outlive it: a
// leftover holds the RPC port, so the next worker cannot start its own, and
// it keeps memory the user expects free. Every child goes through
// startChild, which refuses once the worker stops, so stopChildren sees
// every process there is.

// childStopWait is how long stopping children waits for them to end before
// it kills them.
const childStopWait = 5 * time.Second

var errStopping = errors.New("the cluster worker is stopping")

// child is a process the worker started.
type child struct {
	cmd *exec.Cmd
	// done is closed once the process was waited for.
	done chan struct{}
}

// signalContext ends with the signals that ask the worker to stop. Without
// it they would end the worker at once and leave its children running.
func signalContext(ctx context.Context) (context.Context, context.CancelFunc) {
	return signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
}

// startChild starts cmd in a process group of its own; its context ending
// asks the whole group to end. It refuses once the worker stops.
func (w *Worker) startChild(cmd *exec.Cmd) (*child, error) {
	setChildProcAttr(cmd)
	if cmd.Cancel != nil {
		// only a command with a context has a Cancel to replace
		cmd.Cancel = func() error { return terminateGroup(cmd.Process) }
	}
	if cmd.WaitDelay == 0 {
		cmd.WaitDelay = w.childStop
	}
	w.childMu.Lock()
	defer w.childMu.Unlock()
	if w.stopping {
		return nil, errStopping
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	c := &child{cmd: cmd, done: make(chan struct{})}
	w.children[c] = struct{}{}
	return c, nil
}

// waitChild waits for a child to end and forgets it.
func (w *Worker) waitChild(c *child) error {
	err := c.cmd.Wait()
	w.childMu.Lock()
	delete(w.children, c)
	w.childMu.Unlock()
	close(c.done)
	return err
}

// stopChildren ends every child: no new one starts from now on, those that
// run are asked to end and killed with their process group after
// childStop.
func (w *Worker) stopChildren() {
	w.childMu.Lock()
	w.stopping = true
	all := make([]*child, 0, len(w.children))
	for c := range w.children {
		all = append(all, c)
	}
	w.childMu.Unlock()
	for _, c := range all {
		_ = terminateGroup(c.cmd.Process)
	}
	deadline := time.After(w.childStop)
	for _, c := range all {
		select {
		case <-c.done:
			continue
		case <-deadline:
		}
		break
	}
	for _, c := range all {
		select {
		case <-c.done:
		default:
			slog.Warn("killing a child of the worker that did not stop", "pid", c.cmd.Process.Pid, "cmd", c.cmd.Path)
			_ = killGroup(c.cmd.Process)
			select {
			case <-c.done:
			case <-time.After(2 * time.Second):
			}
		}
	}
}

// stopLeftoverRPC stops an RPC server of this build that a worker killed
// earlier left on one of the worker's ports; it would keep the port, and
// the RPC server started now would fail. Another process on a port is left
// alone and named in the log.
func (w *Worker) stopLeftoverRPC() {
	exe, err := w.rpcExe()
	if err != nil {
		return
	}
	for _, port := range w.ports {
		pid, ok := w.portListener(port)
		if !ok || pid == os.Getpid() {
			continue
		}
		cmdline, _ := w.procCommand(pid)
		if cmdline != exe && !strings.HasPrefix(cmdline, exe+" ") {
			slog.Warn("another process listens on a port of the cluster worker", "port", port, "pid", pid, "command", cmdline)
			continue
		}
		slog.Info("stopping an rpc server left by an earlier cluster worker", "port", port, "pid", pid)
		if err := w.killProc(pid); err != nil {
			slog.Warn("cannot stop the leftover rpc server", "pid", pid, "error", err)
			continue
		}
		for end := time.Now().Add(3 * time.Second); time.Now().Before(end); time.Sleep(50 * time.Millisecond) {
			if p, ok := w.portListener(port); !ok || p != pid {
				break
			}
		}
	}
}
