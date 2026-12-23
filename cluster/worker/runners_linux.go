package worker

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"syscall"
)

// setChildProcAttr puts a child of the worker into a process group of its
// own, so the worker can end it with whatever it started, and makes the
// kernel kill it when the worker dies, so a killed worker leaves no RPC
// server or llama-server holding a port or memory.
func setChildProcAttr(cmd *exec.Cmd) {
	attr := syscall.SysProcAttr{}
	if cmd.SysProcAttr != nil {
		// a copy: the attributes set up for llama-server are shared
		attr = *cmd.SysProcAttr
	}
	attr.Setpgid = true
	attr.Pdeathsig = syscall.SIGKILL
	cmd.SysProcAttr = &attr
}

// processCommand is the command line of a process, its arguments joined by
// spaces.
func processCommand(pid int) (string, bool) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
	if err != nil || len(data) == 0 {
		return "", false
	}
	return strings.Join(strings.Split(strings.TrimRight(string(data), "\x00"), "\x00"), " "), true
}
