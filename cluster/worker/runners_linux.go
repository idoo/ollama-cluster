package worker

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"syscall"
)

// setRunnerDeathSignal makes the kernel kill a runner when the worker
// dies, so a killed worker leaves no llama-server holding the memory.
func setRunnerDeathSignal(cmd *exec.Cmd) {
	attr := syscall.SysProcAttr{}
	if cmd.SysProcAttr != nil {
		// a copy: the attributes set up for llama-server are shared
		attr = *cmd.SysProcAttr
	}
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
