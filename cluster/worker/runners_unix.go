//go:build !linux && !windows

package worker

import (
	"context"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// setChildProcAttr puts a child of the worker into a process group of its
// own, so the worker can end it with whatever it started. Only Linux kills
// a child when its parent dies; a killed worker's leftovers are found at its
// next start instead.
func setChildProcAttr(cmd *exec.Cmd) {
	attr := syscall.SysProcAttr{}
	if cmd.SysProcAttr != nil {
		// a copy: the attributes set up for llama-server are shared
		attr = *cmd.SysProcAttr
	}
	attr.Setpgid = true
	cmd.SysProcAttr = &attr
}

// processCommand is the command line of a process as ps shows it, its
// arguments joined by spaces.
func processCommand(pid int) (string, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ps", "-ww", "-o", "command=", "-p", strconv.Itoa(pid)).Output()
	s := strings.TrimSpace(string(out))
	return s, err == nil && s != ""
}
