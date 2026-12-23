//go:build !windows

package clustercmd

import (
	"os"
	"os/exec"
	"syscall"
)

// execLlama replaces this process with the server, so signals and the exit
// status are the server's own.
func execLlama(bin string, args []string) error {
	return syscall.Exec(bin, append([]string{bin}, args...), os.Environ())
}

// setProcessGroup puts the server in a process group of its own, so that
// it and anything it starts can be ended together.
func setProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

func signalProcessGroup(cmd *exec.Cmd, sig syscall.Signal) {
	if cmd.Process != nil {
		_ = syscall.Kill(-cmd.Process.Pid, sig)
	}
}

// processGroupAlive reports whether any process of the server's group is
// left.
func processGroupAlive(cmd *exec.Cmd) bool {
	return cmd.Process != nil && syscall.Kill(-cmd.Process.Pid, 0) == nil
}
