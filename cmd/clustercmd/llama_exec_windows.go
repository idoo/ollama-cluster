package clustercmd

import (
	"errors"
	"os"
	"os/exec"
	"syscall"
)

// execLlama runs the server and exits with its status: Windows cannot
// replace a process.
func execLlama(bin string, args []string) error {
	cmd := exec.Command(bin, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	err := cmd.Run()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		os.Exit(exit.ExitCode())
	}
	if err != nil {
		return err
	}
	os.Exit(0)
	return nil
}

// --where both is not offered on Windows (bothProblem); these keep the
// build whole.
func setProcessGroup(*exec.Cmd) {}

func signalProcessGroup(cmd *exec.Cmd, _ syscall.Signal) {
	if cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}

func processGroupAlive(*exec.Cmd) bool { return false }
