package worker

import (
	"os"
	"os/exec"
)

// setChildProcAttr does nothing on Windows: there are no process groups to
// signal, children are ended one by one.
func setChildProcAttr(*exec.Cmd) {}

// processCommand is not looked up on Windows, so no leftover runner is
// killed there: a pid alone does not say what the process is.
func processCommand(int) (string, bool) { return "", false }

// portListener is not looked up on Windows.
func portListener(int) (int, bool) { return 0, false }

func terminateGroup(p *os.Process) error { return p.Kill() }

func killGroup(p *os.Process) error { return p.Kill() }
