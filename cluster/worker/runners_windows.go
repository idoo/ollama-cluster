package worker

import "os/exec"

// setRunnerDeathSignal does nothing on Windows; the pid file covers a
// killed worker.
func setRunnerDeathSignal(*exec.Cmd) {}

// processCommand is not looked up on Windows, so no leftover runner is
// killed there: a pid alone does not say what the process is.
func processCommand(int) (string, bool) { return "", false }
