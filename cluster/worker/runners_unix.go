//go:build !linux && !windows

package worker

import (
	"context"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// setRunnerDeathSignal does nothing here: only Linux kills a child when
// its parent dies. The pid file covers a killed worker instead.
func setRunnerDeathSignal(*exec.Cmd) {}

// processCommand is the command line of a process as ps shows it, its
// arguments joined by spaces.
func processCommand(pid int) (string, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ps", "-ww", "-o", "command=", "-p", strconv.Itoa(pid)).Output()
	s := strings.TrimSpace(string(out))
	return s, err == nil && s != ""
}
