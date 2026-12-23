//go:build !windows

package clustercmd

import (
	"os"
	"syscall"
)

// execLlama replaces this process with the server, so signals and the exit
// status are the server's own.
func execLlama(bin string, args []string) error {
	return syscall.Exec(bin, append([]string{bin}, args...), os.Environ())
}
