//go:build !windows

package worker

import "syscall"

// diskFree reports the bytes an unprivileged process may still write on the
// filesystem that holds dir.
func diskFree(dir string) (uint64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, err
	}
	return uint64(st.Bavail) * uint64(st.Bsize), nil
}
