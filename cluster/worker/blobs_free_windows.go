//go:build windows

package worker

import "golang.org/x/sys/windows"

// openNoFollow is 0 here: Windows has no such open flag, and the Lstat
// checks before every open refuse a link already.
const openNoFollow = 0

// diskFree reports the bytes the current user may still write on the volume
// that holds dir, which honours disk quotas.
func diskFree(dir string) (uint64, error) {
	p, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return 0, err
	}
	var free uint64
	if err := windows.GetDiskFreeSpaceEx(p, &free, nil, nil); err != nil {
		return 0, err
	}
	return free, nil
}
