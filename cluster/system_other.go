//go:build !linux && !(darwin && cgo)

package cluster

// systemMemory is not implemented here; callers keep the startup values.
func systemMemory() (total, available uint64, ok bool) {
	return 0, 0, false
}
