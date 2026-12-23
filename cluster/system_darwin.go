//go:build darwin && cgo

package cluster

/*
#include <mach/mach.h>
#include <sys/sysctl.h>

// Available memory as discover/gpu_info_darwin.m getFreeMemory counts it:
// everything not active, inactive, speculative, wired or compressed, plus
// purgeable and file-backed pages the system can drop.
static int clusterSystemMemory(uint64_t *total, uint64_t *avail) {
	size_t len = sizeof(*total);
	if (sysctlbyname("hw.memsize", total, &len, NULL, 0) != 0) {
		return 0;
	}
	mach_port_t host = mach_host_self();
	vm_size_t pagesize;
	vm_statistics64_data_t s;
	mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
	kern_return_t kr = host_page_size(host, &pagesize);
	if (kr == KERN_SUCCESS) {
		kr = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&s, &count);
	}
	mach_port_deallocate(mach_task_self(), host);
	if (kr != KERN_SUCCESS) {
		return 0;
	}
	uint64_t used = ((uint64_t)s.active_count + s.inactive_count + s.speculative_count
		+ s.wire_count + s.compressor_page_count) * pagesize;
	uint64_t reclaim = ((uint64_t)s.purgeable_count + s.external_page_count) * pagesize;
	used = used > reclaim ? used - reclaim : 0;
	*avail = used < *total ? *total - used : 0;
	return 1;
}
*/
import "C"

// systemMemory reads hw.memsize and the VM statistics of the kernel.
func systemMemory() (total, available uint64, ok bool) {
	var t, a C.uint64_t
	if C.clusterSystemMemory(&t, &a) == 0 {
		return 0, 0, false
	}
	return uint64(t), uint64(a), t > 0
}
