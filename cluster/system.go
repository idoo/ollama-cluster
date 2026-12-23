package cluster

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// GPUStats is the load of the GPUs of one machine, read with nvidia-smi, from
// the amdgpu driver in sysfs or from ioreg on a Mac. With several GPUs the
// utilisation is the average and power the sum.
type GPUStats struct {
	Util        float64 `json:"util"`
	Temperature float64 `json:"temperature,omitempty"`
	Power       float64 `json:"power,omitempty"`
}

// SystemMemory returns the total and available memory of this machine. On
// unified-memory machines (DGX Spark, Apple silicon) this is also the GPU
// memory. The implementation is per OS; ok is false where none exists.
func SystemMemory() (total, available uint64, ok bool) {
	return systemMemory()
}

var (
	gpuMu   sync.Mutex
	gpuAt   time.Time
	gpuLast *GPUStats
)

// ReadGPU returns the GPU load, read at most every 3 seconds. It returns nil
// when no source works.
func ReadGPU(ctx context.Context) *GPUStats {
	gpuMu.Lock()
	defer gpuMu.Unlock()
	if time.Since(gpuAt) < 3*time.Second {
		return gpuLast
	}
	gpuAt = time.Now()

	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	gpuLast = readGPU(ctx)
	return gpuLast
}

func readGPU(ctx context.Context) *GPUStats {
	if out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits").Output(); err == nil {
		if s := parseGPU(string(out)); s != nil {
			return s
		}
	}
	switch runtime.GOOS {
	case "linux":
		return amdGPU()
	case "darwin":
		// ioreg needs no sudo; temperature and power would need powermetrics
		out, err := exec.CommandContext(ctx, "ioreg", "-r", "-d", "1", "-c", "IOAccelerator").Output()
		if err != nil {
			return nil
		}
		if util, ok := parseIoregUtil(string(out)); ok {
			return &GPUStats{Util: util}
		}
	}
	return nil
}

func parseGPU(out string) *GPUStats {
	var s GPUStats
	n := 0
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		f := strings.Split(line, ",")
		if len(f) < 3 {
			continue
		}
		util, err := strconv.ParseFloat(strings.TrimSpace(f[0]), 64)
		if err != nil {
			continue
		}
		n++
		s.Util += util
		if t, err := strconv.ParseFloat(strings.TrimSpace(f[1]), 64); err == nil {
			s.Temperature = max(s.Temperature, t)
		}
		if p, err := strconv.ParseFloat(strings.TrimSpace(f[2]), 64); err == nil {
			s.Power += p
		}
	}
	if n == 0 {
		return nil
	}
	s.Util /= float64(n)
	return &s
}

// ioregUtil matches the GPU load in `ioreg -r -d 1 -c IOAccelerator`:
//
//	"PerformanceStatistics" = {..."Device Utilization %"=94,...}
var ioregUtil = regexp.MustCompile(`"Device Utilization %"\s*=\s*(\d+)`)

// parseIoregUtil averages the utilisation of all accelerators ioreg lists.
func parseIoregUtil(out string) (float64, bool) {
	var sum float64
	n := 0
	for _, m := range ioregUtil.FindAllStringSubmatch(out, -1) {
		v, err := strconv.ParseFloat(m[1], 64)
		if err != nil {
			continue
		}
		sum += v
		n++
	}
	if n == 0 {
		return 0, false
	}
	return sum / float64(n), true
}

// amdCards returns the device directories of the amdgpu cards in
// /sys/class/drm, ordered by card number like the ROCm devices.
func amdCards() []string {
	matches, _ := filepath.Glob("/sys/class/drm/card*/device")
	var cards []string
	nums := map[string]int{}
	for _, dir := range matches {
		name := filepath.Base(filepath.Dir(dir))
		n, err := strconv.Atoi(strings.TrimPrefix(name, "card"))
		if err != nil {
			continue // connectors such as card0-DP-1
		}
		if vendor, _ := os.ReadFile(filepath.Join(dir, "vendor")); strings.TrimSpace(string(vendor)) != "0x1002" {
			continue
		}
		nums[dir] = n
		cards = append(cards, dir)
	}
	slices.SortFunc(cards, func(a, b string) int { return nums[a] - nums[b] })
	return cards
}

func readUint(path string) (uint64, bool) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, false
	}
	v, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
	return v, err == nil
}

// amdGPU reads the load of AMD GPUs from the amdgpu driver: busy percent,
// hwmon temperature (millidegrees) and average power (microwatts).
func amdGPU() *GPUStats {
	var s GPUStats
	n := 0
	for _, dir := range amdCards() {
		util, ok := readUint(filepath.Join(dir, "gpu_busy_percent"))
		if !ok {
			continue
		}
		n++
		s.Util += float64(util)
		hwmons, _ := filepath.Glob(filepath.Join(dir, "hwmon", "hwmon*"))
		for _, h := range hwmons {
			if t, ok := readUint(filepath.Join(h, "temp1_input")); ok {
				s.Temperature = max(s.Temperature, float64(t)/1000)
			}
			if p, ok := readUint(filepath.Join(h, "power1_average")); ok {
				s.Power += float64(p) / 1e6
			}
		}
	}
	if n == 0 {
		return nil
	}
	s.Util /= float64(n)
	return &s
}

var (
	freeMu   sync.Mutex
	freeAt   time.Time
	freeLast map[string][]uint64
)

// DiscreteFree returns the free memory in bytes of discrete GPUs by backend
// device prefix ("CUDA", "ROCm"), each list in device order, read at most
// every 3 seconds. Backends whose tool is missing or does not report free
// memory (unified-memory GPUs) are left out.
func DiscreteFree(ctx context.Context) map[string][]uint64 {
	freeMu.Lock()
	defer freeMu.Unlock()
	if time.Since(freeAt) < 3*time.Second {
		return freeLast
	}
	freeAt = time.Now()
	if runtime.GOOS != "linux" {
		return nil
	}

	free := map[string][]uint64{}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits").Output(); err == nil {
		if v := parseNvidiaFree(string(out)); v != nil {
			free["CUDA"] = v
		}
	}
	var amd []uint64
	for _, dir := range amdCards() {
		total, ok1 := readUint(filepath.Join(dir, "mem_info_vram_total"))
		used, ok2 := readUint(filepath.Join(dir, "mem_info_vram_used"))
		if !ok1 || !ok2 || used > total {
			amd = nil
			break
		}
		amd = append(amd, total-used)
	}
	if len(amd) > 0 {
		free["ROCm"] = amd
	}
	freeLast = free
	return free
}

// parseNvidiaFree reads "index, MiB free" lines. A GPU without its own
// memory reports "[N/A]"; then the whole list is unusable.
func parseNvidiaFree(out string) []uint64 {
	var free []uint64
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		_, v, ok := strings.Cut(line, ",")
		if !ok {
			return nil
		}
		mib, err := strconv.ParseUint(strings.TrimSpace(v), 10, 64)
		if err != nil {
			return nil
		}
		free = append(free, mib<<20)
	}
	return free
}
