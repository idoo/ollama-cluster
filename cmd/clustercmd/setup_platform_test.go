package clustercmd

import (
	"slices"
	"testing"
)

func TestDockerGPUFlags(t *testing.T) {
	cases := map[string][]string{
		"CUDA":   {"--gpus", "all"},
		"ROCm":   {"--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video", "--group-add", "render"},
		"Vulkan": {"--device", "/dev/dri"},
		"":       nil,
	}
	for backend, want := range cases {
		if got := dockerGPUFlags(backend); !slices.Equal(got, want) {
			t.Errorf("%q: %v, want %v", backend, got, want)
		}
	}
}

func TestDescribeWorker(t *testing.T) {
	const gb = 1 << 30
	cases := []struct {
		f    hostFacts
		want string
	}{
		{hostFacts{OS: "darwin", OSVersion: "27.2.1", Arch: "arm64", GPU: "Apple M1", Backend: "Metal", MemTotal: 8 * gb, MemAvail: 5 * gb},
			"air: macOS 27.2.1 arm64, Apple M1 (Metal), " + humanBytes(8*gb) + " memory (" + humanBytes(5*gb) + " free)"},
		{hostFacts{OS: "linux", OSVersion: "6.11.0", Arch: "arm64", GPU: "NVIDIA GB10", Backend: "CUDA", Driver: "580.95", CUDA: "13.0", MemTotal: 128 * gb, MemAvail: 100 * gb},
			"air: Linux 6.11.0 arm64, NVIDIA GB10 (CUDA, driver 580.95, CUDA 13.0), " + humanBytes(128*gb) + " memory (" + humanBytes(100*gb) + " free)"},
		{hostFacts{OS: "linux", OSVersion: "6.8.0", Arch: "amd64", MemTotal: 16 * gb, MemAvail: 8 * gb},
			"air: Linux 6.8.0 amd64, no GPU (CPU only), " + humanBytes(16*gb) + " memory (" + humanBytes(8*gb) + " free)"},
	}
	for _, c := range cases {
		if got := describeWorker("air", &c.f); got != c.want {
			t.Errorf("got  %q\nwant %q", got, c.want)
		}
	}
}

func TestAccelLine(t *testing.T) {
	cases := []struct {
		f    hostFacts
		want string
		ok   bool
	}{
		{hostFacts{GPU: "Apple M1 Max", Backend: "Metal"}, "Metal, Apple M1 Max", true},
		{hostFacts{GPU: "NVIDIA GB10", Backend: "CUDA", Driver: "580.95", CUDA: "13.0"}, "CUDA, NVIDIA GB10, driver 580.95, CUDA 13.0", true},
		{hostFacts{GPU: "AMD Radeon 8060S", Backend: "ROCm"}, "ROCm, AMD Radeon 8060S", true},
		{hostFacts{}, "", false},
	}
	for _, c := range cases {
		if got, ok := accelLine(&c.f); got != c.want || ok != c.ok {
			t.Errorf("%+v: %q %v, want %q %v", c.f, got, ok, c.want, c.ok)
		}
	}
}
