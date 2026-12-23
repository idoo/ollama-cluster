package worker

import (
	"io"
	"strings"
	"testing"
	"time"
)

func TestParseProcNetTCP(t *testing.T) {
	data := `  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0230640A:C344 00000000:0000 0A 00000000:00000000 00:00000000 00000000     0        0 1 1 0000000000000000 100 0 0 10 0
   1: 0230640A:C344 0130640A:D2F0 01 00000000:00000000 00:00000000 00000000     0        0 2 1 0000000000000000 20 4 30 10 -1
   2: 0230640A:C345 0130640A:D2F1 01 00000000:00000000 00:00000000 00000000     0        0 3 1 0000000000000000 20 4 30 10 -1
`
	listening, clients := parseProcNetTCP(data, ":C344")
	if !listening || clients != 1 {
		t.Fatalf("got listening=%v clients=%d, want true 1", listening, clients)
	}
	listening, clients = parseProcNetTCP(data, ":0050")
	if listening || clients != 0 {
		t.Fatalf("other port: got listening=%v clients=%d", listening, clients)
	}
}

func TestLinkState(t *testing.T) {
	var l linkState
	steps := []struct {
		line string
		want string
	}{
		{"  transport      : TCP (RDMA auto-negotiate enabled)", ""},
		{"Accepted client connection", "TCP"},
		{"RDMA probed: dev=rocep1s0f0 gid=3 RoCEv2 qpn=4812 inline=316", "TCP"},
		{"RDMA activated: qpn=4812->4927 mtu=1024 rx_depth=24", "RDMA (RoCEv2, rocep1s0f0, MTU 1024)"},
		{"Client connection closed", "RDMA (RoCEv2, rocep1s0f0, MTU 1024)"},
		{"Accepted client connection", "TCP"},
		{"RDMA activate failed, staying on TCP", "TCP (RDMA activation failed)"},
		{"Accepted client connection", "TCP"},
		{"[update_caps] peer does not support RDMA, continuing with TCP", "TCP (peer without RDMA)"},
		// macOS Thunderbolt 5
		{"Accepted client connection", "TCP"},
		{"RDMA(Apple/UC) probed: dev=rdma_en2 port=1 gid=1 qpn=37 lid=0 mtu=4096 ring=32 x 64 KiB", "TCP"},
		{"RDMA(Apple/UC) activated: qpn=37->41 mtu=4096 rx_depth=32", "RDMA (Thunderbolt, rdma_en2, MTU 4096)"},
	}
	for _, s := range steps {
		l.update(s.line)
		if l.label != s.want {
			t.Fatalf("after %q: got %q, want %q", s.line, l.label, s.want)
		}
	}
}

func TestParseDevices(t *testing.T) {
	cases := []struct {
		name, out string
		want      []string
	}{
		{"cuda", `Available devices:
  CUDA0: NVIDIA GB10 (124546 MiB, 110000 MiB free)
`, []string{"CUDA0"}},
		{"metal", `Available devices:
  MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)
  BLAS: Accelerate (0 MiB, 0 MiB free)
`, []string{"MTL0"}},
		{"rocm", `Available devices:
  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)
`, []string{"ROCm0"}},
		{"vulkan", `Available devices:
  Vulkan0: Intel(R) Arc(tm) A770 Graphics (DG2) (16288 MiB, 16288 MiB free)
`, []string{"Vulkan0"}},
		// real output of a CPU-only Linux machine: the CPU is never listed,
		// runOnce then serves the system memory as a CPU device
		{"cpu only", `Available devices:
  (none)
`, nil},
	}
	for _, c := range cases {
		devices := parseDevices(c.out)
		var got []string
		for _, d := range devices {
			got = append(got, d.Name)
		}
		if strings.Join(got, ",") != strings.Join(c.want, ",") {
			t.Errorf("%s: got %v, want %v", c.name, got, c.want)
		}
	}
	if d := parseDevices("  MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)\n"); len(d) != 1 || d[0].Description != "Apple M1 Max" || d[0].TotalMemory != 53084<<20 || d[0].FreeMemory != 53083<<20 {
		t.Fatalf("metal device %+v", d)
	}
}

// stepReader hands out one chunk per Read and runs the check of the previous
// chunk first; bufio.Scanner reads again only after it has handed out every
// line of the last chunk, so each check sees the state after its chunk.
type stepReader struct {
	chunks []string
	checks []func()
	i      int
}

func (r *stepReader) Read(p []byte) (int, error) {
	if r.i > 0 {
		r.checks[r.i-1]()
	}
	if r.i == len(r.chunks) {
		return 0, io.EOF
	}
	n := copy(p, r.chunks[r.i])
	r.i++
	return n, nil
}

// TestOutputSockets follows a Metal worker's output, as on macOS where there
// is no /proc/net/tcp.
func TestOutputSockets(t *testing.T) {
	now := time.Unix(1000, 0)
	w := newWorker(Options{Addrs: []string{"10.100.48.2"}})
	w.now = func() time.Time { return now }
	s := w.slots[0]

	check := func(step string, wantListening bool, wantClients int) func() {
		return func() {
			t.Helper()
			w.mu.Lock()
			defer w.mu.Unlock()
			if l, c := w.outputSockets(s.port); l != wantListening || c != wantClients {
				t.Errorf("%s: got listening=%v clients=%d, want %v %d", step, l, c, wantListening, wantClients)
			}
		}
	}
	r := &stepReader{
		chunks: []string{
			"Starting RPC server v3.0.0\n  endpoint       : 10.100.48.2:50052\n  local cache    : n/a\nDevices:\n  MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)\n",
			"  transport      : TCP (RDMA auto-negotiate enabled)\n",
			"Accepted client connection\n",
			"Client connection closed\n",
		},
		checks: []func(){
			check("before transport line", false, 0),
			func() {
				check("transport just printed, port not bound yet", false, 0)()
				now = now.Add(listenSettle)
				check("listening", true, 0)()
			},
			check("client", true, 1),
			check("client gone", true, 0),
		},
	}
	w.readOutput(r, s)
	check("server exited", false, 0)()
	if w.status.Transport != "TCP (RDMA auto-negotiate enabled)" {
		t.Fatalf("transport %q", w.status.Transport)
	}
}
