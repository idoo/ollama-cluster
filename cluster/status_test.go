package cluster

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/version"
)

// fakeWorker serves a worker status that reports a client for the first
// busyFor requests.
func fakeWorker(t *testing.T, busyFor int32) (Worker, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		clients := 0
		if calls.Add(1) <= busyFor {
			clients = 1
		}
		json.NewEncoder(w).Encode(WorkerStatus{
			Version:  version.Version,
			LlamaCpp: LlamaCppVersion,
			Running:  true,
			Clients:  clients,
			Devices:  []RemoteDevice{{Name: "CUDA0", TotalMemory: 100, FreeMemory: 90}},
		})
	}))
	t.Cleanup(srv.Close)
	host, port, _ := net.SplitHostPort(srv.Listener.Addr().String())
	p, _ := strconv.Atoi(port)
	return Worker{Name: "w", Addr: host, StatusPort: p, RPCPort: p + 1}, &calls
}

func TestCheckAfterRelease(t *testing.T) {
	t.Run("busy without a release", func(t *testing.T) {
		w, calls := fakeWorker(t, 100)
		c := checkAfterRelease(context.Background(), w)
		if !c.Busy || calls.Load() != 1 {
			t.Fatalf("busy=%v calls=%d, want busy after one probe", c.Busy, calls.Load())
		}
	})

	t.Run("busy right after a release", func(t *testing.T) {
		w, calls := fakeWorker(t, 2)
		Released([]string{w.Endpoint()})
		c := checkAfterRelease(context.Background(), w)
		if c.Busy || calls.Load() != 3 {
			t.Fatalf("busy=%v calls=%d, want free on the third probe", c.Busy, calls.Load())
		}
		releasedMu.Lock()
		_, left := released[w.Endpoint()]
		releasedMu.Unlock()
		if left {
			t.Fatal("release still recorded after the worker was found free")
		}
	})

	t.Run("still busy after the grace", func(t *testing.T) {
		w, _ := fakeWorker(t, 1000)
		releasedMu.Lock()
		released[w.Endpoint()] = time.Now().Add(-releaseGrace)
		releasedMu.Unlock()
		if c := checkAfterRelease(context.Background(), w); !c.Busy {
			t.Fatal("worker reported free")
		}
		releasedMu.Lock()
		_, left := released[w.Endpoint()]
		releasedMu.Unlock()
		if left {
			t.Fatal("expired release still recorded")
		}
	})
}

func TestTransportLabel(t *testing.T) {
	cases := []struct {
		st   *WorkerStatus
		want string
	}{
		{nil, ""},
		{&WorkerStatus{}, ""},
		{&WorkerStatus{Transport: "TCP (RDMA auto-negotiate enabled)"}, "TCP (RDMA auto-negotiate enabled), no client yet"},
		{&WorkerStatus{Transport: "TCP (RDMA auto-negotiate enabled)", Link: "RDMA (RoCEv2, rocep1s0f0, MTU 1024)"}, "RDMA (RoCEv2, rocep1s0f0, MTU 1024)"},
	}
	for _, c := range cases {
		if got := c.st.TransportLabel(); got != c.want {
			t.Errorf("TransportLabel(%+v) = %q, want %q", c.st, got, c.want)
		}
	}
}

func TestLocalNetworkBlocked(t *testing.T) {
	// what net/http returns when macOS refuses the connection
	err := &url.Error{Op: "Get", URL: "http://10.100.48.2:50053/v1/status", Err: &net.OpError{Op: "dial", Net: "tcp", Err: os.NewSyscallError("connect", syscall.EHOSTUNREACH)}}
	if !localNetworkBlocked("darwin", err) {
		t.Fatal("EHOSTUNREACH on darwin not recognised")
	}
	if localNetworkBlocked("linux", err) {
		t.Fatal("EHOSTUNREACH on linux is a real routing problem, not privacy")
	}
	if localNetworkBlocked("darwin", &net.OpError{Op: "dial", Net: "tcp", Err: os.NewSyscallError("connect", syscall.ECONNREFUSED)}) {
		t.Fatal("connection refused is not Local Network privacy")
	}

	lne := &LocalNetworkError{Worker: Worker{Name: "air", Addr: "10.100.48.2"}, Err: err}
	if !errors.Is(lne, syscall.EHOSTUNREACH) {
		t.Fatal("LocalNetworkError must unwrap to the cause")
	}
	if !strings.Contains(lne.Problem(), "Local Network") || !strings.Contains(lne.Fix(), `-array "10.100.48.2/32"`) {
		t.Fatalf("problem %q fix %q", lne.Problem(), lne.Fix())
	}
}

func TestParseIoregUtil(t *testing.T) {
	out := `+-o AGXAcceleratorG13X  <class AGXAcceleratorG13X, id 0x100000aa5, registered, matched, active, busy 0 (161801 ms), retain 78>
    {
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=4531765248,"Tiler Utilization %"=92,"recoveryCount"=0,"lastRecoveryTime"=0,"Renderer Utilization %"=92,"TiledSceneBytes"=4915200,"Device Utilization %"=94,"SplitSceneCount"=0,"Allocated PB Size"=128712704,"In use system memory"=1829617664}
    }
`
	if util, ok := parseIoregUtil(out); !ok || util != 94 {
		t.Fatalf("got %v %v, want 94", util, ok)
	}
	if _, ok := parseIoregUtil("+-o IOAccelerator\n"); ok {
		t.Fatal("no statistics must report nothing")
	}
}

func TestParseNvidiaFree(t *testing.T) {
	if got := parseNvidiaFree("0, 80000\n1, 1024\n"); len(got) != 2 || got[0] != 80000<<20 || got[1] != 1024<<20 {
		t.Fatalf("got %v", got)
	}
	// GB10 and other unified-memory GPUs have no own free memory
	if got := parseNvidiaFree("0, [N/A]\n"); got != nil {
		t.Fatalf("got %v, want nil", got)
	}
}
