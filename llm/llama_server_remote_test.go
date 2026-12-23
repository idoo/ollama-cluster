package llm

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/ml"
)

func TestRemoteRunnerHasNoLocalProcess(t *testing.T) {
	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "w0", Library: cluster.RemoteLibrary}, Name: "RPC0"}
	worker2 := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "w1", Library: cluster.RemoteLibrary}, Name: "RPC1"}
	local := ml.DeviceID{ID: "0", Library: "Metal"}

	s := &llamaServerRunner{
		port:   41234,
		remote: &cluster.RemoteRunner{},
		gpus:   []ml.DeviceInfo{worker, worker2},
	}
	s.output = &memoryParsingWriter{inner: io.Discard, runner: s}
	for _, line := range []string{
		"load_tensors:   MTL0_Mapped model buffer size =  1000.00 MiB\n",
		"load_tensors:   CPU_Mapped model buffer size =   100.00 MiB\n",
		"llama_kv_cache:       MTL0 KV buffer size =   512.00 MiB\n",
	} {
		if _, err := s.output.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}

	if got := s.Pid(); got != 0 {
		t.Errorf("Pid() = %d, want 0", got)
	}
	if got := s.GetPort(); got != 0 {
		t.Errorf("GetPort() = %d, want 0", got)
	}
	if s.HasExited() {
		t.Error("HasExited() before the runner ended")
	}
	want := uint64(1512) * 1024 * 1024
	if got := s.VRAMByGPU(worker.DeviceID); got != want {
		t.Errorf("VRAMByGPU(worker) = %d, want the GPU total %d", got, want)
	}
	if got := s.VRAMByGPU(worker2.DeviceID); got != 0 {
		t.Errorf("VRAMByGPU(second worker device) = %d, want 0", got)
	}
	if got := s.VRAMByGPU(local); got != 0 {
		t.Errorf("VRAMByGPU(local) = %d, want 0", got)
	}
}

func TestRemoteRunnerProxyNotReadyIsLoading(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprint(w, `{"error":"runner not ready"}`)
	}))
	defer srv.Close()

	s := &llamaServerRunner{remote: &cluster.RemoteRunner{}, baseURL: srv.URL}
	status, err := s.getServerStatus(t.Context())
	if err != nil || status != ServerStatusLoadingModel {
		t.Fatalf("getServerStatus = %v, %v; want loading", status, err)
	}

	// The same answer from a local llama-server is not a load in progress.
	s.remote = nil
	if status, err := s.getServerStatus(t.Context()); err == nil {
		t.Fatalf("local getServerStatus = %v, want an error", status)
	}
}
