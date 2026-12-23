package llm

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// The expected command lines were recorded from startLlamaServer before its
// arguments were split from the process start, through a stand-in binary that
// wrote its arguments to a file. A local start must keep them byte for byte.
func TestLocalLlamaServerArgsUnchanged(t *testing.T) {
	t.Setenv("OLLAMA_FLASH_ATTENTION", "")
	mmap := false
	tests := []struct {
		name   string
		launch llamaServerLaunchConfig
		want   []string
	}{
		{
			name: "plain",
			launch: llamaServerLaunchConfig{
				modelPath:   "/models/plain.gguf",
				opts:        api.Options{Runner: api.Runner{NumCtx: 4096, NumGPU: -1, NumBatch: 512, NumThread: 6}, NumKeep: 24},
				numParallel: 2,
				kvCacheType: "q8_0",
				config:      LlamaServerConfig{ContextShift: true, DisableJinja: true},
			},
			want: []string{"--model", "/models/plain.gguf", "--port", "49653", "--host", "127.0.0.1", "--no-webui", "--offline", "-c", "8192", "-np", "2", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--no-jinja", "--chat-template", "chatml", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "auto", "-b", "512", "-ub", "512", "-t", "6", "--context-shift", "--keep", "24"},
		},
		{
			name: "projector",
			launch: llamaServerLaunchConfig{
				modelPath:   "/models/vision.gguf",
				modelArch:   "gemma3",
				projectors:  []string{"/models/vision-mmproj.gguf"},
				opts:        api.Options{Runner: api.Runner{NumCtx: 8192, NumGPU: 0, UseMMap: &mmap}},
				numParallel: 1,
				config:      LlamaServerConfig{ContextShift: true},
			},
			want: []string{"--model", "/models/vision.gguf", "--port", "49653", "--host", "127.0.0.1", "--no-webui", "--offline", "-c", "8192", "-np", "1", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--mmproj", "/models/vision-mmproj.gguf", "--no-mmproj-offload", "--load-mode", "none", "--flash-attn", "auto", "-ngl", "0", "--context-shift"},
		},
		{
			name: "draft",
			launch: llamaServerLaunchConfig{
				modelPath:   "/models/main.gguf",
				draftType:   draftTypeMTP,
				adapters:    []string{"/models/adapter.gguf"},
				opts:        api.Options{Runner: api.Runner{NumCtx: 2048, NumGPU: 99, DraftNumPredict: 4}},
				numParallel: 1,
				decision:    true,
				config:      LlamaServerConfig{DraftModelPath: "/models/draft.gguf"},
			},
			want: []string{"--model", "/models/main.gguf", "--port", "49653", "--host", "127.0.0.1", "--no-webui", "--offline", "-c", "2048", "-np", "16", "--kv-unified", "--cache-ram", "0", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-backend-sampling", "--spec-draft-model", "/models/draft.gguf", "--lora", "/models/adapter.gguf", "--flash-attn", "auto", "-ngl", "99"},
		},
		{
			name: "embedding",
			launch: llamaServerLaunchConfig{
				modelPath:   "/models/embed.gguf",
				opts:        api.Options{Runner: api.Runner{NumCtx: 512, NumGPU: -1, NumBatch: 256}},
				numParallel: 4,
				embedding:   true,
			},
			want: []string{"--model", "/models/embed.gguf", "--port", "49653", "--host", "127.0.0.1", "--no-webui", "--offline", "-c", "2048", "-np", "4", "--log-verbosity", "4", "--no-log-prefix", "--no-log-timestamps", "--flash-attn", "auto", "--embedding", "-b", "256", "-ub", "256"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, peer, slots, err := localLlamaServerArgs(tt.launch, 49653)
			if err != nil {
				t.Fatal(err)
			}
			if peer != nil || slots != nil {
				t.Fatalf("no cluster devices, got peer %v slots %v", peer, slots)
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("command line changed\n got: %q\nwant: %q", got, tt.want)
			}

			pure := llamaServerArgs(tt.launch)
			for _, flag := range []string{"--port", "--host", "--rpc", "--fit-target", "--device"} {
				if slices.Contains(pure, flag) {
					t.Errorf("llamaServerArgs contains %s: %q", flag, pure)
				}
			}
			// Without cluster devices the local line is the pure one plus port and host.
			local := slices.Concat(pure[:2], []string{"--port", "49653", "--host", "127.0.0.1"}, pure[2:])
			if !slices.Equal(local, tt.want) {
				t.Errorf("llamaServerArgs = %q, want the local line without port and host", pure)
			}
		})
	}
}

func TestLlamaServerRunnerURL(t *testing.T) {
	s := &llamaServerRunner{port: 41234}
	if got, want := s.url("/health"), "http://127.0.0.1:41234/health"; got != want {
		t.Errorf("local url = %q, want %q", got, want)
	}
	s.baseURL = "http://cluster-worker/v1/runners/r1-abc/proxy"
	if got, want := s.url("/completion"), "http://cluster-worker/v1/runners/r1-abc/proxy/completion"; got != want {
		t.Errorf("remote url = %q, want %q", got, want)
	}
}

// Every request to llama-server goes through url, so a runner elsewhere needs
// to change only its base address.
func TestLlamaServerLoopbackAddressFormattedOnce(t *testing.T) {
	src, err := os.ReadFile("llama_server.go")
	if err != nil {
		t.Fatal(err)
	}
	if n := strings.Count(string(src), "127.0.0.1:%d"); n != 1 {
		t.Fatalf("llama_server.go formats 127.0.0.1:%%d %d times, want once inside url", n)
	}
}
