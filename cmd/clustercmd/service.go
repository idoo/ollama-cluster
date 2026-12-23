package clustercmd

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/cluster"
)

const launchdLabel = "com.ollama.cluster-worker"

// installNativeWorker copies an Ollama build for the worker's system to
// ~/.ollama-cluster/worker and runs `ollama cluster worker` there as a
// service. pkg is a build for the worker's system (a directory or .tgz with
// bin/ollama and lib/ollama) when it differs from this machine; empty means
// this machine's own build (or the cluster image when Ollama runs in Docker).
// facts may be nil (upgrade).
func installNativeWorker(ctx context.Context, rm remote, m *mainOllama, image string, w cluster.Worker, cache bool, pkg string, facts *hostFacts) error {
	osName := w.System()
	if osName == "darwin" && facts != nil && !facts.GUISession {
		// a LaunchAgent starts only in a login session
		return fmt.Errorf("log in on %s once or turn on automatic login (System Settings > Users & Groups)", w.Label())
	}

	pl, err := workerPayload(ctx, m, image, w, pkg)
	if err != nil {
		return err
	}
	defer pl.cleanup()

	dir := "$HOME/.ollama-cluster/worker"
	if osName == "darwin" {
		// stop the old worker before its files go away under it
		_, _ = rm.run(ctx, launchdStopScript())
	}
	step("Copying Ollama with its llama.cpp libraries to %s:%s", w.Label(), "~/.ollama-cluster/worker")
	if err := rm.pipeTo(ctx, pl.cmd, "rm -rf "+dir+".new && mkdir -p "+dir+".new && "+pl.untar+" -C "+dir+".new && rm -rf "+dir+" && mv "+dir+".new "+dir); err != nil {
		return err
	}

	rel := "bin/ollama"
	libRel := "lib/ollama"
	if pl.image {
		rel, libRel = "usr/bin/ollama", "usr/lib/ollama"
	}
	args := workerArgs(w, cache)

	if osName == "darwin" {
		home, err := rm.run(ctx, `printf %s "$HOME"`)
		if err != nil || home == "" {
			return fmt.Errorf("reading $HOME on %s: %v", w.Label(), err)
		}
		root := home + "/.ollama-cluster/worker"
		bin := root + "/" + rel
		plist := launchdPlist(bin, args, home+"/.ollama-cluster/worker.log")
		script := fmt.Sprintf(`set -e
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$HOME/Library/LaunchAgents/%[1]s.plist" <<'PLIST'
%[2]sPLIST
launchctl bootstrap gui/$(id -u) "$HOME/Library/LaunchAgents/%[1]s.plist"
`, launchdLabel, plist)
		if _, err := rm.run(ctx, launchdStopScript()+"\n"+script); err != nil {
			return fmt.Errorf("starting the worker LaunchAgent: %w", err)
		}
		ensureAppFirewall(ctx, &rm, w.Label(), "darwin", []string{bin, root + "/" + libRel + "/ggml-rpc-server"})
		return nil
	}

	bin := dir + "/" + rel
	unit := fmt.Sprintf(`[Unit]
Description=Ollama cluster worker
After=network-online.target

[Service]
ExecStart=%s %s
Restart=always
RestartSec=3
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
`, strings.ReplaceAll(bin, "$HOME", "%h"), strings.Join(args, " "))

	script := fmt.Sprintf(`docker rm -f `+workerContainer+` >/dev/null 2>&1
set -e
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/ollama-cluster-worker.service" <<'UNIT'
%sUNIT
systemctl --user daemon-reload
systemctl --user enable ollama-cluster-worker.service >/dev/null 2>&1
systemctl --user restart ollama-cluster-worker.service
loginctl show-user "$(id -un)" -p Linger 2>/dev/null
`, unit)
	out, err := rm.run(ctx, script)
	if err != nil {
		return fmt.Errorf("starting the worker service: %w", err)
	}
	if !strings.Contains(out, "Linger=yes") {
		fmt.Printf("  The worker runs as a user service. To start it at boot without logging in, run once on %s:\n    sudo loginctl enable-linger %s\n", w.Label(), rm.user())
		if interactive() && confirm("  Run it now (asks for the sudo password on the worker)?", true) {
			_ = rm.runTTY(ctx, "sudo loginctl enable-linger $(id -un)")
		}
	}
	return nil
}

// payload is the worker's Ollama as a stream: cmd writes it, untar unpacks
// it on the worker, image marks the image layout (usr/bin, usr/lib).
type payload struct {
	cmd     *exec.Cmd
	untar   string
	image   bool
	cleanup func()
}

// workerPayload picks the Ollama build the worker gets (see installNativeWorker).
func workerPayload(ctx context.Context, m *mainOllama, image string, w cluster.Worker, pkg string) (*payload, error) {
	nop := func() {}
	tarOf := func(cmd *exec.Cmd, untar string, img bool, cleanup func()) (*payload, error) {
		return &payload{cmd, untar, img, cleanup}, nil
	}
	osName := w.System()

	if pkg != "" {
		st, err := os.Stat(pkg)
		if err != nil {
			return nil, fmt.Errorf("--package: %w", err)
		}
		if st.IsDir() {
			if err := checkPayloadDir(pkg, osName); err != nil {
				return nil, err
			}
			return tarOf(exec.CommandContext(ctx, "tar", "c", "-C", pkg, "bin/ollama", "lib/ollama"), "tar x", false, nop)
		}
		got, err := tgzBinaryOS(pkg)
		if err != nil {
			return nil, err
		}
		if got != osName {
			return nil, fmt.Errorf("%s: bin/ollama is built for %s, %s runs %s", pkg, got, w.Label(), osName)
		}
		return tarOf(exec.CommandContext(ctx, "cat", pkg), "tar xz", false, nop)
	}

	if m != nil && m.container != nil {
		if osName != "linux" {
			return nil, payloadMismatch(w, "linux", w.Arch)
		}
		// from the cluster image, not the running container: during 'add' the
		// container may still run an image without the worker
		return tarOf(exec.CommandContext(ctx, "docker", "run", "--rm", "--entrypoint", "tar", image, "c", "-C", "/", "usr/bin/ollama", "usr/lib/ollama"), "tar x", true, nop)
	}

	if err := payloadMismatch(w, runtime.GOOS, runtime.GOARCH); err != nil {
		return nil, err
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil {
		exe = resolved
	}
	exeDir := filepath.Dir(exe)
	if filepath.Base(exeDir) == "bin" && isDir(filepath.Join(exeDir, "..", "lib", "ollama")) {
		return tarOf(exec.CommandContext(ctx, "tar", "c", "-C", filepath.Dir(exeDir), "bin/ollama", "lib/ollama"), "tar x", false, nop)
	}

	// lib/ollama next to the binary (dist output) or the flat macOS layout
	// with the helpers beside it: stage the <root>/bin, <root>/lib layout with
	// symlinks and let tar follow them.
	lib := filepath.Join(exeDir, "lib", "ollama")
	if !isDir(lib) {
		if runtime.GOOS != "darwin" {
			return nil, fmt.Errorf("cannot find the llama.cpp libraries of %s (expected <root>/bin/ollama and <root>/lib/ollama)", exe)
		}
		lib = exeDir
	}
	stage, err := os.MkdirTemp("", "ollama-cluster-payload")
	if err != nil {
		return nil, err
	}
	cleanup := func() { os.RemoveAll(stage) }
	if err := errors.Join(
		os.MkdirAll(filepath.Join(stage, "bin"), 0o755),
		os.MkdirAll(filepath.Join(stage, "lib"), 0o755),
		os.Symlink(exe, filepath.Join(stage, "bin", "ollama")),
		os.Symlink(lib, filepath.Join(stage, "lib", "ollama")),
	); err != nil {
		cleanup()
		return nil, err
	}
	return tarOf(exec.CommandContext(ctx, "tar", "c", "-h", "-C", stage, "bin/ollama", "lib/ollama"), "tar x", false, cleanup)
}

// payloadMismatch says why this build cannot run on the worker, or nil.
// An empty worker arch is not checked.
func payloadMismatch(w cluster.Worker, goos, goarch string) error {
	if w.System() == goos && (w.Arch == "" || w.Arch == goarch) {
		return nil
	}
	arch := w.Arch
	if arch == "" {
		arch = "?"
	}
	return fmt.Errorf("%s runs %s/%s, this Ollama is %s/%s: build Ollama for it (scripts/build_cluster_%s.sh) and pass --package <dir|tgz>", w.Label(), w.System(), arch, goos, goarch, w.System())
}

func isDir(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

// checkPayloadDir checks that dir holds bin/ollama for osName and lib/ollama.
func checkPayloadDir(dir, osName string) error {
	bin := filepath.Join(dir, "bin", "ollama")
	f, err := os.Open(bin)
	if err != nil {
		return fmt.Errorf("--package %s: %w (expected bin/ollama and lib/ollama)", dir, err)
	}
	defer f.Close()
	got, err := binaryOS(f)
	if err != nil {
		return fmt.Errorf("%s: %w", bin, err)
	}
	if got != osName {
		return fmt.Errorf("%s is built for %s, the worker runs %s", bin, got, osName)
	}
	if !isDir(filepath.Join(dir, "lib", "ollama")) {
		return fmt.Errorf("--package %s has no lib/ollama", dir)
	}
	return nil
}

// tgzBinaryOS reads the system of bin/ollama inside a .tgz package.
func tgzBinaryOS(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return "", fmt.Errorf("%s: not a .tgz: %w", path, err)
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return "", fmt.Errorf("%s has no bin/ollama (expected bin/ollama and lib/ollama at the top)", path)
		}
		if err != nil {
			return "", fmt.Errorf("%s: %w", path, err)
		}
		if strings.TrimPrefix(h.Name, "./") == "bin/ollama" {
			got, err := binaryOS(tr)
			if err != nil {
				return "", fmt.Errorf("%s: bin/ollama: %w", path, err)
			}
			return got, nil
		}
	}
}

// binaryOS tells a Linux (ELF) from a macOS (Mach-O) executable by its magic.
func binaryOS(r io.Reader) (string, error) {
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return "", fmt.Errorf("not an executable: %w", err)
	}
	switch {
	case bytes.Equal(magic[:], []byte{0x7f, 'E', 'L', 'F'}):
		return "linux", nil
	case bytes.Equal(magic[:], []byte{0xcf, 0xfa, 0xed, 0xfe}), // 64-bit, little endian
		bytes.Equal(magic[:], []byte{0xce, 0xfa, 0xed, 0xfe}),
		bytes.Equal(magic[:], []byte{0xfe, 0xed, 0xfa, 0xcf}),
		bytes.Equal(magic[:], []byte{0xfe, 0xed, 0xfa, 0xce}),
		bytes.Equal(magic[:], []byte{0xca, 0xfe, 0xba, 0xbe}): // universal
		return "darwin", nil
	}
	return "", fmt.Errorf("neither ELF nor Mach-O (magic % x)", magic)
}

// launchdPlist is the LaunchAgent of the worker. launchd needs absolute
// paths; it restarts the worker when it exits and logs to logPath.
func launchdPlist(bin string, args []string, logPath string) string {
	var b strings.Builder
	esc := func(s string) string {
		var e bytes.Buffer
		_ = xml.EscapeText(&e, []byte(s))
		return e.String()
	}
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>` + launchdLabel + `</string>
	<key>ProgramArguments</key>
	<array>
`)
	for _, a := range append([]string{bin}, args...) {
		b.WriteString("\t\t<string>" + esc(a) + "</string>\n")
	}
	b.WriteString(`	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>ThrottleInterval</key>
	<integer>3</integer>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>StandardOutPath</key>
	<string>` + esc(logPath) + `</string>
	<key>StandardErrorPath</key>
	<string>` + esc(logPath) + `</string>
</dict>
</plist>
`)
	return b.String()
}

// launchdStopScript unloads the worker LaunchAgent and waits until launchd
// has let it go, so a bootstrap right after does not fail.
func launchdStopScript() string {
	return `launchctl bootout gui/$(id -u)/` + launchdLabel + ` >/dev/null 2>&1
for i in 1 2 3 4 5; do launchctl print gui/$(id -u)/` + launchdLabel + ` >/dev/null 2>&1 || break; sleep 1; done
true`
}

// stopNativeWorkerScript stops and removes a native worker on a machine
// running osName ("linux" or "darwin"); it does nothing when there is none.
func stopNativeWorkerScript(osName string) string {
	if osName == "darwin" {
		return launchdStopScript() + `
rm -f "$HOME/Library/LaunchAgents/` + launchdLabel + `.plist"
rm -rf "$HOME/.ollama-cluster/worker"`
	}
	return `if [ -f "$HOME/.config/systemd/user/ollama-cluster-worker.service" ]; then
  systemctl --user disable --now ollama-cluster-worker.service >/dev/null 2>&1
  rm -f "$HOME/.config/systemd/user/ollama-cluster-worker.service"
  systemctl --user daemon-reload
  rm -rf "$HOME/.ollama-cluster/worker"
fi`
}

// workerLogHint is the command, run on the worker, that shows its log.
func workerLogHint(w cluster.Worker) string {
	switch {
	case w.Mode == "docker":
		return "docker logs " + workerContainer
	case w.System() == "darwin":
		return "tail -50 ~/.ollama-cluster/worker.log"
	}
	return "journalctl --user -u ollama-cluster-worker"
}
