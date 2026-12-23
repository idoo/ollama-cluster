package cluster

import (
	"fmt"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
)

// The worker fields end up in SSH command lines, shell scripts and systemd
// units on the worker, so they are held to plain forms: IP literals, a
// user@host target, simple names. The config can be written through the API,
// so this is checked on every save and before any command uses it.
var (
	sshTarget = regexp.MustCompile(`^[A-Za-z0-9._][A-Za-z0-9._-]*@[A-Za-z0-9.:_-]+$`)
	plainName = regexp.MustCompile(`^[A-Za-z0-9._-]*$`)
	imageRef  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/:@-]*$`)
	hostLabel = regexp.MustCompile(`^[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?$`)
)

// Validate checks that the worker fields are safe to use in commands.
func (w Worker) Validate() error {
	label := w.Name
	if label == "" {
		label = w.Addr
	}
	if !plainName.MatchString(w.Name) {
		return fmt.Errorf("worker %q: the name may contain only letters, digits, '.', '_' and '-'", label)
	}
	if w.SSH != "" && !sshTarget.MatchString(w.SSH) {
		return fmt.Errorf("worker %s: ssh must be user@host, got %q", label, w.SSH)
	}
	if ip := net.ParseIP(w.Addr); ip == nil || ip.IsUnspecified() || ip.IsMulticast() {
		return fmt.Errorf("worker %s: addr must be the IP address of the worker, got %q", label, w.Addr)
	}
	if w.LocalAddr != "" && net.ParseIP(w.LocalAddr) == nil {
		return fmt.Errorf("worker %s: local_addr must be an IP address, got %q", label, w.LocalAddr)
	}
	switch w.Kind {
	case "", RouteRDMA, RouteDirect, RouteLAN:
	default:
		return fmt.Errorf("worker %s: link must be %s, %s or %s, got %q", label, RouteRDMA, RouteDirect, RouteLAN, w.Kind)
	}
	if w.LAN != nil {
		ip := net.ParseIP(w.LAN.Addr)
		if ip == nil || ip.IsUnspecified() || ip.IsMulticast() {
			return fmt.Errorf("worker %s: lan addr must be the IP address of the worker on the local network, got %q", label, w.LAN.Addr)
		}
		if ip.Equal(net.ParseIP(w.Addr)) {
			return fmt.Errorf("worker %s: lan addr must differ from addr %s", label, w.Addr)
		}
		if w.LAN.LocalAddr != "" && net.ParseIP(w.LAN.LocalAddr) == nil {
			return fmt.Errorf("worker %s: lan local_addr must be an IP address, got %q", label, w.LAN.LocalAddr)
		}
	}
	// Host is resolved on every LoadConfig and without it a worker with
	// AutoCable is never found on its cable.
	if (w.AutoCable || w.Host != "") && !plainHost(w.Host) {
		return fmt.Errorf("worker %s: host must be the Bonjour name of the worker, e.g. air.local, got %q: run 'ollama cluster add' for it again", label, w.Host)
	}
	for _, p := range []int{w.RPCPort, w.StatusPort} {
		if p < 0 || p > 65535 {
			return fmt.Errorf("worker %s: port %d is out of range", label, p)
		}
	}
	if w.MaxSlots < 0 || w.MaxSlots > MaxSlotLimit {
		return fmt.Errorf("worker %s: max_slots must be between 1 and %d, got %d", label, MaxSlotLimit, w.MaxSlots)
	}
	if w.SlotIdle < 0 {
		return fmt.Errorf("worker %s: slot_idle must not be negative, got %d", label, w.SlotIdle)
	}
	switch w.Mode {
	case "", "docker", "native":
	default:
		return fmt.Errorf("worker %s: mode must be docker or native, got %q", label, w.Mode)
	}
	if w.Image != "" && !imageRef.MatchString(w.Image) {
		return fmt.Errorf("worker %s: %q is not a Docker image name", label, w.Image)
	}
	switch w.OS {
	case "", "linux", "darwin":
	default:
		return fmt.Errorf("worker %s: os must be linux or darwin, got %q", label, w.OS)
	}
	switch w.Arch {
	case "", "amd64", "arm64":
	default:
		return fmt.Errorf("worker %s: arch must be amd64 or arm64, got %q", label, w.Arch)
	}
	return nil
}

// plainHost reports whether host is a host name of letters, digits, '-' and
// '.', e.g. "air.local".
func plainHost(host string) bool {
	if host == "" || len(host) > 253 {
		return false
	}
	for _, l := range strings.Split(host, ".") {
		if !hostLabel.MatchString(l) {
			return false
		}
	}
	return true
}

// A location is mounted into the Ollama container read-write (or read by a
// native Ollama), so system directories are refused: the trees with
// everything below them, the roots themselves.
func systemTrees(goos, home string) []string {
	if goos == "darwin" {
		// /etc and /var are listed as well as their /private targets: the
		// last part of a path may be a symlink out of them (docker.sock)
		trees := []string{"/System", "/Library", "/Applications", "/private/etc", "/private/var", "/etc", "/var", "/cores", "/opt/homebrew",
			"/bin", "/sbin", "/usr", "/dev"}
		if home != "" {
			trees = append(trees, filepath.Join(home, "Library"))
		}
		return trees
	}
	return []string{"/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/root/.ssh", "/sbin", "/sys", "/usr", "/var/lib/docker", "/var/run"}
}

func systemRoots(goos string) []string {
	if goos == "darwin" {
		return []string{"/", "/Users", "/Volumes", "/private"}
	}
	return []string{"/", "/home", "/root", "/run", "/var", "/var/lib"}
}

// isSystemDir reports whether path is a system directory. On a Mac /etc,
// /var and /tmp are symlinks into /private, so the path is also checked with
// symlinks resolved in its deepest existing parent.
func isSystemDir(path, goos, home string) bool {
	trees, roots := systemTrees(goos, home), systemRoots(goos)
	hit := func(p string) bool {
		return slices.Contains(roots, p) || slices.ContainsFunc(trees, func(d string) bool { return p == d || strings.HasPrefix(p, d+"/") })
	}
	return hit(path) || hit(resolveExisting(path))
}

// resolveExisting resolves symlinks in the deepest existing parent of path
// and appends the rest unchanged.
func resolveExisting(path string) string {
	rest := ""
	for dir := path; ; dir = filepath.Dir(dir) {
		if real, err := filepath.EvalSymlinks(dir); err == nil {
			return filepath.Join(real, rest)
		}
		if dir == filepath.Dir(dir) {
			return path
		}
		rest = filepath.Join(filepath.Base(dir), rest)
	}
}

// validateLocations checks that locations are absolute, clean paths that can
// be mounted into a container.
func validateLocations(locs []Location) error {
	home, _ := os.UserHomeDir()
	for _, l := range locs {
		if !filepath.IsAbs(l.Path) || filepath.Clean(l.Path) != l.Path || strings.ContainsAny(l.Path, ":,\n") {
			return fmt.Errorf("location %q must be an absolute path without '..', ':', ',' or a trailing '/'", l.Path)
		}
		if isSystemDir(l.Path, runtime.GOOS, home) {
			return fmt.Errorf("location %q is a system directory", l.Path)
		}
	}
	return nil
}
