package cluster

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
)

// SelfAssignedNet is the range the system takes an IPv4 address from when
// nothing else gives an interface one. It is never routed, so a source in it
// is on a cable or network plugged straight into this machine.
const SelfAssignedNet = "169.254.0.0/16"

// ErrNoCable says that this machine has no cable with self-assigned
// addresses plugged in.
var ErrNoCable = errors.New("no cable with self-assigned addresses is plugged into this machine")

// SelfAssignedAddrs are this machine's ends of cables that go straight to
// another machine and got their addresses from the system: the self-assigned
// IPv4 addresses (169.254.x.x) of wired interfaces that have a link and no
// other IPv4 address. A USB-C cable between two Macs is such a cable (the
// Macs make it a USB network link whatever the cable, USB 2.0 included); so
// is a Thunderbolt or Ethernet cable nobody gave addresses. Wi-Fi is left
// out: a wireless network without DHCP is no cable. The main Ollama tells
// from it whether to look for a worker with AutoCable; such a worker listens
// on these addresses.
func SelfAssignedAddrs() []string {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil
	}
	var addrs []string
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagRunning == 0 ||
			iface.Flags&(net.FlagLoopback|net.FlagPointToPoint) != 0 || wireless(iface.Name) {
			continue
		}
		ifAddrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		var self []string
		other := false
		for _, a := range ifAddrs {
			ipNet, ok := a.(*net.IPNet)
			if !ok || ipNet.IP.To4() == nil {
				continue
			}
			if ipNet.IP.IsLinkLocalUnicast() {
				self = append(self, ipNet.IP.String())
			} else {
				other = true
			}
		}
		if !other {
			addrs = append(addrs, self...)
		}
	}
	return addrs
}

// selfAssignedAddrs is SelfAssignedAddrs; tests replace it.
var selfAssignedAddrs = SelfAssignedAddrs

var (
	portsMu    sync.Mutex
	portNames  map[string]string // device -> hardware port; nil until networksetup answered
	portsAsked time.Time
)

// hardwarePort is the name macOS gives the hardware port of an interface in
// `networksetup -listallhardwareports` ("Wi-Fi", "Thunderbolt Bridge"), ""
// for an interface it does not list. The answer is kept: the ports of a
// machine do not change. ok is false while macOS does not tell; it is asked
// again every few seconds.
func hardwarePort(name string) (port string, ok bool) {
	portsMu.Lock()
	defer portsMu.Unlock()
	if portNames == nil {
		if time.Since(portsAsked) < 10*time.Second {
			return "", false
		}
		portsAsked = time.Now()
		out, err := exec.Command("/usr/sbin/networksetup", "-listallhardwareports").Output()
		if err != nil {
			return "", false
		}
		portNames = parseHardwarePorts(string(out))
	}
	return portNames[name], true
}

// wireless reports a Wi-Fi interface. macOS names them among its hardware
// ports; Linux marks them in sysfs. While macOS does not tell, every
// interface counts as wireless, so nothing is taken for a cable by mistake.
func wireless(name string) bool {
	if runtime.GOOS != "darwin" {
		for _, mark := range []string{"wireless", "phy80211"} {
			if _, err := os.Stat(filepath.Join("/sys/class/net", name, mark)); err == nil {
				return true
			}
		}
		return false
	}
	port, ok := hardwarePort(name)
	return !ok || port == "Wi-Fi" || port == "AirPort"
}

// thunderboltLink reports an interface that carries IP over Thunderbolt:
// on macOS the Thunderbolt Bridge and the Thunderbolt ports, on Linux the
// interfaces of thunderbolt-net.
func thunderboltLink(name string) bool {
	if runtime.GOOS != "darwin" {
		return strings.HasPrefix(name, "thunderbolt")
	}
	port, _ := hardwarePort(name)
	return strings.HasPrefix(port, "Thunderbolt")
}

// parseHardwarePorts returns the hardware port of every device in the
// output of `networksetup -listallhardwareports`.
func parseHardwarePorts(out string) map[string]string {
	ports := map[string]string{}
	port := ""
	sc := bufio.NewScanner(strings.NewReader(out))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if p, ok := strings.CutPrefix(line, "Hardware Port: "); ok {
			port = p
		} else if dev, ok := strings.CutPrefix(line, "Device: "); ok && port != "" {
			ports[dev] = port
		}
	}
	return ports
}

// cableLookupTimeout bounds the lookup of a worker by name. On a plugged
// cable the answer comes within milliseconds; a name nobody answers to
// would otherwise hold the caller for seconds.
var cableLookupTimeout = 500 * time.Millisecond

// How long a lookup is kept. A found cable is asked again now and then, and
// at once after it failed (ForgetCable). A worker that is not on the cable
// plugged in here is asked for again soon at first, a new cable takes a few
// seconds to get its addresses, and rarely after cableQuickRetries misses:
// the cable then leads to some other machine.
var (
	cableFoundTTL     = 30 * time.Second
	cableRetry        = 5 * time.Second
	cableRetrySlow    = 30 * time.Second
	cableQuickRetries = 3
)

// lookupIP resolves a Bonjour name to IPv4 addresses; tests replace it.
var lookupIP = func(ctx context.Context, host string) ([]net.IP, error) {
	return net.DefaultResolver.LookupIP(ctx, "ip4", host)
}

// cableLookup is what the last lookup of one worker gave, for the
// self-assigned addresses this machine had then.
type cableLookup struct {
	locals []string
	route  *Route
	err    error
	at     time.Time
	misses int // lookups in a row that did not find the worker
}

func (l *cableLookup) fresh(locals []string, now time.Time) bool {
	if l == nil || !slices.Equal(l.locals, locals) {
		return false
	}
	ttl := cableFoundTTL
	switch {
	case l.route != nil:
	case l.misses < cableQuickRetries:
		ttl = cableRetry
	default:
		ttl = cableRetrySlow
	}
	return now.Sub(l.at) < ttl
}

var (
	cableMu      sync.Mutex
	cableLookups = map[string]*cableLookup{} // by Worker.Host
)

// FindCable looks the worker up on a cable with self-assigned addresses
// plugged into this machine: the system resolver answers the Bonjour name of
// the worker with its address on every link they share, the cable among
// them. It returns ErrNoCable when this machine has no such cable. The
// answer is kept for a while, so LoadConfig can ask on every call. Lookups
// run one at a time: callers at the same moment share the one in flight,
// and a lookup for another worker waits for it (cableLookupTimeout at most).
func FindCable(ctx context.Context, w Worker) (*Route, error) {
	locals := selfAssignedAddrs()
	if len(locals) == 0 {
		return nil, ErrNoCable
	}
	if w.Host == "" {
		return nil, fmt.Errorf("the Bonjour name of worker %s is not recorded: run 'ollama cluster add' for it again", w.Label())
	}
	cableMu.Lock()
	defer cableMu.Unlock()
	last := cableLookups[w.Host]
	if !last.fresh(locals, time.Now()) {
		l := &cableLookup{locals: locals}
		l.route, l.err = lookupCable(ctx, w.Host, locals)
		if l.route == nil && ctx.Err() != nil {
			// the caller gave up, which says nothing about the cable
			return nil, l.err
		}
		if l.route == nil && last != nil && slices.Equal(last.locals, locals) {
			l.misses = last.misses + 1
		}
		l.at = time.Now()
		cableLookups[w.Host] = l
		last = l
	}
	if last.route == nil {
		return nil, last.err
	}
	r := *last.route
	return &r, nil
}

// findCable is FindCable; tests replace it.
var findCable = FindCable

// ForgetCable drops what the last lookup of the worker gave, so the next
// FindCable asks again. CheckWorker calls it when the worker does not answer
// on the cable that was found.
func ForgetCable(w Worker) {
	cableMu.Lock()
	defer cableMu.Unlock()
	delete(cableLookups, w.Host)
}

// lookupCable asks the resolver for host and returns its self-assigned
// address as a route from this machine. A Thunderbolt cable is two links at
// once, Thunderbolt and the USB 2.0 pair of the same cable, and the worker
// answers with an address on each: the one reached over Thunderbolt is
// taken, else the first.
func lookupCable(ctx context.Context, host string, locals []string) (*Route, error) {
	ctx, cancel := context.WithTimeout(ctx, cableLookupTimeout)
	defer cancel()
	ips, err := lookupIP(ctx, host)
	var first *Route
	for _, ip := range ips {
		if ip.To4() == nil || !ip.IsLinkLocalUnicast() {
			continue
		}
		addr := ip.String()
		local, thunderbolt := cableLink(addr, locals)
		r := &Route{Kind: RouteDirect, Addr: addr, LocalAddr: local}
		if thunderbolt {
			return r, nil
		}
		if first == nil {
			first = r
		}
	}
	if first != nil {
		return first, nil
	}
	if err != nil {
		return nil, fmt.Errorf("%s is not found on the cable (this machine has %s on it): %w", host, strings.Join(locals, ", "), err)
	}
	return nil, fmt.Errorf("%s has no address on the cable (this machine has %s on it)", host, strings.Join(locals, ", "))
}

// cableLink is the address of this machine on the cable that leads to addr
// and whether that cable is a Thunderbolt link; tests replace it.
var cableLink = func(addr string, locals []string) (local string, thunderbolt bool) {
	local = sourceFor(addr, locals)
	return local, ThunderboltAddr(local)
}

// ThunderboltAddr reports whether local, an address of this machine, is on
// an interface that carries IP over Thunderbolt.
func ThunderboltAddr(local string) bool {
	ifaces, err := net.Interfaces()
	if err != nil {
		return false
	}
	for _, iface := range ifaces {
		ifAddrs, err := iface.Addrs()
		if err != nil {
			continue
		}
		for _, a := range ifAddrs {
			if ipNet, ok := a.(*net.IPNet); ok && ipNet.IP.String() == local {
				return thunderboltLink(iface.Name)
			}
		}
	}
	return false
}

// sourceFor is the address of this machine on the cable that leads to addr:
// the source the system would send from, when it is one of locals.
func sourceFor(addr string, locals []string) string {
	if len(locals) > 1 {
		if c, err := net.Dial("udp4", net.JoinHostPort(addr, "9")); err == nil {
			defer c.Close()
			if a, ok := c.LocalAddr().(*net.UDPAddr); ok && slices.Contains(locals, a.IP.String()) {
				return a.IP.String()
			}
		}
	}
	return locals[0]
}
