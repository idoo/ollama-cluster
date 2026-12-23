package clustercmd

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/ollama/ollama/cluster"
)

// remote runs commands on the worker machine over SSH. Authentication is the
// user's own SSH setup (keys, agent, config); when no key works, `add` copies
// one with ssh-copy-id so the password is typed once.
type remote struct {
	target string // user@host or host
}

func (r remote) host() string {
	if _, h, ok := strings.Cut(r.target, "@"); ok {
		return h
	}
	return r.target
}

func (r remote) user() string {
	if u, _, ok := strings.Cut(r.target, "@"); ok {
		return u
	}
	return ""
}

func sshArgs(target string, batch bool) []string {
	args := []string{"-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15", "-o", "StrictHostKeyChecking=accept-new"}
	if batch {
		args = append(args, "-o", "BatchMode=yes")
	}
	// "--": a target can never be read as an ssh option
	return append(args, "--", target)
}

// run executes a shell script on the worker and returns its stdout.
func (r remote) run(ctx context.Context, script string) (string, error) {
	cmd := exec.CommandContext(ctx, "ssh", append(sshArgs(r.target, true), "sh", "-s")...)
	cmd.Stdin = strings.NewReader(script)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return stdout.String(), errors.New(msg)
	}
	return stdout.String(), nil
}

// runTTY executes a command on the worker with the local terminal attached,
// for steps that ask for the sudo password.
func (r remote) runTTY(ctx context.Context, command string) error {
	cmd := exec.CommandContext(ctx, "ssh", append([]string{"-t"}, append(sshArgs(r.target, false), command)...)...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd.Run()
}

// ensureAccess checks key-based SSH access and, in a terminal, installs the
// user's key on the worker when only a password works.
func (r remote) ensureAccess(ctx context.Context) error {
	if strings.HasPrefix(r.target, "-") {
		return fmt.Errorf("%q is not an SSH target (user@host)", r.target)
	}
	if _, err := r.run(ctx, "true"); err == nil {
		return nil
	} else if !strings.Contains(err.Error(), "Permission denied") {
		return fmt.Errorf("cannot connect to %s over SSH: %v", r.target, err)
	}

	if !interactive() {
		return fmt.Errorf("SSH to %s needs a password; run 'ssh-copy-id %s' once and try again", r.target, r.target)
	}
	fmt.Printf("  %s accepts only a password. Copying your SSH key there (asked once).\n", r.host())
	cmd := exec.CommandContext(ctx, "ssh-copy-id", r.target)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("ssh-copy-id %s: %w", r.target, err)
	}
	_, err := r.run(ctx, "true")
	return err
}

// pipeTo streams the output of a local command into a command on the worker,
// e.g. `docker save | ssh worker docker load`.
func (r remote) pipeTo(ctx context.Context, local *exec.Cmd, remoteCmd string) error {
	ssh := exec.CommandContext(ctx, "ssh", append(sshArgs(r.target, true), remoteCmd)...)
	pipe, err := local.StdoutPipe()
	if err != nil {
		return err
	}
	ssh.Stdin = pipe
	var lstderr, rstderr bytes.Buffer
	local.Stderr = &lstderr
	ssh.Stderr = &rstderr
	ssh.Stdout = &rstderr

	if err := ssh.Start(); err != nil {
		return err
	}
	if err := local.Run(); err != nil {
		_ = ssh.Wait()
		return fmt.Errorf("%s: %v %s", local.Path, err, strings.TrimSpace(lstderr.String()))
	}
	if err := ssh.Wait(); err != nil {
		return fmt.Errorf("%s on %s: %v %s", remoteCmd, r.host(), err, strings.TrimSpace(rstderr.String()))
	}
	return nil
}

// netIf is a network interface with an IPv4 address.
type netIf struct {
	Name    string
	Addr    net.IP
	Net     *net.IPNet
	RDMADev string // e.g. rocep1s0f0 (Linux) or rdma_en2 (macOS) when the interface supports RDMA

	// Port is the kind of port: portThunderbolt for a Thunderbolt/USB4
	// network port (macOS "Thunderbolt N", Linux thunderbolt-net),
	// portBridge for the macOS Thunderbolt Bridge (bridge0), empty otherwise.
	Port string
}

const (
	portThunderbolt = "thunderbolt"
	portBridge      = "bridge"
)

// localLinkInterfaces lists this machine's IPv4 interfaces with the same
// classification the worker script prints: the RDMA device (ConnectX on a
// DGX Spark, rdma_enX over Thunderbolt 5 on a Mac) and the port kind.
func localLinkInterfaces() []netIf {
	ifaces, err := net.Interfaces()
	if err != nil {
		return nil
	}
	var ports map[string]string
	var active map[string]bool
	if runtime.GOOS == "darwin" {
		out, _ := exec.Command("networksetup", "-listallhardwareports").Output()
		ports = parseHardwarePorts(string(out))
		out, _ = exec.Command("ibv_devinfo").Output()
		active = parseActiveRDMA(string(out))
	}
	var out []netIf
	for _, iface := range ifaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 || (runtime.GOOS == "darwin" && skipIface(iface.Name)) {
			continue
		}
		dev, port := "", ""
		if runtime.GOOS == "darwin" {
			port = ports[iface.Name]
			if active["rdma_"+iface.Name] {
				dev = "rdma_" + iface.Name
			}
		} else {
			dev = rdmaDevice(iface.Name)
			port = linuxPort(iface.Name)
		}
		addrs, _ := iface.Addrs()
		for _, a := range addrs {
			ip, ipnet, err := net.ParseCIDR(a.String())
			if err != nil || ip.To4() == nil {
				continue
			}
			out = append(out, netIf{Name: iface.Name, Addr: ip, Net: ipnet, RDMADev: dev, Port: port})
		}
	}
	return out
}

// localAddrHasRDMA reports whether the interface holding addr on this
// machine has an RDMA device. An address not found here (another network
// namespace, a changed address) counts as RDMA-capable, so the RDMA checks
// still run.
func localAddrHasRDMA(addr string) bool {
	for _, i := range localLinkInterfaces() {
		if i.Addr.String() == addr {
			return i.RDMADev != ""
		}
	}
	return true
}

// skipIface drops macOS tunnels and Wi-Fi peer links (AirDrop, VPN, the
// Apple Neural/USB private links); they never carry the cluster.
func skipIface(name string) bool {
	for _, p := range []string{"utun", "awdl", "llw", "anpi", "ap", "gif", "stf"} {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

func rdmaDevice(iface string) string {
	entries, err := os.ReadDir(filepath.Join("/sys/class/net", iface, "device", "infiniband"))
	if err != nil || len(entries) == 0 {
		return ""
	}
	return entries[0].Name()
}

// linuxPort reports a Thunderbolt/USB4 network port (thunderbolt-net).
func linuxPort(iface string) string {
	drv, _ := os.Readlink(filepath.Join("/sys/class/net", iface, "device", "driver"))
	if strings.HasPrefix(iface, "thunderbolt") || filepath.Base(drv) == "thunderbolt-net" {
		return portThunderbolt
	}
	return ""
}

// parseHardwarePorts maps macOS devices to port kinds from
// `networksetup -listallhardwareports`: "Thunderbolt N" is a Thunderbolt
// port, "Thunderbolt Bridge" (bridge0) bonds them.
func parseHardwarePorts(out string) map[string]string {
	ports := map[string]string{}
	var name string
	sc := bufio.NewScanner(strings.NewReader(out))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if v, ok := strings.CutPrefix(line, "Hardware Port: "); ok {
			name = v
		} else if dev, ok := strings.CutPrefix(line, "Device: "); ok {
			switch {
			case name == "Thunderbolt Bridge":
				ports[dev] = portBridge
			case strings.HasPrefix(name, "Thunderbolt"):
				ports[dev] = portThunderbolt
			}
		}
	}
	if _, ok := ports["bridge0"]; !ok {
		ports["bridge0"] = portBridge
	}
	return ports
}

// parseActiveRDMA lists the RDMA devices of `ibv_devinfo` with an active
// port, i.e. a Thunderbolt 5 cable is plugged and rdma_ctl is enabled.
func parseActiveRDMA(out string) map[string]bool {
	active := map[string]bool{}
	var dev string
	sc := bufio.NewScanner(strings.NewReader(out))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		switch {
		case len(f) >= 2 && f[0] == "hca_id:":
			dev = f[1]
		case len(f) >= 2 && f[0] == "state:" && strings.HasPrefix(f[1], "PORT_ACTIVE"):
			active[dev] = true
		}
	}
	return active
}

// remoteInterfacesScript prints "name addr/prefix rdma-device port" per IPv4
// address on the worker, "-" for no RDMA device or plain port. On macOS the
// netmask is hex (0xffffff00) and is turned into a prefix length.
const remoteInterfacesScript = `
if [ "$(uname -s)" = Darwin ]; then
  ports=$(networksetup -listallhardwareports 2>/dev/null | awk '/^Hardware Port:/{sub(/^Hardware Port: /,""); p=$0} /^Device:/{print $2 " " p}')
  for name in $(ifconfig -lu); do
    case $name in lo*|utun*|awdl*|llw*|anpi*|ap*|gif*|stf*) continue ;; esac
    hw=$(echo "$ports" | awk -v n="$name" '$1==n{sub(/^[^ ]* /,""); print; exit}')
    case "$hw" in
      "Thunderbolt Bridge") port=bridge ;;
      Thunderbolt*) port=thunderbolt ;;
      *) port=- ;;
    esac
    [ "$name" = bridge0 ] && port=bridge
    dev=-
    ibv_devinfo -d "rdma_$name" 2>/dev/null | grep -q PORT_ACTIVE && dev="rdma_$name"
    ifconfig "$name" | awk -v n="$name" -v d="$dev" -v p="$port" '$1=="inet"{
      m=tolower($4); sub(/^0x/,"",m); bits=0
      for(i=1;i<=length(m);i++){c=index("0123456789abcdef",substr(m,i,1))-1; while(c>0){bits+=c%2; c=int(c/2)}}
      print n, $2 "/" bits, d, p}'
  done
else
  ip -o -4 addr show up 2>/dev/null | while read -r idx name fam addr rest; do
    dev=$(ls /sys/class/net/"$name"/device/infiniband 2>/dev/null | head -1)
    port=-
    case $name in thunderbolt*) port=thunderbolt ;; esac
    [ "$(basename "$(readlink /sys/class/net/"$name"/device/driver 2>/dev/null)")" = thunderbolt-net ] && port=thunderbolt
    echo "$name $addr ${dev:--} $port"
  done
fi
`

func parseRemoteInterfaces(out string) []netIf {
	var ifs []netIf
	scanner := bufio.NewScanner(strings.NewReader(out))
	for scanner.Scan() {
		f := strings.Fields(scanner.Text())
		if len(f) < 3 {
			continue
		}
		ip, ipnet, err := net.ParseCIDR(f[1])
		if err != nil {
			continue
		}
		n := netIf{Name: f[0], Addr: ip, Net: ipnet}
		if f[2] != "-" {
			n.RDMADev = f[2]
		}
		if len(f) > 3 && f[3] != "-" {
			n.Port = f[3]
		}
		ifs = append(ifs, n)
	}
	return ifs
}

// linkPair is one link between this machine and the worker.
type linkPair struct {
	Local  netIf
	Remote netIf
	Kind   string // cluster.RouteRDMA, cluster.RouteDirect or cluster.RouteLAN
}

// Route is the link as the configuration records it.
func (p linkPair) Route() cluster.Route {
	return cluster.Route{Kind: p.Kind, Addr: p.Remote.Addr.String(), LocalAddr: p.Local.Addr.String()}
}

// Describe names the link for messages, e.g. "RDMA rocep1s0f0 <-> rocep1s0f0",
// "Thunderbolt/USB4 cable, TCP" or "local network".
func (p linkPair) Describe() string {
	switch p.Kind {
	case cluster.RouteRDMA:
		return "RDMA " + p.Local.RDMADev + " <-> " + p.Remote.RDMADev
	case cluster.RouteDirect:
		return "Thunderbolt/USB4 cable, TCP"
	}
	return "local network"
}

// selfAssigned reports a 169.254 address: the system picks it when nothing
// else gives the port one, and picks another after a reboot.
func selfAssigned(ip net.IP) bool {
	return ip.IsLinkLocalUnicast()
}

// linkAdvice returns one sentence on how to make the link better or stable,
// or "" when there is nothing to change. rdma says that RDMA over
// Thunderbolt is enabled on both ends: only then is the bridge in the way.
func linkAdvice(p linkPair, rdma bool) string {
	if p.Kind == cluster.RouteLAN {
		return ""
	}
	if selfAssigned(p.Local.Addr) || selfAssigned(p.Remote.Addr) {
		return "the 169.254 address of the cable is self-assigned and changes after a reboot: set a fixed address on both ends"
	}
	if rdma && (p.Local.Port == portBridge || p.Remote.Port == portBridge) {
		return "the cable runs over Thunderbolt Bridge, which is TCP only: RDMA (Thunderbolt 5) needs a static address on the Thunderbolt port itself ('Thunderbolt N', enX) and Thunderbolt Bridge inactive"
	}
	return ""
}

// cableRank orders cable pairs, lower is better: RDMA, then a cable with
// fixed addresses, then one on self-assigned addresses, which works now but
// not after a reboot.
func cableRank(p linkPair) int {
	switch {
	case p.Kind == cluster.RouteRDMA:
		return 0
	case selfAssigned(p.Local.Addr) || selfAssigned(p.Remote.Addr):
		return 2
	}
	return 1
}

// findLinks matches local and remote interfaces on the same subnet and
// returns the links to use, best first: at most one cable (RDMA on both
// ends, else Thunderbolt/USB4 ports on both ends, TCP) and, with allowLAN,
// at most one shared LAN subnet. wantAddr selects the remote address: the
// cable with that address, else the LAN with it, and nothing else.
func findLinks(local, remote []netIf, wantAddr string, allowLAN bool) []linkPair {
	var cable, lan *linkPair
	for _, r := range remote {
		if wantAddr != "" && r.Addr.String() != wantAddr {
			continue
		}
		for _, l := range local {
			if !l.Net.Contains(r.Addr) || l.Addr.Equal(r.Addr) {
				continue
			}
			p := linkPair{Local: l, Remote: r}
			switch {
			case l.RDMADev != "" && r.RDMADev != "":
				p.Kind = cluster.RouteRDMA
			case l.Port != "" && r.Port != "":
				p.Kind = cluster.RouteDirect
			default:
				p.Kind = cluster.RouteLAN
				if lan == nil {
					lan = &p
				}
				continue
			}
			if cable == nil || cableRank(p) < cableRank(*cable) {
				cable = &p
			}
		}
	}
	var links []linkPair
	if cable != nil {
		links = append(links, *cable)
		if wantAddr != "" {
			return links
		}
	}
	if lan != nil && allowLAN {
		links = append(links, *lan)
	}
	return links
}

// ping runs the system ping once. The timeout flag differs: Linux -W is
// seconds, macOS -W is milliseconds and -t is the deadline. On macOS it is
// under Local Network privacy like any other program started from an app
// without that permission.
func ping(ctx context.Context, addr string) error {
	args := []string{"-c", "1", "-W", "2", addr}
	if runtime.GOOS == "darwin" {
		args = []string{"-c", "1", "-t", "2", addr}
	}
	return exec.CommandContext(ctx, "ping", args...).Run()
}

// pingWait pings until the address answers or the time is up. Creating or
// changing a network service makes macOS apply its network configuration
// again, and the packets of the next seconds can get lost; the first one
// after a quiet time on Wi-Fi too.
func pingWait(ctx context.Context, addr string, wait time.Duration) error {
	deadline := time.Now().Add(wait)
	for {
		err := ping(ctx, addr)
		if err == nil || time.Now().After(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Second):
		}
	}
}
