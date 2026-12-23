package clustercmd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"os/exec"
	"strings"

	"github.com/ollama/ollama/cluster"
)

// scriptRunner runs a POSIX sh script on one machine and returns its stdout;
// the error carries what the script printed on stderr. (remote).run runs on
// the worker, localRunner on this machine.
type scriptRunner func(ctx context.Context, script string) (string, error)

// localRunner runs the sh script on this machine.
func localRunner(ctx context.Context, script string) (string, error) {
	cmd := exec.CommandContext(ctx, "sh", "-s")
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

// cablePlan holds the fixed addresses of the cable between two Macs: this
// machine, the worker and the dotted netmask.
type cablePlan struct{ Local, Remote, Mask string }

// planCable picks fixed addresses for the Thunderbolt cable between this Mac
// and the worker, so the cable keeps its addresses across reboots instead of
// the self-assigned 169.254 ones. It returns false unless both machines are
// Macs with a Thunderbolt Bridge port. A subnet already given to the service
// on this machine is kept, so every worker on its cables shares it.
func planCable(local, remote *hostFacts, workers []cluster.Worker) (cablePlan, bool) {
	if local == nil || remote == nil || local.OS != "darwin" || remote.OS != "darwin" || !local.TBBridge || !remote.TBBridge {
		return cablePlan{}, false
	}
	mask := net.CIDRMask(24, 32)
	var subnet *net.IPNet
	localIP := net.ParseIP(local.CableAddr).To4()
	if localIP != nil {
		subnet = &net.IPNet{IP: localIP.Mask(mask), Mask: mask}
	} else {
		for third := 48; third <= 63 && subnet == nil; third++ {
			c := &net.IPNet{IP: net.IPv4(10, 100, byte(third), 0).To4(), Mask: mask}
			if !subnetUsed(c, local.Interfaces) && !subnetUsed(c, remote.Interfaces) {
				subnet = c
			}
		}
		if subnet == nil {
			return cablePlan{}, false
		}
		localIP = hostIn(subnet, 1)
	}

	taken := map[string]bool{localIP.String(): true}
	for _, w := range workers {
		taken[w.Addr] = true
		if w.LAN != nil {
			taken[w.LAN.Addr] = true
		}
	}
	remoteIP := net.ParseIP(remote.CableAddr).To4()
	if remoteIP == nil || !subnet.Contains(remoteIP) || remoteIP.Equal(localIP) {
		remoteIP = nil
		for host := 2; host < 255; host++ {
			if ip := hostIn(subnet, byte(host)); !taken[ip.String()] {
				remoteIP = ip
				break
			}
		}
		if remoteIP == nil {
			return cablePlan{}, false
		}
	}
	return cablePlan{Local: localIP.String(), Remote: remoteIP.String(), Mask: net.IP(mask).String()}, true
}

// subnetUsed reports whether the subnet overlaps a network of the interfaces.
func subnetUsed(subnet *net.IPNet, ifs []netIf) bool {
	for _, i := range ifs {
		if subnet.Contains(i.Addr) || (i.Net != nil && i.Net.Contains(subnet.IP)) {
			return true
		}
	}
	return false
}

// hostIn returns host number n of a /24.
func hostIn(subnet *net.IPNet, n byte) net.IP {
	ip := make(net.IP, 4)
	copy(ip, subnet.IP.To4())
	ip[3] = n
	return ip
}

// pair is the planned cable as the link between the two Thunderbolt Bridge
// ports.
func (p cablePlan) pair() linkPair {
	side := func(addr string) netIf {
		ip := net.ParseIP(addr).To4()
		mask := net.IPMask(net.ParseIP(p.Mask).To4())
		return netIf{Name: "bridge0", Port: portBridge, Addr: ip, Net: &net.IPNet{IP: ip.Mask(mask), Mask: mask}}
	}
	return linkPair{Local: side(p.Local), Remote: side(p.Remote), Kind: cluster.RouteDirect}
}

// cableScriptHead defines ns, which runs networksetup and stops the script
// with its output on stderr when it fails. networksetup may exit 0 after
// printing an error, so the output is checked too.
const cableScriptHead = `
ns() {
  out=$(networksetup "$@" 2>&1); rc=$?
  case "$out" in *rror*) rc=1 ;; esac
  if [ $rc -ne 0 ]; then echo "networksetup $1: $out" >&2; exit 1; fi
}
svc=`

// cableEnsureScript creates the cable service on the Thunderbolt Bridge port
// when it is missing, enables it when it is disabled ("*" in the listing) and
// gives it the fixed address. Running it again changes nothing.
func cableEnsureScript(addr, mask string) string {
	return cableScriptHead + shellQuote(cluster.CableService) + `
ns -listallnetworkservices
if printf '%s\n' "$out" | grep -Fqx "*$svc"; then
  ns -setnetworkserviceenabled "$svc" on
elif ! printf '%s\n' "$out" | grep -Fqx "$svc"; then
  ns -createnetworkservice "$svc" "Thunderbolt Bridge"
fi
ns -setmanual "$svc" ` + shellQuote(addr) + ` ` + shellQuote(mask) + `
ns -setv6off "$svc"
`
}

// cableRemoveScript removes the cable service when it is listed.
func cableRemoveScript() string {
	return cableScriptHead + shellQuote(cluster.CableService) + `
ns -listallnetworkservices
if printf '%s\n' "$out" | grep -Fqx -e "$svc" -e "*$svc"; then
  ns -removenetworkservice "$svc"
fi
`
}

// ensureCableService creates or updates the cable service on the machine
// behind run.
func ensureCableService(ctx context.Context, run scriptRunner, addr, mask string) error {
	if _, err := run(ctx, cableEnsureScript(addr, mask)); err != nil {
		return fmt.Errorf("set up the network service %q: %w", cluster.CableService, err)
	}
	return nil
}

// removeCableService removes the cable service from the machine behind run;
// a machine without it is left as it is.
func removeCableService(ctx context.Context, run scriptRunner) error {
	if _, err := run(ctx, cableRemoveScript()); err != nil {
		return fmt.Errorf("remove the network service %q: %w", cluster.CableService, err)
	}
	return nil
}
