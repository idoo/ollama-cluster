package clustercmd

import (
	"testing"

	"github.com/ollama/ollama/cluster"
)

// Captured 2026-11-22 with workerFactsScript on an M1 Max (local sh -s) and
// an M1 MacBook Air (over SSH).
const darwinFactsSample = `arch=arm64
hostname=air
os=darwin
osversion=27.2.1
gpu=Apple M1
backend=Metal
memtotal=8388608
memavail=3342608
appfirewall=yes
guisession=yes
sleepoff=yes
tbbridge=yes
tbactive=yes
cableaddr=10.100.48.2
diskfree=116444092
docker=
nvruntime=0
worker=
--interfaces--
en0 192.168.1.14/24 - -
`

const darwinHeadSample = `arch=arm64
hostname=jvcr
os=darwin
osversion=27.0.1
gpu=Apple M1 Max
backend=Metal
memtotal=67108864
memavail=25268336
appfirewall=yes
guisession=yes
diskfree=189156972
docker=29.8.2
nvruntime=0
worker=
--interfaces--
en0 192.168.1.6/24 - -
bridge100 192.168.139.3/23 - -
`

// A DGX Spark worker: CUDA, ConnectX RDMA ports.
const linuxCUDASample = `arch=arm64
hostname=spark-2
os=linux
osversion=6.11.0-1016-nvidia
gpu=NVIDIA GB10
backend=CUDA
driver=580.95.05
cuda=13.0
memtotal=128443648
memavail=120000000
infiniband=yes
diskfree=3500000000
docker=28.3.3
nvruntime=1
worker=running ollama/ollama:cluster
--interfaces--
enP7s7 192.168.5.61/24 - -
enp1s0f0np0 10.100.48.2/24 rocep1s0f0 -
enP2p1s0f0np0 10.100.49.2/24 roceP2p1s0f0 -
`

// An AMD Strix Halo box without Docker, linked by a Thunderbolt cable.
const linuxAMDSample = `arch=amd64
hostname=halo
os=linux
osversion=6.14.0-29-generic
gpu=AMD Radeon 8060S
backend=ROCm
driver=6.12.12
memtotal=131072000
memavail=100000000
infiniband=
diskfree=900000000
docker=
nvruntime=0
worker=
--interfaces--
wlp192s0 192.168.1.20/24 - -
thunderbolt0 10.0.7.2/24 - thunderbolt
`

func TestWorkerFactsDarwin(t *testing.T) {
	f := parseWorkerFacts(darwinFactsSample)
	if f.OS != "darwin" || f.Arch != "arm64" || f.OSVersion != "27.2.1" || f.Hostname != "air" {
		t.Fatalf("system: %+v", f)
	}
	if f.GPU != "Apple M1" || f.Backend != "Metal" || f.CUDA != "" {
		t.Fatalf("gpu: %+v", f)
	}
	if f.MemTotal != 8<<30 || f.MemAvail != 3342608<<10 {
		t.Fatalf("memory: %d %d", f.MemTotal, f.MemAvail)
	}
	if !f.AppFirewall || !f.GUISession || !f.SleepOff || f.RDMAEnabled || f.Docker != "" {
		t.Fatalf("mac flags: %+v", f)
	}
	if !f.TBBridge || !f.TBActive || f.CableAddr != "10.100.48.2" {
		t.Fatalf("cable: %+v", f)
	}
	if len(f.Interfaces) != 1 || f.Interfaces[0].Name != "en0" || f.Interfaces[0].Port != "" || f.Interfaces[0].RDMADev != "" {
		t.Fatalf("interfaces: %+v", f.Interfaces)
	}

	h := parseWorkerFacts(darwinHeadSample)
	if h.GPU != "Apple M1 Max" || h.SleepOff || h.Docker != "29.8.2" || len(h.Interfaces) != 2 || h.Interfaces[1].Net.String() != "192.168.138.0/23" || h.TBBridge || h.TBActive || h.CableAddr != "" {
		t.Fatalf("head: %+v", h)
	}
}

func TestWorkerFactsLinux(t *testing.T) {
	f := parseWorkerFacts(linuxCUDASample)
	if f.OS != "linux" || f.Backend != "CUDA" || f.GPU != "NVIDIA GB10" || f.CUDA != "13.0" || !f.NVRuntime || !f.Infiniband || f.AppFirewall {
		t.Fatalf("cuda: %+v", f)
	}
	if len(f.Interfaces) != 3 || f.Interfaces[1].RDMADev != "rocep1s0f0" {
		t.Fatalf("cuda interfaces: %+v", f.Interfaces)
	}

	a := parseWorkerFacts(linuxAMDSample)
	if a.Arch != "amd64" || a.Backend != "ROCm" || a.GPU != "AMD Radeon 8060S" || a.CUDA != "" || a.NVRuntime || a.Infiniband {
		t.Fatalf("amd: %+v", a)
	}
	if len(a.Interfaces) != 2 || a.Interfaces[1].Port != portThunderbolt {
		t.Fatalf("amd interfaces: %+v", a.Interfaces)
	}
}

func TestRemoteInterfacesOldFormat(t *testing.T) {
	// Three columns, as the script printed before the port column.
	ifs := parseRemoteInterfaces("enp1s0f0np0 10.100.48.2/24 rocep1s0f0\n")
	if len(ifs) != 1 || ifs[0].RDMADev != "rocep1s0f0" || ifs[0].Port != "" {
		t.Fatalf("%+v", ifs)
	}
}

func TestRemoteInterfacesPortKinds(t *testing.T) {
	ifs := parseRemoteInterfaces("en0 192.168.1.14/24 - wifi\nen19 169.254.253.154/16 - usb\nen1 10.0.7.2/24 - thunderbolt\nbridge0 169.254.9.2/16 - bridge\nen9 192.168.1.15/24 - -\n")
	if len(ifs) != 5 || ifs[0].Port != portWiFi || ifs[1].Port != portUSB || ifs[2].Port != portThunderbolt || ifs[3].Port != portBridge || ifs[4].Port != "" {
		t.Fatalf("%+v", ifs)
	}
}

func TestPortFromIfconfig(t *testing.T) {
	usb := "en19: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n\tinet 169.254.253.154 netmask 0xffff0000 broadcast 169.254.255.255\n\ttype: USB Ethernet\n\tstatus: active\n"
	if p := portFromIfconfig(usb); p != portUSB {
		t.Fatalf("usb: %q", p)
	}
	if p := portFromIfconfig("en0: flags=8863<UP>\n\ttype: Wi-Fi\n"); p != portWiFi {
		t.Fatalf("wifi: %q", p)
	}
	if p := portFromIfconfig("en1: flags=8863<UP>\n\ttype: IP over Thunderbolt\n"); p != "" {
		t.Fatalf("thunderbolt: %q", p)
	}
}

func TestWorkerFactsBonjour(t *testing.T) {
	if f := parseWorkerFacts("bonjour=air\n--interfaces--\n"); f.BonjourName != "air.local" {
		t.Fatalf("%q", f.BonjourName)
	}
	if f := parseWorkerFacts("bonjour=\n--interfaces--\n"); f.BonjourName != "" {
		t.Fatalf("empty: %q", f.BonjourName)
	}
	if f := parseWorkerFacts(darwinFactsSample); f.BonjourName != "" {
		t.Fatalf("absent: %q", f.BonjourName)
	}
}

// Captured from `networksetup -listallhardwareports` on the M1 Max.
const hardwarePortsSample = `
Hardware Port: Ethernet Adapter (en4)
Device: en4
Ethernet Address: b6:0b:22:f0:aa:42

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 02:00:00:00:00:00

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: bc:d0:74:09:43:d8

Hardware Port: Thunderbolt 1
Device: en1
Ethernet Address: 36:52:ad:00:03:c0

Hardware Port: Thunderbolt 2
Device: en2
Ethernet Address: 36:52:ad:00:03:c4

VLAN Configurations
===================
`

func TestParseHardwarePorts(t *testing.T) {
	p := parseHardwarePorts(hardwarePortsSample)
	if p["en1"] != portThunderbolt || p["en2"] != portThunderbolt || p["bridge0"] != portBridge || p["en0"] != portWiFi || p["en4"] != portUSB {
		t.Fatalf("%v", p)
	}
	if _, ok := p["en19"]; ok {
		t.Fatal("en19 is in no hardware port")
	}
	q := parseHardwarePorts("Hardware Port: USB 10/100/1000 LAN\nDevice: en7\n\nHardware Port: Ethernet\nDevice: en8\n")
	if q["en7"] != portUSB || q["en8"] != "" {
		t.Fatalf("%v", q)
	}
}

func TestParseActiveRDMA(t *testing.T) {
	out := `hca_id:	rdma_en2
	transport:			InfiniBand (0)
	phys_port_cnt:			1
		port:	1
			state:			PORT_ACTIVE (4)
			active_mtu:		4096 (5)

hca_id:	rdma_en3
		port:	1
			state:			PORT_DOWN (1)
`
	a := parseActiveRDMA(out)
	if !a["rdma_en2"] || a["rdma_en3"] {
		t.Fatalf("%v", a)
	}
}

func TestLinkAdvice(t *testing.T) {
	bridge := iface("bridge0", "10.0.7.1/24", "")
	bridge.Port = portBridge
	tb := iface("en2", "10.0.7.2/24", "")
	tb.Port = portThunderbolt
	if linkAdvice(linkPair{Local: bridge, Remote: tb, Kind: cluster.RouteDirect}, true) == "" {
		t.Fatal("bridge0 must get advice where RDMA is enabled")
	}
	if a := linkAdvice(linkPair{Local: bridge, Remote: tb, Kind: cluster.RouteDirect}, false); a != "" {
		t.Fatalf("without RDMA the bridge is fine: %s", a)
	}
	self := iface("en2", "169.254.10.2/16", "")
	self.Port = portThunderbolt
	if linkAdvice(linkPair{Local: self, Remote: tb, Kind: cluster.RouteDirect}, false) == "" {
		t.Fatal("169.254 must get advice")
	}
	usb := iface("en19", "169.254.253.154/16", "")
	usb.Port = portUSB
	if a := linkAdvice(linkPair{Local: usb, Remote: self, Kind: cluster.RouteDirect}, false); a != "" {
		t.Fatalf("a USB-C cable cannot get fixed addresses: %s", a)
	}
	tb2 := iface("en2", "10.0.7.1/24", "rdma_en2")
	if a := linkAdvice(linkPair{Local: tb2, Remote: tb, Kind: cluster.RouteRDMA}, true); a != "" {
		t.Fatalf("static Thunderbolt port needs no advice: %s", a)
	}
	lan := iface("en0", "192.168.1.6/24", "")
	if a := linkAdvice(linkPair{Local: lan, Remote: lan, Kind: cluster.RouteLAN}, true); a != "" {
		t.Fatalf("the LAN needs no cable advice: %s", a)
	}
}
