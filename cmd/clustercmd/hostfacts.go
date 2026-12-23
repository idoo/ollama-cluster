package clustercmd

import (
	"bufio"
	"context"
	"os/exec"
	"runtime"
	"strconv"
	"strings"

	"github.com/ollama/ollama/cluster"
)

// hostFacts describes one machine of the cluster: the worker, collected over
// SSH by workerFactsScript, or this machine (localFacts).
type hostFacts struct {
	OS        string // "linux" or "darwin" (runtime.GOOS names)
	Arch      string // "arm64" or "amd64" (runtime.GOARCH names)
	OSVersion string // macOS product version ("26.2") or Linux kernel release
	Hostname  string

	// GPU is the accelerator name ("NVIDIA GB10", "Apple M1 Max", "AMD
	// Radeon 8060S"), empty when none was found. Backend is "CUDA", "ROCm",
	// "Metal" or "Vulkan", empty when only the CPU computes.
	GPU     string
	Backend string
	Driver  string // GPU driver version when known (NVIDIA, AMD)
	CUDA    string // CUDA version reported by nvidia-smi

	MemTotal uint64 // bytes
	MemAvail uint64 // bytes
	DiskFree uint64 // bytes free in $HOME

	Docker     string // Docker server version, empty without Docker
	NVRuntime  bool
	Infiniband bool   // /dev/infiniband exists (Linux RDMA NIC)
	Worker     string // state and image of an existing worker container

	Interfaces []netIf

	// macOS only.
	AppFirewall bool // the Application Firewall is on: unsigned listeners need an exception
	GUISession  bool // the user has a console session, so a LaunchAgent can run
	SleepOff    bool // system sleep is disabled (Thunderbolt has no wake-on-LAN)
	RDMAEnabled bool // RDMA over Thunderbolt is enabled (rdma_ctl), devices listed by ibv_devices
	TBBridge    bool // the "Thunderbolt Bridge" hardware port exists

	// CableAddr is the IPv4 address of the cluster.CableService network
	// service, empty when the service does not exist (macOS only).
	CableAddr string

	// TBActive reports that a Thunderbolt/USB4 network port has a link now:
	// a cable to another computer is plugged.
	TBActive bool

	// BonjourName is the name the machine answers to on its links, e.g.
	// "air.local" (macOS LocalHostName), empty when unknown. It becomes
	// cluster.Worker.Host.
	BonjourName string
}

// workerFactsScript prints the facts of the machine it runs on as key=value
// lines, then "--interfaces--" and one interface per line. It is plain POSIX
// sh so the same text runs on Linux and macOS, over SSH and locally.
func workerFactsScript() string {
	return `
case "$(uname -m)" in
  x86_64|amd64) arch=amd64 ;;
  aarch64|arm64) arch=arm64 ;;
  *) arch=$(uname -m) ;;
esac
echo "arch=$arch"
echo "hostname=$(hostname)"
if [ "$(uname -s)" = Darwin ]; then
  echo "os=darwin"
  echo "osversion=$(sw_vers -productVersion 2>/dev/null)"
  echo "bonjour=$(scutil --get LocalHostName 2>/dev/null)"
  # Apple silicon: the GPU is part of the chip, Metal computes on it.
  chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
  case "$chip" in Apple*) echo "gpu=$chip"; echo "backend=Metal" ;; esac
  echo "memtotal=$(( $(sysctl -n hw.memsize) / 1024 ))"
  vm_stat 2>/dev/null | awk '/page size of/{ps=$8} /^Pages (free|inactive|speculative):/{gsub(/\./,"",$NF); n+=$NF} END{printf "memavail=%d\n", n*ps/1024}'
  /usr/libexec/ApplicationFirewall/socketfilterfw --getglobalstate 2>/dev/null | grep -q enabled && echo "appfirewall=yes"
  [ "$(stat -f %Su /dev/console 2>/dev/null)" = "$(id -un)" ] && echo "guisession=yes"
  [ "$(pmset -g 2>/dev/null | awk '$1=="sleep"{print $2; exit}')" = 0 ] && echo "sleepoff=yes"
  hwports=$(networksetup -listallhardwareports 2>/dev/null)
  echo "$hwports" | grep -q '^Hardware Port: Thunderbolt Bridge$' && echo "tbbridge=yes"
  # The bridge (bridge0) and the "Thunderbolt N" ports under it show
  # "status: active" only while a cable to another computer is plugged.
  for d in $(echo "$hwports" | awk '/^Hardware Port:/{p=$0} /^Device:/{if (p ~ /^Hardware Port: Thunderbolt/) print $2}'); do
    if ifconfig "$d" 2>/dev/null | grep -q 'status: active'; then echo "tbactive=yes"; break; fi
  done
  cableaddr=$(networksetup -getinfo "` + cluster.CableService + `" 2>/dev/null | sed -n 's/^IP address: //p' | head -1)
  [ -n "$cableaddr" ] && echo "cableaddr=$cableaddr"
  ibv_devices 2>/dev/null | grep -q rdma_ && echo "rdma=yes"
else
  echo "os=linux"
  echo "osversion=$(uname -r)"
  # The machine answers to <hostname>.local only while avahi runs.
  systemctl is-active --quiet avahi-daemon 2>/dev/null && echo "bonjour=$(hostname | cut -d. -f1)"
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  if [ -n "$gpu" ]; then
    echo "gpu=$gpu"
    echo "backend=CUDA"
    echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    echo "cuda=$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')"
  else
    gpu=$(rocm-smi --showproductname 2>/dev/null | sed -n 's/.*Card [Ss]eries:[[:space:]]*//p' | head -1)
    [ -z "$gpu" ] && gpu=$(amd-smi static --asic 2>/dev/null | sed -n 's/.*MARKET_NAME:[[:space:]]*//p' | head -1)
    if [ -z "$gpu" ]; then
      for d in /sys/class/drm/card*/device; do
        if [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ]; then
          gpu=$(cat "$d/product_name" 2>/dev/null)
          [ -z "$gpu" ] && gpu="AMD GPU"
          break
        fi
      done
    fi
    if [ -n "$gpu" ]; then
      echo "gpu=$gpu"
      echo "backend=ROCm"
      echo "driver=$(cat /sys/module/amdgpu/version 2>/dev/null)"
    else
      # llvmpipe is Mesa's CPU renderer, not a GPU.
      gpu=$(vulkaninfo --summary 2>/dev/null | sed -n 's/.*deviceName[[:space:]]*=[[:space:]]*//p' | grep -v llvmpipe | head -1)
      [ -n "$gpu" ] && echo "gpu=$gpu" && echo "backend=Vulkan"
    fi
  fi
  echo "memtotal=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
  echo "memavail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
  echo "infiniband=$(test -d /dev/infiniband && echo yes)"
  for n in /sys/class/net/*; do
    case ${n##*/} in
      thunderbolt*) ;;
      *) [ "$(basename "$(readlink "$n/device/driver" 2>/dev/null)")" = thunderbolt-net ] || continue ;;
    esac
    if [ "$(cat "$n/operstate" 2>/dev/null)" = up ]; then echo "tbactive=yes"; break; fi
  done
fi
echo "diskfree=$(df -Pk "$HOME" | awk 'NR==2{print $4}')"
echo "docker=$(docker info --format '{{.ServerVersion}}' 2>/dev/null)"
echo "nvruntime=$(docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -c nvidia)"
echo "worker=$(docker inspect ` + workerContainer + ` --format '{{.State.Status}} {{.Image}}' 2>/dev/null)"
echo "--interfaces--"
` + remoteInterfacesScript
}

// collectWorkerFacts runs workerFactsScript on the worker.
func collectWorkerFacts(ctx context.Context, rm remote) (*hostFacts, error) {
	out, err := rm.run(ctx, workerFactsScript())
	if err != nil {
		return nil, err
	}
	return parseWorkerFacts(out), nil
}

// parseWorkerFacts reads the output of workerFactsScript.
func parseWorkerFacts(out string) *hostFacts {
	f := &hostFacts{}
	head, ifaces, _ := strings.Cut(out, "--interfaces--")
	sc := bufio.NewScanner(strings.NewReader(head))
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), "=")
		if !ok {
			continue
		}
		v = strings.TrimSpace(v)
		switch k {
		case "os":
			f.OS = v
		case "arch":
			f.Arch = v
		case "osversion":
			f.OSVersion = v
		case "hostname":
			f.Hostname = v
		case "gpu":
			f.GPU = v
		case "backend":
			f.Backend = v
		case "driver":
			f.Driver = v
		case "cuda":
			f.CUDA = v
		case "memtotal":
			n, _ := strconv.ParseUint(v, 10, 64)
			f.MemTotal = n << 10
		case "memavail":
			n, _ := strconv.ParseUint(v, 10, 64)
			f.MemAvail = n << 10
		case "diskfree":
			n, _ := strconv.ParseUint(v, 10, 64)
			f.DiskFree = n << 10
		case "docker":
			f.Docker = v
		case "nvruntime":
			f.NVRuntime = v != "" && v != "0"
		case "infiniband":
			f.Infiniband = v == "yes"
		case "worker":
			f.Worker = v
		case "appfirewall":
			f.AppFirewall = v == "yes"
		case "guisession":
			f.GUISession = v == "yes"
		case "sleepoff":
			f.SleepOff = v == "yes"
		case "rdma":
			f.RDMAEnabled = v == "yes"
		case "tbbridge":
			f.TBBridge = v == "yes"
		case "tbactive":
			f.TBActive = v == "yes"
		case "cableaddr":
			f.CableAddr = v
		case "bonjour":
			if v = strings.TrimSuffix(v, ".local"); v != "" {
				f.BonjourName = v + ".local"
			}
		}
	}
	f.Interfaces = parseRemoteInterfaces(ifaces)
	return f
}

// localFacts collects the same facts for this machine with the same script,
// so the head and the worker are described alike.
func localFacts(ctx context.Context) *hostFacts {
	cmd := exec.CommandContext(ctx, "sh", "-s")
	cmd.Stdin = strings.NewReader(workerFactsScript())
	out, _ := cmd.Output() // a failing probe inside still printed the rest
	f := parseWorkerFacts(string(out))
	if f.OS == "" {
		f.OS = runtime.GOOS
	}
	if f.Arch == "" {
		f.Arch = runtime.GOARCH
	}
	f.Interfaces = localLinkInterfaces()
	return f
}
