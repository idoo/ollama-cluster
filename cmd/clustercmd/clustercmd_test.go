package clustercmd

import (
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

func iface(name, cidr, rdma string) netIf {
	ip, n, err := net.ParseCIDR(cidr)
	if err != nil {
		panic(err)
	}
	return netIf{Name: name, Addr: ip, Net: n, RDMADev: rdma}
}

func TestFindLink(t *testing.T) {
	local := []netIf{
		iface("enP7s7", "192.168.5.60/24", ""),
		iface("enp1s0f0np0", "10.100.48.1/24", "rocep1s0f0"),
		iface("enP2p1s0f0np0", "10.100.49.1/24", "roceP2p1s0f0"),
	}
	remote := []netIf{
		iface("enP7s7", "192.168.5.61/24", ""),
		iface("enp1s0f0np0", "10.100.48.2/24", "rocep1s0f0"),
		iface("enP2p1s0f0np0", "10.100.49.2/24", "roceP2p1s0f0"),
	}

	l := findLinks(local, remote, "", false)
	if len(l) != 1 || l[0].Remote.Addr.String() != "10.100.48.2" || l[0].Local.Addr.String() != "10.100.48.1" || l[0].Kind != cluster.RouteRDMA {
		t.Fatalf("auto: %+v", l)
	}
	if l[0].Describe() != "RDMA rocep1s0f0 <-> rocep1s0f0" {
		t.Fatalf("describe: %s", l[0].Describe())
	}
	if r := l[0].Route(); r != (cluster.Route{Kind: cluster.RouteRDMA, Addr: "10.100.48.2", LocalAddr: "10.100.48.1"}) {
		t.Fatalf("route: %+v", r)
	}
	// The cable comes first, the LAN follows only with allowLAN.
	l = findLinks(local, remote, "", true)
	if len(l) != 2 || l[0].Kind != cluster.RouteRDMA || l[1].Kind != cluster.RouteLAN || l[1].Local.Addr.String() != "192.168.5.60" {
		t.Fatalf("cable and LAN: %+v", l)
	}
	// wantAddr picks one route and only that one.
	l = findLinks(local, remote, "10.100.49.2", true)
	if len(l) != 1 || l[0].Local.Addr.String() != "10.100.49.1" {
		t.Fatalf("wanted address: %+v", l)
	}
	if l := findLinks(local, remote, "192.168.5.61", false); len(l) != 0 {
		t.Fatalf("LAN address must be refused without allowLAN: %+v", l)
	}
	if l := findLinks(local, remote, "192.168.5.61", true); len(l) != 1 || l[0].Local.Addr.String() != "192.168.5.60" || l[0].Kind != cluster.RouteLAN {
		t.Fatalf("allowLAN: %+v", l)
	}
	if l := findLinks(local[:1], remote, "", false); len(l) != 0 {
		t.Fatalf("no cable must be refused: %+v", l)
	}

	// Two Macs: Wi-Fi plus a Thunderbolt cable without RDMA.
	tbL, tbR := iface("en2", "10.0.7.1/24", ""), iface("en1", "10.0.7.2/24", "")
	tbL.Port, tbR.Port = portThunderbolt, portThunderbolt
	macL := []netIf{iface("en0", "192.168.1.6/24", ""), tbL}
	macR := []netIf{iface("en0", "192.168.1.14/24", ""), tbR}
	l = findLinks(macL, macR, "", true)
	if len(l) != 2 || l[0].Kind != cluster.RouteDirect || l[0].Remote.Name != "en1" || l[0].Describe() != "Thunderbolt/USB4 cable, TCP" || l[1].Remote.Name != "en0" {
		t.Fatalf("thunderbolt: %+v", l)
	}
	// Fixed addresses on the cable beat the self-assigned ones, wherever
	// they are listed.
	selfL, selfR := iface("bridge0", "169.254.3.1/16", ""), iface("bridge0", "169.254.9.2/16", "")
	selfL.Port, selfR.Port = portBridge, portBridge
	l = findLinks([]netIf{selfL, tbL}, []netIf{selfR, tbR}, "", false)
	if len(l) != 1 || l[0].Remote.Addr.String() != "10.0.7.2" {
		t.Fatalf("fixed over 169.254: %+v", l)
	}
	if l := findLinks([]netIf{selfL}, []netIf{selfR}, "", false); len(l) != 1 || l[0].Kind != cluster.RouteDirect {
		t.Fatalf("169.254 alone is still a cable: %+v", l)
	}
	// Apple RDMA over Thunderbolt 5 beats both.
	rL, rR := iface("en3", "10.0.8.1/24", "rdma_en3"), iface("en3", "10.0.8.2/24", "rdma_en3")
	rL.Port, rR.Port = portThunderbolt, portThunderbolt
	l = findLinks(append(macL, selfL, rL), append(macR, selfR, rR), "", false)
	if len(l) != 1 || l[0].Kind != cluster.RouteRDMA || l[0].Describe() != "RDMA rdma_en3 <-> rdma_en3" {
		t.Fatalf("apple rdma: %+v", l)
	}
	if l := findLinks(macL[:1], macR[:1], "", false); len(l) != 0 {
		t.Fatalf("Wi-Fi only must be refused without allowLAN: %+v", l)
	}
	if l := findLinks(macL[:1], macR[:1], "", true); len(l) != 1 || l[0].Kind != cluster.RouteLAN || l[0].Describe() != "local network" {
		t.Fatalf("Wi-Fi with allowLAN: %+v", l)
	}

	// A USB-C cable between two Macs: the USB host side (en19, in no
	// hardware port) and "Ethernet Adapter (en5)" on the other Mac, both
	// with self-assigned addresses.
	usbL, usbR := iface("en19", "169.254.253.154/16", ""), iface("en5", "169.254.190.5/16", "")
	usbL.Port, usbR.Port = portUSB, portUSB
	l = findLinks(append(macL[:1:1], usbL), append(macR[:1:1], usbR), "", false)
	if len(l) != 1 || l[0].Kind != cluster.RouteDirect || !l[0].SelfAssigned() || l[0].Describe() != "USB-C cable, TCP" || l[0].Remote.Name != "en5" {
		t.Fatalf("USB-C cable: %+v", l)
	}
	// Self-assigned addresses with Wi-Fi on one end are no cable.
	wifiL := usbL
	wifiL.Port = portWiFi
	if l := findLinks([]netIf{wifiL}, []netIf{usbR}, "", false); len(l) != 0 {
		t.Fatalf("169.254 over Wi-Fi must not be a cable: %+v", l)
	}
	// A USB Ethernet adapter with an address from a network is the local network.
	adL, adR := iface("en7", "192.168.2.10/24", ""), iface("en8", "192.168.2.11/24", "")
	adL.Port, adR.Port = portUSB, portUSB
	if l := findLinks([]netIf{adL}, []netIf{adR}, "", false); len(l) != 0 {
		t.Fatalf("USB adapter on a network must not be a cable: %+v", l)
	}
	if l := findLinks([]netIf{adL}, []netIf{adR}, "", true); len(l) != 1 || l[0].Kind != cluster.RouteLAN {
		t.Fatalf("USB adapter with allowLAN: %+v", l)
	}
	// A Thunderbolt cable with fixed addresses beats the USB-C cable.
	l = findLinks([]netIf{usbL, tbL}, []netIf{usbR, tbR}, "", false)
	if len(l) != 1 || l[0].Remote.Addr.String() != "10.0.7.2" || l[0].Describe() != "Thunderbolt/USB4 cable, TCP" {
		t.Fatalf("Thunderbolt over USB-C: %+v", l)
	}
	// Self-assigned on Thunderbolt Bridge beats self-assigned on USB.
	l = findLinks([]netIf{usbL, selfL}, []netIf{usbR, selfR}, "", false)
	if len(l) != 1 || l[0].Remote.Name != "bridge0" {
		t.Fatalf("bridge over USB-C: %+v", l)
	}
}

func TestParseRepoTag(t *testing.T) {
	for _, in := range []string{"unsloth/Qwen3-4B-GGUF:Q4_K_M", "hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M", "https://huggingface.co/unsloth/Qwen3-4B-GGUF:Q4_K_M"} {
		repo, tag, err := parseRepoTag(in)
		if err != nil || repo != "unsloth/Qwen3-4B-GGUF" || tag != "Q4_K_M" {
			t.Fatalf("%s: %s %s %v", in, repo, tag, err)
		}
	}
	if _, _, err := parseRepoTag("unsloth/Qwen3-4B-GGUF"); err == nil {
		t.Fatal("missing tag must fail")
	}
}

func TestSelectFiles(t *testing.T) {
	files := []hfFile{
		{Path: "Qwen-Q4_K_M.gguf", Size: 10, SHA: "a"},
		{Path: "Qwen-UD-Q4_K_M.gguf", Size: 11, SHA: "b"},
		{Path: "UD-IQ3_XXS/Qwen-UD-IQ3_XXS-00002-of-00002.gguf", Size: 5, SHA: "c2"},
		{Path: "UD-IQ3_XXS/Qwen-UD-IQ3_XXS-00001-of-00002.gguf", Size: 5, SHA: "c1"},
		{Path: "mmproj-BF16.gguf", Size: 3, SHA: "p1"},
		{Path: "mmproj-F16.gguf", Size: 3, SHA: "p2"},
		{Path: "config.json", Size: 1},
		{Path: "README.md", Size: 1},
	}

	model, proj, extra, err := selectFiles(files, "q4_k_m")
	if err != nil || len(model) != 1 || model[0].SHA != "a" {
		t.Fatalf("Q4_K_M must prefer the plain file: %+v %v", model, err)
	}
	if proj == nil || proj.SHA != "p2" {
		t.Fatalf("projector must prefer F16: %+v", proj)
	}
	if len(extra) != 2 {
		t.Fatalf("extra files: %+v", extra)
	}

	model, _, _, err = selectFiles(files, "UD-Q4_K_M")
	if err != nil || len(model) != 1 || model[0].SHA != "b" {
		t.Fatalf("UD-Q4_K_M: %+v %v", model, err)
	}

	model, _, _, err = selectFiles(files, "IQ3_XXS")
	if err != nil || len(model) != 2 || model[0].SHA != "c1" {
		t.Fatalf("sharded IQ3_XXS in order: %+v %v", model, err)
	}

	if _, _, _, err := selectFiles(files, "Q8_0"); err == nil {
		t.Fatal("unknown tag must fail")
	}
}

func TestImportFollowsLinkChain(t *testing.T) {
	cache, loc := t.TempDir(), t.TempDir()
	sha := strings.Repeat("ab", 32)
	repoDir := filepath.Join(cache, "models--owner--repo")
	shared := filepath.Join(cache, "blobs", "5e", "data")
	mustMkdir(t, filepath.Dir(shared), filepath.Join(repoDir, "blobs"), filepath.Join(repoDir, "refs"), filepath.Join(repoDir, "snapshots", "rev1", "Q4"))
	if err := os.WriteFile(shared, []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("../../blobs/5e/data", filepath.Join(repoDir, "blobs", sha)); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("../../../blobs/"+sha, filepath.Join(repoDir, "snapshots", "rev1", "Q4", "m.gguf")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repoDir, "refs", "main"), []byte("rev1"), 0o644); err != nil {
		t.Fatal(err)
	}

	repos, err := scanHFCache(cache, loc, nil)
	if err != nil || len(repos) != 1 || len(repos[0].files) != 1 {
		t.Fatalf("scan: %+v %v", repos, err)
	}
	f := repos[0].files[0]
	// The scan resolves links; on macOS the temp dir itself is behind one
	// (/var -> /private/var).
	wantBlob, err := filepath.EvalSymlinks(shared)
	if err != nil {
		t.Fatal(err)
	}
	if f.sha != sha || f.blob != wantBlob || f.done || f.path != "Q4/m.gguf" {
		t.Fatalf("file: %+v", f)
	}

	// move like runImport does, then the scan reports it as done and the
	// cache path still reads the data
	mustMkdir(t, filepath.Dir(f.dest))
	if err := os.Rename(f.blob, f.dest); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(f.dest, f.blob); err != nil {
		t.Fatal(err)
	}
	repos, _ = scanHFCache(cache, loc, nil)
	if !repos[0].files[0].done {
		t.Fatal("moved file must be reported as done")
	}
	data, err := os.ReadFile(filepath.Join(repoDir, "snapshots", "rev1", "Q4", "m.gguf"))
	if err != nil || string(data) != "GGUF" {
		t.Fatalf("cache path broken: %q %v", data, err)
	}
}

func mustMkdir(t *testing.T, dirs ...string) {
	t.Helper()
	for _, d := range dirs {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
}

func TestHostListenAddr(t *testing.T) {
	for _, c := range []struct {
		ports []string
		want  string
	}{
		{nil, ""},
		{[]string{"11434:11434/tcp"}, ""},
		{[]string{"0.0.0.0:11434:11434/tcp", ":::11434:11434/tcp"}, ""},
		{[]string{"8080:11434/tcp"}, "0.0.0.0:8080"},
		{[]string{"127.0.0.1:11434:11434/tcp"}, "127.0.0.1:11434"},
		{[]string{"192.168.5.60:11500:11434/tcp"}, "192.168.5.60:11500"},
		{[]string{"127.0.0.1:11434:11434/tcp", "0.0.0.0:11434:11434/tcp"}, ""},
		{[]string{"::1:11434:11434/tcp", "127.0.0.1:11434:11434/tcp"}, "127.0.0.1:11434"},
		{[]string{"::1:11434:11434/tcp"}, "[::1]:11434"},
		{[]string{"127.0.0.1:3000:8080/tcp"}, ""},
	} {
		if got := hostListenAddr(c.ports); got != c.want {
			t.Errorf("%v: got %q, want %q", c.ports, got, c.want)
		}
	}
}

func TestSpecKeepsSettings(t *testing.T) {
	var c containerInfo
	inspect := `{"Name":"/ollama","Config":{"Image":"ollama/ollama","User":"1000:1000","Labels":{"com.example":"x","org.opencontainers.image.version":"24.04"}},
		"HostConfig":{"NetworkMode":"host","Mounts":[{"Type":"bind","Source":"/data/models","Target":"/root/.ollama","ReadOnly":false},{"Type":"volume","Source":"cache","Target":"/cache","ReadOnly":true}],
		"Memory":8589934592,"NanoCpus":2500000000,"Tmpfs":{"/tmp":"size=1g"},"SecurityOpt":["no-new-privileges"],"LogConfig":{"Type":"local","Config":{"max-size":"10m"}}}}`
	if err := json.Unmarshal([]byte(inspect), &c); err != nil {
		t.Fatal(err)
	}
	args := strings.Join(specFromContainer(t.Context(), &c).runArgs(), " ")
	for _, want := range []string{
		"--mount type=bind,target=/root/.ollama,source=/data/models",
		"--mount type=volume,target=/cache,source=cache,readonly",
		"--user 1000:1000", "--label com.example=x", "--memory 8589934592", "--cpus 2.5",
		"--tmpfs /tmp:size=1g", "--security-opt no-new-privileges", "--log-driver local --log-opt max-size=10m",
	} {
		if !strings.Contains(args, want) {
			t.Errorf("missing %q in %s", want, args)
		}
	}
	if strings.Contains(args, "org.opencontainers") {
		t.Errorf("image label carried over: %s", args)
	}
}
