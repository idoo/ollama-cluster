package clustercmd

import (
	"context"
	"errors"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

func cableWorker() cluster.Worker {
	return cluster.Worker{
		Name: "air", SSH: "ivan@air", OS: "darwin",
		Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect,
		LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.14", LocalAddr: "192.168.1.10"},
	}
}

// autoCableWorker is a Mac worker with a prepared Thunderbolt cable, the
// local network and the USB-C cable found now.
func autoCableWorker() cluster.Worker {
	w := cluster.Worker{
		Name: "air", SSH: "ivan@air", OS: "darwin", AutoCable: true, Host: "air.local",
		Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect,
		LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.20", LocalAddr: "192.168.1.10"},
	}
	return w.WithCable(&cluster.Route{Kind: cluster.RouteDirect, Addr: "169.254.190.5", LocalAddr: "169.254.253.154"})
}

// routeIndex is the index of the route of conf with the address addr.
func routeIndex(t *testing.T, conf cluster.Worker, addr string) int {
	t.Helper()
	for i, rt := range conf.Routes() {
		if rt.Addr == addr {
			return i
		}
	}
	t.Fatalf("no route %s in %+v", addr, conf.Routes())
	return -1
}

func TestRouteRowsAutoCable(t *testing.T) {
	conf := autoCableWorker()
	if n := len(conf.Routes()); n != 3 {
		t.Fatalf("got %d routes %+v, want 3", n, conf.Routes())
	}
	usb := routeIndex(t, conf, "169.254.190.5")
	fixed := routeIndex(t, conf, "10.100.48.2")
	lan := routeIndex(t, conf, "192.168.1.20")
	up := func(idx ...int) []bool {
		b := make([]bool, 3)
		for _, i := range idx {
			b[i] = true
		}
		return b
	}
	// the configuration the server sends does not carry the found cable
	stored := conf.WithCable(nil)
	unplugged := stored.Via(stored.Routes()[0])
	unplugged.LAN = stored.LAN

	tests := []struct {
		name  string
		conf  cluster.Worker
		check cluster.WorkerCheck
		want  []routeRow
	}{
		{
			name:  "USB-C cable in use, prepared cable down",
			conf:  stored,
			check: check(conf, usb, up(usb, lan), nil, []string{"169.254.190.5", "192.168.1.20"}),
			want: []routeRow{
				{Level: "ok", Value: "cable 169.254.190.5 (USB-C, self-assigned address), in use"},
				{Level: "info", Value: "local network 192.168.1.20, fallback"},
			},
		},
		{
			name:  "no cable up",
			conf:  stored,
			check: check(conf, lan, up(lan), nil, []string{"192.168.1.20"}),
			want: []routeRow{
				{Level: "info", Value: "cable not connected, models go over the local network (slower loading)", Fix: "plug a USB-C cable between the Macs (any cable with data wires works; Thunderbolt 3/4/5 or USB4 loads models faster)"},
				{Level: "ok", Value: "local network 192.168.1.20, in use"},
			},
		},
		{
			name:  "two cables, the used one first",
			conf:  stored,
			check: check(conf, usb, up(usb, fixed, lan), nil, []string{"169.254.190.5", "10.100.48.2", "192.168.1.20"}),
			want: []routeRow{
				{Level: "ok", Value: "cable 169.254.190.5 (USB-C, self-assigned address), in use"},
				{
					Level: "warn", Value: "cable 10.100.48.2, connected, worker does not answer",
					Why: "The cable is connected, but the worker does not answer on 10.100.48.2.",
					Fix: "ollama cluster add ivan@air (runs the setup again)",
				},
				{Level: "info", Value: "local network 192.168.1.20, fallback"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := routeRows(tt.conf, tt.check, false)
			if len(got) != len(tt.want) {
				t.Fatalf("got %d rows %+v, want %+v", len(got), got, tt.want)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("row %d:\n got %+v\nwant %+v", i, got[i], tt.want[i])
				}
			}
		})
	}

	if c := check(conf, lan, up(lan), nil, nil); !cableIdle(stored, c) {
		t.Error("cableIdle: no cable up, want true")
	}
	if c := check(conf, usb, up(usb, lan), nil, nil); cableIdle(stored, c) {
		t.Error("cableIdle: USB-C cable in use, want false")
	}
	if got := routeInUse(stored, conf.Via(conf.Routes()[usb])); got != "cable (USB-C)" {
		t.Errorf("USB-C cable in use: %q", got)
	}
}

// A worker whose only route is the USB-C cable, unplugged: the address in
// the configuration is the one 'add' saw and the next plug gives another,
// so the row must not show it as the address of the cable.
func TestRouteRowsUnpluggedUSBOnly(t *testing.T) {
	conf := cluster.Worker{
		Name: "air", SSH: "ivan@air", OS: "darwin", AutoCable: true, Host: "air.local",
		Addr: "169.254.190.5", LocalAddr: "169.254.253.154", Kind: cluster.RouteDirect,
	}
	c := cluster.WorkerCheck{Worker: conf, Problem: "the USB-C cable to worker air is not connected", Routes: []cluster.RouteState{{Route: conf.Routes()[0]}}}
	got := routeRows(conf, c, false)
	if len(got) != 1 || got[0].Value != "USB-C cable not connected" || got[0].Fix == "" {
		t.Fatalf("rows = %+v", got)
	}
}

// doctor must not send the reader to doctor: it names the log of the worker,
// or, without SSH access (a worker started by hand), the command that starts
// it, with the default ports when cluster.json leaves them out.
func TestDoctorFix(t *testing.T) {
	conf := autoCableWorker()
	if got, want := doctorFix(conf, cluster.DoctorFix), "ssh ivan@air tail -50 ~/.ollama-cluster/worker.log"; got != want {
		t.Errorf("with SSH: %q, want %q", got, want)
	}
	if got := doctorFix(conf, "ollama cluster upgrade"); got != "ollama cluster upgrade" {
		t.Errorf("a fix of its own: %q", got)
	}
	conf.SSH = ""
	if got, want := doctorFix(conf, cluster.DoctorFix), "on the worker: ollama cluster worker --addr 10.100.48.2 --addr 192.168.1.20 --auto-cable --port 50052 --status-port 50053"; got != want {
		t.Errorf("without SSH: %q, want %q", got, want)
	}
}

// The fix of the tensor warning must turn off everything that asks for
// tensor parallelism: the default and each model rule, and nothing else.
func TestTensorOff(t *testing.T) {
	if got := tensorOff(&cluster.Config{Models: map[string]string{"a": cluster.PlaceWorker}}); len(got) != 0 {
		t.Errorf("nothing asks for tensor parallelism: %v", got)
	}
	c := &cluster.Config{Tensor: true, Models: map[string]string{
		"qwen3:8b": cluster.PlaceTensor, "a:1b": cluster.PlaceTensor, "b": cluster.PlaceHere,
	}}
	want := []string{"ollama cluster policy tensor off", "ollama cluster policy model a:1b auto", "ollama cluster policy model qwen3:8b auto"}
	if got := tensorOff(c); !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestCableHint(t *testing.T) {
	if got, want := cableHint(cableWorker(), cluster.RouteDirect), "plug a Thunderbolt 3/4/5 or USB4 cable, or a network cable, between the machines"; got != want {
		t.Errorf("fixed cable: %q", got)
	}
	linux := cluster.Worker{OS: "linux"}
	if got, want := cableHint(linux, cluster.RouteRDMA), "connect the direct cable between the machines"; got != want {
		t.Errorf("RDMA: %q", got)
	}
	for _, w := range []cluster.Worker{cableWorker(), autoCableWorker(), linux} {
		for _, kind := range []string{cluster.RouteDirect, cluster.RouteRDMA} {
			if got := cableHint(w, kind); strings.Contains(got, "no network") {
				t.Errorf("hint says a cable carries no network: %q", got)
			}
		}
	}
}

func TestStrayCableRow(t *testing.T) {
	got := strayCableRow(autoCableWorker(), []string{"169.254.253.154"}, errors.New("air.local has no self-assigned address"))
	want := routeRow{
		Level: "warn",
		Value: "a cable is plugged in here (169.254.253.154), but air.local does not answer on it",
		Why:   "This machine has a self-assigned address on a cable, but the worker was not found there: air.local has no self-assigned address.",
		Fix:   "check that the cable goes to air.local; a worker added before this version needs: ollama cluster add ivan@air",
	}
	if got != want {
		t.Errorf("got %+v\nwant %+v", got, want)
	}
}

func TestUSBMacLinkSpeed(t *testing.T) {
	const hub = `USB:

    USB 3.1 Bus:

      Host Controller Driver: AppleT8112USBXHCI

        USB3.0 Hub:

          Product ID: 0x0813
          Link Speed: 5 Gb/s
`
	mac := func(speed string) string {
		return hub + `
        Mac:

          Product ID: 0x1905
          Vendor ID: 0x05ac (Apple Inc.)
          Link Speed: ` + speed + `
          Manufacturer: Apple Inc.

        Keyboard:

          Link Speed: 12 Mb/s
`
	}
	tests := []struct {
		name, out, want string
	}{
		{"USB 2.0 cable", mac("480 Mb/s"), "480 Mb/s"},
		{"USB 3 cable", mac("10 Gb/s"), "10 Gb/s"},
		{"this Mac is the USB device", hub, ""},
		{"block without a speed", hub + "\n        Mac:\n\n          Product ID: 0x1905\n\n        Keyboard:\n\n          Link Speed: 12 Mb/s\n", ""},
		{"empty", "", ""},
	}
	for _, tt := range tests {
		if got := usbMacLinkSpeed(tt.out); got != tt.want {
			t.Errorf("%s: got %q, want %q", tt.name, got, tt.want)
		}
	}
}

func TestUSB2CableToHost(t *testing.T) {
	// ioreg -rw0 -c IOPort of a Mac that became the USB device
	port := func(connect, active string) string {
		return `+-o Port-HDMI@1  <class AppleHDMIPortController, id 0x100000a55, registered>
  | {
  |   "ConnectionActive" = No
  |   "TransportsActive" = ()
  | }
  |
+-o Port-USB-C@1  <class AppleTCControllerType10, id 0x100000532, registered>
  | {
  |   "TransportsProvisioned" = ("CC","USB2")
  |   "IOAccessoryUSBConnectString" = "` + connect + `"
  |   "ConnectionActive" = Yes
  |   "TransportsActive" = ` + active + `
  | }
  |
  +-o USB2  <class IOPortTransportStateUSB2, id 0x1001ce074, registered>
  |   {
  |     "TransportsActive" = ("CC","USB2","USB3")
  |   }
  |
+-o Port-USB-C@3  <class AppleTCControllerType10, id 0x100000616, registered>
    {
      "IOAccessoryUSBConnectString" = "None"
      "ConnectionActive" = Yes
      "TransportsActive" = ("CC")
    }
`
	}
	tests := []struct {
		name, out string
		want      bool
	}{
		{"USB 2.0 cable to the other Mac", port("Host", `("CC","USB2")`), true},
		{"USB 3 cable", port("Host", `("CC","USB2","USB3")`), false},
		{"Thunderbolt cable", port("Host", `("CC","CIO")`), false},
		{"a USB 2.0 device plugged into this Mac", port("Device", `("CC","USB2")`), false},
		{"charger only", port("None", `("CC")`), false},
		{"empty", "", false},
	}
	for _, tt := range tests {
		if got := usb2CableToHost(tt.out); got != tt.want {
			t.Errorf("%s: got %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestUSBCableNote(t *testing.T) {
	oldHost, oldPort := usbHostData, usbPortData
	t.Cleanup(func() { usbHostData, usbPortData = oldHost, oldPort })
	fail := func(context.Context) (string, error) { return "", errors.New("no such command") }
	usbHostData, usbPortData = fail, fail
	if got := usbCableNote(context.Background()); got != "" {
		t.Errorf("failed commands: %q", got)
	}
	if runtime.GOOS != "darwin" {
		return
	}
	// the USB device side: the host tree has no other Mac, the port says USB 2.0
	usbHostData = func(context.Context) (string, error) { return "USB:\n", nil }
	usbPortData = func(context.Context) (string, error) {
		return "+-o Port-USB-C@1  <class AppleTCControllerType10>\n  {\n    \"IOAccessoryUSBConnectString\" = \"Host\"\n    \"ConnectionActive\" = Yes\n    \"TransportsActive\" = (\"CC\",\"USB2\")\n  }\n", nil
	}
	if got := usbCableNote(context.Background()); !strings.HasPrefix(got, "USB 2.0 cable") {
		t.Errorf("USB device side: %q", got)
	}
}

func TestCheckedWorkerCarriesFoundCable(t *testing.T) {
	conf := autoCableWorker()
	stored := conf.WithCable(nil)
	cfg := &cluster.Config{Workers: []cluster.Worker{stored}}
	usb := routeIndex(t, conf, "169.254.190.5")
	c := check(conf, usb, []bool{false, true, true}, nil, nil)
	if got := checkedWorker(cfg, c).Addrs(); !slices.Contains(got, "169.254.190.5") {
		t.Errorf("found cable missing: %v", got)
	}
	plain := cableWorker()
	c = check(plain, 0, []bool{true, true}, nil, nil)
	if got := checkedWorker(&cluster.Config{Workers: []cluster.Worker{plain}}, c).Addrs(); len(got) != 2 {
		t.Errorf("worker without AutoCable: %v", got)
	}
}

// check builds what cluster.CheckWorker returns for conf when the route at
// index used answered; used -1 means none did.
func check(conf cluster.Worker, used int, up []bool, errs []string, addrs []string) cluster.WorkerCheck {
	routes := conf.Routes()
	c := cluster.WorkerCheck{Worker: conf.Via(routes[0])}
	for i, rt := range routes {
		s := cluster.RouteState{Route: rt, Up: up[i], Used: i == used}
		if errs != nil {
			s.Error = errs[i]
		}
		c.Routes = append(c.Routes, s)
	}
	if used >= 0 {
		c.Worker = conf.Via(routes[used])
		c.Usable = true
		c.Status = &cluster.WorkerStatus{Addrs: addrs}
	}
	return c
}

func TestRouteRows(t *testing.T) {
	conf := cableWorker()
	lanOnly := cluster.Worker{Name: "box", SSH: "ivan@box", Addr: "192.168.1.20", LocalAddr: "192.168.1.10", Kind: cluster.RouteLAN}

	tests := []struct {
		name     string
		conf     cluster.Worker
		check    cluster.WorkerCheck
		tbActive bool
		want     []routeRow
	}{
		{
			name:  "cable in use",
			conf:  conf,
			check: check(conf, 0, []bool{true, true}, nil, []string{"10.100.48.2", "192.168.1.14"}),
			want: []routeRow{
				{Level: "ok", Value: "cable 10.100.48.2, in use"},
				{Level: "info", Value: "local network 192.168.1.14, fallback"},
			},
		},
		{
			name:  "LAN in use, cable unplugged",
			conf:  conf,
			check: check(conf, 1, []bool{false, true}, nil, []string{"192.168.1.14"}),
			want: []routeRow{
				{Level: "info", Value: "cable not connected, models go over the local network (slower loading)", Fix: cableHint(conf, cluster.RouteDirect)},
				{Level: "ok", Value: "local network 192.168.1.14, in use"},
			},
		},
		{
			name:  "cable up but silent",
			conf:  conf,
			check: check(conf, 1, []bool{true, true}, []string{"connection refused", ""}, []string{"192.168.1.14"}),
			want: []routeRow{
				{
					Level: "warn", Value: "cable 10.100.48.2, connected, worker does not answer",
					Why: "The cable is connected, but the worker does not answer on 10.100.48.2 (connection refused). The worker has no cable address yet (it does not listen on 10.100.48.2).",
					Fix: "ollama cluster add ivan@air (runs the setup again)",
				},
				{Level: "ok", Value: "local network 192.168.1.14, in use"},
			},
		},
		{
			name:     "cable plugged here but address missing",
			conf:     conf,
			check:    check(conf, 1, []bool{false, true}, nil, []string{"10.100.48.2", "192.168.1.14"}),
			tbActive: true,
			want: []routeRow{
				{
					Level: "warn", Value: "cable 10.100.48.2, connected, worker does not answer",
					Why: "The cable is connected, but this machine has no address 10.100.48.1 on it.",
					Fix: "ollama cluster add ivan@air (runs the setup again)",
				},
				{Level: "ok", Value: "local network 192.168.1.14, in use"},
			},
		},
		{
			name:  "single LAN route",
			conf:  lanOnly,
			check: check(lanOnly, 0, []bool{true}, nil, []string{"192.168.1.20"}),
			want:  []routeRow{{Level: "ok", Value: "local network 192.168.1.20, in use"}},
		},
		{
			name:  "no route answers",
			conf:  conf,
			check: check(conf, -1, []bool{false, true}, []string{"", "timeout"}, nil),
			want: []routeRow{
				{Level: "info", Value: "cable 10.100.48.2, not connected", Fix: cableHint(conf, cluster.RouteDirect)},
				{Level: "info", Value: "local network 192.168.1.14, no answer"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := routeRows(tt.conf, tt.check, tt.tbActive)
			if len(got) != len(tt.want) {
				t.Fatalf("got %d rows %+v, want %+v", len(got), got, tt.want)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("row %d:\n got %+v\nwant %+v", i, got[i], tt.want[i])
				}
			}
		})
	}
}

func TestRouteInUse(t *testing.T) {
	conf := cableWorker()
	if got := routeInUse(conf, conf.Via(conf.Routes()[1])); got != "local network, cable not connected" {
		t.Errorf("LAN in use: %q", got)
	}
	if got := routeInUse(conf, conf.Via(conf.Routes()[0])); got != "cable (Thunderbolt/USB4)" {
		t.Errorf("cable in use: %q", got)
	}
	old := cluster.Worker{Name: "old", Addr: "192.168.1.20"}
	if got := routeInUse(old, old); got != "" {
		t.Errorf("old worker: %q", got)
	}
}

func TestRunnerRow(t *testing.T) {
	c := cluster.WorkerCheck{Usable: true, Status: &cluster.WorkerStatus{}}
	row, ok := runnerRow(c)
	if !ok || row.Level != "warn" || row.Value != "worker build has no native runner" ||
		!strings.Contains(row.Why, "through RPC") || row.Fix != "update Ollama on the worker and start 'ollama cluster worker' again" {
		t.Fatalf("without the feature: %+v", row)
	}
	c.Status = &cluster.WorkerStatus{Features: []string{cluster.FeatureRunners}, BlobCacheBytes: 4_700_000_000, BlobCacheDir: "/Users/x/Library/Caches/ollama-cluster/blobs"}
	row, ok = runnerRow(c)
	if want := "native, model cache 4.7 GB in /Users/x/Library/Caches/ollama-cluster/blobs"; !ok || row.Level != "ok" || row.Value != want {
		t.Fatalf("with the feature: %+v, want %q", row, want)
	}
	if _, ok := runnerRow(cluster.WorkerCheck{Status: c.Status}); ok {
		t.Fatal("a row for an unusable worker")
	}
}

func TestRunnerLines(t *testing.T) {
	now := time.Now()
	w := cluster.WorkerCheck{Worker: cluster.Worker{Name: "air", Addr: "10.100.48.2"}, Status: &cluster.WorkerStatus{}}
	if got := runnerLines([]cluster.WorkerCheck{w}, "mini", now); len(got) != 0 {
		t.Fatalf("no runners: %q", got)
	}
	w.Status.Runners = []cluster.RunnerInfo{
		{Model: "llama3.1:8b", State: cluster.RunnerReady, Head: "mini", LeaseEnd: now.Add(15 * time.Second)},
		{Model: "qwen3:32b", State: cluster.RunnerStarting, Head: "studio", LeaseEnd: now.Add(-time.Second)},
	}
	got := runnerLines([]cluster.WorkerCheck{w}, "mini", now)
	if len(got) != 2 {
		t.Fatalf("lines: %q", got)
	}
	if !strings.Contains(got[0], "llama3.1:8b") || !strings.HasSuffix(got[0], "ready, lease 15 s") {
		t.Errorf("own runner: %q", got[0])
	}
	if !strings.Contains(got[1], "qwen3:32b") || !strings.HasSuffix(got[1], "starting, lease ran out, other head") {
		t.Errorf("foreign runner: %q", got[1])
	}
}

func TestBothRuleRow(t *testing.T) {
	cfg := &cluster.Config{Models: map[string]string{"llama3.1:8b": cluster.PlaceBoth, "big": cluster.PlaceWorker}}
	c := cluster.WorkerCheck{Usable: true, Status: &cluster.WorkerStatus{}}
	row, ok := bothRuleRow(cfg, c)
	if !ok || row.Value != "llama3.1:8b: this machine only" || row.Fix != "update Ollama on the worker and start 'ollama cluster worker' again" {
		t.Fatalf("without the feature: %+v %v", row, ok)
	}
	c.Status.Features = []string{cluster.FeatureRunners}
	if _, ok := bothRuleRow(cfg, c); ok {
		t.Fatal("a warning for a worker with a native runner")
	}
	c.Status.Features = nil
	if _, ok := bothRuleRow(&cluster.Config{}, c); ok {
		t.Fatal("a warning without a rule both")
	}
}
