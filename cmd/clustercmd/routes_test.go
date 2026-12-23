package clustercmd

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

func cableWorker() cluster.Worker {
	return cluster.Worker{
		Name: "air", SSH: "ivan@air", OS: "darwin",
		Addr: "10.100.48.2", LocalAddr: "10.100.48.1", Kind: cluster.RouteDirect,
		LAN: &cluster.Route{Kind: cluster.RouteLAN, Addr: "192.168.1.14", LocalAddr: "192.168.1.10"},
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

func TestRouteAddrsNeverCallsLANACable(t *testing.T) {
	got := routeAddrs(cableWorker())
	if !strings.Contains(got, "the cable address 10.100.48.2") || !strings.Contains(got, "the local network address 192.168.1.14") {
		t.Errorf("routeAddrs = %q", got)
	}
}
