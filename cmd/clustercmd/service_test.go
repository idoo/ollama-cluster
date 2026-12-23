package clustercmd

import (
	"bytes"
	"encoding/xml"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
)

func TestLaunchdPlist(t *testing.T) {
	w := cluster.Worker{Addr: "10.0.0.2", RPCPort: 50052, StatusPort: 50053, OS: "darwin"}
	args := workerArgs(w, true)
	p := launchdPlist("/Users/a b/.ollama-cluster/worker/bin/ollama", args, "/Users/a b/.ollama-cluster/worker.log")

	// a plist is XML: <dict> of <key>/<value> pairs
	var doc struct {
		Dict struct {
			Items []struct {
				XMLName xml.Name
				Text    string   `xml:",chardata"`
				Strings []string `xml:"string"`
			} `xml:",any"`
		} `xml:"dict"`
	}
	if err := xml.Unmarshal([]byte(p), &doc); err != nil {
		t.Fatalf("not XML: %v\n%s", err, p)
	}
	vals := map[string][]string{}
	items := doc.Dict.Items
	for i := 0; i+1 < len(items); i += 2 {
		v := items[i+1]
		if v.XMLName.Local == "array" {
			vals[items[i].Text] = v.Strings
		} else {
			vals[items[i].Text] = []string{v.XMLName.Local + ":" + v.Text}
		}
	}
	want := append([]string{"/Users/a b/.ollama-cluster/worker/bin/ollama"}, args...)
	if got := vals["ProgramArguments"]; strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("ProgramArguments %q, want %q", got, want)
	}
	for k, v := range map[string]string{
		"Label":             "string:" + launchdLabel,
		"StandardOutPath":   "string:/Users/a b/.ollama-cluster/worker.log",
		"StandardErrorPath": "string:/Users/a b/.ollama-cluster/worker.log",
		"KeepAlive":         "true:",
		"RunAtLoad":         "true:",
		"ThrottleInterval":  "integer:3",
		"ProcessType":       "string:Interactive",
	} {
		if got := vals[k]; len(got) != 1 || got[0] != v {
			t.Errorf("%s = %q, want %q", k, got, v)
		}
	}
}

func TestServiceStopScript(t *testing.T) {
	mac := stopNativeWorkerScript("darwin")
	for _, s := range []string{"launchctl bootout gui/$(id -u)/" + launchdLabel, "rm -f \"$HOME/Library/LaunchAgents/" + launchdLabel + ".plist\"", "rm -rf \"$HOME/.ollama-cluster/worker\""} {
		if !strings.Contains(mac, s) {
			t.Errorf("darwin stop script lacks %q:\n%s", s, mac)
		}
	}
	if strings.Contains(mac, "systemctl") {
		t.Errorf("darwin stop script uses systemctl")
	}
	if linux := stopNativeWorkerScript("linux"); !strings.Contains(linux, "systemctl --user disable --now ollama-cluster-worker.service") || strings.Contains(linux, "launchctl") {
		t.Errorf("linux stop script:\n%s", linux)
	}
	if got := workerLogHint(cluster.Worker{OS: "darwin"}); got != "tail -50 ~/.ollama-cluster/worker.log" {
		t.Errorf("darwin log hint %q", got)
	}
}

func TestPayloadMismatch(t *testing.T) {
	w := cluster.Worker{Name: "air", Addr: "10.0.0.2", OS: "darwin", Arch: "arm64"}
	if err := payloadMismatch(w, "darwin", "arm64"); err != nil {
		t.Fatal(err)
	}
	err := payloadMismatch(w, "linux", "arm64")
	if err == nil || !strings.Contains(err.Error(), "runs darwin/arm64, this Ollama is linux/arm64") || !strings.Contains(err.Error(), "scripts/build_cluster_darwin.sh") || !strings.Contains(err.Error(), "--package") {
		t.Fatalf("mismatch error: %v", err)
	}
	if err := payloadMismatch(cluster.Worker{Addr: "x", Arch: "amd64"}, "linux", "arm64"); err == nil {
		t.Fatal("arch mismatch accepted")
	}
}

func TestPayloadMagic(t *testing.T) {
	for _, c := range []struct {
		magic []byte
		want  string
	}{
		{[]byte{0x7f, 'E', 'L', 'F', 2, 1, 1}, "linux"},
		{[]byte{0xcf, 0xfa, 0xed, 0xfe, 0x0c, 0, 0, 1}, "darwin"},
		{[]byte{0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 2}, "darwin"},
		{[]byte("#!/bin/sh\n"), ""},
		{[]byte{1}, ""},
	} {
		got, err := binaryOS(bytes.NewReader(c.magic))
		if got != c.want || (c.want == "") != (err != nil) {
			t.Errorf("% x: got %q, %v; want %q", c.magic, got, err, c.want)
		}
	}

	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "lib", "ollama"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "bin", "ollama"), []byte{0x7f, 'E', 'L', 'F'}, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := checkPayloadDir(dir, "linux"); err != nil {
		t.Errorf("linux package: %v", err)
	}
	if err := checkPayloadDir(dir, "darwin"); err == nil || !strings.Contains(err.Error(), "built for linux") {
		t.Errorf("linux package for a Mac: %v", err)
	}
}
