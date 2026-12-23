package cluster

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"
)

// speedsTemp points the cluster configuration, and with it speeds.json, at
// a temporary directory.
func speedsTemp(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("OLLAMA_CLUSTER_CONFIG", filepath.Join(dir, "cluster.json"))
	return filepath.Join(dir, speedsFileName)
}

// clockStore is a store whose clock the test moves.
func clockStore(path string, now *time.Time) *speedStore {
	s := newSpeedStore(path)
	s.now = func() time.Time { return *now }
	return s
}

func TestSpeedRatioMedian(t *testing.T) {
	cases := []struct {
		name  string
		pairs [][2]float64 // here, there
		want  float64
	}{
		{"one model", [][2]float64{{30, 90}}, 3},
		{"two models", [][2]float64{{30, 90}, {100, 200}}, 2.5},
		{"three models", [][2]float64{{30, 90}, {100, 200}, {10, 100}}, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			speedsTemp(t)
			for i, p := range c.pairs {
				if err := RecordSpeeds("w1", fmt.Sprintf("m%d", i), Speed{Gen: p[0]}, Speed{Gen: p[1]}); err != nil {
					t.Fatal(err)
				}
			}
			got, ok := WorkerSpeedRatio("w1")
			if !ok || got != c.want {
				t.Fatalf("ratio = %v %v, want %v", got, ok, c.want)
			}
			if _, ok := WorkerSpeedRatio("w2"); ok {
				t.Fatal("a worker never compared has a ratio")
			}
		})
	}
}

func TestSpeedStaleIgnored(t *testing.T) {
	path := speedsTemp(t)
	now := time.Date(2026, 11, 1, 12, 0, 0, 0, time.UTC)
	s := clockStore(path, &now)
	if err := s.record("w1", "old", Speed{Gen: 10}, Speed{Gen: 100}); err != nil {
		t.Fatal(err)
	}
	now = now.Add(20 * 24 * time.Hour)
	if err := s.record("w1", "new", Speed{Gen: 30}, Speed{Gen: 60}); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.ratio("w1"); got != 6 {
		t.Fatalf("both count: ratio %v, want the median 6", got)
	}
	now = now.Add(11 * 24 * time.Hour) // "old" is 31 days old now
	if got, ok := s.ratio("w1"); !ok || got != 2 {
		t.Fatalf("ratio %v %v, want 2 from the newer comparison only", got, ok)
	}
	now = now.Add(30 * 24 * time.Hour)
	if _, ok := s.ratio("w1"); ok {
		t.Fatal("only stale comparisons give a ratio")
	}
	if n := len(s.comparisons("w1")); n != 2 {
		t.Fatalf("stale comparisons are still listed for display: %d", n)
	}
}

func TestSpeedNewestReplacesSameModel(t *testing.T) {
	path := speedsTemp(t)
	now := time.Date(2026, 11, 1, 12, 0, 0, 0, time.UTC)
	s := clockStore(path, &now)
	s.record("w1", "a", Speed{Gen: 10}, Speed{Gen: 50})
	now = now.Add(time.Hour)
	s.record("w1", "b", Speed{Gen: 10}, Speed{Gen: 20})
	now = now.Add(time.Hour)
	if err := s.record("w1", "a", Speed{Gen: 30, Prompt: 480}, Speed{Gen: 90, Prompt: 1100}); err != nil {
		t.Fatal(err)
	}
	cs := s.comparisons("w1")
	if len(cs) != 2 || cs[0].Model != "a" || cs[1].Model != "b" {
		t.Fatalf("comparisons %+v, want a (newest) then b", cs)
	}
	if cs[0].Here != (Speed{Gen: 30, Prompt: 480}) || cs[0].There != (Speed{Gen: 90, Prompt: 1100}) || !cs[0].Time.Equal(now) {
		t.Fatalf("a was not replaced: %+v", cs[0])
	}
	if got, _ := s.ratio("w1"); got != 2.5 {
		t.Fatalf("ratio %v, want the median of 3 and 2", got)
	}
}

func TestSpeedCorruptOrMissingFile(t *testing.T) {
	path := speedsTemp(t)
	if _, ok := WorkerSpeedRatio("w1"); ok || SpeedComparisons("w1") != nil {
		t.Fatal("a missing file has comparisons")
	}
	if err := os.WriteFile(path, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, ok := WorkerSpeedRatio("w1"); ok || SpeedComparisons("w1") != nil {
		t.Fatal("a corrupt file has comparisons")
	}
	if err := RecordSpeeds("w1", "m", Speed{Gen: 30}, Speed{Gen: 90}); err != nil {
		t.Fatalf("recording over a corrupt file: %v", err)
	}
	if got, ok := WorkerSpeedRatio("w1"); !ok || got != 3 {
		t.Fatalf("ratio %v %v after recording", got, ok)
	}
	if runtime.GOOS != "windows" {
		fi, err := os.Stat(path)
		if err != nil || fi.Mode().Perm() != 0o600 {
			t.Fatalf("speeds.json mode %v %v, want 0600", fi.Mode().Perm(), err)
		}
	}
	if left, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "*.tmp")); len(left) != 0 {
		t.Fatalf("temporary files left: %v", left)
	}
}

func TestSpeedRejectsNonPositiveRates(t *testing.T) {
	speedsTemp(t)
	for _, c := range [][2]float64{{0, 90}, {30, 0}, {-1, 90}} {
		if err := RecordSpeeds("w1", "m", Speed{Gen: c[0]}, Speed{Gen: c[1]}); err == nil {
			t.Errorf("rates %v accepted", c)
		}
	}
	if err := RecordSpeeds("", "m", Speed{Gen: 1}, Speed{Gen: 1}); err == nil {
		t.Error("a comparison without a worker name accepted")
	}
	if _, ok := WorkerSpeedRatio("w1"); ok {
		t.Fatal("a rejected comparison counts")
	}
}

func TestSpeedCapPerWorker(t *testing.T) {
	path := speedsTemp(t)
	now := time.Date(2026, 11, 1, 12, 0, 0, 0, time.UTC)
	s := clockStore(path, &now)
	for i := range maxSpeedModels + 8 {
		now = now.Add(time.Minute)
		if err := s.record("w1", fmt.Sprintf("m%02d", i), Speed{Gen: 10}, Speed{Gen: 30}); err != nil {
			t.Fatal(err)
		}
	}
	s.record("w2", "other", Speed{Gen: 10}, Speed{Gen: 30})
	cs := newSpeedStore(path).comparisons("w1")
	if len(cs) != maxSpeedModels {
		t.Fatalf("%d comparisons kept, want %d", len(cs), maxSpeedModels)
	}
	if cs[0].Model != "m39" || cs[len(cs)-1].Model != "m08" {
		t.Fatalf("kept %s .. %s, want the newest m39 .. m08", cs[0].Model, cs[len(cs)-1].Model)
	}
	if len(s.comparisons("w2")) != 1 {
		t.Fatal("the cap of one worker touched another")
	}
}

func TestSpeedConcurrentRecords(t *testing.T) {
	speedsTemp(t)
	var wg sync.WaitGroup
	for g := range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 10 {
				if err := RecordSpeeds("w1", fmt.Sprintf("g%d-%d", g, i), Speed{Gen: 10}, Speed{Gen: 20}); err != nil {
					t.Error(err)
				}
				WorkerSpeedRatio("w1")
			}
		}()
	}
	wg.Wait()
	if n := len(SpeedComparisons("w1")); n != 20 {
		t.Fatalf("%d comparisons after 20 records from two goroutines", n)
	}
}

func TestSpeedSecondStoreSeesWrites(t *testing.T) {
	path := speedsTemp(t)
	writer, reader := newSpeedStore(path), newSpeedStore(path)
	if _, ok := reader.ratio("w1"); ok {
		t.Fatal("ratio before anything was recorded")
	}
	if err := writer.record("w1", "m", Speed{Gen: 30}, Speed{Gen: 90}); err != nil {
		t.Fatal(err)
	}
	if got, ok := reader.ratio("w1"); !ok || got != 3 {
		t.Fatalf("second store: ratio %v %v, want 3", got, ok)
	}
	if err := writer.record("w1", "m", Speed{Gen: 30}, Speed{Gen: 60}); err != nil {
		t.Fatal(err)
	}
	// a file system with coarse times may keep the mtime; make it differ
	later := time.Now().Add(time.Minute)
	if err := os.Chtimes(path, later, later); err != nil {
		t.Fatal(err)
	}
	if got, _ := reader.ratio("w1"); got != 2 {
		t.Fatalf("second store after a rewrite: ratio %v, want 2", got)
	}
	// the reader records on top of what the writer wrote, not of its memory
	if err := reader.record("w1", "n", Speed{Gen: 10}, Speed{Gen: 40}); err != nil {
		t.Fatal(err)
	}
	if n := len(writer.comparisons("w1")); n != 2 {
		t.Fatalf("first store sees %d comparisons, want 2", n)
	}
}
