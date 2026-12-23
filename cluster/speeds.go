package cluster

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"
)

const (
	// speedsFileName sits next to the cluster configuration.
	speedsFileName = "speeds.json"
	// maxSpeedModels is how many models are kept per worker; the oldest
	// comparison goes first.
	maxSpeedModels = 32
	// speedMaxAge is how long a comparison counts: machines get other work,
	// builds change.
	speedMaxAge = 30 * 24 * time.Hour
)

// Speed is what one machine did with a model, one request at a time, in
// tokens per second. Prompt is 0 when prompt processing was not measured.
type Speed struct {
	Gen    float64 `json:"gen"`
	Prompt float64 `json:"prompt,omitempty"`
}

// SpeedComparison is one model measured on this machine (Here) and on a
// worker (There), close in time.
type SpeedComparison struct {
	Model string    `json:"model"`
	Here  Speed     `json:"here"`
	There Speed     `json:"there"`
	Time  time.Time `json:"time"`
}

// ratio is how many times faster the worker generated; false when a rate is
// not a positive number.
func (c SpeedComparison) ratio() (float64, bool) {
	if !positive(c.Here.Gen) || !positive(c.There.Gen) {
		return 0, false
	}
	return c.There.Gen / c.Here.Gen, true
}

func positive(x float64) bool {
	return x > 0 && !math.IsInf(x, 0)
}

// speedsData is the content of speeds.json: the comparisons per worker
// name, newest first.
type speedsData struct {
	Workers map[string][]SpeedComparison `json:"workers"`
}

// speedStore is speeds.json of one directory. `ollama cluster bench` and
// the server both record, so every read looks whether the file changed and
// every record starts from the file. Two processes that record in the same
// instant keep the comparisons of the one that renamed last.
type speedStore struct {
	path string
	now  func() time.Time

	mu      sync.Mutex
	loaded  bool
	mtime   time.Time
	size    int64
	workers map[string][]SpeedComparison
}

func newSpeedStore(path string) *speedStore {
	return &speedStore{path: path, now: time.Now}
}

// load brings the comparisons in memory up to date with the file. A missing
// or unreadable file means no comparisons.
func (s *speedStore) load() {
	fi, err := os.Stat(s.path)
	if err != nil {
		s.loaded, s.workers = false, nil
		return
	}
	if s.loaded && fi.ModTime().Equal(s.mtime) && fi.Size() == s.size {
		return
	}
	s.loaded, s.workers = false, nil

	// stat and content come from the same open file: a rename in between
	// cannot pair the old time with the new content
	f, err := os.Open(s.path)
	if err != nil {
		return
	}
	defer f.Close()
	if fi, err = f.Stat(); err != nil {
		return
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return
	}
	s.loaded, s.mtime, s.size = true, fi.ModTime(), fi.Size()
	var d speedsData
	if json.Unmarshal(data, &d) == nil {
		s.workers = d.Workers
	}
}

func (s *speedStore) record(worker, model string, here, there Speed) error {
	if worker == "" || model == "" {
		return errors.New("a speed comparison needs the name of the worker and of the model")
	}
	c := SpeedComparison{Model: model, Here: here, There: there, Time: s.now().UTC()}
	if _, ok := c.ratio(); !ok {
		return fmt.Errorf("a speed comparison needs a generation rate above zero on both machines (this machine %v, worker %v)", here.Gen, there.Gen)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	// the file, not the memory, is what another process may have added to
	s.loaded = false
	s.load()

	workers := make(map[string][]SpeedComparison, len(s.workers)+1)
	for name, cs := range s.workers {
		workers[name] = cs
	}
	list := []SpeedComparison{c}
	for _, old := range workers[worker] {
		if old.Model != model {
			list = append(list, old)
		}
	}
	sortNewestFirst(list)
	if len(list) > maxSpeedModels {
		list = list[:maxSpeedModels]
	}
	workers[worker] = list

	if err := s.write(workers); err != nil {
		return err
	}
	s.workers = workers
	s.loaded = false
	if fi, err := os.Stat(s.path); err == nil {
		s.loaded, s.mtime, s.size = true, fi.ModTime(), fi.Size()
	}
	return nil
}

// write replaces the file in one step, so a reader sees the old content or
// the new, never a part.
func (s *speedStore) write(workers map[string][]SpeedComparison) error {
	data, err := json.MarshalIndent(speedsData{Workers: workers}, "", "  ")
	if err != nil {
		return err
	}
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, speedsFileName+".*.tmp")
	if err != nil {
		return err
	}
	_, err = tmp.Write(append(data, '\n'))
	if err == nil {
		err = tmp.Chmod(0o600)
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), s.path)
	}
	if err != nil {
		os.Remove(tmp.Name())
		return fmt.Errorf("saving the speed comparison: %w", err)
	}
	return nil
}

func (s *speedStore) comparisons(worker string) []SpeedComparison {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.load()
	list := slices.Clone(s.workers[worker])
	sortNewestFirst(list)
	return list
}

func (s *speedStore) ratio(worker string) (float64, bool) {
	oldest := s.now().Add(-speedMaxAge)
	var ratios []float64
	for _, c := range s.comparisons(worker) {
		if c.Time.Before(oldest) {
			continue
		}
		if r, ok := c.ratio(); ok {
			ratios = append(ratios, r)
		}
	}
	if len(ratios) == 0 {
		return 0, false
	}
	slices.Sort(ratios)
	mid := len(ratios) / 2
	if len(ratios)%2 == 1 {
		return ratios[mid], true
	}
	return (ratios[mid-1] + ratios[mid]) / 2, true
}

func sortNewestFirst(list []SpeedComparison) {
	slices.SortStableFunc(list, func(a, b SpeedComparison) int {
		return b.Time.Compare(a.Time)
	})
}

// speedStores holds one store per file, so all callers in this process
// share its lock.
var speedStores = struct {
	sync.Mutex
	byPath map[string]*speedStore
}{byPath: map[string]*speedStore{}}

// speeds returns the store next to the cluster configuration.
func speeds() *speedStore {
	path := filepath.Join(filepath.Dir(ConfigPath()), speedsFileName)
	speedStores.Lock()
	defer speedStores.Unlock()
	s := speedStores.byPath[path]
	if s == nil {
		s = newSpeedStore(path)
		speedStores.byPath[path] = s
	}
	return s
}

// RecordSpeeds stores one comparison of this machine with a worker: the same
// model measured on both, close in time. It replaces an earlier comparison
// of the same model.
func RecordSpeeds(worker, model string, here, there Speed) error {
	return speeds().record(worker, model, here, there)
}

// WorkerSpeedRatio returns how many times faster than this machine the
// worker generates (below 1: slower), and false while the two were never
// compared. It is the median over the models compared in the last 30 days.
func WorkerSpeedRatio(worker string) (float64, bool) {
	return speeds().ratio(worker)
}

// SpeedComparisons returns the comparisons of this machine with the worker,
// newest first, including those too old to count.
func SpeedComparisons(worker string) []SpeedComparison {
	return speeds().comparisons(worker)
}
