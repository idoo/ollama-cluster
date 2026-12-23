package worker

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/cluster"
)

const blobPartialSuffix = ".partial"

// blobCache keeps the model files the head uploads, named by their SHA-256,
// so a native runner on this worker can load them from local disk.
type blobCache struct {
	dir      string
	keepFree uint64
	// free reports the free bytes of the filesystem that holds dir. It is a
	// field so a test can fake a full disk.
	free func(dir string) (uint64, error)
	// openPartial opens the partial for appending; a field so a test can make
	// the disk fail.
	openPartial func(path string) (io.WriteCloser, error)
	// staleAfter is how long a partial nobody writes may sit before it is
	// taken for abandoned and removed.
	staleAfter time.Duration
	// idle is how long an upload may send nothing before the ref is given
	// back, so a stalled head cannot hold it forever.
	idle time.Duration

	mu       sync.Mutex
	pins     map[string]int  // complete blobs a runner is using; never evicted
	writing  map[string]bool // refs with an upload in progress
	reserved uint64          // declared bytes of the uploads in progress
	swept    bool            // abandoned partials were removed once
}

func newBlobCache(dir string, keepFree uint64) *blobCache {
	// The directory is made by the first upload, so a worker that never gets
	// a blob (and every test that builds one) leaves no trace on disk.
	return &blobCache{
		dir:         dir,
		keepFree:    keepFree,
		free:        diskFree,
		openPartial: openPartialFile,
		staleAfter:  time.Hour,
		idle:        30 * time.Second,
		pins:        map[string]int{},
		writing:     map[string]bool{},
	}
}

func openPartialFile(path string) (io.WriteCloser, error) {
	return os.OpenFile(path, os.O_WRONLY|os.O_APPEND|os.O_CREATE|openNoFollow, 0o644)
}

// checkRef accepts only "sha256-<64 hex>" (or the ":" spelling). BlobRef
// alone also accepts a path whose base name is a ref, and the ref comes from
// the URL, so anything it had to cut off is refused here.
func checkRef(ref string) (string, error) {
	norm, err := cluster.BlobRef(ref)
	if err != nil {
		return "", err
	}
	hexPart := strings.TrimPrefix(norm, "sha256-")
	if norm != strings.Replace(ref, ":", "-", 1) || len(hexPart) != sha256.Size*2 {
		return "", fmt.Errorf("%q is not a blob ref", ref)
	}
	if _, err := hex.DecodeString(hexPart); err != nil {
		return "", fmt.Errorf("%q is not a blob ref", ref)
	}
	return norm, nil
}

func (c *blobCache) path(ref string) string { return filepath.Join(c.dir, ref) }

var errNotRegular = errors.New("is not a regular file")

// fileSize reports the size of a regular file without following a symlink:
// a link planted in the cache must not let an upload write, or a runner
// read, a file outside it. err is errNotRegular for anything else that
// exists under the name.
func fileSize(path string) (n int64, ok bool, err error) {
	fi, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return 0, false, nil
	}
	if err != nil {
		return 0, false, err
	}
	if !fi.Mode().IsRegular() {
		return 0, false, fmt.Errorf("%s %w", path, errNotRegular)
	}
	return fi.Size(), true, nil
}

func (c *blobCache) serveHead(w http.ResponseWriter, r *http.Request, ref string) {
	ref, err := checkRef(ref)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if n, ok, _ := fileSize(c.path(ref)); ok {
		w.Header().Set("Content-Length", strconv.FormatInt(n, 10))
		w.WriteHeader(http.StatusOK)
		return
	}
	if n, ok, _ := fileSize(c.path(ref) + blobPartialSuffix); ok {
		w.Header().Set(cluster.BlobOffsetHeader, strconv.FormatInt(n, 10))
		w.WriteHeader(http.StatusPartialContent)
		return
	}
	http.NotFound(w, r)
}

func writeBlobOffset(w http.ResponseWriter, status int, offset int64) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(cluster.BlobOffset{Offset: offset})
}

// hashFile feeds the file at path into sum without following a symlink.
func hashFile(path string, sum io.Writer) error {
	f, err := os.OpenFile(path, os.O_RDONLY|openNoFollow, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = io.Copy(sum, f)
	return err
}

func (c *blobCache) servePut(w http.ResponseWriter, r *http.Request, ref string) {
	ref, err := checkRef(ref)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	// The length is what the room is reserved for and what tells a broken
	// connection from wrong data; the head always sends it.
	if r.ContentLength < 0 {
		http.Error(w, "a blob upload needs a Content-Length", http.StatusLengthRequired)
		return
	}
	final := c.path(ref)
	partial := final + blobPartialSuffix

	c.mu.Lock()
	if !c.swept {
		c.swept = true
		c.removeAbandonedLocked()
	}
	if c.writing[ref] {
		c.mu.Unlock()
		// The other upload is still appending; the offset is where it is now.
		have, _, _ := fileSize(partial)
		writeBlobOffset(w, http.StatusConflict, have)
		return
	}
	c.writing[ref] = true
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		delete(c.writing, ref)
		c.mu.Unlock()
	}()

	if _, ok, err := fileSize(final); ok {
		// Verified when it was renamed; there is nothing to add.
		w.WriteHeader(http.StatusCreated)
		return
	} else if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	have, _, err := fileSize(partial)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	var offset int64
	if h := r.Header.Get(cluster.BlobOffsetHeader); h != "" {
		offset, err = strconv.ParseInt(h, 10, 64)
		if err != nil {
			http.Error(w, "bad "+cluster.BlobOffsetHeader+" header", http.StatusBadRequest)
			return
		}
	}
	if offset != have {
		writeBlobOffset(w, http.StatusConflict, have)
		return
	}

	// The digest covers the whole file, so a resumed upload starts with the
	// bytes that are already here.
	sum := sha256.New()
	if have > 0 {
		if err := hashFile(partial, sum); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
	}
	want := strings.TrimPrefix(ref, "sha256-")

	if r.ContentLength == 0 {
		// An empty body proves nothing about the partial, so it is never
		// dropped for one; it only completes a partial that is already whole.
		if have > 0 && hex.EncodeToString(sum.Sum(nil)) == want {
			if err := os.Rename(partial, final); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			w.WriteHeader(http.StatusCreated)
			return
		}
		writeBlobOffset(w, http.StatusConflict, have)
		return
	}

	// The free-space query below needs the directory to exist.
	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		http.Error(w, "creating the blob cache: "+err.Error(), http.StatusInternalServerError)
		return
	}
	need := uint64(r.ContentLength)
	if err := c.reserve(need); err != nil {
		http.Error(w, err.Error(), http.StatusInsufficientStorage)
		return
	}
	defer func() {
		c.mu.Lock()
		c.reserved -= need
		c.mu.Unlock()
	}()

	f, err := c.openPartial(partial)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	// Writes and reads are told apart: a failed write is this disk's fault,
	// a failed read is a broken or stalled connection the head resumes from.
	var writeErr error
	dst := writerFunc(func(p []byte) (int, error) {
		n, err := f.Write(p)
		if err != nil {
			writeErr = err
		}
		sum.Write(p[:n])
		return n, err
	})
	rc := http.NewResponseController(w)
	src := readerFunc(func(p []byte) (int, error) {
		// Refreshed before every read, so only a silent connection times out.
		// A writer without deadlines (a test recorder) just reads on.
		_ = rc.SetReadDeadline(time.Now().Add(c.idle))
		return r.Body.Read(p)
	})
	got, readErr := io.Copy(dst, io.LimitReader(src, r.ContentLength))
	_ = rc.SetReadDeadline(time.Time{})
	if writeErr != nil {
		readErr = nil
	}
	closeErr := f.Close()
	if writeErr == nil {
		writeErr = closeErr
	}
	if writeErr != nil {
		// What reached the disk is unknown, so it cannot be resumed from.
		os.Remove(partial)
		http.Error(w, "writing the blob: "+writeErr.Error(), http.StatusInternalServerError)
		return
	}

	if hex.EncodeToString(sum.Sum(nil)) == want {
		if err := os.Rename(partial, final); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusCreated)
		return
	}

	if readErr == nil && got == r.ContentLength {
		// Everything the head meant to send arrived and it is not the blob:
		// a resume could never repair it.
		os.Remove(partial)
		http.Error(w, "the uploaded data does not have the digest "+ref, http.StatusUnprocessableEntity)
		return
	}
	// The connection broke or stalled early. The partial stays for a resume;
	// the head usually never sees this answer.
	writeBlobOffset(w, http.StatusBadRequest, have+got)
}

type writerFunc func(p []byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }

type readerFunc func(p []byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }

// listBlobs lists the regular files of the cache whose names are refs, with
// suffix "" for complete blobs or blobPartialSuffix for partials.
func (c *blobCache) listBlobs(suffix string) []os.FileInfo {
	entries, err := os.ReadDir(c.dir)
	if err != nil {
		return nil
	}
	var out []os.FileInfo
	for _, e := range entries {
		name, ok := strings.CutSuffix(e.Name(), suffix)
		if !ok && suffix != "" {
			continue
		}
		if _, err := checkRef(name); err != nil {
			continue
		}
		// DirEntry.Info is an lstat, so a symlink is skipped here.
		if fi, err := e.Info(); err == nil && fi.Mode().IsRegular() {
			out = append(out, fi)
		}
	}
	return out
}

// removeAbandonedLocked deletes partials nobody is writing that have not
// grown for staleAfter: a head that gave up would otherwise hold their disk
// space forever. c.mu must be held.
func (c *blobCache) removeAbandonedLocked() {
	cutoff := time.Now().Add(-c.staleAfter)
	for _, fi := range c.listBlobs(blobPartialSuffix) {
		ref := strings.TrimSuffix(fi.Name(), blobPartialSuffix)
		if c.writing[ref] || fi.ModTime().After(cutoff) {
			continue
		}
		os.Remove(c.path(fi.Name()))
	}
}

// reserve makes room for need more bytes while keepFree stays free, counting
// the bytes other uploads in progress have reserved, and reserves them. It
// removes the least recently used blobs no runner has pinned, but only when
// that is enough: a request that cannot fit deletes nothing.
func (c *blobCache) reserve(need uint64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	want := c.keepFree + need
	avail := func() (uint64, error) {
		free, err := c.free(c.dir)
		if err != nil {
			return 0, fmt.Errorf("reading the free space of %s: %w", c.dir, err)
		}
		if free < c.reserved {
			return 0, nil
		}
		return free - c.reserved, nil
	}
	have, err := avail()
	if err != nil {
		return err
	}
	if have < want {
		c.removeAbandonedLocked()
		if have, err = avail(); err != nil {
			return err
		}
	}
	if have < want {
		var victims []os.FileInfo
		var evictable uint64
		for _, fi := range c.listBlobs("") {
			if c.pins[fi.Name()] == 0 {
				victims = append(victims, fi)
				evictable += uint64(fi.Size())
			}
		}
		if have+evictable < want {
			return fmt.Errorf("not enough disk space in %s: %d more bytes are needed even after removing every unused model", c.dir, want-have-evictable)
		}
		sort.Slice(victims, func(i, j int) bool { return victims[i].ModTime().Before(victims[j].ModTime()) })
		for _, fi := range victims {
			if err := os.Remove(c.path(fi.Name())); err != nil && !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("removing an unused model: %w", err)
			}
			if have, err = avail(); err != nil {
				return err
			}
			if have >= want {
				break
			}
		}
		if have < want {
			return fmt.Errorf("not enough disk space in %s: %d more bytes are needed", c.dir, want-have)
		}
	}
	c.reserved += need
	return nil
}

// acquire returns the path of a complete blob and pins it against eviction
// until release is called; it records the use for least-recently-used
// eviction. ok is false when the blob is not complete.
func (c *blobCache) acquire(ref string) (path string, release func(), ok bool) {
	ref, err := checkRef(ref)
	if err != nil {
		return "", nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	path = c.path(ref)
	if _, ok, _ := fileSize(path); !ok {
		return "", nil, false
	}
	c.pins[ref]++
	// The modification time is the last use: eviction sorts by it, and it
	// survives a restart of the worker.
	now := time.Now()
	_ = os.Chtimes(path, now, now)
	var once sync.Once
	return path, func() {
		once.Do(func() {
			c.mu.Lock()
			defer c.mu.Unlock()
			if c.pins[ref]--; c.pins[ref] <= 0 {
				delete(c.pins, ref)
			}
		})
	}, true
}

// size returns the bytes of the complete blobs.
func (c *blobCache) size() int64 {
	var n int64
	for _, fi := range c.listBlobs("") {
		n += fi.Size()
	}
	return n
}
