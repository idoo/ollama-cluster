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

	mu      sync.Mutex
	pins    map[string]int  // complete blobs a runner is using; never evicted
	writing map[string]bool // refs with an upload in progress
}

func newBlobCache(dir string, keepFree uint64) *blobCache {
	// The directory is made by the first upload, so a worker that never gets
	// a blob (and every test that builds one) leaves no trace on disk.
	return &blobCache{
		dir:      dir,
		keepFree: keepFree,
		free:     diskFree,
		pins:     map[string]int{},
		writing:  map[string]bool{},
	}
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

func fileSize(path string) (int64, bool) {
	fi, err := os.Stat(path)
	if err != nil || !fi.Mode().IsRegular() {
		return 0, false
	}
	return fi.Size(), true
}

func (c *blobCache) serveHead(w http.ResponseWriter, r *http.Request, ref string) {
	ref, err := checkRef(ref)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if n, ok := fileSize(c.path(ref)); ok {
		w.Header().Set("Content-Length", strconv.FormatInt(n, 10))
		w.WriteHeader(http.StatusOK)
		return
	}
	if n, ok := fileSize(c.path(ref) + blobPartialSuffix); ok {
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

func (c *blobCache) servePut(w http.ResponseWriter, r *http.Request, ref string) {
	ref, err := checkRef(ref)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	final := c.path(ref)
	partial := final + blobPartialSuffix

	c.mu.Lock()
	if c.writing[ref] {
		c.mu.Unlock()
		// The other upload is still appending; the offset is where it is now.
		have, _ := fileSize(partial)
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

	if _, ok := fileSize(final); ok {
		// Verified when it was renamed; there is nothing to add.
		w.WriteHeader(http.StatusCreated)
		return
	}

	have, _ := fileSize(partial)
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

	// The free-space query below needs the directory to exist.
	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		http.Error(w, "creating the blob cache: "+err.Error(), http.StatusInternalServerError)
		return
	}

	if r.ContentLength > 0 {
		if err := c.makeRoom(uint64(r.ContentLength)); err != nil {
			http.Error(w, err.Error(), http.StatusInsufficientStorage)
			return
		}
	}

	// The digest covers the whole file, so a resumed upload starts with the
	// bytes that are already here.
	sum := sha256.New()
	if have > 0 {
		old, err := os.Open(partial)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		_, err = io.Copy(sum, old)
		old.Close()
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
	}
	f, err := os.OpenFile(partial, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	// Writes and reads are told apart: a failed write is this disk's fault,
	// a failed read is a broken connection the head resumes from.
	var writeErr error
	dst := writerFunc(func(p []byte) (int, error) {
		n, err := f.Write(p)
		if err != nil {
			writeErr = err
		}
		sum.Write(p[:n])
		return n, err
	})
	got, readErr := io.Copy(dst, r.Body)
	if writeErr != nil {
		readErr = nil
	}
	closeErr := f.Close()
	if writeErr == nil {
		writeErr = closeErr
	}
	if writeErr != nil {
		http.Error(w, "writing the blob: "+writeErr.Error(), http.StatusInternalServerError)
		return
	}

	if hex.EncodeToString(sum.Sum(nil)) == strings.TrimPrefix(ref, "sha256-") {
		if err := os.Rename(partial, final); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusCreated)
		return
	}

	if readErr == nil && (r.ContentLength < 0 || got == r.ContentLength) {
		// Everything the head meant to send arrived and it is not the blob:
		// a resume could never repair it.
		os.Remove(partial)
		http.Error(w, "the uploaded data does not have the digest "+ref, http.StatusUnprocessableEntity)
		return
	}
	// The connection broke early. The partial stays for a resume; the head
	// usually never sees this answer.
	writeBlobOffset(w, http.StatusBadRequest, have+got)
}

type writerFunc func(p []byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }

// complete lists the complete blobs of the cache.
func (c *blobCache) complete() []os.FileInfo {
	entries, err := os.ReadDir(c.dir)
	if err != nil {
		return nil
	}
	var out []os.FileInfo
	for _, e := range entries {
		if _, err := checkRef(e.Name()); err != nil {
			continue
		}
		if fi, err := e.Info(); err == nil && fi.Mode().IsRegular() {
			out = append(out, fi)
		}
	}
	return out
}

// makeRoom removes the least recently used blobs no runner has pinned until
// need more bytes fit while keepFree stays free.
func (c *blobCache) makeRoom(need uint64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	for {
		free, err := c.free(c.dir)
		if err != nil {
			return fmt.Errorf("reading the free space of %s: %w", c.dir, err)
		}
		want := c.keepFree + need
		if free >= want {
			return nil
		}
		var oldest os.FileInfo
		for _, fi := range c.complete() {
			if c.pins[fi.Name()] > 0 {
				continue
			}
			if oldest == nil || fi.ModTime().Before(oldest.ModTime()) {
				oldest = fi
			}
		}
		if oldest == nil {
			return fmt.Errorf("not enough disk space in %s: %d more bytes are needed and no unused model is left to remove", c.dir, want-free)
		}
		if err := os.Remove(c.path(oldest.Name())); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("removing an unused model: %w", err)
		}
	}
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
	if _, ok := fileSize(path); !ok {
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
	for _, fi := range c.complete() {
		n += fi.Size()
	}
	return n
}
