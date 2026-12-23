package worker

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/cluster"
)

func blobOf(data []byte) string {
	s := sha256.Sum256(data)
	return "sha256-" + hex.EncodeToString(s[:])
}

func newTestBlobCache(t *testing.T) *blobCache {
	t.Helper()
	c := newBlobCache(filepath.Join(t.TempDir(), "blobs"), 0)
	// Plenty of space unless a test says otherwise.
	c.free = func(string) (uint64, error) { return 1 << 40, nil }
	return c
}

// brokenBody hands out data and then fails like a connection cut mid-upload.
type brokenBody struct{ r io.Reader }

func (b *brokenBody) Read(p []byte) (int, error) {
	n, err := b.r.Read(p)
	if err == io.EOF {
		return n, io.ErrUnexpectedEOF
	}
	return n, err
}

func putBlob(c *blobCache, ref string, offset int64, body io.Reader, length int64) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPut, "/v1/blobs/"+ref, body)
	req.ContentLength = length
	req.Header.Set(cluster.BlobOffsetHeader, strconv.FormatInt(offset, 10))
	rec := httptest.NewRecorder()
	c.servePut(rec, req, ref)
	return rec
}

func headBlob(c *blobCache, ref string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	c.serveHead(rec, httptest.NewRequest(http.MethodHead, "/v1/blobs/"+ref, nil), ref)
	return rec
}

func responseOffset(t *testing.T, rec *httptest.ResponseRecorder) int64 {
	t.Helper()
	var off cluster.BlobOffset
	if err := json.Unmarshal(rec.Body.Bytes(), &off); err != nil {
		t.Fatalf("body %q is not a BlobOffset: %v", rec.Body.String(), err)
	}
	return off.Offset
}

func TestBlobUploadComplete(t *testing.T) {
	c := newTestBlobCache(t)
	data := bytes.Repeat([]byte("gguf"), 1000)
	ref := blobOf(data)

	if rec := headBlob(c, ref); rec.Code != http.StatusNotFound {
		t.Fatalf("HEAD before upload = %d, want 404", rec.Code)
	}
	if rec := putBlob(c, ref, 0, bytes.NewReader(data), int64(len(data))); rec.Code != http.StatusCreated {
		t.Fatalf("PUT = %d %s, want 201", rec.Code, rec.Body)
	}
	got, err := os.ReadFile(filepath.Join(c.dir, ref))
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("blob on disk = %d bytes, %v", len(got), err)
	}
	if _, err := os.Stat(filepath.Join(c.dir, ref+blobPartialSuffix)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("partial still there: %v", err)
	}
	rec := headBlob(c, ref)
	if rec.Code != http.StatusOK || rec.Header().Get("Content-Length") != strconv.Itoa(len(data)) {
		t.Fatalf("HEAD = %d, Content-Length %q, want 200 and %d", rec.Code, rec.Header().Get("Content-Length"), len(data))
	}
	if c.size() != int64(len(data)) {
		t.Fatalf("size = %d, want %d", c.size(), len(data))
	}
	path, release, ok := c.acquire(ref)
	if !ok || path != filepath.Join(c.dir, ref) {
		t.Fatalf("acquire = %q, %v", path, ok)
	}
	release()
}

func TestBlobUploadResume(t *testing.T) {
	c := newTestBlobCache(t)
	data := bytes.Repeat([]byte("0123456789"), 500)
	ref := blobOf(data)
	half := int64(len(data) / 2)

	putBlob(c, ref, 0, &brokenBody{bytes.NewReader(data[:half])}, int64(len(data)))
	if n, ok, _ := fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)); !ok || n != half {
		t.Fatalf("partial = %d bytes (%v), want %d", n, ok, half)
	}
	if _, _, ok := c.acquire(ref); ok {
		t.Fatal("acquire succeeded on a partial blob")
	}
	rec := headBlob(c, ref)
	if rec.Code != http.StatusPartialContent || rec.Header().Get(cluster.BlobOffsetHeader) != strconv.FormatInt(half, 10) {
		t.Fatalf("HEAD = %d, offset %q, want 206 and %d", rec.Code, rec.Header().Get(cluster.BlobOffsetHeader), half)
	}
	if rec := putBlob(c, ref, half, bytes.NewReader(data[half:]), int64(len(data))-half); rec.Code != http.StatusCreated {
		t.Fatalf("resumed PUT = %d %s, want 201", rec.Code, rec.Body)
	}
	if got, _ := os.ReadFile(filepath.Join(c.dir, ref)); !bytes.Equal(got, data) {
		t.Fatal("resumed blob differs from the data")
	}
}

func TestBlobWrongOffset(t *testing.T) {
	c := newTestBlobCache(t)
	data := []byte("some model bytes")
	ref := blobOf(data)
	putBlob(c, ref, 0, &brokenBody{bytes.NewReader(data[:5])}, int64(len(data)))

	rec := putBlob(c, ref, 0, bytes.NewReader(data), int64(len(data)))
	if rec.Code != http.StatusConflict || responseOffset(t, rec) != 5 {
		t.Fatalf("PUT at 0 over a 5-byte partial = %d %s, want 409 offset 5", rec.Code, rec.Body)
	}
	rec = putBlob(c, blobOf([]byte("other")), 3, bytes.NewReader([]byte("er")), 2)
	if rec.Code != http.StatusConflict || responseOffset(t, rec) != 0 {
		t.Fatalf("PUT at 3 with nothing = %d %s, want 409 offset 0", rec.Code, rec.Body)
	}
}

func TestBlobWrongContent(t *testing.T) {
	c := newTestBlobCache(t)
	ref := blobOf([]byte("the real model"))
	wrong := []byte("not the model!")
	rec := putBlob(c, ref, 0, bytes.NewReader(wrong), int64(len(wrong)))
	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("PUT of wrong data = %d %s, want 422", rec.Code, rec.Body)
	}
	for _, name := range []string{ref, ref + blobPartialSuffix} {
		if _, err := os.Stat(filepath.Join(c.dir, name)); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s left behind: %v", name, err)
		}
	}
	if rec := headBlob(c, ref); rec.Code != http.StatusNotFound {
		t.Fatalf("HEAD after 422 = %d, want 404", rec.Code)
	}
}

func TestBlobSecondWriter(t *testing.T) {
	c := newTestBlobCache(t)
	data := []byte("first half|second half")
	ref := blobOf(data)
	pr, pw := io.Pipe()
	done := make(chan int)
	go func() { done <- putBlob(c, ref, 0, pr, int64(len(data))).Code }()
	if _, err := pw.Write(data[:11]); err != nil {
		t.Fatal(err)
	}
	// The pipe write returns once the handler has read the bytes; wait for them on disk.
	deadline := time.Now().Add(5 * time.Second)
	for n, _, _ := fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)); n != 11; n, _, _ = fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)) {
		if time.Now().After(deadline) {
			t.Fatalf("partial = %d bytes, want 11", n)
		}
		time.Sleep(5 * time.Millisecond)
	}

	rec := putBlob(c, ref, 11, bytes.NewReader(data[11:]), int64(len(data)-11))
	if rec.Code != http.StatusConflict || responseOffset(t, rec) != 11 {
		t.Fatalf("second PUT = %d %s, want 409 offset 11", rec.Code, rec.Body)
	}
	if _, err := pw.Write(data[11:]); err != nil {
		t.Fatal(err)
	}
	pw.Close()
	if code := <-done; code != http.StatusCreated {
		t.Fatalf("first PUT = %d, want 201", code)
	}
}

func TestBlobEviction(t *testing.T) {
	c := newTestBlobCache(t)
	c.keepFree = 100
	old, mid, pinned := []byte("old blob data"), []byte("middle blob data"), []byte("pinned blob data")
	stamp := time.Now().Add(-time.Hour)
	for i, data := range [][]byte{pinned, old, mid} {
		ref := blobOf(data)
		if rec := putBlob(c, ref, 0, bytes.NewReader(data), int64(len(data))); rec.Code != http.StatusCreated {
			t.Fatalf("seed PUT = %d", rec.Code)
		}
		ts := stamp.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(filepath.Join(c.dir, ref), ts, ts); err != nil {
			t.Fatal(err)
		}
	}
	// The pinned blob is the oldest by time, but in use; acquire also makes it the newest.
	_, release, ok := c.acquire(blobOf(pinned))
	if !ok {
		t.Fatal("acquire of a complete blob failed")
	}
	defer release()
	_, release2, _ := c.acquire(blobOf(pinned))
	release2() // one of two pins gone: still pinned

	// Free space is 100 bytes plus whatever eviction gave back since now.
	base := c.size()
	c.free = func(string) (uint64, error) {
		if gained := base - c.size(); gained > 0 {
			return 100 + uint64(gained), nil
		}
		return 100, nil
	}

	// As long as the old blob, so removing exactly that one makes room.
	data := []byte("new blob data")
	if len(data) != len(old) {
		t.Fatal("test data lengths drifted")
	}
	if rec := putBlob(c, blobOf(data), 0, bytes.NewReader(data), int64(len(data))); rec.Code != http.StatusCreated {
		t.Fatalf("PUT needing %d bytes = %d %s, want 201", len(data), rec.Code, rec.Body)
	}
	exists := func(b []byte) bool { _, ok, _ := fileSize(filepath.Join(c.dir, blobOf(b))); return ok }
	if exists(old) || !exists(mid) || !exists(pinned) {
		t.Fatalf("after eviction old=%v mid=%v pinned=%v, want only old gone", exists(old), exists(mid), exists(pinned))
	}

	big := bytes.Repeat([]byte("x"), 1000)
	rec := putBlob(c, blobOf(big), 0, bytes.NewReader(big), int64(len(big)))
	if rec.Code != http.StatusInsufficientStorage {
		t.Fatalf("PUT that cannot fit = %d %s, want 507", rec.Code, rec.Body)
	}
	// Even removing every unused blob would not make room, so none is removed.
	if !exists(mid) || !exists(data) || !exists(pinned) {
		t.Fatalf("after 507 mid=%v new=%v pinned=%v, want all kept", exists(mid), exists(data), exists(pinned))
	}
	if !bytes.Contains(rec.Body.Bytes(), []byte("more bytes are needed")) {
		t.Fatalf("507 body %q does not say how much is missing", rec.Body)
	}
	if _, err := os.Stat(filepath.Join(c.dir, blobOf(big)+blobPartialSuffix)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("507 left a partial: %v", err)
	}
}

func TestBlobBadRef(t *testing.T) {
	c := newTestBlobCache(t)
	good := blobOf([]byte("x"))
	parent := filepath.Dir(c.dir)
	for _, ref := range []string{
		"../../etc/passwd",
		"sha256-abc",
		"sha256-" + good[len("sha256-"):len(good)-1] + "g",
		"../" + good,
		"sub/" + good,
		"sha512-" + good[len("sha256-"):],
		"",
	} {
		if rec := putBlob(c, ref, 0, bytes.NewReader([]byte("x")), 1); rec.Code != http.StatusBadRequest {
			t.Errorf("PUT %q = %d, want 400", ref, rec.Code)
		}
		if rec := headBlob(c, ref); rec.Code != http.StatusBadRequest {
			t.Errorf("HEAD %q = %d, want 400", ref, rec.Code)
		}
		if _, _, ok := c.acquire(ref); ok {
			t.Errorf("acquire %q succeeded", ref)
		}
	}
	// A refused ref is refused before anything is created, the cache
	// directory included.
	if entries, _ := os.ReadDir(parent); len(entries) != 0 {
		t.Fatalf("files created by refused refs: %v", entries)
	}
}

func TestBlobDirCreatedByFirstPut(t *testing.T) {
	c := newTestBlobCache(t)
	ref := blobOf([]byte("model"))
	if rec := headBlob(c, ref); rec.Code != http.StatusNotFound {
		t.Fatalf("HEAD on a missing cache = %d, want 404", rec.Code)
	}
	if _, _, ok := c.acquire(ref); ok || c.size() != 0 {
		t.Fatalf("missing cache: acquire ok=%v size=%d, want an empty cache", ok, c.size())
	}
	if _, err := os.Stat(c.dir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("cache directory exists before any upload: %v", err)
	}
	if rec := putBlob(c, ref, 0, bytes.NewReader([]byte("model")), 5); rec.Code != http.StatusCreated {
		t.Fatalf("first PUT = %d %s, want 201", rec.Code, rec.Body)
	}
	if c.size() != 5 {
		t.Fatalf("size after first PUT = %d, want 5", c.size())
	}
}

func TestBlobChunkedRefused(t *testing.T) {
	c := newTestBlobCache(t)
	ref := blobOf([]byte("model"))
	if rec := putBlob(c, ref, 0, bytes.NewReader([]byte("model")), -1); rec.Code != http.StatusLengthRequired {
		t.Fatalf("PUT without a length = %d %s, want 411", rec.Code, rec.Body)
	}
	if _, err := os.Stat(c.dir); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a refused chunked PUT created the cache: %v", err)
	}
}

func TestBlobParallelReservation(t *testing.T) {
	c := newTestBlobCache(t)
	c.free = func(string) (uint64, error) { return 100, nil }
	first := bytes.Repeat([]byte("a"), 60)
	pr, pw := io.Pipe()
	done := make(chan int)
	go func() { done <- putBlob(c, blobOf(first), 0, pr, int64(len(first))).Code }()
	deadline := time.Now().Add(5 * time.Second)
	for {
		c.mu.Lock()
		r := c.reserved
		c.mu.Unlock()
		if r == 60 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("reserved = %d, want 60", r)
		}
		time.Sleep(5 * time.Millisecond)
	}
	// 60 bytes fit into 100 alone, but not next to the 60 in flight.
	second := bytes.Repeat([]byte("b"), 60)
	if rec := putBlob(c, blobOf(second), 0, bytes.NewReader(second), int64(len(second))); rec.Code != http.StatusInsufficientStorage {
		t.Fatalf("parallel PUT = %d %s, want 507", rec.Code, rec.Body)
	}
	pw.Write(first)
	pw.Close()
	if code := <-done; code != http.StatusCreated {
		t.Fatalf("first PUT = %d, want 201", code)
	}
	if c.reserved != 0 {
		t.Fatalf("reserved after both ended = %d, want 0", c.reserved)
	}
}

type failingWriter struct{ f io.WriteCloser }

func (w failingWriter) Write(p []byte) (int, error) { return 0, errors.New("no space left on device") }
func (w failingWriter) Close() error                { return w.f.Close() }

func TestBlobWriteErrorDropsPartial(t *testing.T) {
	c := newTestBlobCache(t)
	c.openPartial = func(path string) (io.WriteCloser, error) {
		f, err := openPartialFile(path)
		return failingWriter{f}, err
	}
	data := []byte("model bytes")
	ref := blobOf(data)
	if rec := putBlob(c, ref, 0, bytes.NewReader(data), int64(len(data))); rec.Code != http.StatusInternalServerError {
		t.Fatalf("PUT on a failing disk = %d %s, want 500", rec.Code, rec.Body)
	}
	if _, err := os.Lstat(filepath.Join(c.dir, ref+blobPartialSuffix)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("partial left after a write error: %v", err)
	}
}

func TestBlobAbandonedPartials(t *testing.T) {
	c := newTestBlobCache(t)
	c.staleAfter = time.Minute
	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		t.Fatal(err)
	}
	stale, fresh, busy := blobOf([]byte("stale")), blobOf([]byte("fresh")), blobOf([]byte("busy"))
	old := time.Now().Add(-time.Hour)
	for _, ref := range []string{stale, fresh, busy} {
		p := filepath.Join(c.dir, ref+blobPartialSuffix)
		if err := os.WriteFile(p, []byte("part"), 0o644); err != nil {
			t.Fatal(err)
		}
		if ref != fresh {
			if err := os.Chtimes(p, old, old); err != nil {
				t.Fatal(err)
			}
		}
	}
	c.writing[busy] = true
	// The first PUT of the cache sweeps, whatever it is for.
	if rec := putBlob(c, blobOf([]byte("other")), 7, bytes.NewReader([]byte("x")), 1); rec.Code != http.StatusConflict {
		t.Fatalf("PUT at a wrong offset = %d, want 409", rec.Code)
	}
	for ref, want := range map[string]bool{stale: false, fresh: true, busy: true} {
		if _, ok, _ := fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)); ok != want {
			t.Errorf("partial %s present=%v, want %v", ref[:12], ok, want)
		}
	}
}

func TestBlobEmptyPutKeepsPartial(t *testing.T) {
	c := newTestBlobCache(t)
	data := []byte("some model bytes")
	ref := blobOf(data)
	putBlob(c, ref, 0, &brokenBody{bytes.NewReader(data[:5])}, int64(len(data)))
	rec := putBlob(c, ref, 5, bytes.NewReader(nil), 0)
	if rec.Code != http.StatusConflict || responseOffset(t, rec) != 5 {
		t.Fatalf("empty PUT = %d %s, want 409 offset 5", rec.Code, rec.Body)
	}
	if n, ok, _ := fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)); !ok || n != 5 {
		t.Fatalf("partial after an empty PUT = %d (%v), want 5 bytes kept", n, ok)
	}
}

func TestBlobSymlinkRefused(t *testing.T) {
	c := newTestBlobCache(t)
	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		t.Fatal(err)
	}
	victim := filepath.Join(t.TempDir(), "victim")
	if err := os.WriteFile(victim, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	data := []byte("model")
	ref := blobOf(data)
	if err := os.Symlink(victim, filepath.Join(c.dir, ref+blobPartialSuffix)); err != nil {
		t.Skipf("no symlinks here: %v", err)
	}
	if rec := headBlob(c, ref); rec.Code != http.StatusNotFound {
		t.Fatalf("HEAD of a symlinked partial = %d, want 404", rec.Code)
	}
	if rec := putBlob(c, ref, 0, bytes.NewReader(data), int64(len(data))); rec.Code != http.StatusInternalServerError {
		t.Fatalf("PUT onto a symlinked partial = %d %s, want 500", rec.Code, rec.Body)
	}
	if got, _ := os.ReadFile(victim); string(got) != "secret" {
		t.Fatalf("the symlink target was written: %q", got)
	}

	other := blobOf([]byte("other"))
	if err := os.Symlink(victim, filepath.Join(c.dir, other)); err != nil {
		t.Fatal(err)
	}
	if _, _, ok := c.acquire(other); ok {
		t.Fatal("acquire followed a symlinked blob")
	}
	if c.size() != 0 {
		t.Fatalf("size counted a symlink: %d", c.size())
	}
}
