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
	if n, ok := fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)); !ok || n != half {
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
	for n, _ := fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)); n != 11; n, _ = fileSize(filepath.Join(c.dir, ref+blobPartialSuffix)) {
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
	exists := func(b []byte) bool { _, ok := fileSize(filepath.Join(c.dir, blobOf(b))); return ok }
	if exists(old) || !exists(mid) || !exists(pinned) {
		t.Fatalf("after eviction old=%v mid=%v pinned=%v, want only old gone", exists(old), exists(mid), exists(pinned))
	}

	big := bytes.Repeat([]byte("x"), 1000)
	rec := putBlob(c, blobOf(big), 0, bytes.NewReader(big), int64(len(big)))
	if rec.Code != http.StatusInsufficientStorage {
		t.Fatalf("PUT that cannot fit = %d %s, want 507", rec.Code, rec.Body)
	}
	if exists(mid) || !exists(pinned) {
		t.Fatalf("after 507 mid=%v pinned=%v, want mid evicted and pinned kept", exists(mid), exists(pinned))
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
