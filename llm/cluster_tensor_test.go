package llm

import (
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

// watchedRoute starts a route watch for a made-up llama-server whose worker
// slot is up or not as the returned switch says, and counts the stops.
func watchedRoute(t *testing.T, pid int) (up *atomic.Bool, stops *atomic.Int32) {
	t.Helper()
	oldEvery, oldGrace, oldUp := routeWatchEvery, routeGoneGrace, endpointUp
	routeWatchEvery, routeGoneGrace = 5*time.Millisecond, 40*time.Millisecond
	up, stops = &atomic.Bool{}, &atomic.Int32{}
	endpointUp = func(string) bool { return up.Load() }
	slots := map[string]string{"169.254.190.5:50052": "169.254.190.5:50052"}
	registerWorkerSlots(pid, slots)
	t.Cleanup(func() {
		unregisterWorkerSlots(pid)
		routeWatchEvery, routeGoneGrace, endpointUp = oldEvery, oldGrace, oldUp
	})
	return up, stops
}

func TestWatchWorkerRoutes(t *testing.T) {
	t.Run("cable unplugged under a loaded model", func(t *testing.T) {
		up, stops := watchedRoute(t, 5001)
		up.Store(true)
		watchWorkerRoutes(5001, workerSlotsOf(5001), func() { stops.Add(1) })
		time.Sleep(20 * time.Millisecond)
		up.Store(false)
		time.Sleep(20 * time.Millisecond)
		if stops.Load() != 0 {
			t.Fatal("stopped before the grace: a link that renegotiates is back sooner")
		}
		time.Sleep(80 * time.Millisecond)
		if stops.Load() != 1 {
			t.Fatalf("stops = %d, want the runner stopped once", stops.Load())
		}
	})
	t.Run("link back within the grace", func(t *testing.T) {
		up, stops := watchedRoute(t, 5002)
		up.Store(true)
		watchWorkerRoutes(5002, workerSlotsOf(5002), func() { stops.Add(1) })
		time.Sleep(20 * time.Millisecond)
		up.Store(false)
		time.Sleep(20 * time.Millisecond)
		up.Store(true)
		time.Sleep(80 * time.Millisecond)
		if stops.Load() != 0 {
			t.Fatal("a short break of the link stopped the runner")
		}
	})
	t.Run("route never seen up", func(t *testing.T) {
		// a container that does not see the interfaces of its host
		_, stops := watchedRoute(t, 5003)
		watchWorkerRoutes(5003, workerSlotsOf(5003), func() { stops.Add(1) })
		time.Sleep(100 * time.Millisecond)
		if stops.Load() != 0 {
			t.Fatal("a route that never looked up stopped the runner")
		}
	})
	t.Run("runner exits first", func(t *testing.T) {
		up, stops := watchedRoute(t, 5004)
		up.Store(true)
		watchWorkerRoutes(5004, workerSlotsOf(5004), func() { stops.Add(1) })
		time.Sleep(20 * time.Millisecond)
		unregisterWorkerSlots(5004)
		up.Store(false)
		time.Sleep(100 * time.Millisecond)
		if stops.Load() != 0 {
			t.Fatal("the watch outlived its runner")
		}
	})
}

func TestTensorDeviceArgs(t *testing.T) {
	got := tensorDeviceArgs("10.100.48.2:50052", "10.100.48.1:41000")
	want := []string{"--rpc", "10.100.48.2:50052,10.100.48.1:41000", "--device", "RPC0,RPC1", "--split-mode", "tensor", "--tensor-split", "1,1", "-ngl", "999", "--fit", "off"}
	if !slices.Equal(got, want) {
		t.Fatalf("got %v", got)
	}
}

func TestTensorShare(t *testing.T) {
	registerTensorPeer(4242, &tensorPeer{endpoint: "10.100.48.1:41000"})
	defer func() {
		tensorPeersMu.Lock()
		delete(tensorPeers, 4242)
		tensorPeersMu.Unlock()
	}()
	byDevice := map[string]uint64{tensorBuffer: 3000, "CUDA0": 100}
	if got := tensorShare(4242, byDevice); got != 3000 {
		t.Errorf("tensor runner: %d", got)
	}
	if got := tensorShare(1, byDevice); got != 0 {
		t.Errorf("runner without tensor parallelism: %d", got)
	}
	if !TensorParallel(4242) || TensorParallel(1) {
		t.Error("TensorParallel")
	}
}
