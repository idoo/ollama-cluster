#!/bin/sh
# Build an ollama-cluster package for macOS (Apple Silicon, Metal).
#
# The result is the layout `ollama cluster add --package` takes:
#   dist/ollama-cluster-darwin-<arch>/bin/ollama
#   dist/ollama-cluster-darwin-<arch>/lib/ollama/{llama-server,llama-quantize,ggml-rpc-server}
#   dist/ollama-cluster-darwin-<arch>.tgz
#
# Needs: Xcode command line tools, cmake >= 3.24, Go (version from go.mod).
# Apple RDMA over Thunderbolt 5 is compiled in by llama.cpp when the SDK is
# macOS 26.2 or newer; it is weak-linked, so the binaries still run on older
# macOS (over TCP).
#
#   scripts/build_cluster_darwin.sh
#   VERSION=0.40.3-cluster scripts/build_cluster_darwin.sh
#   CODESIGN_IDENTITY="Developer ID Application: ..." scripts/build_cluster_darwin.sh
#
# A Developer ID signature matters on a worker Mac: the Application Firewall
# lets signed listeners through by itself, while an ad-hoc signed
# ggml-rpc-server waits for someone to click Allow on that Mac's screen.
set -eu

cd "$(dirname "$0")/.."
[ "$(uname -s)" = Darwin ] || { echo "this script builds on macOS; use scripts/build_cluster_linux.sh on Linux" >&2; exit 1; }

VERSION=${VERSION:-$(git describe --tags --always 2>/dev/null | sed 's/^v//')-cluster}
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
case "$(uname -m)" in
    arm64) ARCH=arm64 ;;
    x86_64) ARCH=amd64 ;;
    *) echo "unsupported arch: $(uname -m)" >&2; exit 1 ;;
esac
NAME=ollama-cluster-darwin-$ARCH
OUT=dist/$NAME
BUILD=build/llama-server-darwin

for tool in cmake go codesign otool; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done

# Metal llama-server, llama-quantize and the RPC worker, all static with the
# Metal library embedded, so the three files are the whole native payload.
cmake -S llama/server --preset darwin -DOLLAMA_RPC=ON
cmake --build "$BUILD" -j "$JOBS" --target llama-server llama-quantize ggml-rpc-server

rm -rf "$OUT" "$OUT.tgz"
mkdir -p "$OUT/bin"
# Only the llama-server component: llama.cpp's own install rules would add
# headers and static archives that nothing needs at runtime.
cmake --install "$BUILD" --prefix "$OUT" --component llama-server
for bin in llama-server llama-quantize ggml-rpc-server; do
    [ -x "$OUT/lib/ollama/$bin" ] || { echo "$bin missing from the build" >&2; exit 1; }
done

CGO_ENABLED=1 go build -trimpath \
    -ldflags "-w -s -X github.com/ollama/ollama/version.Version=$VERSION" \
    -o "$OUT/bin/ollama" .

# Apple RDMA: the link to librdma is weak, so check both the link and the
# startup line the worker prints.
if otool -L "$OUT/lib/ollama/ggml-rpc-server" | grep -q librdma; then
    rdma_link="weak link to $(otool -L "$OUT/lib/ollama/ggml-rpc-server" | awk '/librdma/{print $1}')"
else
    rdma_link="no librdma link (SDK older than macOS 26.2?)"
fi

if [ -n "${CODESIGN_IDENTITY:-}" ]; then
    # Hardened runtime + timestamp, the form the Application Firewall and
    # notarization accept. Nothing may touch the files after this.
    find "$OUT" -type f | while read -r f; do
        if file -b "$f" | grep -q Mach-O; then
            codesign --force --options runtime --timestamp -s "$CODESIGN_IDENTITY" "$f"
            codesign -v --strict "$f"
        fi
    done
else
    echo "warning: CODESIGN_IDENTITY not set; binaries stay ad-hoc signed and a worker Mac's Application Firewall will hold ggml-rpc-server until someone clicks Allow" >&2
fi

# Start the worker on loopback for a moment to read its transport line. A
# loopback listener does not trigger the Application Firewall. Port 0 is
# refused by the server, so pick a high port from the shell's pid.
log=$(mktemp)
"$OUT/lib/ollama/ggml-rpc-server" -H 127.0.0.1 -p $((59000 + $$ % 1000)) >"$log" 2>&1 &
pid=$!
i=0
while [ $i -lt 50 ] && ! grep -q 'transport' "$log"; do
    sleep 0.1
    i=$((i + 1))
done
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
transport=$(sed -n 's/^ *transport *: *//p' "$log" | head -n 1)
rm -f "$log"

# COPYFILE_DISABLE keeps macOS from adding ._* AppleDouble files (xattrs such
# as com.apple.provenance) that would land next to the binaries on a worker.
# bin/ and lib/ at the top: the layout 'ollama cluster add --package' unpacks
COPYFILE_DISABLE=1 tar -czf "$OUT.tgz" -C "$OUT" bin lib

echo "built $OUT ($VERSION)"
echo "  package  : $OUT.tgz"
echo "  rdma     : $rdma_link"
echo "  transport: ${transport:-unknown (worker did not print it)}"
