#!/bin/sh
# Build an ollama-cluster package for Linux with any GPU backend.
#
# The result is the layout `ollama cluster add --package` takes:
#   dist/ollama-cluster-linux-<arch>/bin/ollama
#   dist/ollama-cluster-linux-<arch>/lib/ollama/{llama-server,llama-quantize,ggml-rpc-server,lib*.so,<backend>/}
#   dist/ollama-cluster-linux-<arch>.tgz
#
# Settings (environment):
#   BACKENDS            GPU backends next to the always-built CPU base:
#                       cuda_v12 cuda_v13 rocm_v7_2 vulkan ("cpu" alone = CPU only).
#                       Default: cuda_v13 when nvcc is found, else rocm_v7_2 when
#                       hipcc is, else vulkan when glslc is, else cpu.
#   CUDA_ARCHITECTURES  e.g. 121 (DGX Spark), passed as CMAKE_CUDA_ARCHITECTURES
#   HIP_ARCHITECTURES   e.g. gfx1151, passed as AMDGPU_TARGETS
#   CPU_ALL_VARIANTS    ON or OFF (only the baseline CPU backend). Default ON, but
#                       OFF on arm64 when the compiler does not know +sme (GCC < 14)
#   VERSION             version string compiled into bin/ollama
#   IMAGE               when set, also build this Docker image with Dockerfile.cluster
#
# Needs: cmake >= 3.24, gcc/g++, Go (version from go.mod), the toolkit of each
# backend (CUDA, ROCm, Vulkan SDK/glslc). RDMA for the RPC link comes from
# libibverbs headers (apt install libibverbs-dev); without them the link is TCP.
#
#   scripts/build_cluster_linux.sh
#   BACKENDS="cuda_v13" CUDA_ARCHITECTURES=121 IMAGE=ollama-cluster:dev scripts/build_cluster_linux.sh
set -eu

cd "$(dirname "$0")/.."
[ "$(uname -s)" = Linux ] || { echo "this script builds on Linux; use scripts/build_cluster_darwin.sh on macOS" >&2; exit 1; }

VERSION=${VERSION:-$(git describe --tags --always 2>/dev/null | sed 's/^v//')-cluster}
JOBS=${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}
case "$(uname -m)" in
    x86_64) ARCH=amd64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) echo "unsupported arch: $(uname -m)" >&2; exit 1 ;;
esac
# the arm64 variant list includes armv9.2+sme, which GCC 13 (Ubuntu 24.04)
# rejects; build only the baseline CPU backend there
if [ -z "${CPU_ALL_VARIANTS:-}" ]; then
    CPU_ALL_VARIANTS=ON
    if [ "$ARCH" = arm64 ] && ! echo 'int x;' | ${CC:-cc} -march=armv9.2-a+sme -x c -c -o /dev/null - 2>/dev/null; then
        echo "note: ${CC:-cc} does not support +sme; building only the baseline arm64 CPU backend (CPU_ALL_VARIANTS=OFF)"
        CPU_ALL_VARIANTS=OFF
    fi
fi
NAME=ollama-cluster-linux-$ARCH
OUT=dist/$NAME

[ -d /usr/local/cuda/bin ] && PATH=/usr/local/cuda/bin:$PATH
[ -d /opt/rocm/bin ] && PATH=$PATH:/opt/rocm/bin
export PATH

if [ -z "${BACKENDS:-}" ]; then
    if command -v nvcc >/dev/null; then BACKENDS=cuda_v13
    elif command -v hipcc >/dev/null; then BACKENDS=rocm_v7_2
    elif command -v glslc >/dev/null; then BACKENDS=vulkan
    else BACKENDS=cpu
    fi
fi

need() {
    command -v "$1" >/dev/null || { echo "missing: $1${2:+ ($2)}" >&2; exit 1; }
}
need cmake
need go
[ -z "${IMAGE:-}" ] || need docker
for b in $BACKENDS; do
    case "$b" in
        cpu) ;;
        cuda_v12|cuda_v13) need nvcc "CUDA toolkit for $b" ;;
        rocm_v7_2) need hipcc "ROCm for $b" ;;
        vulkan) need glslc "Vulkan SDK for $b" ;;
        *) echo "unknown backend: $b (cpu cuda_v12 cuda_v13 rocm_v7_2 vulkan)" >&2; exit 1 ;;
    esac
done

# ggml turns RDMA on by itself when it finds libibverbs; say so when it won't.
if [ -e /usr/include/infiniband/verbs.h ]; then
    echo "RDMA: libibverbs found, RPC link can use RoCE/InfiniBand"
else
    echo "warning: libibverbs-dev not installed; the RPC link will be TCP only (apt install libibverbs-dev)" >&2
fi

rm -rf "$OUT" "$OUT.tgz"
mkdir -p "$OUT/bin"

# CPU base: llama-server, llama-quantize, the RPC worker (ggml-rpc-server,
# libggml-rpc) and the CPU backend. Every GPU backend loads on top of it.
cmake -S llama/server --preset cpu -DOLLAMA_RPC=ON -DGGML_CPU_ALL_VARIANTS="$CPU_ALL_VARIANTS"
cmake --build build/llama-server-cpu -j "$JOBS"
cmake --install build/llama-server-cpu --prefix "$OUT" --component llama-server

for b in $BACKENDS; do
    case "$b" in
        cpu) continue ;;
        cuda_v12|cuda_v13)
            if [ -n "${CUDA_ARCHITECTURES:-}" ]; then
                set -- --preset "llama_${b}_user_arch" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES"
            else
                set -- --preset "llama_${b}_linux"
            fi ;;
        rocm_v7_2)
            if [ -n "${HIP_ARCHITECTURES:-}" ]; then
                set -- --preset "${b}_user_arch" -DAMDGPU_TARGETS="$HIP_ARCHITECTURES"
            else
                set -- --preset "${b}_linux"
            fi ;;
        vulkan) set -- --preset vulkan ;;
    esac
    cmake -S llama/server "$@"
    cmake --build "build/llama-server-$b" -j "$JOBS"
    cmake --install "build/llama-server-$b" --prefix "$OUT" --component llama-server
done

for bin in llama-server llama-quantize ggml-rpc-server; do
    [ -x "$OUT/lib/ollama/$bin" ] || { echo "$bin missing from the build" >&2; exit 1; }
done

CGO_ENABLED=1 go build -trimpath -buildmode=pie \
    -ldflags "-w -s -X github.com/ollama/ollama/version.Version=$VERSION" \
    -o "$OUT/bin/ollama" .

# bin/ and lib/ at the top: the layout 'ollama cluster add --package' unpacks
tar -czf "$OUT.tgz" -C "$OUT" bin lib
echo "built $OUT ($VERSION, backends: $BACKENDS)"
echo "  package: $OUT.tgz"

if [ -n "${IMAGE:-}" ]; then
    # The Vulkan loader and Mesa drivers come from the distro, not the payload.
    extra=""
    case " $BACKENDS " in *" vulkan "*) extra="libvulkan1 mesa-vulkan-drivers" ;; esac
    docker build -f Dockerfile.cluster --build-arg EXTRA_PACKAGES="$extra" -t "$IMAGE" "$OUT"
    echo "built image $IMAGE"
fi
