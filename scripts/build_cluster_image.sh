#!/bin/sh
# Build the ollama-cluster image natively on an NVIDIA DGX Spark.
#
# Needs: CUDA 13 toolkit (/usr/local/cuda), cmake >= 3.24, gcc/g++,
# libibverbs-dev (RDMA for the RPC link), Go (version from go.mod), Docker.
#
#   scripts/build_cluster_image.sh                    # tag ollama-cluster:<version>
#   VERSION=0.40.3-cluster scripts/build_cluster_image.sh
#
# A thin wrapper over scripts/build_cluster_linux.sh with the DGX settings;
# use that script directly for other GPUs.
set -eu

cd "$(dirname "$0")/.."
VERSION=${VERSION:-$(git describe --tags --always 2>/dev/null | sed 's/^v//')-cluster}
TAG=${TAG:-ollama-cluster:$VERSION}

# The DGX link is RDMA over ConnectX, so a build without it is a mistake here.
[ -e /usr/include/infiniband/verbs.h ] || { echo "missing: libibverbs-dev (sudo apt install libibverbs-dev)" >&2; exit 1; }

# CUDA 13 for the GB10 (compute capability 12.1). GGML_CPU_ALL_VARIANTS is off
# because the host gcc does not know every arm64 variant (+sme); the native
# CPU backend matches the DGX Spark.
VERSION=$VERSION IMAGE=$TAG BACKENDS=cuda_v13 CUDA_ARCHITECTURES=121 CPU_ALL_VARIANTS=OFF \
    exec scripts/build_cluster_linux.sh
