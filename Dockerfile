# syntax=docker/dockerfile:1
# TensorFold native CUDA server for one GB10/SM12.1 device (Qwen4 MoE FP8).
# The sharpe-nl FP8 checkpoint is mounted at runtime; it is not baked into this
# image. Note: the native server's qwen4 family serves the checkpoint's FP8
# block-quantized weights directly (see README).
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS builder

ARG TF_REPO
ARG TF_REF
ARG ZIG_VERSION
ARG ZIG_SHA256
ARG TF_SM
ARG TF_RELEASE_URL
ARG TF_RELEASE_AARCH64_SHA256
# Optional cap on concurrent build jobs, passed to zig as -j<N>. Docker Desktop
# on macOS often caps the build VM at a few GiB; the CUDA compile can exhaust
# it. prepare.sh sets this to 1 on macOS; when unset, zig uses all cores.
ARG TF_BUILD_JOBS

RUN set -eux; \
    apt-get update -qq; \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils; \
    rm -rf /var/lib/apt/lists/*; \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz; \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; \
    mkdir -p /opt/zig; \
    tar -xJf /tmp/zig.tar.xz --strip-components=1 -C /opt/zig; \
    rm -f /tmp/zig.tar.xz; \
    mkdir -p /tensorfold; \
    cd /tensorfold; \
    git init -q; \
    git remote add origin "${TF_REPO}"; \
    git fetch --depth 1 origin "${TF_REF}"; \
    git checkout -q --detach FETCH_HEAD

# The -Dgpu=spark product build is the one stripped tensorfold-native server for
# a GB10 (SM12.1), with every model family's kernels including the qwen4 family
# (Flash Next); it installs to <prefix>/native/bin.
RUN set -eux; \
    cd /tensorfold; \
    /opt/zig/zig build -Dgpu=spark \
      -Dnvcc=/usr/local/cuda/bin/nvcc \
      ${TF_BUILD_JOBS:+-j${TF_BUILD_JOBS}} \
      --prefix /opt/tensorfold

# The dedicated server needs the grammar library and notices from the matching
# official TensorFold release archive. Both downloads are SHA-256 verified.
RUN set -eux; \
    curl -fsSL "${TF_RELEASE_URL}" -o /tmp/tensorfold.tar.gz; \
    echo "${TF_RELEASE_AARCH64_SHA256}  /tmp/tensorfold.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/tensorfold-release /opt/tensorfold/native/lib /opt/tensorfold/share/doc/tensorfold; \
    tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /tmp/tensorfold-release; \
    cp -a /tmp/tensorfold-release/lib/libtfgrammar.so /opt/tensorfold/native/lib/; \
    cp -a /tmp/tensorfold-release/LICENSE /tmp/tensorfold-release/NOTICE \
          /tmp/tensorfold-release/THIRD_PARTY_NOTICES.md \
          /tmp/tensorfold-release/LICENSES \
          /opt/tensorfold/share/doc/tensorfold/ 2>/dev/null || true; \
    rm -rf /tmp/tensorfold.tar.gz /tmp/tensorfold-release

FROM ${BASE_IMAGE}
ARG TF_REF
ARG TF_SM
COPY --from=builder /opt/tensorfold /opt/tensorfold
RUN ln -sf /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    /opt/tensorfold/native/bin/tensorfold-native --version || true

ENV LD_LIBRARY_PATH="/opt/tensorfold/native/lib:${LD_LIBRARY_PATH}" \
    CUDA_CACHE_PATH="/cache/nv" \
    TENSORFOLD_NO_UPDATE_CHECK="1"

LABEL org.opencontainers.image.title="Qwen4-35B-A3B FP8 Cyber single-Spark TensorFold" \
      org.opencontainers.image.source="https://github.com/ashhart/TensorFold" \
      tf.engine="tensorfold-native" \
      tf.ref="${TF_REF}" \
      tf.sm="${TF_SM}"

ENTRYPOINT ["tensorfold-native"]
