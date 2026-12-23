# SPDX-License-Identifier: Apache-2.0
# Adapted by Sharpe-LAI from MiaAI-Lab (Copyright 2026 MiaAI-Lab).
# Changes: fetch upstream, apply the local patch, check Zig, package notices and label the build.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04 AS build
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_VERSION=0.17.0
ARG LIBJPEG_TURBO_VERSION=3.1.4.1
ARG LIBJPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG LIBWEBP_VERSION=1.6.0
ARG LIBWEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils git build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version

# Build pinned vision decoder libraries (libjpeg-turbo 3.1.4.1 & libwebp 1.6.0) required by TensorFold --vision
RUN set -eux; \
    mkdir -p /tmp/vision-src /opt/vision-libs; \
    curl -fsSL -o /tmp/vision-src/libjpeg-turbo.tar.gz \
      "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz"; \
    echo "${LIBJPEG_TURBO_SHA256}  /tmp/vision-src/libjpeg-turbo.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/vision-src/libjpeg-turbo.tar.gz -C /tmp/vision-src; \
    cmake -S "/tmp/vision-src/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B /tmp/vision-src/jpeg-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vision-libs -DCMAKE_INSTALL_LIBDIR=lib \
      -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON; \
    cmake --build /tmp/vision-src/jpeg-build --target install; \
    curl -fsSL -o /tmp/vision-src/libwebp.tar.gz \
      "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz"; \
    echo "${LIBWEBP_SHA256}  /tmp/vision-src/libwebp.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/vision-src/libwebp.tar.gz -C /tmp/vision-src; \
    cmake -S "/tmp/vision-src/libwebp-${LIBWEBP_VERSION}" -B /tmp/vision-src/webp-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vision-libs -DCMAKE_INSTALL_LIBDIR=lib \
      -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
      -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF \
      -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF; \
    cmake --build /tmp/vision-src/webp-build --target install; \
    rm -rf /tmp/vision-src

WORKDIR /tensorfold
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF=3d0b1b5043a04b595c9ec5241af0f731054613df
ARG TF_BUILD_JOBS
RUN git init -q && git fetch --depth 1 "$TF_REPO" "$TF_REF" && \
    git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "3d0b1b5043a04b595c9ec5241af0f731054613df"
COPY patches/flashnext.patch /tmp/flashnext.patch
RUN git apply --check /tmp/flashnext.patch && git apply --whitespace=nowarn /tmp/flashnext.patch
RUN /opt/zig/zig build ${TF_BUILD_JOBS:+-j${TF_BUILD_JOBS}} -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold native
# Build libtfgrammar.so (structured output / required tool calls) from the pinned xgrammar release.
RUN set -eux; \
    git clone -q --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /opt/xgrammar; \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "97787376faee5ed8466cfad57c99855e4ce2f6aa"; \
    /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast \
      --prefix /opt/tensorfold -j"${TF_BUILD_JOBS:-$(nproc)}"; \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so; \
    rm -rf /opt/xgrammar

FROM nvidia/cuda:13.0.2-base-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libcublas-13-0 libnccl2 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o ubuntu -g ubuntu /huggingface
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=build /opt/vision-libs /opt/vision-libs
ENV PATH=/opt/tensorfold/native/bin:$PATH \
    LD_LIBRARY_PATH=/opt/vision-libs/lib:${LD_LIBRARY_PATH:-} \
    HF_HOME=/huggingface \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TENSORFOLD_LIBTURBOJPEG=/opt/vision-libs/lib/libturbojpeg.so.0 \
    TENSORFOLD_LIBWEBP=/opt/vision-libs/lib/libwebpdecoder.so.3
COPY licenses/ /opt/tensorfold/share/doc/licenses/
COPY NOTICE LICENSE CREDITS.md /opt/tensorfold/share/doc/
ARG TF_REF=3d0b1b5043a04b595c9ec5241af0f731054613df
LABEL tf.engine="tensorfold-native" tf.ref="${TF_REF}" tf.sm="121" tf.profile="flashnext-v1"
ENV CUDA_CACHE_PATH=/cache/nv
USER ubuntu
EXPOSE 8080
ENTRYPOINT ["tensorfold-native"]
CMD ["--version"]
