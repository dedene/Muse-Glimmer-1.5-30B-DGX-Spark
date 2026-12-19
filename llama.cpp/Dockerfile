# llama-server from ggml-org/llama.cpp b13502, built for the GB10 (sm_121a). Muse Glimmer 1.5's vision projector
# landed in #35153 on 2026-12-18; the newest official server-cuda13 image (b13449) predates it. Once an official
# image at b13502 or later is published, this file goes and compose pins that image instead.
# Static build, API only (no web UI), CUDA 13.0 to match driver 580.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d AS build

ARG LLAMA_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_COMMIT=fc811bad2d1cf4ddc179b4671fb7a28e81b498ae

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init -q . \
    && git remote add origin "$LLAMA_REPO" \
    && git fetch -q --depth 1 origin "$LLAMA_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$LLAMA_COMMIT" \
    && grep -q muse-glimmer src/llama-arch.cpp

# No libcuda at build time: link against the stub so the binary links, then check it exists.
RUN cmake -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=121a-real \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --config Release --target llama-server -j"$(nproc)" \
    && test -x build/bin/llama-server

FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:95318efecfd68ab3d109da5277863257b06137c84f34a87f38de970d5cd035d3

ARG LLAMA_COMMIT=fc811bad2d1cf4ddc179b4671fb7a28e81b498ae
# curl: the compose healthcheck and tools/download.sh. libgomp1: llama.cpp's CPU threads. No ffmpeg, so no video input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/build/bin/llama-server /app/llama-server
RUN test -x /app/llama-server

LABEL org.opencontainers.image.title="muse-glimmer-1.5-dgx-spark-llama.cpp" \
      org.opencontainers.image.revision="${LLAMA_COMMIT}"
