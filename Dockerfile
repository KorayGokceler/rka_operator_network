# One image with everything: rka_solve (C++), backend, built web interface, surrogate + PyTorch.
#
#   docker build -t rka:cpu .                                          # no GPU
#   docker build -t rka:cuda --build-arg TORCH_VARIANT=cu132 .         # NVIDIA Turing (RTX 20) and newer, driver >= 580
#   docker run -d --init --name rka -p 127.0.0.1:8000:8000 -v "$PWD/rka-data:/data" rka:cpu
#   docker logs rka                                                    # address with the access key (first start)
#
# TORCH_VARIANT is a folder of https://download.pytorch.org/whl/ (cpu, cu132, ...); "none" leaves PyTorch and the
# surrogate's packages out (solver and interface only). `rka up` (tools/rka) builds and starts all this by itself.
#
# Nothing below /opt is written at run time: the image also works read-only and under any user id (Apptainer).
# Two writable folders: /data (jobs, models, access key: keep it) and /work (caches: may be deleted).

# Base images by digest: the same files on every build. To take a newer base, change tag and digest together.
ARG UBUNTU=24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG NODE=22-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e

# ---------------------------------------------------------------------------------------------------- C++ solver
FROM ubuntu:${UBUNTU} AS solver
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        g++ cmake ninja-build libeigen3-dev libhdf5-dev nlohmann-json3-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY core ./core
COPY apps ./apps
# x86-64-v3 = AVX2 + FMA (Intel since 2013, AMD Zen since 2017): never -march=native, the image moves between machines
ARG RKA_MARCH=x86-64-v3
# commit written into the result files (the build context has no .git): --build-arg GIT_COMMIT=$(git rev-parse HEAD)
ARG GIT_COMMIT=
RUN cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRKA_NATIVE=OFF -DRKA_BUILD_TESTS=OFF \
        -DRKA_GIT_COMMIT="${GIT_COMMIT}" \
        -DCMAKE_CXX_FLAGS="-march=${RKA_MARCH} -mtune=generic" \
 && cmake --build /build --target rka_solve \
 && if grep -q -e "-march=native" /build/compile_commands.json; then echo "built for this CPU only"; exit 1; fi \
 && grep -q RKA_HAVE_MLFMA /build/compile_commands.json \
 && install -s -D -m 0755 /build/apps/rka_solve/rka_solve /out/rka_solve \
 && /out/rka_solve --version

# ------------------------------------------------------------------------------------------------- web interface
FROM node:${NODE} AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend ./
# the backend sends <file>.gz to browsers and cannot create them in a read-only image
RUN npm run build \
 && find dist -type f -size +1023c \( -name '*.js' -o -name '*.css' -o -name '*.html' -o -name '*.svg' \
        -o -name '*.json' -o -name '*.txt' -o -name '*.map' -o -name '*.wasm' \) -exec gzip -9 -k -n {} +

# ------------------------------------------------------------------------------------------------------- runtime
FROM ubuntu:${UBUNTU} AS runtime
# the X / GL libraries are for the gmsh wheel (it loads them even without a display)
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3 python3-venv ca-certificates libhdf5-103-1t64 libgomp1 \
        libgl1 libglu1-mesa libx11-6 libxext6 libxfixes3 libxrender1 libxcursor1 libxft2 libxinerama1 libsm6 libice6 \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# PyTorch first and alone: the largest layer, and the one that differs between the variants. torch itself comes from its
# own index only; what it needs comes from PyPI (by version: that index publishes no hashes we can lock here).
ARG TORCH_VARIANT=cpu
ARG TORCH_VERSION=2.15.0
ARG TORCH_INDEX=https://download.pytorch.org/whl
RUN if [ "$TORCH_VARIANT" != none ]; then \
        pip install --no-deps "torch==${TORCH_VERSION}+${TORCH_VARIANT}" --index-url "${TORCH_INDEX}/${TORCH_VARIANT}" \
        && pip install "torch==${TORCH_VERSION}+${TORCH_VARIANT}"; \
    fi

# Everything else: exactly the files of the lock (SHA-256 checked). "pip check" fails the build if something is missing.
COPY backend/requirements.lock backend/requirements-train.lock /opt/req/
RUN lock=/opt/req/requirements-train.lock; [ "$TORCH_VARIANT" != none ] || lock=/opt/req/requirements.lock; \
    pip install --require-hashes --no-deps -r "$lock" \
 && pip check \
 && pip freeze > /opt/pip-freeze.txt \
 && python3 -c "import gmsh, h5py, scipy, fastapi, uvicorn"

COPY --from=solver /out/rka_solve /usr/local/bin/rka_solve
COPY --from=frontend /src/dist /opt/rka/frontend/dist
COPY tools/rka /opt/rka/tools/rka
COPY python /opt/rka/python
COPY surrogate /opt/rka/surrogate
COPY backend /opt/rka/backend
COPY THIRD_PARTY_NOTICES.md /opt/rka/THIRD_PARTY_NOTICES.md
# readable for every user id whatever the modes of the checkout; the folders are mount points
RUN pip install --no-deps /opt/rka/tools/rka \
 && rm -rf /opt/rka/tools/rka/build /opt/rka/tools/rka/*.egg-info \
 && python3 -m compileall -q /opt/rka \
 && chmod -R a+rX /opt \
 && (userdel -r ubuntu 2>/dev/null || true) \
 && useradd --uid 1000 --create-home --shell /bin/bash rka \
 && mkdir -p /data /work && chmod 1777 /data /work

ENV RKA_IN_IMAGE=1 \
    RKA_TORCH_VARIANT=${TORCH_VARIANT} \
    RKA_SOLVER_PATH=/usr/local/bin/rka_solve \
    RKA_FRONTEND_DIST=/opt/rka/frontend/dist \
    RKA_DATA_DIR=/data \
    RKA_WORK_DIR=/work \
    PYTHONPATH=/opt/rka:/opt/rka/python:/opt/rka/surrogate \
    PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    LC_ALL=C.UTF-8
USER rka
WORKDIR /data
VOLUME ["/data", "/work"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 CMD ["/opt/venv/bin/rka-entry", "health"]
ENTRYPOINT ["/opt/venv/bin/rka-entry"]
CMD ["serve"]
