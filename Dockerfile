FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ pkg-config libcairo2-dev libexpat1-dev libdeflate-dev \
    && case "$(dpkg --print-architecture)" in \
        arm64) apt-get install -y --no-install-recommends libopenblas-serial-dev ;; \
        amd64) apt-get install -y --no-install-recommends libopenblas-serial-dev libsimde-dev ;; \
    esac
WORKDIR /src
COPY pyproject.toml setup.py README.md LICENSE ./
COPY map_boundary_builder ./map_boundary_builder
ARG BUILDARCH
ARG TARGETARCH
ARG MAP_BOUNDARY_BUILD_JOBS
# Large translation units can exhaust the compiler under CPU emulation.
RUN jobs=2 && if [ "$BUILDARCH" != "$TARGETARCH" ]; then jobs=1; fi \
    && MAP_BOUNDARY_BUILD_JOBS="${MAP_BOUNDARY_BUILD_JOBS:-$jobs}" pip wheel --no-deps --no-cache-dir --wheel-dir /wheels .

FROM python:3.12-slim

# cairosvg needs libcairo; opencv-headless needs glib.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libcairo2 libexpat1 libdeflate0 libglib2.0-0 libgomp1 fonts-dejavu-core fonts-liberation \
    && case "$(dpkg --print-architecture)" in arm64|amd64) apt-get install -y --no-install-recommends libopenblas0-serial ;; esac \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Models and atlases occupy most of the wheel. Mount it just for installation
# so the compressed copy does not also become a permanent image layer.
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    pip install --no-cache-dir /wheels/*.whl

ENV MAP_BOUNDARY_CACHE_DIR=/tmp/map-boundary-builder-cache \
    MAP_BOUNDARY_INDEX_DIR=/opt/map-boundary-builder/indexes \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN python -c 'import _boundary_native, _boundary_png, _boundary_svg' \
    && case "$(dpkg --print-architecture)" in \
        amd64|arm64) python -c 'import _boundary_detector, _boundary_mask' ;; \
    esac \
    && python -m map_boundary_builder.place_index

EXPOSE 8765
CMD ["map-boundary-web", "--host", "0.0.0.0", "--port", "8765"]
