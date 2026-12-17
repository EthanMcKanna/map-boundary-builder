"""Compile the pixel and registration kernels for the host Python ABI."""

import platform
import shlex
import subprocess
import sys
from pathlib import Path

from pybind11.setup_helpers import ParallelCompile, Pybind11Extension, build_ext
from setuptools import setup

ParallelCompile("MAP_BOUNDARY_BUILD_JOBS", default=1, max=4).install()
sources = Path("map_boundary_builder/native")
optimization = ["/O2"] if sys.platform == "win32" else ["-O3"]
extensions = [
    Pybind11Extension(
        "_boundary_native",
        sorted(str(path) for path in sources.glob("*.cpp")),
        depends=sorted(str(path) for path in sources.glob("*.hpp")),
        cxx_std=20,
        extra_compile_args=optimization.copy(),
    )
]


def add_codec(name, *packages, headers=(), source=None, compile_args=(), link_args=()):
    def pkg_config(flag):
        output = subprocess.check_output(
            ["pkg-config", flag, *packages], text=True, stderr=subprocess.DEVNULL
        )
        return shlex.split(output)

    try:
        flags = pkg_config("--cflags") if packages else []
        libraries = pkg_config("--libs") if packages else []
    except (OSError, subprocess.CalledProcessError):
        return
    codecs = Path("map_boundary_builder/codecs")
    extensions.append(
        Pybind11Extension(
            "_boundary_" + name,
            [str(codecs / ((source or name) + ".cpp"))],
            depends=[str(codecs / h) for h in headers],
            cxx_std=20,
            extra_compile_args=optimization + flags + list(compile_args),
            extra_link_args=libraries + list(link_args),
            optional=True,
        )
    )


# ONNX Runtime handles other architectures, missing system libraries, and
# replacement graphs. The accelerators verify the entire model at load.
detector_headers = ("detector_weights.hpp", "blas.hpp", "simd.hpp", "../native/pixels.hpp")
field_headers = ("field_weights.hpp", "blas.hpp", "../native/pixels.hpp")
mask_headers = ("mask_weights.hpp", "blas.hpp", "simd.hpp", "../native/pixels.hpp")
if sys.platform == "darwin" and platform.machine() == "arm64":
    accelerate = ("-framework", "Accelerate")
    add_codec("reader", source="recognize", headers=("tiny_weights.hpp",), link_args=accelerate)
    add_codec("detector", headers=detector_headers, link_args=accelerate)
    add_codec("mask", headers=mask_headers, link_args=accelerate)
    add_codec("fields", headers=field_headers, link_args=accelerate)
elif sys.platform.startswith("linux") and platform.machine() in {"aarch64", "x86_64"}:
    for name, headers in (("detector", detector_headers), ("mask", mask_headers), ("fields", field_headers)):
        add_codec(name, "openblas", headers=headers, compile_args=("-fopenmp",), link_args=("-fopenmp",))

# Pillow and resvg cover machines without the optional codec headers.
add_codec("svg", "cairo", "expat", headers=("path.hpp", "style.hpp", "lines.hpp"))
add_codec("png", "libdeflate")
setup(ext_modules=extensions, cmdclass={"build_ext": build_ext})
