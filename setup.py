import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "reasoning_lab._native",
            ["src/bindings.cpp"],
            include_dirs=["src/reasoning_lab/include"],
            cxx_std=20,
            extra_compile_args=["/fp:strict" if sys.platform == "win32" else "-ffp-contract=off"],
        )
    ]
)
