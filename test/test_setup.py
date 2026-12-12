# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from setuptools.dist import Distribution
from torch.utils import cpp_extension
from torch.utils.cpp_extension import BuildExtension

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SETUP_PY = _REPO_ROOT / "setup.py"


def _load_setup_namespace():
    src = _SETUP_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_SETUP_PY))
    body = []
    for node in tree.body:
        if isinstance(node, ast.If):
            segment = ast.get_source_segment(src, node) or ""
            if "check_submodules" in segment:
                continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if getattr(node.value.func, "id", None) == "setup":
                continue
        body.append(node)
    mod_tree = ast.Module(body=body, type_ignores=[])
    ns = {"__file__": str(_SETUP_PY), "__name__": "torchao_setup_test"}
    prev_cwd = os.getcwd()
    try:
        os.chdir(_REPO_ROOT)
        exec(compile(mod_tree, str(_SETUP_PY), "exec"), ns)
    finally:
        os.chdir(prev_cwd)
    return ns


@unittest.skipUnless(_SETUP_PY.is_file(), "setup.py not present in test environment")
class TestSetupExtensions(unittest.TestCase):
    def _build_cuda_extensions(self, *, freethreaded: bool):
        ns = _load_setup_namespace()
        ns["use_cpp"] = "1"
        ns["CUDA_HOME"] = "/fake/cuda"
        ns["IS_WINDOWS"] = False
        ns["get_cuda_version_from_nvcc"] = lambda: "12.8"
        ns["is_freethreaded"] = lambda: freethreaded

        prev_cwd = os.getcwd()
        try:
            os.chdir(_REPO_ROOT)
            with (
                patch.object(cpp_extension, "CUDA_HOME", "/fake/cuda"),
                patch.object(ns["torch"].version, "cuda", "12.8"),
                patch.object(ns["torch"].version, "hip", None),
                patch.object(ns["torch"], "__version__", "2.11.0"),
            ):
                return ns["get_extensions"]()
        finally:
            os.chdir(prev_cwd)

    def test_cuda_extensions_use_py_limited_api_on_standard_cpython(self):
        exts = self._build_cuda_extensions(freethreaded=False)
        by_name = {ext.name: ext for ext in exts}
        self.assertIn("torchao._C_mxfp8", by_name)
        self.assertIn("torchao._C_cutlass_90a", by_name)

        dist = Distribution({"name": "torchao", "ext_modules": exts})
        cmd = BuildExtension(dist)
        cmd.ensure_finalized()

        for name in ("torchao._C_mxfp8", "torchao._C_cutlass_90a"):
            ext = by_name[name]
            self.assertTrue(
                ext.py_limited_api,
                f"{name} must enable py_limited_api for abi3 wheels",
            )
            self.assertTrue(
                cmd.get_ext_filename(name).endswith(".abi3.so")
                or cmd.get_ext_filename(name).endswith(".pyd"),
                f"{name} emitted non-abi3 filename: {cmd.get_ext_filename(name)}",
            )
            self.assertNotIn(
                "torch_python",
                ext.libraries,
                f"{name} must not link libtorch_python when py_limited_api=True",
            )

    def test_cuda_extensions_disable_py_limited_api_on_freethreaded_cpython(self):
        exts = self._build_cuda_extensions(freethreaded=True)
        by_name = {ext.name: ext for ext in exts}
        self.assertIn("torchao._C_mxfp8", by_name)
        self.assertIn("torchao._C_cutlass_90a", by_name)

        for name in ("torchao._C_mxfp8", "torchao._C_cutlass_90a"):
            self.assertFalse(by_name[name].py_limited_api)


if __name__ == "__main__":
    unittest.main()
