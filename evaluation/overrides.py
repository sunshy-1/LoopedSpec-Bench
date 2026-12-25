"""Process-local imports for the Inkling verification kernels."""

from importlib.util import spec_from_file_location
from pathlib import Path
import sys

FILES = {
    "sglang.srt.models.inkling2": "inkling2.py",
    "sglang.kernels.ops.mamba.inkling2_sconv": "inkling2_sconv.py",
    "sglang.kernels.ops.attention.inkling2_attn_prologue": "inkling2_attn_prologue.py",
    "sglang.srt.speculative.dflash_worker_v2": "dflash_worker_v2.py",
    "sglang.srt.layers.attention.flashattention_backend": "flashattention_backend.py",
}


class LocalKernels:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname in FILES:
            file = Path(__file__).parent / "patched" / FILES[fullname]
            if file.is_file():
                return spec_from_file_location(fullname, file)


if __name__ == "sitecustomize":
    sys.meta_path.insert(0, LocalKernels())
