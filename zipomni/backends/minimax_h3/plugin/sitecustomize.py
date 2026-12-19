"""Lazy zero-invasive auto-loader for the ZipH3 plugin on SGLang MiniMax-H3.

Defers all SGLang/PyTorch imports via a lightweight MetaPathFinder until SGLang
itself imports its runtime modules (AFTER platform & distributed initialization).
"""
import importlib.machinery
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_ACTIVE = any(
    os.environ.get(k, "").strip() not in ("", "0", "off", "false", "none")
    for k in (
        "ZIPH3_GEMM", "ZIPH3_ATTN", "ZIPH3_VAE", "ZIPH3_ZIPFLOAT_TE", "ZIPH3_TE_MODE",
        "ZIPH3_FUSED_LORA", "ZIPH3_SPARSE_SHM", "ZIPH3_DUMP_TE_OUT",
        "ZIPH3_RING_V3", "ZIPH3_SHM_RING", "ZIPH3_PROFILE", "ZIPH3_DUMP_TENSORS_DIR",
    )
)

_TARGETS = {
    "sglang.multimodal_gen.runtime.layers.linear": "linear",
    "sglang.multimodal_gen.runtime.layers.lora.linear": "lora_linear",
    "sglang.multimodal_gen.runtime.layers.usp": "usp",
    "sglang.multimodal_gen.runtime.models.dits.minimax_h3": "minimax_h3",
    "sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache": "minimax_h3_adaln_cache",
    "sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload": "layerwise_offload",
    "sglang.multimodal_gen.runtime.models.vaes.minimax_h3": "video_vae",
    "sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl": "te_encoder",
}


if _ACTIVE:
    class _ZipH3LazyHook:
        _busy = False

        def find_spec(self, fullname, path, target=None):
            if self._busy or fullname not in _TARGETS:
                return None
            self._busy = True
            try:
                spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            finally:
                self._busy = False
            if spec is None or spec.loader is None:
                return None
            orig_exec = spec.loader.exec_module
            tag = _TARGETS[fullname]

            def wrapped_exec(module):
                orig_exec(module)
                import ziph3_plugin
                ziph3_plugin.on_module_loaded(tag, module)

            spec.loader.exec_module = wrapped_exec
            return spec

    sys.meta_path.insert(0, _ZipH3LazyHook())
