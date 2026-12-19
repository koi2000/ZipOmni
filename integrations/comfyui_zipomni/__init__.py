"""ComfyUI Custom Node Pack for ZipOmni (Multi-Precision SM89 Tensor Cores + Halo-4 VAE + Omni).

Install by symlinking or copying this folder into ``ComfyUI/custom_nodes/ComfyUI-ZipOmni``:
    ln -s /path/to/ZipOmni/integrations/comfyui_zipomni /path/to/ComfyUI/custom_nodes/ComfyUI-ZipOmni
"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
