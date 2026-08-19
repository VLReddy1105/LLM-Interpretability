from __future__ import annotations


def select_device(torch_module) -> str:
    """Keep hardware branching out of model and route code."""
    if torch_module.cuda.is_available():
        return "cuda"
    mps = getattr(torch_module.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
