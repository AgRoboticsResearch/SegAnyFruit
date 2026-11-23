"""Explicit legacy checkpoint semantics, scoped to the upstream adapter."""
from functools import partial
from types import SimpleNamespace


def configure_adapter_checkpointing(adapter_module):
    # Upstream uses cp.checkpoint in two places. Replace only its module-local
    # alias, not torch.utils.checkpoint globally. True preserves torch 2.1's
    # previous default, including recomputation and RNG handling.
    import torch.utils.checkpoint as checkpoint_module
    adapter_module.cp = SimpleNamespace(
        checkpoint=partial(checkpoint_module.checkpoint, use_reentrant=True))


def set_adapter_checkpoint_mode(adapter, enabled):
    """Toggle extractors only; the spatial-prior module stays unchanged."""
    count = 0
    for module in adapter.modules():
        if type(module).__name__ == "Extractor":
            module.with_cp = bool(enabled)
            count += 1
    if count == 0:
        raise RuntimeError("Adapter contains no checkpoint-enabled extractors")
    return count
