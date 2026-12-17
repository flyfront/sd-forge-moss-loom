"""prepend the vectors to the text encoder output while the conditions are computed

The hook sits on the outside of model.get_learned_conditioning and only for the
duration of one setup_conds / calculate_hr_conds call, so whatever else patches
that method (NegPiP) is neither replaced nor left behind.
"""

from contextlib import contextmanager
from functools import wraps

import torch

from modules import shared
from modules.prompt_parser import SdConditioning

from .prompt import extract


def is_moss(model) -> bool:
    return type(model).__name__ == "MOSSImage"


def _prepend(cond: torch.Tensor, vectors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([*(v.to(device=cond.device, dtype=cond.dtype) for v in vectors), cond], dim=0)


def _add(conds, vectors: list[list[torch.Tensor]]):
    """conds: one (T, 4096) per prompt, or NegPiP's dict of such lists with a (T, 1 or 2) mask"""
    if isinstance(conds, dict):
        out = dict(conds)
        out["crossattn"] = _add(conds["crossattn"], vectors)
        for key, values in conds.items():
            if key == "crossattn":
                continue
            if not key.endswith("negpip_mask"):
                raise RuntimeError(f"unknown condition {key!r}")
            # the vectors are ordinary tokens for NegPiP: weight 1, one row per vector
            out[key] = [torch.cat([m.new_ones((sum(len(t) for t in v), *m.shape[1:])), m], dim=0) if v else m for m, v in zip(values, vectors)]
        return out
    return [_prepend(c, v) if v else c for c, v in zip(conds, vectors)]


@contextmanager
def encoding(tables):
    model = shared.sd_model
    if not is_moss(model) or getattr(model, "_moss_loom_active", False):
        yield
        return

    entries = tables.entries
    own = "get_learned_conditioning" in vars(model)
    original = model.get_learned_conditioning

    @torch.inference_mode()
    def hooked(prompt):
        found = [extract(text, entries) for text in prompt]
        if not any(keys for _, keys, _ in found):
            return original(prompt)
        texts = SdConditioning([text for text, _, _ in found], copy_from=prompt)
        return _add(original(texts), [[tables.vector(k) for k in keys] for _, keys, _ in found])

    model._moss_loom_active = True
    model.get_learned_conditioning = hooked
    try:
        yield
    finally:
        if own:
            model.get_learned_conditioning = original
        else:
            del model.get_learned_conditioning
        del model._moss_loom_active


def wrap_method(p, name: str, tables):
    """run p.<name>() inside encoding()"""
    original = getattr(p, name, None)
    if original is None or getattr(original, "_moss_loom", False):
        return

    @wraps(original)
    def wrapped(*args, **kwargs):
        with encoding(tables):
            return original(*args, **kwargs)

    wrapped._moss_loom = True
    setattr(p, name, wrapped)
