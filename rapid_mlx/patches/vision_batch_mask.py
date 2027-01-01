# SPDX-License-Identifier: Apache-2.0
"""Mask the padding of shorter sessions in every mlx-vlm text model.

Sessions of unequal length are padded on the left when they run in one batch,
and the batch cache owns the mask that hides the padding. About twenty mlx-vlm
text models ask for that mask with the *list* of layer caches. The list has no
``make_mask``, so a decode step got no mask and the shorter sessions attended
to their padding, which changed their answers.

Qwen2-VL and Qwen2.5-VL additionally cut the mask to the number of new keys
before the cache adds the older ones, so for them the cut has to move as well.

Single sessions have no padding and keep the released code path. Both parts do
nothing once mlx-vlm no longer needs them.
"""

from __future__ import annotations

import functools
import inspect
import logging
import sys
import threading

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CUT_FAMILIES = {"qwen2_vl", "qwen2_5_vl"}
_MARK = "_rapid_mlx_batch_mask"
_CUT = "mask[..., : keys.shape[-2]]"


def _first_padded(caches):
    """The first attention cache that pads its rows, if any.

    State caches also have ``left_padding`` but own no attention mask.
    """
    return next(
        (c for c in caches if hasattr(c, "left_padding") and hasattr(c, "keys")), None
    )


def _patch_mask_function() -> None:
    base = sys.modules.get("mlx_vlm.models.base")
    if base is None:  # no model of the library is loaded
        return

    released = base.create_attention_mask
    if hasattr(released, _MARK):
        return

    @functools.wraps(released)  # source checks still see the released function
    def create_attention_mask(h, cache=None, *args, **kwargs):
        if isinstance(cache, (list, tuple)):
            padded = _first_padded(cache)
            if padded is not None:
                cache = padded
        return released(h, cache, *args, **kwargs)

    setattr(create_attention_mask, _MARK, True)

    # Model modules import the function by name, so rebind the loaded ones.
    attribute = released.__name__
    for name, module in list(sys.modules.items()):
        if (
            name.startswith("mlx_vlm.models.")
            and getattr(module, attribute, None) is released
        ):
            setattr(module, attribute, create_attention_mask)


def _patch_early_cut(language) -> bool:
    import mlx.core as mx

    attention = language.Attention
    released = attention.__call__
    if released.__module__ == __name__:
        return False
    try:
        source = inspect.getsource(released)
    except OSError:  # an install without sources must still load the model
        logger.warning(
            "[vision_batch_mask] no mlx-vlm source for %s; concurrent sessions of "
            "different lengths may affect each other",
            language.__name__,
        )
        return False
    if _CUT not in source or source.index(_CUT) > source.index("update_and_fetch"):
        return False

    def call(
        self,
        x,
        mask=None,
        cache=None,
        position_ids=None,
        position_embeddings=None,
    ):
        unplaced = position_ids is None and position_embeddings is None
        if cache is None or unplaced or not isinstance(mask, mx.array):
            return released(self, x, mask, cache, position_ids, position_embeddings)
        rows, length, _ = x.shape

        def heads(values, count):
            return values.reshape(rows, length, count, self.head_dim).swapaxes(1, 2)

        queries = heads(self.q_proj(x), self.n_heads)
        keys = heads(self.k_proj(x), self.n_kv_heads)
        if position_embeddings is None:
            queries, keys = self.rotary_emb.apply_rotary(
                queries, keys, position_ids, unsqueeze_dim=1
            )
        else:
            queries, keys = language.apply_multimodal_rotary_pos_emb(
                queries, keys, *position_embeddings, unqueeze_dim=1
            )
        keys, values = cache.update_and_fetch(
            keys, heads(self.v_proj(x), self.n_kv_heads)
        )
        output = language.scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache,
            scale=self.scale,
            mask=mask[..., : keys.shape[-2]],
        )
        return self.o_proj(output.swapaxes(1, 2).reshape(rows, length, -1))

    attention.__call__ = call
    return True


def install_vision_batch_mask(model_type: str | None = None) -> None:
    """Install once; safe to call before every vision model load."""
    with _LOCK:
        _patch_mask_function()
        language = sys.modules.get(f"mlx_vlm.models.{model_type}.language")
        if model_type in _CUT_FAMILIES and language is not None:
            _patch_early_cut(language)
