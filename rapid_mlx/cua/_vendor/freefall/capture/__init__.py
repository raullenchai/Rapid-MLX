"""Screen capture: continuous, change-gated, downscaled, timestamped frames."""

from .._lazy import lazy_exports

__all__ = ["ChangeGate", "FrameRing", "diff_score", "downscale", "encode_jpeg", "fit_size"]

# Loaded on first use (see _lazy): the frame ring does not load the image code.
__getattr__, __dir__ = lazy_exports(
    __name__,
    globals(),
    {
        **dict.fromkeys(("ChangeGate", "diff_score", "downscale", "encode_jpeg", "fit_size"), ".gate"),
        "FrameRing": ".ring",
    },
)
