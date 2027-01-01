# SPDX-License-Identifier: Apache-2.0
"""
Multimodal processor for VLM continuous batching.

This module handles preprocessing of multimodal inputs (images, videos)
for use with the continuous batching scheduler. It extracts processed
inputs that can be batched together efficiently.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from .models.mllm import (
    DEFAULT_FPS,
    MAX_FRAMES,
    extract_video_frames_smart,
    process_image_input,
    process_video_input,
    save_frames_to_temp,
)
from .request import ClientRequestError

logger = logging.getLogger(__name__)


@dataclass
class ProcessedMultimodalInput:
    """
    Container for processed multimodal inputs ready for batching.

    Attributes:
        input_ids: Tokenized text with image/video tokens (mx.array)
        pixel_values: Processed image tensors (mx.array)
        attention_mask: Attention mask for the input (mx.array)
        image_grid_thw: Grid info for Qwen-VL models (mx.array)
        num_images: Number of images in this input
        num_tokens: Number of tokens in input_ids
        extra_kwargs: Additional model-specific kwargs
    """

    input_ids: mx.array
    pixel_values: mx.array | None = None
    attention_mask: mx.array | None = None
    image_grid_thw: mx.array | None = None
    num_images: int = 0
    num_tokens: int = 0
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


class MultimodalProcessor:
    """
    Processor for preparing multimodal inputs for VLM batching.

    This class wraps mlx_vlm's prepare_inputs function and provides
    a clean interface for the scheduler to preprocess requests.

    Example:
        >>> processor = MultimodalProcessor(model, vlm_processor)
        >>> processed = processor.process(
        ...     prompt="What's in this image?",
        ...     images=["photo.jpg"]
        ... )
        >>> # processed.input_ids, processed.pixel_values ready for batching
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        config: Any | None = None,
    ):
        """
        Initialize the multimodal processor.

        Args:
            model: The VLM model (for config access)
            processor: The VLM processor (tokenizer + image processor)
            config: Optional model config
        """
        self.model = model
        self.processor = processor
        self.config = config or getattr(model, "config", None)

        # Get tokenizer from processor
        self.tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )

        # Get image token index if available
        self.image_token_index = (
            getattr(self.config, "image_token_index", None) if self.config else None
        )

    def process(
        self,
        prompt: str,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        video_fps: float = DEFAULT_FPS,
        video_max_frames: int = MAX_FRAMES,
        add_special_tokens: bool = True,
        **kwargs,
    ) -> ProcessedMultimodalInput:
        """
        Process multimodal inputs for batching.

        Args:
            prompt: Text prompt (already formatted with chat template)
            images: List of image paths, URLs, or base64 strings
            videos: List of video inputs
            video_fps: FPS for video frame extraction
            video_max_frames: Max frames per video
            add_special_tokens: Whether to add special tokens
            **kwargs: Additional model-specific parameters

        Returns:
            ProcessedMultimodalInput with all processed tensors
        """
        from rapid_mlx.models.mlx_vlm_vendored.inputs import prepare_inputs

        # Process raw images
        # Image-fetch failures used to be swallowed with logger.warning + continue,
        # leaving the request to proceed with an empty image list. The model would
        # then either emit an empty completion (case in #457) or hallucinate plausible
        # content from no input. Raise to surface a clean HTTP 400 at the route layer
        # — mirrors the pattern already used by mllm_batch_generator.py:485.
        all_images = []
        if images:
            for img in images:
                try:
                    path = process_image_input(img)
                except Exception as e:
                    raise ValueError(f"Failed to process image: {e}") from e
                all_images.append(path)

        # Extract frames from videos — same semantics as images above.
        if videos:
            for video in videos:
                try:
                    video_path = process_video_input(video)
                    frames = extract_video_frames_smart(
                        video_path,
                        fps=video_fps,
                        max_frames=video_max_frames,
                    )
                    frame_paths = save_frames_to_temp(frames)
                except ClientRequestError:
                    # Already client-safe (e.g. a build without OpenCV).
                    raise
                except Exception as e:
                    raise ValueError(f"Failed to process video: {e}") from e
                all_images.extend(frame_paths)
                logger.debug(f"Extracted {len(frame_paths)} frames from video")

        # Determine add_special_tokens based on model type
        if self.config and self.config.model_type in ["gemma3", "gemma3n"]:
            add_special_tokens = not hasattr(self.processor, "chat_template")

        # Prepare inputs using mlx_vlm
        inputs = prepare_inputs(
            self.processor,
            images=all_images if all_images else None,
            prompts=prompt,
            image_token_index=self.image_token_index,
            add_special_tokens=add_special_tokens,
            **kwargs,
        )

        # Extract processed tensors
        input_ids = inputs.get("input_ids")
        pixel_values = inputs.get("pixel_values")
        attention_mask = inputs.get("attention_mask")

        # Extract model-specific kwargs
        extra_kwargs = {
            k: v
            for k, v in inputs.items()
            if k not in ["input_ids", "pixel_values", "attention_mask"]
        }

        # Get image_grid_thw for Qwen-VL models
        image_grid_thw = extra_kwargs.pop("image_grid_thw", None)

        return ProcessedMultimodalInput(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            num_images=len(all_images),
            num_tokens=input_ids.size if input_ids is not None else 0,
            extra_kwargs=extra_kwargs,
        )

    def batch_pixel_values(
        self,
        pixel_values_list: list[mx.array | None],
    ) -> mx.array | None:
        """
        Batch multiple pixel_values tensors together.

        For VLM batching, we need to concatenate pixel values from
        multiple requests. This handles the case where some requests
        may not have images.

        Args:
            pixel_values_list: List of pixel_values from multiple requests

        Returns:
            Batched pixel_values or None if no images
        """
        # Filter out None values
        valid_pixels = [p for p in pixel_values_list if p is not None]

        if not valid_pixels:
            return None

        # Concatenate along batch dimension
        try:
            return mx.concatenate(valid_pixels, axis=0)
        except Exception as e:
            logger.warning(f"Failed to batch pixel_values: {e}")
            # Fall back to returning first valid
            return valid_pixels[0] if valid_pixels else None

    def batch_image_grid_thw(
        self,
        grid_thw_list: list[mx.array | None],
    ) -> mx.array | None:
        """
        Batch multiple image_grid_thw tensors together.

        Args:
            grid_thw_list: List of image_grid_thw from multiple requests

        Returns:
            Batched image_grid_thw or None
        """
        valid_grids = [g for g in grid_thw_list if g is not None]

        if not valid_grids:
            return None

        try:
            return mx.concatenate(valid_grids, axis=0)
        except Exception as e:
            logger.warning(f"Failed to batch image_grid_thw: {e}")
            return valid_grids[0] if valid_grids else None
