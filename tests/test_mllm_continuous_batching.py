# SPDX-License-Identifier: Apache-2.0
"""
Tests for MLLM (Multimodal Language Model) continuous batching.

These tests verify that the MLLM batch generator and scheduler work correctly
for batching multiple multimodal requests together.

Test Cases:
- Single MLLM request works correctly
- 2, 4, 8 concurrent requests with batching
- Vision cache hits/misses
- Streaming with batching
- Mixed text-only and multimodal requests
"""

import base64
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Skip all tests if MLX is not available
try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

try:
    import mlx_lm  # noqa: F401

    HAS_MLX_LM = True
except ImportError:
    HAS_MLX_LM = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
_skip_no_mlx_lm = pytest.mark.skipif(not HAS_MLX_LM, reason="mlx-lm not available")


# Test image (small PNG)
TEST_IMAGE_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def create_test_image(path: str, size: tuple = (32, 32)) -> str:
    """Create a test image file."""
    try:
        import numpy as np
        from PIL import Image

        img = Image.fromarray(np.random.randint(0, 255, (*size, 3), dtype=np.uint8))
        img.save(path)
        return path
    except ImportError:
        # Fallback: write a minimal valid PNG
        png_data = base64.b64decode(TEST_IMAGE_B64)
        with open(path, "wb") as f:
            f.write(png_data)
        return path


class TestMLLMBatchRequest:
    """Tests for MLLMBatchRequest dataclass."""

    def test_create_request(self):
        """Test creating a basic request."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchRequest

        req = MLLMBatchRequest(
            uid=0,
            request_id="test-1",
            prompt="What's in this image?",
            images=["test.jpg"],
            max_tokens=100,
        )

        assert req.uid == 0
        assert req.request_id == "test-1"
        assert req.prompt == "What's in this image?"
        assert req.images == ["test.jpg"]
        assert req.max_tokens == 100
        assert req.num_tokens == 0
        assert req.vision_encoded is False

    def test_request_defaults(self):
        """Test default values."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchRequest

        req = MLLMBatchRequest(
            uid=1,
            request_id="test-2",
            prompt="Hello",
        )

        assert req.images is None
        assert req.videos is None
        assert req.max_tokens == 256
        assert req.temperature == 0.7
        assert req.top_p == 0.9
        assert req.output_tokens == []


class TestMLLMBatchResponse:
    """Tests for MLLMBatchResponse dataclass."""

    def test_create_response(self):
        """Test creating a response."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse

        logprobs = mx.array([0.1, 0.2, 0.3])

        resp = MLLMBatchResponse(
            uid=0,
            request_id="test-1",
            token=42,
            logprobs=logprobs,
            finish_reason=None,
        )

        assert resp.uid == 0
        assert resp.request_id == "test-1"
        assert resp.token == 42
        assert resp.finish_reason is None

    def test_finished_response(self):
        """Test response with finish reason."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse

        resp = MLLMBatchResponse(
            uid=0,
            request_id="test-1",
            token=2,  # EOS
            logprobs=mx.array([0.1]),
            finish_reason="stop",
        )

        assert resp.finish_reason == "stop"


class TestMLLMBatch:
    """Tests for MLLMBatch class."""

    def test_batch_length(self):
        """Test batch length calculation."""
        from rapid_mlx.mllm_batch_generator import MLLMBatch, MLLMBatchRequest

        requests = [
            MLLMBatchRequest(uid=i, request_id=f"req-{i}", prompt=f"prompt {i}")
            for i in range(3)
        ]

        batch = MLLMBatch(
            uids=[0, 1, 2],
            request_ids=["req-0", "req-1", "req-2"],
            y=mx.array([100, 200, 300]),
            logprobs=[mx.array([0.1]), mx.array([0.2]), mx.array([0.3])],
            max_tokens=[100, 100, 100],
            num_tokens=[0, 0, 0],
            cache=[],
            requests=requests,
        )

        assert len(batch) == 3

    def test_batch_filter(self):
        """Test filtering a batch."""
        from rapid_mlx.mllm_batch_generator import MLLMBatch, MLLMBatchRequest

        requests = [
            MLLMBatchRequest(uid=i, request_id=f"req-{i}", prompt=f"prompt {i}")
            for i in range(4)
        ]

        batch = MLLMBatch(
            uids=[0, 1, 2, 3],
            request_ids=["req-0", "req-1", "req-2", "req-3"],
            y=mx.array([100, 200, 300, 400]),
            logprobs=[
                mx.array([0.1]),
                mx.array([0.2]),
                mx.array([0.3]),
                mx.array([0.4]),
            ],
            max_tokens=[100, 100, 100, 100],
            num_tokens=[0, 0, 0, 0],
            cache=[],
            requests=requests,
        )

        # Keep only indices 1 and 3
        batch.filter([1, 3])

        assert len(batch) == 2
        assert batch.uids == [1, 3]
        assert batch.request_ids == ["req-1", "req-3"]


class TestMLLMBatchStats:
    """Tests for MLLMBatchStats."""

    def test_stats_initialization(self):
        """Test stats initialization."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchStats

        stats = MLLMBatchStats()

        assert stats.prompt_tokens == 0
        assert stats.generation_tokens == 0
        assert stats.prompt_time == 0
        assert stats.generation_time == 0
        assert stats.num_images_processed == 0

    def test_tps_calculation(self):
        """Test tokens per second calculation."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchStats

        stats = MLLMBatchStats()
        stats.prompt_tokens = 100
        stats.prompt_time = 2.0
        stats.generation_tokens = 50
        stats.generation_time = 1.0

        assert stats.prompt_tps == 50.0
        assert stats.generation_tps == 50.0

    def test_tps_zero_time(self):
        """Test TPS with zero time."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchStats

        stats = MLLMBatchStats()

        assert stats.prompt_tps == 0
        assert stats.generation_tps == 0


class TestMLLMSchedulerConfig:
    """Tests for MLLMSchedulerConfig."""

    def test_vision_pixel_bounds_default_off_and_validate(self):
        from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig

        config = MLLMSchedulerConfig()
        assert config.vision_min_pixels == 0
        assert config.vision_max_pixels == 0

        with pytest.raises(ValueError, match="must not exceed"):
            MLLMSchedulerConfig(vision_min_pixels=200, vision_max_pixels=100)

    def test_default_config(self):
        """Test default configuration."""
        from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig

        config = MLLMSchedulerConfig()

        assert config.max_num_seqs == 16
        # prefill_batch_size set equal to max_num_seqs to avoid batch extend issues
        assert config.prefill_batch_size == 16
        assert config.completion_batch_size == 16
        assert config.vision_prefill_token_budget == 8192
        assert config.enable_vision_cache is True
        assert config.vision_cache_size == 100

    def test_vision_budget_preserves_direct_large_prefill_compatibility(self):
        from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig

        assert (
            MLLMSchedulerConfig(prefill_step_size=16_384).vision_prefill_token_budget
            == 16_384
        )
        assert (
            MLLMSchedulerConfig(prefill_step_size=512).vision_prefill_token_budget
            == 512
        )
        assert (
            MLLMSchedulerConfig(
                prefill_step_size=512,
                vision_prefill_token_budget=12_000,
            ).vision_prefill_token_budget
            == 12_000
        )

    def test_custom_config(self):
        """Test custom configuration."""
        from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig

        config = MLLMSchedulerConfig(
            max_num_seqs=8,
            prefill_batch_size=2,
            completion_batch_size=8,
            enable_vision_cache=False,
        )

        assert config.max_num_seqs == 8
        assert config.prefill_batch_size == 2
        assert config.completion_batch_size == 8
        assert config.enable_vision_cache is False


class TestMLLMRequest:
    """Tests for MLLMRequest dataclass."""

    def test_create_request(self):
        """Test creating an MLLM request."""
        from rapid_mlx.mllm_scheduler import MLLMRequest
        from rapid_mlx.request import RequestStatus

        req = MLLMRequest(
            request_id="req-1",
            prompt="Describe this image",
            images=["image.jpg"],
        )

        assert req.request_id == "req-1"
        assert req.prompt == "Describe this image"
        assert req.images == ["image.jpg"]
        assert req.status == RequestStatus.WAITING
        assert req.output_text == ""


class TestMLLMSchedulerOutput:
    """Tests for MLLMSchedulerOutput."""

    def test_empty_output(self):
        """Test empty scheduler output."""
        from rapid_mlx.mllm_scheduler import MLLMSchedulerOutput

        output = MLLMSchedulerOutput()

        assert output.scheduled_request_ids == []
        assert output.num_scheduled_tokens == 0
        assert output.finished_request_ids == set()
        assert output.outputs == []
        assert output.has_work is False


class TestMultimodalProcessorBatch:
    """Tests for MultimodalProcessor batch methods."""

    def test_process_resolves_vendored_prepare_inputs(self, monkeypatch):
        """The second lane-facing call site must use the vendored closure."""
        from rapid_mlx.models.mlx_vlm_vendored import inputs as vendored_inputs
        from rapid_mlx.multimodal_processor import MultimodalProcessor

        seen = {}

        def _prepare(processor, **kwargs):
            seen.update(kwargs)
            return {
                "input_ids": mx.array([[1, 2, 3]]),
                "attention_mask": mx.array([[1, 1, 1]]),
                "pixel_values": None,
            }

        monkeypatch.setattr(vendored_inputs, "prepare_inputs", _prepare)
        processor = MultimodalProcessor(
            SimpleNamespace(),
            SimpleNamespace(tokenizer=object()),
        )

        result = processor.process("hello", add_special_tokens=False)

        assert seen == {
            "images": None,
            "prompts": "hello",
            "image_token_index": None,
            "add_special_tokens": False,
        }
        assert result.input_ids.tolist() == [[1, 2, 3]]
        assert result.num_tokens == 3

    def test_process_keeps_the_no_opencv_video_error_typed(self, monkeypatch):
        """Streaming exposes only ClientRequestError text, so the no-OpenCV
        rejection must not be re-wrapped as a plain ValueError."""
        from rapid_mlx import multimodal_processor as mp
        from rapid_mlx.models import mllm as mllm_models
        from rapid_mlx.request import ClientRequestError

        def no_opencv(_path, **_kwargs):
            raise ClientRequestError(mllm_models.VIDEO_INPUT_UNAVAILABLE_MESSAGE)

        monkeypatch.setattr(mp, "process_video_input", lambda video: video)
        monkeypatch.setattr(mp, "extract_video_frames_smart", no_opencv)
        processor = mp.MultimodalProcessor(
            SimpleNamespace(), SimpleNamespace(tokenizer=object())
        )

        with pytest.raises(ClientRequestError) as caught:
            processor.process("describe", videos=["clip.mp4"])
        assert str(caught.value) == mllm_models.VIDEO_INPUT_UNAVAILABLE_MESSAGE

    def test_batch_pixel_values_empty(self):
        """Test batching empty pixel values."""
        from rapid_mlx.multimodal_processor import MultimodalProcessor

        # Create mock processor
        mock_model = MagicMock()
        mock_processor = MagicMock()

        processor = MultimodalProcessor(mock_model, mock_processor)

        result = processor.batch_pixel_values([None, None])
        assert result is None

    def test_batch_pixel_values_single(self):
        """Test batching single pixel value."""
        from rapid_mlx.multimodal_processor import MultimodalProcessor

        mock_model = MagicMock()
        mock_processor = MagicMock()

        processor = MultimodalProcessor(mock_model, mock_processor)

        pixels = mx.ones((1, 3, 32, 32))
        result = processor.batch_pixel_values([pixels])

        assert result is not None
        assert result.shape == (1, 3, 32, 32)

    def test_batch_pixel_values_multiple(self):
        """Test batching multiple pixel values."""
        from rapid_mlx.multimodal_processor import MultimodalProcessor

        mock_model = MagicMock()
        mock_processor = MagicMock()

        processor = MultimodalProcessor(mock_model, mock_processor)

        pixels1 = mx.ones((1, 3, 32, 32))
        pixels2 = mx.ones((1, 3, 32, 32)) * 2

        result = processor.batch_pixel_values([pixels1, pixels2])

        assert result is not None
        assert result.shape == (2, 3, 32, 32)

    def test_batch_image_grid_thw(self):
        """Test batching image grid thw."""
        from rapid_mlx.multimodal_processor import MultimodalProcessor

        mock_model = MagicMock()
        mock_processor = MagicMock()

        processor = MultimodalProcessor(mock_model, mock_processor)

        grid1 = mx.array([[1, 4, 4]])
        grid2 = mx.array([[1, 8, 8]])

        result = processor.batch_image_grid_thw([grid1, grid2])

        assert result is not None
        assert result.shape[0] == 2

    def test_prepare_for_batch(self):
        """Test prepare_for_batch method."""
        from rapid_mlx.multimodal_processor import (
            MultimodalProcessor,
            ProcessedMultimodalInput,
        )

        mock_model = MagicMock()
        mock_processor = MagicMock()

        processor = MultimodalProcessor(mock_model, mock_processor)

        # Create processed inputs
        inputs = [
            ProcessedMultimodalInput(
                input_ids=mx.array([1, 2, 3]),
                pixel_values=mx.ones((1, 3, 32, 32)),
                num_images=1,
                num_tokens=3,
            ),
            ProcessedMultimodalInput(
                input_ids=mx.array([4, 5, 6, 7, 8]),
                pixel_values=mx.ones((1, 3, 32, 32)),
                num_images=1,
                num_tokens=5,
            ),
        ]

        input_ids, batch_kwargs, padding = processor.prepare_for_batch(inputs)

        # Check left-padding
        assert input_ids.shape == (2, 5)  # max length is 5
        assert padding == [2, 0]  # first input needs 2 padding

    def test_compute_vision_hash(self):
        """Test vision hash computation."""
        from rapid_mlx.multimodal_processor import MultimodalProcessor

        mock_model = MagicMock()
        mock_processor = MagicMock()

        processor = MultimodalProcessor(mock_model, mock_processor)

        pixels = mx.ones((1, 3, 32, 32))
        hash1 = processor.compute_vision_hash(pixels)
        hash2 = processor.compute_vision_hash(pixels)

        # Same input should give same hash
        assert hash1 == hash2
        assert len(hash1) == 16  # SHA256 truncated to 16 chars


class TestVisionCache:
    """Tests for VLM cache functionality."""

    def test_cache_creation(self):
        """Test VLM cache creation."""
        from rapid_mlx.mllm_cache import MLLMCacheManager

        cache = MLLMCacheManager(max_entries=10)

        assert len(cache) == 0
        assert cache.max_size == 10

    def test_cache_miss(self):
        """Test cache miss."""
        from rapid_mlx.mllm_cache import MLLMCacheManager

        cache = MLLMCacheManager()

        result, hit = cache.fetch_cache(["image.jpg"], "prompt")

        assert result is None
        assert hit is False
        assert cache.stats.misses == 1

    def test_cache_store_and_fetch(self):
        """Test storing and fetching from cache."""
        from rapid_mlx.mllm_cache import MLLMCacheManager

        cache = MLLMCacheManager()

        # Store cache
        test_cache = [{"key": "value"}]
        cache.store_cache(["image.jpg"], "prompt", test_cache, num_tokens=100)

        # Fetch cache
        result, hit = cache.fetch_cache(["image.jpg"], "prompt")

        assert result is not None
        assert hit is True
        assert cache.stats.hits == 1
        assert cache.stats.tokens_saved == 100

    def test_cache_eviction(self):
        """Test cache eviction when full."""
        from rapid_mlx.mllm_cache import MLLMCacheManager

        cache = MLLMCacheManager(max_entries=2)

        # Fill cache
        cache.store_cache(["img1.jpg"], "prompt1", [1], num_tokens=10)
        cache.store_cache(["img2.jpg"], "prompt2", [2], num_tokens=20)

        assert len(cache) == 2

        # Add one more (should evict oldest)
        cache.store_cache(["img3.jpg"], "prompt3", [3], num_tokens=30)

        assert len(cache) == 2
        assert cache.stats.evictions == 1

        # img1 should be evicted
        _, hit = cache.fetch_cache(["img1.jpg"], "prompt1")
        assert hit is False


class TestVisionEmbeddingCacheHash:
    """Regression tests for vision_embedding_cache hash correctness (PR #22)."""

    def test_image_order_produces_different_hashes(self):
        """Reversed image order must produce a different cache key."""
        from rapid_mlx.vision_embedding_cache import compute_images_hash

        h1 = compute_images_hash(["img_a.jpg", "img_b.jpg"])
        h2 = compute_images_hash(["img_b.jpg", "img_a.jpg"])
        assert h1 != h2, "Image order must be significant for cache keys"

    def test_full_file_hash_no_64kb_collision(self):
        """Two files differing only after 64KB must produce different hashes."""
        import os
        import tempfile

        from rapid_mlx.vision_embedding_cache import compute_image_hash

        # Create two files with identical first 64KB but different tails
        prefix = b"\x00" * 65536
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f1:
            f1.write(prefix + b"AAAA")
            path1 = f1.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f2:
            f2.write(prefix + b"BBBB")
            path2 = f2.name

        try:
            h1 = compute_image_hash(path1)
            h2 = compute_image_hash(path2)
            assert h1 != h2, "Files differing after 64KB must have different hashes"
        finally:
            os.unlink(path1)
            os.unlink(path2)


@_skip_no_mlx_lm
class TestVideoFpsForwarding:
    """Regression tests for video_fps/video_max_frames forwarding (PR #22)."""

    def test_mllm_request_carries_video_params(self):
        """MLLMRequest should store video_fps and video_max_frames."""
        from rapid_mlx.mllm_scheduler import MLLMRequest

        req = MLLMRequest(
            request_id="test-video",
            prompt="Describe this video",
            video_fps=4.0,
            video_max_frames=64,
        )
        assert req.video_fps == 4.0
        assert req.video_max_frames == 64

    def test_batch_request_carries_video_params(self):
        """MLLMBatchRequest should store video_fps and video_max_frames."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchRequest

        req = MLLMBatchRequest(
            uid=0,
            request_id="test-video",
            prompt="Describe",
            video_fps=5.0,
            video_max_frames=32,
        )
        assert req.video_fps == 5.0
        assert req.video_max_frames == 32

    def test_add_request_forwards_video_params(self):
        """add_request should store video params on the MLLMRequest."""
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_processor.tokenizer = MagicMock()

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())

        req_id = scheduler.add_request(
            prompt="test",
            videos=["video.mp4"],
            video_fps=10.0,
            video_max_frames=50,
        )

        request = scheduler.requests[req_id]
        assert request.video_fps == 10.0
        assert request.video_max_frames == 50

    def test_schedule_waiting_forwards_video_params(self):
        """_schedule_waiting should copy video params to MLLMBatchRequest."""
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_processor.tokenizer = MagicMock()

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        scheduler._ensure_batch_generator()

        scheduler.add_request(
            prompt="test",
            videos=["video.mp4"],
            video_fps=3.0,
            video_max_frames=24,
        )

        scheduled = scheduler._schedule_waiting()
        assert len(scheduled) == 1

        # Check the batch request in the generator
        bg = scheduler.batch_generator
        assert len(bg.unprocessed_requests) == 1
        batch_req = bg.unprocessed_requests[0]
        assert batch_req.video_fps == 3.0
        assert batch_req.video_max_frames == 24

    def test_schedule_waiting_forwards_exact_benchmark_contract(self):
        """Pre-tokenized work and ignore-EOS remain request-local."""
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_processor.tokenizer = MagicMock()
        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())

        scheduler.add_request(
            prompt=[11, 12, 13],
            ignore_eos=True,
            top_k=7,
            min_p=0.05,
            seed=23,
        )
        scheduler._schedule_waiting()

        assert scheduler.batch_generator is not None
        batch_req = scheduler.batch_generator.unprocessed_requests[0]
        assert batch_req.prompt == [11, 12, 13]
        assert batch_req.ignore_eos is True
        assert batch_req.top_k == 7
        assert batch_req.min_p == 0.05
        assert batch_req.seed == 23

    def test_ignore_eos_suppresses_only_model_control_stops(self):
        from rapid_mlx.mllm_batch_generator import (
            MLLMBatchRequest,
            _is_control_stop_token,
        )

        normal = MLLMBatchRequest(uid=1, request_id="normal", prompt="hi")
        benchmark = MLLMBatchRequest(
            uid=2, request_id="benchmark", prompt=[1, 2], ignore_eos=True
        )

        assert _is_control_stop_token(99, {99}, normal) is True
        assert _is_control_stop_token(99, {99}, benchmark) is False
        assert _is_control_stop_token(98, {99}, benchmark) is False

    def test_request_sampler_uses_every_registered_sampling_control(self, monkeypatch):
        from rapid_mlx import mllm_batch_generator as batch_module
        from rapid_mlx.mllm_batch_generator import MLLMBatchRequest, _request_sampler

        observed = []

        def fake_sampler(**kwargs):
            observed.append(("unseeded", kwargs))
            return object()

        def fake_seeded_sampler(**kwargs):
            observed.append(("seeded", kwargs))
            return object()

        monkeypatch.setattr(batch_module, "make_sampler", fake_sampler)
        monkeypatch.setattr(batch_module, "make_seeded_sampler", fake_seeded_sampler)

        request = MLLMBatchRequest(
            uid=1,
            request_id="sampled",
            prompt=[1, 2],
            temperature=0.7,
            top_p=0.9,
            top_k=11,
            min_p=0.04,
        )
        first = _request_sampler(request)
        assert _request_sampler(request) is first
        assert observed == [
            (
                "unseeded",
                {"temp": 0.7, "top_p": 0.9, "min_p": 0.04, "top_k": 11},
            )
        ]

        request.seed = 29
        seeded = _request_sampler(request)
        assert seeded is not first
        assert observed[-1] == (
            "seeded",
            {
                "seed": 29,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.04,
                "top_k": 11,
            },
        )

    def test_pretokenized_text_prompt_bypasses_processor_round_trip(self):
        """Exact registered IDs must reach MLX without decode/re-tokenize."""
        from rapid_mlx.mllm_batch_generator import (
            MLLMBatchGenerator,
            MLLMBatchRequest,
        )

        generator = object.__new__(MLLMBatchGenerator)
        request = MLLMBatchRequest(
            uid=1, request_id="benchmark", prompt=[101, 202, 303]
        )

        generator._preprocess_request(request)

        assert request.input_ids.tolist() == [[101, 202, 303]]
        assert request.pixel_values is None
        assert request.extra_kwargs == {}


@_skip_no_mlx_lm
class TestMLLMEosContract:
    """The MLLM generator must honor the loaded model's EOS contract."""

    def test_model_config_eos_reaches_batch_generator(self):
        """A processor/model EOS mismatch must still terminate generation.

        Qwen3.5's processor tokenizer uses ``<|im_end|>`` while the loaded
        multimodal model resolves ``<|endoftext|>`` as its model EOS.  The
        latter is the token emitted by the affected title-generation path.
        """
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        tokenizer = SimpleNamespace(eos_token_id=248046)
        processor = SimpleNamespace(tokenizer=tokenizer)
        model = SimpleNamespace(config=SimpleNamespace(eos_token_id=248044))

        scheduler = MLLMScheduler(model, processor, MLLMSchedulerConfig())
        scheduler._ensure_batch_generator()

        assert scheduler.stop_tokens == {248044, 248046}
        assert scheduler.batch_generator is not None
        assert scheduler.batch_generator.stop_tokens == {248044, 248046}

    def test_nested_text_config_eos_is_a_supported_fallback(self):
        """Raw config-shaped MLLM models may retain EOS under text_config."""
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=11))
        model = SimpleNamespace(config={"text_config": {"eos_token_id": [12, 13]}})

        scheduler = MLLMScheduler(model, processor, MLLMSchedulerConfig())

        assert scheduler.stop_tokens == {11, 12, 13}

    def test_boolean_model_eos_is_not_a_token_id(self):
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=11))
        model = SimpleNamespace(config=SimpleNamespace(eos_token_id=True))

        scheduler = MLLMScheduler(model, processor, MLLMSchedulerConfig())

        assert scheduler.stop_tokens == {11}

    def test_request_logits_processor_reaches_batch_generator(self):
        """Structured-output state stays request-local through admission."""
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        constraint = MagicMock()
        processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=7))
        model = SimpleNamespace(config=SimpleNamespace(eos_token_id=7))
        scheduler = MLLMScheduler(model, processor, MLLMSchedulerConfig())

        scheduler.add_request(prompt="title", logits_processors=[constraint])
        scheduler._schedule_waiting()

        assert scheduler.batch_generator is not None
        assert scheduler.batch_generator.active_batch is None
        assert scheduler.batch_generator.unprocessed_requests[0].logits_processors == [
            constraint
        ]


@_skip_no_mlx_lm
class TestMLLMSchedulerStopSequences:
    """Regression tests for stop sequence forwarding (PR #21)."""

    def test_mllm_request_carries_stop(self):
        """MLLMRequest should carry text-based stop sequences."""
        from rapid_mlx.mllm_scheduler import MLLMRequest

        req = MLLMRequest(
            request_id="test-stop",
            prompt="Hello",
            stop=["###", "\n\n"],
        )
        assert req.stop == ["###", "\n\n"]

    def test_mllm_request_default_stop_empty(self):
        """MLLMRequest.stop should default to empty list."""
        from rapid_mlx.mllm_scheduler import MLLMRequest

        req = MLLMRequest(request_id="test-default", prompt="Hello")
        assert req.stop == []

    def test_empty_stop_string_uses_normal_text_accumulation(self):
        """Empty stop entries are ineffective and must not bypass streaming text
        accumulation.
        """
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["hel", "lo"])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer
        mock_tokenizer.decode.side_effect = AssertionError(
            "empty stop entries should not trigger stop matching decodes"
        )

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-empty-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=[""],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=i,
                logprobs=mx.array([0.1]),
                finish_reason=None,
                cached_tokens=7,
            )
            for i in range(2)
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == set()
        assert [o.new_text for o in outputs] == ["hel", "lo"]
        assert [o.output_text for o in outputs] == ["hel", "hello"]
        assert request.output_text == "hello"
        assert request.cached_tokens == 7
        assert mock_tokenizer.decode.call_count == 0

    def test_process_batch_responses_stop_string(self):
        """_process_batch_responses should finish request when stop string found."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        # Create scheduler with mocks
        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        # Simulate tokenizer decoding:
        # Token 10 -> "Hello", Token 20 -> " world", Token 30 -> "###end"
        mock_tokenizer.decode.side_effect = lambda ids: {
            (10,): "Hello",
            (20,): " world",
            (30,): "###end",
            (10, 20): "Hello world",
            (10, 20, 30): "Hello world###end",
        }.get(tuple(ids), "")

        config = MLLMSchedulerConfig()
        scheduler = MLLMScheduler(mock_model, mock_processor, config)

        # Create a request with stop sequences
        request = MLLMRequest(
            request_id="req-1",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=100),
            stop=["###"],
        )
        request.output_tokens = [10, 20]  # Already has "Hello world"
        request.num_output_tokens = 2

        scheduler.running["req-1"] = request
        scheduler.uid_to_request_id[0] = "req-1"

        # Process a response with token 30 (contains "###")
        response = MLLMBatchResponse(
            uid=0,
            request_id="req-1",
            token=30,
            logprobs=mx.array([0.1]),
            finish_reason=None,  # BatchGenerator didn't detect stop
        )

        outputs, finished_ids = scheduler._process_batch_responses([response])

        assert "req-1" in finished_ids
        assert outputs[0].finished is True
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].matched_stop == "###"
        # Output text should be trimmed at stop string
        assert outputs[0].output_text == "Hello world"
        # new_text must be cleared so the stop string isn't streamed
        assert outputs[0].new_text == ""

    def test_stop_string_no_match_does_not_full_decode_per_token(self):
        """Long no-match streams must not re-decode all output tokens.

        The previous MLLM stop-string path called
        ``tokenizer.decode(request.output_tokens)`` on every generated
        token, making no-match streaming O(n^2). The rolling tail
        matcher should need zero full decodes until an actual match.
        """
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class FakeDetok:
            last_segment = ""
            text = ""

            def reset(self):
                self.last_segment = ""
                self.text = ""

            def add_token(self, token):
                self.last_segment = "x"
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer
        mock_tokenizer.decode.side_effect = AssertionError(
            "full decode should not run on no-match stop checks"
        )

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-no-match",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=100),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = FakeDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=i,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            )
            for i in range(128)
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert len(outputs) == 128
        assert finished_ids == set()
        assert mock_tokenizer.decode.call_count == 0

    def test_stop_string_uses_streamed_text_when_detokenizer_buffers(self):
        """Stop offsets must follow text emitted by the streaming detokenizer.

        Some tokenizers hold partial bytes and release text only on a
        later token. The rolling matcher must not advance offsets from a
        fresh full decode while the streaming surface has emitted
        nothing, otherwise stop trimming can leak or drop bytes at that
        boundary.
        """
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class BufferingDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["", "helloSTOPtail"])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer
        mock_tokenizer.decode.side_effect = AssertionError(
            "stop offsets must use streamed detokenizer text"
        )

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-buffered-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = BufferingDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=i,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            )
            for i in range(2)
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[1].new_text == "hello"
        assert outputs[1].finish_reason == "stop"
        assert outputs[1].output_text == "hello"
        assert mock_tokenizer.decode.call_count == 0

    def test_stop_string_split_across_chunks_does_not_leak_prefix(self):
        """Hold back enough tail text to hide stop prefixes split by chunks."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["helloST", "OPtail"])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer
        mock_tokenizer.decode.side_effect = AssertionError(
            "split stop checks should not full-decode"
        )

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-split-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=i,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            )
            for i in range(2)
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == "hell"
        assert outputs[1].new_text == "o"
        assert outputs[1].output_text == "hello"
        assert "ST" not in "".join(o.new_text for o in outputs)
        assert mock_tokenizer.decode.call_count == 0

    def test_stop_holdback_flushes_when_generation_finishes_without_match(self):
        """A no-match terminal chunk must release the held stop tail."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["hello", " world"])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-finish-no-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=0,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            ),
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=1,
                logprobs=mx.array([0.1]),
                finish_reason="length",
            ),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == "he"
        assert outputs[1].new_text == "llo world"
        assert outputs[1].finish_reason == "length"
        assert outputs[1].output_text == "hello world"

    def test_terminal_stop_check_does_not_rematch_already_emitted_text(self):
        """Terminal holdback search must ignore stop strings already emitted."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class EmptyTerminalDetok:
            last_segment = ""

            def __init__(self, text):
                self.text = text

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = ""

            def finalize(self):
                pass

        emitted_text = "already STOP emitted"
        held_tail = " tail"
        full_text = emitted_text + held_tail
        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-terminal-old-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        request.stop_text = full_text
        request.stop_text_len = len(emitted_text)
        request.output_text = emitted_text
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = EmptyTerminalDetok(full_text)

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=1,
                    logprobs=mx.array([0.1]),
                    finish_reason="length",
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].finish_reason == "length"
        assert outputs[0].matched_stop is None
        assert outputs[0].new_text == held_tail
        assert outputs[0].output_text == full_text

    def test_terminal_finalize_suffix_is_streamed_through_stop_flush(self):
        """EOF detokenizer suffix must reach streaming clients as new_text."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class FinalizingDetok:
            last_segment = ""

            def __init__(self, text):
                self.text = text

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = ""

            def finalize(self):
                pass

        emitted_text = "hello "
        held_text = "wor"
        finalized_suffix = "ld"
        full_text = emitted_text + held_text + finalized_suffix
        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-terminal-finalize-suffix",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        request.stop_text = emitted_text + held_text
        request.stop_text_len = len(emitted_text)
        request.output_text = emitted_text
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = FinalizingDetok(full_text)

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=1,
                    logprobs=mx.array([0.1]),
                    finish_reason="length",
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].finish_reason == "length"
        assert outputs[0].new_text == "world"
        assert outputs[0].output_text == full_text

    def test_short_initial_stop_holdback_flushes_on_empty_terminal_chunk(self):
        """Held text shorter than the stop lookbehind must not be dropped."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["hi", ""])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-short-held-tail",
            prompt="Say hi",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=0,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            ),
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=1,
                logprobs=mx.array([0.1]),
                finish_reason="length",
            ),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[1].new_text == "hi"
        assert outputs[1].finish_reason == "length"
        assert outputs[1].output_text == "hi"

    def test_stop_holdback_flushes_on_backend_stop_finish(self):
        """Backend stop-token finish must still release safe held text."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["hi", ""])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-backend-stop-held-tail",
            prompt="Say hi",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=0,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            ),
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=1,
                logprobs=mx.array([0.1]),
                finish_reason="stop",
            ),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[1].new_text == "hi"
        assert outputs[1].finish_reason == "stop"
        assert outputs[1].output_text == "hi"

    def test_backend_stop_finish_trims_stop_marker_and_keeps_prefix(self):
        """Backend stop finish trims the marker but keeps visible prefix text."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["hi", " thereSTOP"])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-backend-stop-token-text",
            prompt="Say hi",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=0,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            ),
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=1,
                logprobs=mx.array([0.1]),
                finish_reason="stop",
            ),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[1].new_text == "hi there"
        assert outputs[1].finish_reason == "stop"
        assert outputs[1].matched_stop == "STOP"
        assert outputs[1].output_text == "hi there"
        assert request.output_text == "hi there"

    def test_backend_stop_finish_flushes_visible_text_without_stop_match(self):
        """Backend stop finish without a user stop match still emits text."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            def __init__(self):
                self.last_segment = ""
                self.text = ""
                self._segments = iter(["hel", "lo"])

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = next(self._segments)
                self.text += self.last_segment

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-backend-stop-visible-text",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        responses = [
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=0,
                logprobs=mx.array([0.1]),
                finish_reason=None,
            ),
            MLLMBatchResponse(
                uid=0,
                request_id=request.request_id,
                token=1,
                logprobs=mx.array([0.1]),
                finish_reason="stop",
            ),
        ]

        outputs, finished_ids = scheduler._process_batch_responses(responses)

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[1].new_text == "hello"
        assert outputs[1].finish_reason == "stop"
        assert outputs[1].output_text == "hello"
        assert request.output_text == "hello"

    def test_backend_stop_token_without_user_stop_is_not_decoded(self):
        """Backend EOS/stop token ids must not leak as visible text."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            last_segment = ""
            text = ""

            def reset(self):
                pass

            def add_token(self, _token):
                raise AssertionError("backend stop token should not be detokenized")

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-backend-stop-token-only",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
        )
        request.output_text = "hello"
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=0,
                    logprobs=mx.array([0.1]),
                    finish_reason="stop",
                    token_is_stop_token=True,
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[0].new_token_ids == []
        assert outputs[0].output_token_ids == []
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].matched_stop is None
        assert outputs[0].output_text == "hello"
        assert request.output_text == "hello"

    def test_backend_stop_with_bad_detokenizer_segment_does_not_fallback_decode(self):
        """A broken detokenizer must not make backend stop ids visible."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class BadDetok:
            last_segment = object()
            text = "hello"

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = object()

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode.side_effect = AssertionError(
            "backend stop fallback decode would leak the stop token"
        )
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-backend-stop-bad-detok",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        request.output_text = "hello"
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = BadDetok()

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=0,
                    logprobs=mx.array([0.1]),
                    finish_reason="stop",
                    token_is_stop_token=True,
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[0].new_token_ids == []
        assert outputs[0].output_token_ids == []
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].output_text == "hello"

    def test_backend_stop_token_finalizes_buffered_visible_text(self):
        """EOS/control stop tokens should flush buffered pre-EOS text."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class BufferingDetok:
            last_segment = ""
            text = "hel"

            def reset(self):
                pass

            def add_token(self, _token):
                raise AssertionError("backend stop token should not be detokenized")

            def finalize(self):
                self.text = "hello"

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer
        mock_tokenizer.decode.side_effect = AssertionError(
            "backend stop finalize should not full-decode"
        )

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-backend-stop-buffered-visible",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
        )
        request.output_text = "hel"
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = BufferingDetok()

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=0,
                    logprobs=mx.array([0.1]),
                    finish_reason="stop",
                    token_is_stop_token=True,
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == "lo"
        assert outputs[0].new_token_ids == []
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].output_text == "hello"
        assert request.output_text == "hello"
        assert mock_tokenizer.decode.call_count == 0

    def test_empty_terminal_chunk_scans_held_stop_before_flush(self):
        """Terminal empty chunks must not flush a held stop sequence."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            last_segment = ""
            text = "helloSTOP"

            def reset(self):
                pass

            def add_token(self, _token):
                raise AssertionError("backend stop token should not be detokenized")

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer
        mock_tokenizer.decode.side_effect = AssertionError(
            "terminal held-stop scan should not full-decode"
        )

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-empty-terminal-held-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        request.output_text = "hello"
        request.stop_text = "helloSTOP"
        request.stop_text_len = len("hello")
        request.stop_tail = "STO"
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=1,
                    logprobs=mx.array([0.1]),
                    finish_reason="stop",
                    token_is_stop_token=True,
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].matched_stop == "STOP"
        assert outputs[0].output_text == "hello"
        assert request.output_text == "hello"
        assert "STOP" not in "".join(o.new_text for o in outputs)
        assert mock_tokenizer.decode.call_count == 0

    def test_length_terminal_held_stop_reports_stop_finish_reason(self):
        """A terminal held user stop should override backend length finish."""
        from rapid_mlx.mllm_batch_generator import MLLMBatchResponse
        from rapid_mlx.mllm_scheduler import (
            MLLMRequest,
            MLLMScheduler,
            MLLMSchedulerConfig,
        )
        from rapid_mlx.request import SamplingParams

        class SegmentDetok:
            last_segment = ""
            text = "helloSTOP"

            def reset(self):
                pass

            def add_token(self, _token):
                self.last_segment = ""

            def finalize(self):
                pass

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_processor.tokenizer = mock_tokenizer

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())
        request = MLLMRequest(
            request_id="req-length-terminal-held-stop",
            prompt="Say hello",
            sampling_params=SamplingParams(max_tokens=10),
            stop=["STOP"],
        )
        request.output_text = "hello"
        request.stop_text = "helloSTOP"
        request.stop_text_len = len("hello")
        request.stop_tail = "STO"
        scheduler.running[request.request_id] = request
        scheduler.uid_to_request_id[0] = request.request_id
        scheduler._detokenizer_pool[request.request_id] = SegmentDetok()

        outputs, finished_ids = scheduler._process_batch_responses(
            [
                MLLMBatchResponse(
                    uid=0,
                    request_id=request.request_id,
                    token=1,
                    logprobs=mx.array([0.1]),
                    finish_reason="length",
                )
            ]
        )

        assert finished_ids == {request.request_id}
        assert outputs[0].new_text == ""
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].matched_stop == "STOP"
        assert outputs[0].output_text == "hello"

    def test_add_request_forwards_stop(self):
        """add_request should store stop sequences on the MLLMRequest."""
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_processor.tokenizer = MagicMock()

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())

        req_id = scheduler.add_request(
            prompt="test",
            stop=["<|end|>", "STOP"],
        )

        request = scheduler.requests[req_id]
        assert request.stop == ["<|end|>", "STOP"]


@_skip_no_mlx_lm
class TestPrefillErrorCleanup:
    """Regression tests for prefill error cleaning batch generator state (PR #21)."""

    def test_error_removes_from_batch_generator(self):
        """step() error path must remove failed requests from batch generator."""
        import asyncio

        from rapid_mlx.mllm_batch_generator import MLLMBatchRequest
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig
        from rapid_mlx.request import ClientRequestError, RequestStatus

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = [1, 2, 3]
        mock_processor.tokenizer = mock_tokenizer

        config = MLLMSchedulerConfig()
        scheduler = MLLMScheduler(mock_model, mock_processor, config)

        # Force-create batch generator via _ensure_batch_generator
        scheduler._ensure_batch_generator()
        bg = scheduler.batch_generator
        assert bg is not None

        # Manually insert a request as if it was scheduled
        req_id = "bad-req"
        from rapid_mlx.mllm_scheduler import MLLMRequest

        scheduler.requests[req_id] = MLLMRequest(
            request_id=req_id,
            prompt="oversized prompt",
            num_prompt_tokens=7,
        )
        scheduler.requests[req_id].status = RequestStatus.RUNNING
        scheduler.running[req_id] = scheduler.requests[req_id]
        scheduler.output_queues[req_id] = asyncio.Queue()

        # Insert a fake batch request into the batch generator
        fake_batch_req = MLLMBatchRequest(
            uid=42,
            request_id=req_id,
            prompt="oversized prompt",
        )
        bg.unprocessed_requests.append(fake_batch_req)
        scheduler.request_id_to_uid[req_id] = 42
        scheduler.uid_to_request_id[42] = req_id

        # Make next() raise the typed client-error shape used by prompt/media
        # validation. This branch must stay distinct from runtime failures:
        # bounded input diagnostics are logged without a crash traceback and
        # retain their HTTP 400 classification.
        bg.next = MagicMock(side_effect=ClientRequestError("prompt too large"))

        scheduler.step()

        # Batch generator should have had remove() called
        assert len(bg.unprocessed_requests) == 0
        # Scheduler bookkeeping should be clean
        assert req_id not in scheduler.running
        assert req_id not in scheduler.request_id_to_uid
        # Error output should have been queued with the client-owned type.
        queued = scheduler.output_queues[req_id].get_nowait()
        assert queued.finished is True
        assert queued.finish_reason == "error"
        assert queued.error == "prompt too large"
        assert queued.error_kind == "invalid_request"
        performance = scheduler.performance.snapshot()
        assert performance.requests_failed == 1
        assert performance.prompt_tokens == 7

    def test_subsequent_request_not_poisoned(self):
        """A good request after a failed one should not be affected."""
        import asyncio

        from rapid_mlx.mllm_batch_generator import MLLMBatchRequest
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = [1, 2, 3]
        mock_processor.tokenizer = mock_tokenizer

        config = MLLMSchedulerConfig()
        scheduler = MLLMScheduler(mock_model, mock_processor, config)
        scheduler._ensure_batch_generator()
        bg = scheduler.batch_generator

        # First request: will fail
        bad_id = "bad-req"
        scheduler.requests[bad_id] = MagicMock()
        scheduler.running[bad_id] = scheduler.requests[bad_id]
        scheduler.output_queues[bad_id] = asyncio.Queue()
        bad_batch = MLLMBatchRequest(uid=1, request_id=bad_id, prompt="bad")
        bg.unprocessed_requests.append(bad_batch)
        scheduler.request_id_to_uid[bad_id] = 1
        scheduler.uid_to_request_id[1] = bad_id

        # Trigger error
        bg.next = MagicMock(side_effect=ValueError("too large"))
        scheduler.step()

        # After cleanup, batch generator should be empty
        assert len(bg.unprocessed_requests) == 0
        assert bad_id not in scheduler.running

        # Now add a good request — it should not be affected by the old one
        good_batch = MLLMBatchRequest(uid=2, request_id="good-req", prompt="ok")
        bg.unprocessed_requests.append(good_batch)

        assert len(bg.unprocessed_requests) == 1
        assert bg.unprocessed_requests[0].request_id == "good-req"


@_skip_no_mlx_lm
class TestDeferredAbortWaitingDeque:
    """Regression tests for deferred abort cleaning up waiting deque (PR #21)."""

    def test_do_abort_removes_waiting_when_request_none(self):
        """_do_abort_request should remove from waiting even if request already cleaned."""
        from rapid_mlx.request import Request, RequestStatus, SamplingParams
        from rapid_mlx.scheduler import Scheduler, SchedulerConfig

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = [1, 2, 3]

        config = SchedulerConfig()
        scheduler = Scheduler(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=config,
        )

        # Manually add a request to the waiting deque
        request = Request(
            request_id="test-abort",
            prompt="hello",
            sampling_params=SamplingParams(),
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
        )
        request.status = RequestStatus.WAITING
        scheduler.waiting.append(request)
        # Do NOT add to scheduler.requests — simulates _cleanup_request
        # having already popped it

        assert len(scheduler.waiting) == 1

        # Call _do_abort_request — request is None in self.requests
        scheduler._do_abort_request("test-abort")

        # Waiting deque should be empty now
        assert len(scheduler.waiting) == 0
        assert "test-abort" in scheduler.finished_req_ids


@_skip_no_mlx_lm
class TestMLLMAbortMissingRequest:
    """Regression: late/duplicate abort for an id no longer in self.requests
    must not raise on the new token-credit dereference (codex post-v0.6.14)."""

    def test_do_abort_request_when_request_missing(self):
        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        mock_model = MagicMock()
        mock_processor = MagicMock()
        mock_processor.tokenizer = MagicMock()

        scheduler = MLLMScheduler(mock_model, mock_processor, MLLMSchedulerConfig())

        # No add_request call — simulate cleanup having already popped it.
        scheduler._do_abort_request("orphan-id")

        assert "orphan-id" in scheduler.finished_req_ids
        assert "orphan-id" in scheduler._aborted_queue_ids
        # Token counters must not move when there's no request to credit.
        assert scheduler.total_completion_tokens == 0
        assert scheduler.total_prompt_tokens == 0


# Integration tests (require model loading)
@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("RUN_SLOW_TESTS"), reason="Slow tests disabled")
class TestMLLMSchedulerIntegration:
    """Integration tests for MLLMScheduler with real models."""

    @pytest.fixture
    def test_image_path(self):
        """Create a test image."""
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            path = create_test_image(f.name)
            yield path
            os.unlink(path)

    async def test_single_request(self, test_image_path):
        """Test single MLLM request."""
        from mlx_vlm import load

        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        # Load a small model
        model, processor = load("mlx-community/Qwen3-VL-4B-Instruct-3bit")

        config = MLLMSchedulerConfig(max_num_seqs=4)
        scheduler = MLLMScheduler(model, processor, config)

        await scheduler.start()

        try:
            request_id = scheduler.add_request(
                prompt="What's in this image?",
                images=[test_image_path],
                max_tokens=50,
            )

            # Run until complete
            while scheduler.has_requests():
                output = scheduler.step()
                if request_id in output.finished_request_ids:
                    break

            # Check result
            request = scheduler.get_request(request_id)
            assert request is not None
            assert len(request.output_tokens) > 0

        finally:
            await scheduler.stop()

    async def test_concurrent_requests(self, test_image_path):
        """Test multiple concurrent MLLM requests."""
        from mlx_vlm import load

        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        model, processor = load("mlx-community/Qwen3-VL-4B-Instruct-3bit")

        config = MLLMSchedulerConfig(max_num_seqs=4)
        scheduler = MLLMScheduler(model, processor, config)

        await scheduler.start()

        try:
            # Add multiple requests
            request_ids = []
            for i in range(4):
                req_id = scheduler.add_request(
                    prompt=f"Describe image {i}",
                    images=[test_image_path],
                    max_tokens=30,
                )
                request_ids.append(req_id)

            # Run until all complete
            finished = set()
            while len(finished) < len(request_ids):
                output = scheduler.step()
                finished.update(output.finished_request_ids)

            # Check all completed
            assert len(finished) == 4

            # Check stats show batching
            stats = scheduler.get_stats()
            assert stats["num_requests_processed"] == 4

        finally:
            await scheduler.stop()

    async def test_streaming(self, test_image_path):
        """Test streaming MLLM generation."""
        from mlx_vlm import load

        from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

        model, processor = load("mlx-community/Qwen3-VL-4B-Instruct-3bit")

        config = MLLMSchedulerConfig()
        scheduler = MLLMScheduler(model, processor, config)

        await scheduler.start()

        try:
            request_id = await scheduler.add_request_async(
                prompt="Describe this image briefly",
                images=[test_image_path],
                max_tokens=30,
            )

            tokens_received = 0
            async for output in scheduler.stream_outputs(request_id):
                tokens_received += len(output.new_token_ids)
                if output.finished:
                    break

            assert tokens_received > 0

        finally:
            await scheduler.stop()


class TestMLLMSchedulerErrorPropagation:
    """Pin the contract that scheduler client errors (image/video fetch
    failures) surface to the route as exceptions — NOT as silent
    HTTP 200 + empty content + finish_reason=length.

    Regression for #457: prior behavior was that the scheduler's
    ``except (ValueError, RuntimeError)`` around ``batch_generator.next()``
    caught image-fetch errors raised from ``mllm_batch_generator.py:485``
    and synthesized a fake-success RequestOutput with empty text and
    ``finish_reason="length"``. The route layer then returned 200 OK,
    making client errors indistinguishable from model refusals or
    aggressive max_tokens caps.
    """

    @pytest.mark.asyncio
    async def test_stream_outputs_raises_when_request_output_has_error(self):
        """When a queued RequestOutput carries ``error``, stream_outputs
        must raise ValueError instead of yielding the fake-success output."""
        import asyncio

        from rapid_mlx.mllm_scheduler import MLLMScheduler
        from rapid_mlx.request import RequestOutput

        sched = MLLMScheduler.__new__(MLLMScheduler)
        sched.output_queues = {}

        req_id = "req-test-image-fail"
        queue: asyncio.Queue = asyncio.Queue()
        sched.output_queues[req_id] = queue

        await queue.put(
            RequestOutput(
                request_id=req_id,
                output_text="",
                finished=True,
                error="Failed to process image: 404 Client Error",
                finish_reason="error",
            )
        )

        with pytest.raises(
            ValueError, match=r"Failed to process image: 404 Client Error"
        ):
            async for _ in sched.stream_outputs(req_id):
                pass

    @pytest.mark.asyncio
    async def test_stream_outputs_preserves_explicit_client_error_type(self):
        """Only scheduler-vetted public errors cross the route trust boundary."""
        import asyncio

        from rapid_mlx.mllm_scheduler import MLLMScheduler
        from rapid_mlx.request import ClientRequestError, RequestOutput

        sched = MLLMScheduler.__new__(MLLMScheduler)
        sched.output_queues = {}
        req_id = "req-explicit-client-error"
        queue: asyncio.Queue = asyncio.Queue()
        sched.output_queues[req_id] = queue
        await queue.put(
            RequestOutput(
                request_id=req_id,
                output_text="",
                finished=True,
                error="Failed to process image: image too small",
                error_kind="invalid_request",
                finish_reason="error",
            )
        )

        with pytest.raises(ClientRequestError, match="image too small"):
            async for _ in sched.stream_outputs(req_id):
                pass

    @pytest.mark.asyncio
    async def test_stream_outputs_yields_normally_when_no_error(self):
        """Non-error outputs MUST continue to flow through stream_outputs
        unchanged — the error check is additive, not a behavior swap."""
        import asyncio

        from rapid_mlx.mllm_scheduler import MLLMScheduler
        from rapid_mlx.request import RequestOutput

        sched = MLLMScheduler.__new__(MLLMScheduler)
        sched.output_queues = {}

        req_id = "req-test-normal"
        queue: asyncio.Queue = asyncio.Queue()
        sched.output_queues[req_id] = queue

        await queue.put(
            RequestOutput(
                request_id=req_id,
                output_text="hello",
                new_text="hello",
                finished=True,
                finish_reason="stop",
            )
        )

        outputs = []
        async for output in sched.stream_outputs(req_id):
            outputs.append(output)

        assert len(outputs) == 1
        assert outputs[0].finish_reason == "stop"
        assert outputs[0].error is None

    @pytest.mark.asyncio
    async def test_final_output_consumer_break_does_not_abort_completed_request(self):
        """A caller may stop as soon as it receives the terminal output.

        Async-generator code after ``yield`` does not run when that caller
        closes the generator, so completion must be recorded before yielding.
        """
        import asyncio

        from rapid_mlx.mllm_scheduler import MLLMScheduler
        from rapid_mlx.request import RequestOutput

        sched = MLLMScheduler.__new__(MLLMScheduler)
        sched.output_queues = {}
        sched.abort_request = MagicMock()

        req_id = "req-completed-before-consumer-break"
        queue: asyncio.Queue = asyncio.Queue()
        sched.output_queues[req_id] = queue
        await queue.put(
            RequestOutput(
                request_id=req_id,
                output_text="done",
                new_text="done",
                finished=True,
                finish_reason="stop",
            )
        )

        stream = sched.stream_outputs(req_id)
        async for output in stream:
            assert output.finished is True
            break
        await stream.aclose()

        sched.abort_request.assert_not_called()
        assert req_id not in sched.output_queues


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@_skip_no_mlx_lm
@pytest.mark.parametrize("enabled", [False, True])
def test_cooperative_prefill_reaches_lazily_created_generator(enabled):
    from rapid_mlx.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig

    model = SimpleNamespace(config=SimpleNamespace(eos_token_id=2))
    processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    scheduler = MLLMScheduler(model, processor, MLLMSchedulerConfig())
    assert scheduler.batch_generator is None
    scheduler.cooperative_prefill = enabled
    scheduler._ensure_batch_generator()
    assert scheduler.batch_generator.cooperative_prefill is enabled


class TestVisionLaneIdleRelease:
    """An idle vision lane gives back its saved chat state, once per spell."""

    @staticmethod
    def _scheduler(idle_seconds: float, idle_for: float = 60):
        import collections
        import time
        from concurrent.futures import ThreadPoolExecutor

        from rapid_mlx.mllm_scheduler import MLLMScheduler

        scheduler = MLLMScheduler.__new__(MLLMScheduler)
        scheduler.running = {}
        scheduler.waiting = collections.deque()
        scheduler.batch_generator = MagicMock()
        scheduler._step_executor = ThreadPoolExecutor(max_workers=1)
        scheduler._idle_cache_clear_seconds = idle_seconds
        scheduler._last_request_activity = time.monotonic() - idle_for
        return scheduler

    @pytest.mark.asyncio
    async def test_releases_once_per_idle_spell(self):
        scheduler = self._scheduler(30)
        await scheduler._clear_prefix_cache_if_idle()
        await scheduler._clear_prefix_cache_if_idle()
        scheduler.batch_generator.clear_prefix_cache.assert_called_once_with(
            reset_stats=False
        )
        assert scheduler._inflight_step_cf is None
        scheduler._step_executor.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("idle_seconds", "busy"), [(0, False), (90, False), (30, True)]
    )
    async def test_keeps_state_when_disabled_recent_or_busy(self, idle_seconds, busy):
        scheduler = self._scheduler(idle_seconds)
        if busy:
            scheduler.waiting.append(object())
        await scheduler._clear_prefix_cache_if_idle()
        scheduler.batch_generator.clear_prefix_cache.assert_not_called()
        scheduler._step_executor.shutdown()

    @pytest.mark.asyncio
    async def test_a_failed_release_does_not_reach_the_loop(self):
        scheduler = self._scheduler(30)
        scheduler.batch_generator.clear_prefix_cache.side_effect = RuntimeError("no")
        await scheduler._clear_prefix_cache_if_idle()
        assert scheduler._inflight_step_cf is None
        scheduler._step_executor.shutdown()

    @pytest.mark.asyncio
    async def test_idle_time_counts_from_the_last_step(self):
        """The loop itself restarts the clock and re-arms the release."""
        import asyncio
        import time

        scheduler = self._scheduler(0.2)
        scheduler._injected_step_executor = scheduler._step_executor
        scheduler._new_request_event = asyncio.Event()
        scheduler._running = True
        scheduler._idle_cache_clear_armed = False
        scheduler.waiting.append(object())
        released: list[float] = []
        scheduler.batch_generator.clear_prefix_cache.side_effect = lambda **_: (
            released.append(time.monotonic())
        )
        stepped: list[float] = []

        def step():
            stepped.append(time.monotonic())
            scheduler.waiting.clear()

        scheduler._step_no_queue = step
        loop_task = asyncio.create_task(scheduler._process_loop())
        for _ in range(200):
            if released:
                break
            await asyncio.sleep(0.02)
        scheduler._running = False
        await asyncio.wait_for(loop_task, 10)

        assert len(stepped) == 1
        assert len(released) == 1
        assert released[0] - stepped[0] >= 0.2
        scheduler._injected_step_executor.shutdown()
