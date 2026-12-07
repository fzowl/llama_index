import json
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import requests

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.voyageai import VoyageEmbedding
from llama_index.embeddings.voyageai.base import (
    CONTEXT_MODELS,
    MULTIMODAL_MODELS,
    VIDEO_MODELS,
    SUPPORTED_VIDEO_FORMATS,
    VIDEO_SUPPORT,
)


def test_embedding_class():
    emb = VoyageEmbedding(model_name="", voyage_api_key="NOT_A_VALID_KEY")
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == ""


def test_embedding_class_voyage_2():
    emb = VoyageEmbedding(
        model_name="voyage-2", voyage_api_key="NOT_A_VALID_KEY", truncation=True
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == "voyage-2"
    assert emb.truncation
    assert emb.output_dimension is None
    assert emb.output_dtype is None


def test_embedding_class_voyage_2_with_batch_size():
    emb = VoyageEmbedding(
        model_name="voyage-2", voyage_api_key="NOT_A_VALID_KEY", embed_batch_size=49
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 49
    assert emb.model_name == "voyage-2"
    assert emb.truncation is None
    assert emb.output_dimension is None
    assert emb.output_dtype is None


def test_embedding_class_voyage_3_large_with_output_dimension():
    emb = VoyageEmbedding(
        model_name="voyage-3-large",
        voyage_api_key="NOT_A_VALID_KEY",
        output_dimension=512,
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == "voyage-3-large"
    assert emb.truncation is None
    assert emb.output_dimension == 512
    assert emb.output_dtype is None


def test_embedding_class_voyage_3_large_with_output_dtype():
    emb = VoyageEmbedding(
        model_name="voyage-3-large",
        voyage_api_key="NOT_A_VALID_KEY",
        output_dtype="float",
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == "voyage-3-large"
    assert emb.truncation is None
    assert emb.output_dimension is None
    assert emb.output_dtype == "float"


def test_voyageai_embedding_class():
    names_of_base_classes = [b.__name__ for b in VoyageEmbedding.__mro__]
    assert BaseEmbedding.__name__ in names_of_base_classes


def test_embedding_class_context_model():
    emb = VoyageEmbedding(
        model_name="voyage-context-3",
        voyage_api_key="NOT_A_VALID_KEY",
        output_dimension=1024,
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == "voyage-context-3"
    assert emb.output_dimension == 1024
    assert emb.output_dtype is None


def test_embedding_class_context_model_with_params():
    emb = VoyageEmbedding(
        model_name="voyage-context-3",
        voyage_api_key="NOT_A_VALID_KEY",
        truncation=True,
        output_dtype="float",
        output_dimension=512,
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == "voyage-context-3"
    assert emb.output_dimension == 512
    assert emb.output_dtype == "float"


def test_embedding_class_context_4_model():
    emb = VoyageEmbedding(
        model_name="voyage-context-4",
        voyage_api_key="NOT_A_VALID_KEY",
        output_dimension=1024,
    )
    assert isinstance(emb, BaseEmbedding)
    assert emb.embed_batch_size == 1000
    assert emb.model_name == "voyage-context-4"
    assert emb.output_dimension == 1024
    assert emb.output_dtype is None


def test_context_model_detection():
    context_emb = VoyageEmbedding(
        model_name="voyage-context-3", voyage_api_key="NOT_A_VALID_KEY"
    )
    context_4_emb = VoyageEmbedding(
        model_name="voyage-context-4", voyage_api_key="NOT_A_VALID_KEY"
    )
    regular_emb = VoyageEmbedding(
        model_name="voyage-3", voyage_api_key="NOT_A_VALID_KEY"
    )

    assert context_emb.model_name in CONTEXT_MODELS
    assert context_4_emb.model_name in CONTEXT_MODELS
    assert regular_emb.model_name not in CONTEXT_MODELS


# Unit tests for _build_batches method


def test_build_batches_basic():
    """Test basic batch building."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=2,
    )

    # Mock tokenize to return predictable token counts
    mock_tokenize = Mock(return_value=[[1, 2, 3]])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3", "text4"]
    batches = list(emb._build_batches(texts))

    # Should create 2 batches of 2 texts each
    assert len(batches) == 2
    assert batches[0] == (["text1", "text2"], 2)
    assert batches[1] == (["text3", "text4"], 2)


def test_build_batches_token_limit():
    """Test batch building respects token limits."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=10,
    )

    # Mock tokenize to return large token counts that exceed limits
    # Each text has 200k tokens, so with 320k limit, only 1 text per batch
    mock_tokenize = Mock(return_value=[[1] * 200000])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3"]
    batches = list(emb._build_batches(texts))

    # Token limit for voyage-2 is 320,000
    # Each text has 200k tokens, so should create 3 separate batches
    assert len(batches) == 3
    assert batches[0] == (["text1"], 1)
    assert batches[1] == (["text2"], 1)
    assert batches[2] == (["text3"], 1)


def test_build_batches_single_text():
    """Test batch building with single text."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=10,
    )

    mock_tokenize = Mock(return_value=[[1, 2, 3]])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    texts = ["single text"]
    batches = list(emb._build_batches(texts))

    assert len(batches) == 1
    assert batches[0] == (["single text"], 1)


def test_build_batches_empty_list():
    """Test batch building with empty list."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
    )

    texts = []
    batches = list(emb._build_batches(texts))

    assert len(batches) == 0


def test_build_batches_respects_max_batch_size():
    """Test that batches never exceed MAX_BATCH_SIZE (1000)."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=1000,  # Default, but should cap at 1000
    )

    # Mock tokenize to return small token counts
    mock_tokenize = Mock(return_value=[[1, 2, 3]])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    # Create 1500 texts
    texts = [f"text{i}" for i in range(1500)]
    batches = list(emb._build_batches(texts))

    # Should have at least 2 batches (1500 texts / 1000 max = 1.5)
    assert len(batches) >= 2

    # No batch should exceed 1000 items
    for batch_texts, batch_size in batches:
        assert len(batch_texts) <= 1000
        assert batch_size <= 1000


def test_build_batches_context_model_token_limit():
    """Context models take 120k tokens per request in document mode, 32k in query mode."""
    emb = VoyageEmbedding(
        model_name="voyage-context-3",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=100,
    )

    emb._client.tokenize = Mock(return_value=[[1] * 50000])  # type: ignore[method-assign]
    texts = ["text1", "text2", "text3"]

    # 50k tokens each, 120k limit: two texts fit, the third starts a new batch
    batches = list(emb._build_batches(texts, "document"))
    assert batches == [(["text1", "text2"], 2), (["text3"], 1)]

    # 20k tokens each, 32k limit without auto-chunking: one text per batch
    emb._client.tokenize = Mock(return_value=[[1] * 20000])  # type: ignore[method-assign]
    batches = list(emb._build_batches(texts, "query"))
    assert batches == [(["text1"], 1), (["text2"], 1), (["text3"], 1)]


def test_build_batches_mixed_token_sizes():
    """Test batch building with texts of varying token sizes."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=10,
    )

    # Mock tokenize to return varying token counts
    # Each call returns a list of token lists
    token_counts = [
        [[1] * 100],  # text1: 100 tokens
        [[1] * 200],  # text2: 200 tokens
        [[1] * 50],  # text3: 50 tokens
        [[1] * 150],  # text4: 150 tokens
    ]
    mock_tokenize = Mock(side_effect=token_counts)
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3", "text4"]
    batches = list(emb._build_batches(texts))

    # All texts should be included
    total_texts = sum(batch_size for _, batch_size in batches)
    assert total_texts == 4


def test_embed_with_batching():
    """Test _embed method uses batching correctly."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=2,
    )

    # Mock tokenize and embed
    mock_tokenize = Mock(return_value=[[1, 2, 3]])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    mock_embed_result = Mock()
    mock_embed_result.embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    mock_embed = Mock(return_value=mock_embed_result)
    emb._client.embed = mock_embed  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3", "text4"]
    result = emb._embed(texts, "document")

    # Should call embed twice (2 batches of 2 texts each)
    assert mock_embed.call_count == 2
    # Should return all 4 embeddings
    assert len(result) == 4


@pytest.mark.asyncio
async def test_aembed_with_batching():
    """Test _aembed method uses batching correctly."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=2,
    )

    # Mock tokenize and async embed
    mock_tokenize = Mock(return_value=[[1, 2, 3]])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    from unittest.mock import AsyncMock

    mock_embed_result = Mock()
    mock_embed_result.embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    mock_aembed = AsyncMock(return_value=mock_embed_result)
    emb._aclient.embed = mock_aembed  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3", "text4"]
    result = await emb._aembed(texts, "document")

    # Should call embed twice (2 batches of 2 texts each)
    assert mock_aembed.call_count == 2
    # Should return all 4 embeddings
    assert len(result) == 4


def _contextualized_response(counts, indexes=None):
    """Build a fake contextualized_embed response; counts[i] chunks for input i."""
    indexes = indexes if indexes is not None else range(len(counts))
    return SimpleNamespace(
        results=[
            SimpleNamespace(
                index=index,
                embeddings=[[float(index), float(chunk)] for chunk in range(count)],
            )
            for index, count in zip(indexes, counts)
        ]
    )


def _context_embedder(embed_batch_size: int = 2) -> VoyageEmbedding:
    emb = VoyageEmbedding(
        model_name="voyage-context-4",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=embed_batch_size,
    )
    emb._client.tokenize = Mock(return_value=[[1, 2, 3]])  # type: ignore[method-assign]
    return emb


def test_embed_context_model_document_batches_are_flat_and_auto_chunked():
    emb = _context_embedder()
    mock_embed = Mock(
        side_effect=lambda inputs, **kwargs: _contextualized_response([1] * len(inputs))
    )
    emb._client.contextualized_embed = mock_embed  # type: ignore[method-assign]

    result = emb._embed(["text1", "text2", "text3"], "document")

    assert len(result) == 3
    assert mock_embed.call_count == 2
    for call, expected in zip(
        mock_embed.call_args_list, [["text1", "text2"], ["text3"]]
    ):
        assert call.kwargs["inputs"] == expected
        assert call.kwargs["enable_auto_chunking"] is True
        assert call.kwargs["chunk_size"] == 32_000
        assert call.kwargs["input_type"] == "document"


def test_embed_context_model_query_is_not_auto_chunked():
    emb = _context_embedder()
    mock_embed = Mock(return_value=_contextualized_response([1]))
    emb._client.contextualized_embed = mock_embed  # type: ignore[method-assign]

    emb._embed(["a question"], "query")

    kwargs = mock_embed.call_args.kwargs
    assert kwargs["inputs"] == ["a question"]
    assert kwargs["input_type"] == "query"
    assert "enable_auto_chunking" not in kwargs
    assert "chunk_size" not in kwargs


def test_embed_context_model_keeps_input_order():
    emb = _context_embedder(embed_batch_size=3)
    emb._client.contextualized_embed = Mock(  # type: ignore[method-assign]
        return_value=_contextualized_response([1, 1, 1], indexes=[2, 0, 1])
    )

    result = emb._embed(["a", "b", "c"], "document")

    assert [vector[0] for vector in result] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("input_type", [None, "search"])
def test_embed_context_model_rejects_unsupported_input_type(input_type):
    emb = _context_embedder()
    emb._client.contextualized_embed = Mock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="'document' or 'query'"):
        emb.get_general_text_embedding("text", input_type=input_type)
    emb._client.contextualized_embed.assert_not_called()


def test_embed_context_model_rejects_text_split_into_several_chunks():
    emb = _context_embedder()
    emb._client.contextualized_embed = Mock(  # type: ignore[method-assign]
        return_value=_contextualized_response([1, 2])
    )

    with pytest.raises(ValueError, match="split into 2 chunks"):
        emb._embed(["short", "very long"], "document")


@pytest.mark.asyncio
async def test_aembed_context_model_flat_auto_chunked_and_rejects_split():
    emb = _context_embedder()
    mock_embed = AsyncMock(return_value=_contextualized_response([1, 1]))
    emb._aclient.contextualized_embed = mock_embed  # type: ignore[method-assign]

    result = await emb._aembed(["a", "b"], "document")

    assert len(result) == 2
    assert mock_embed.call_args.kwargs["inputs"] == ["a", "b"]
    assert mock_embed.call_args.kwargs["enable_auto_chunking"] is True

    mock_embed.return_value = _contextualized_response([3, 1])
    with pytest.raises(ValueError, match="split into 3 chunks"):
        await emb._aembed(["a", "b"], "document")


def test_multimodal_text_embedding_passes_output_dimension():
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5",
        voyage_api_key="NOT_A_VALID_KEY",
        output_dimension=512,
        output_dtype="int8",
    )
    emb._client.tokenize = Mock(return_value=[[1, 2, 3]])  # type: ignore[method-assign]
    mock_embed = Mock(return_value=SimpleNamespace(embeddings=[[1, 2]]))
    emb._client.multimodal_embed = mock_embed  # type: ignore[method-assign]

    emb._embed(["text"], "document")

    assert mock_embed.call_args.kwargs["output_dimension"] == 512
    assert mock_embed.call_args.kwargs["output_dtype"] == "int8"


def test_automatic_batching_due_to_token_limits():
    """Test that batching happens automatically when token limits are exceeded."""
    emb = VoyageEmbedding(
        model_name="voyage-2",
        voyage_api_key="NOT_A_VALID_KEY",
        # Use default batch_size (1000) - batching should happen due to token limits
    )

    # Mock tokenize to return large token counts
    # Each text has 100k tokens, so with 320k limit for voyage-2,
    # we can fit max 3 texts per batch, but we have 5 texts
    mock_tokenize = Mock(return_value=[[1] * 100000])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    # Mock embed to return embeddings matching the batch size
    def mock_embed_side_effect(*args, **kwargs):
        # Get the batch of texts from the call
        texts_in_batch = args[0] if args else kwargs.get("texts", [])
        batch_size = len(texts_in_batch)
        mock_result = Mock()
        mock_result.embeddings = [[0.1, 0.2, 0.3] for _ in range(batch_size)]
        return mock_result

    mock_embed = Mock(side_effect=mock_embed_side_effect)
    emb._client.embed = mock_embed  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3", "text4", "text5"]
    result = emb._embed(texts, "document")

    # Verify all texts were embedded
    assert len(result) == 5

    # Verify multiple batches were created due to token limits
    # With 100k tokens per text and 320k limit:
    # Batch 1: text1, text2, text3 (300k tokens)
    # Batch 2: text4, text5 (200k tokens)
    assert mock_embed.call_count >= 2, (
        f"Expected at least 2 API calls, got {mock_embed.call_count}"
    )


# Unit tests for multimodal and video models


def test_multimodal_models_list():
    """Test that multimodal models list includes expected models."""
    assert "voyage-multimodal-3" in MULTIMODAL_MODELS
    assert "voyage-multimodal-3.5" in MULTIMODAL_MODELS


def test_video_models_list():
    """Test that video models list includes only models that support video."""
    assert "voyage-multimodal-3.5" in VIDEO_MODELS
    # voyage-multimodal-3 does not support video
    assert "voyage-multimodal-3" not in VIDEO_MODELS


def test_supported_video_formats():
    """Test that common video formats are supported."""
    expected_formats = {"mp4", "mpeg", "mov", "avi", "webm"}
    for fmt in expected_formats:
        assert fmt in SUPPORTED_VIDEO_FORMATS


def test_multimodal_model_detection():
    """Test detection of multimodal models."""
    mm_emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )
    regular_emb = VoyageEmbedding(
        model_name="voyage-3", voyage_api_key="NOT_A_VALID_KEY"
    )

    assert mm_emb.model_name in MULTIMODAL_MODELS
    assert regular_emb.model_name not in MULTIMODAL_MODELS


def test_video_model_detection():
    """Test detection of video-capable models."""
    video_emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )
    no_video_emb = VoyageEmbedding(
        model_name="voyage-multimodal-3", voyage_api_key="NOT_A_VALID_KEY"
    )

    assert video_emb.model_name in VIDEO_MODELS
    assert no_video_emb.model_name not in VIDEO_MODELS


def test_validate_video_format_valid():
    """Test video format validation with valid formats."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )

    assert emb._validate_video_format("mp4") is True
    assert emb._validate_video_format("MP4") is True
    assert emb._validate_video_format("mov") is True
    assert emb._validate_video_format("webm") is True


def test_validate_video_format_invalid():
    """Test video format validation with invalid formats."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )

    assert emb._validate_video_format("txt") is False
    assert emb._validate_video_format("pdf") is False
    assert emb._validate_video_format("png") is False


def test_video_embedding_unsupported_model():
    """Test that video embedding raises error for unsupported models."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3", voyage_api_key="NOT_A_VALID_KEY"
    )

    with pytest.raises(ValueError) as excinfo:
        emb.get_video_embedding("/path/to/video.mp4")

    assert "does not support video embeddings" in str(excinfo.value)


@pytest.mark.skipif(
    VIDEO_SUPPORT, reason="Test only runs when video support is unavailable"
)
def test_video_embedding_no_video_support():
    """Test that video embedding raises ImportError when voyageai<0.3.6."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )

    with pytest.raises(ImportError) as excinfo:
        emb.get_video_embedding("/path/to/video.mp4")

    assert "Video support requires voyageai>=0.3.6" in str(excinfo.value)


@pytest.mark.skipif(not VIDEO_SUPPORT, reason="Video support requires voyageai>=0.3.6")
def test_video_embedding_with_mocked_client():
    """Test video embedding with mocked client."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )

    # Mock the Video.from_path and multimodal_embed
    mock_video = Mock()
    mock_embed_result = Mock()
    mock_embed_result.embeddings = [[0.1, 0.2, 0.3]]

    with patch(
        "llama_index.embeddings.voyageai.base.Video.from_path", return_value=mock_video
    ):
        emb._client.multimodal_embed = Mock(return_value=mock_embed_result)

        result = emb.get_video_embedding("/path/to/video.mp4")

        assert result == [0.1, 0.2, 0.3]
        emb._client.multimodal_embed.assert_called_once()


@pytest.mark.skipif(not VIDEO_SUPPORT, reason="Video support requires voyageai>=0.3.6")
def test_video_embeddings_multiple_with_mocked_client():
    """Test multiple video embeddings with mocked client."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )

    mock_video = Mock()
    mock_embed_result = Mock()
    mock_embed_result.embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    with patch(
        "llama_index.embeddings.voyageai.base.Video.from_path", return_value=mock_video
    ):
        emb._client.multimodal_embed = Mock(return_value=mock_embed_result)

        result = emb.get_video_embeddings(
            ["/path/to/video1.mp4", "/path/to/video2.mp4"]
        )

        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.4, 0.5, 0.6]


@pytest.mark.skipif(not VIDEO_SUPPORT, reason="Video support requires voyageai>=0.3.6")
@pytest.mark.asyncio
async def test_async_video_embedding_with_mocked_client():
    """Test async video embedding with mocked client."""
    from unittest.mock import AsyncMock

    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="NOT_A_VALID_KEY"
    )

    mock_video = Mock()
    mock_embed_result = Mock()
    mock_embed_result.embeddings = [[0.1, 0.2, 0.3]]

    with patch(
        "llama_index.embeddings.voyageai.base.Video.from_path", return_value=mock_video
    ):
        emb._aclient.multimodal_embed = AsyncMock(return_value=mock_embed_result)

        result = await emb.aget_video_embedding("/path/to/video.mp4")

        assert result == [0.1, 0.2, 0.3]
        emb._aclient.multimodal_embed.assert_called_once()


def test_multimodal_embed_text_with_batching():
    """Test multimodal model text embedding uses batching correctly."""
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5",
        voyage_api_key="NOT_A_VALID_KEY",
        embed_batch_size=2,
    )

    # Mock tokenize and multimodal_embed
    mock_tokenize = Mock(return_value=[[1, 2, 3]])
    emb._client.tokenize = mock_tokenize  # type: ignore[method-assign]

    mock_embed_result = Mock()
    mock_embed_result.embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    mock_multimodal_embed = Mock(return_value=mock_embed_result)
    emb._client.multimodal_embed = mock_multimodal_embed  # type: ignore[method-assign]

    texts = ["text1", "text2", "text3", "text4"]
    result = emb._embed(texts, "document")

    # Should call multimodal_embed twice (2 batches of 2 texts each)
    assert mock_multimodal_embed.call_count == 2
    # Should return all 4 embeddings
    assert len(result) == 4


def _json_response(payload: dict) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps(payload).encode()
    return response


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (
            "voyage-4",
            {
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
                "model": "voyage-4",
                "usage": {"total_tokens": 1},
            },
        ),
        (
            "voyage-context-4",
            {
                "object": "list",
                "data": [
                    {
                        "object": "list",
                        "index": 0,
                        "data": [
                            {"object": "embedding", "embedding": [0.1], "index": 0}
                        ],
                    }
                ],
                "model": "voyage-context-4",
                "usage": {"total_tokens": 1},
            },
        ),
    ],
)
def test_requests_identify_the_integration_and_model(model, payload):
    emb = VoyageEmbedding(model_name=model, voyage_api_key="NOT_A_VALID_KEY")
    emb._client.tokenize = Mock(return_value=[[1]])  # type: ignore[method-assign]

    with patch(
        "requests.Session.request", return_value=_json_response(payload)
    ) as request:
        emb._get_text_embedding("text")

    headers = request.call_args.kwargs["headers"]
    body = json.loads(request.call_args.kwargs["data"])
    package = "llama-index-embeddings-voyageai"
    assert headers["X-Voyage-Wrapper"] == f"{package}/{version(package)}"
    assert headers["X-Voyage-Model"] == body["model"] == model
    assert headers["User-Agent"].startswith("voyageai-python/")


def test_async_client_identifies_the_integration():
    emb = VoyageEmbedding(model_name="voyage-4", voyage_api_key="NOT_A_VALID_KEY")

    package = "llama-index-embeddings-voyageai"
    wrapper = emb._aclient._metadata_headers["X-Voyage-Wrapper"]
    assert wrapper == f"{package}/{version(package)}"
