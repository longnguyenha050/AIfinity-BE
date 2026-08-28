from __future__ import annotations

import httpx
import numpy as np
import pytest

from app.image_search.input_image import NormalizedInputImage
from app.retrieval.visual.encoder import FakeSiglipEncoder, RemoteSiglipEncoder


@pytest.fixture
def sample_normalized_image():
    return NormalizedInputImage(
        bytes=b"fake-webp-image-bytes",
        mime_type="image/webp",
        width=640,
        height=480,
        sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )


@pytest.mark.asyncio
async def test_fake_siglip_encoder_encode_image(sample_normalized_image):
    encoder = FakeSiglipEncoder(dim=1152)
    vec1 = await encoder.encode_image(sample_normalized_image)
    vec2 = await encoder.encode_image(sample_normalized_image)

    assert isinstance(vec1, np.ndarray)
    assert vec1.shape == (1152,)
    assert np.isclose(np.linalg.norm(vec1), 1.0, atol=1e-5)
    # Deterministic
    assert np.allclose(vec1, vec2)


@pytest.mark.asyncio
async def test_remote_siglip_encoder_encode_image_success(sample_normalized_image):
    expected_vector = [0.1] * 1152
    requested_url = None
    captured_data = {}

    def handler(request: httpx.Request):
        nonlocal requested_url, captured_data
        requested_url = str(request.url)
        assert request.headers.get("authorization") == "Bearer test-token"
        assert "application/json" in request.headers.get("content-type", "")
        return httpx.Response(200, json={"embedding": expected_vector})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        encoder = RemoteSiglipEncoder(
            base_url="https://embed.example.com",
            api_token="test-token",
            dim=1152,
            http_client=client,
        )
        vec = await encoder.encode_image(sample_normalized_image)

    assert requested_url == "https://embed.example.com/embed/image"
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (1152,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


@pytest.mark.asyncio
async def test_remote_siglip_encoder_dimension_mismatch(sample_normalized_image):
    wrong_vector = [0.1] * 512

    def handler(request: httpx.Request):
        return httpx.Response(200, json={"embedding": wrong_vector})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        encoder = RemoteSiglipEncoder(
            base_url="https://embed.example.com",
            dim=1152,
            http_client=client,
        )
        with pytest.raises(ValueError, match="dimension mismatch"):
            await encoder.encode_image(sample_normalized_image)


@pytest.mark.asyncio
async def test_remote_siglip_encoder_non_finite_values(sample_normalized_image):
    def handler(request: httpx.Request):
        body = b'{"embedding": [NaN, ' + b", ".join([b"0.1"] * 1151) + b"]}"
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        encoder = RemoteSiglipEncoder(
            base_url="https://embed.example.com",
            dim=1152,
            http_client=client,
        )
        with pytest.raises(ValueError, match="non-finite"):
            await encoder.encode_image(sample_normalized_image)

@pytest.mark.asyncio
async def test_remote_siglip_encoder_missing_base_url(sample_normalized_image):
    encoder = RemoteSiglipEncoder(base_url="", dim=1152)
    with pytest.raises(ValueError, match="EMBED_BASE_URL is not configured"):
        await encoder.encode_image(sample_normalized_image)


@pytest.mark.asyncio
async def test_remote_siglip_encoder_http_error(sample_normalized_image):
    def handler(request: httpx.Request):
        return httpx.Response(500, json={"detail": "Internal model failure"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        encoder = RemoteSiglipEncoder(
            base_url="https://embed.example.com",
            dim=1152,
            http_client=client,
        )
        with pytest.raises(httpx.HTTPStatusError):
            await encoder.encode_image(sample_normalized_image)
