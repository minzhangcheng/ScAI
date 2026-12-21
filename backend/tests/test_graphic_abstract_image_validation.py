"""Graphic abstract image payloads must decode to real raster images."""
import base64
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from backend.utils.image_utils import decode_image_base64


def _image_b64(fmt="PNG", size=1):
    image = Image.new("RGB", (size, size), (255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize(("fmt", "mime"), [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_decode_image_base64_accepts_real_raster_images(fmt, mime):
    raw = decode_image_base64(_image_b64(fmt))
    assert raw.startswith({"PNG": b"\x89PNG", "JPEG": b"\xff\xd8\xff", "WEBP": b"RIFF"}[fmt])


def test_decode_image_base64_rejects_text():
    with pytest.raises(ValueError):
        decode_image_base64(
            "Below is a publication-ready SVG graphic abstract describing the "
            "main findings of this study."
        )


def test_extract_image_from_response_rejects_text_for_heuristic_branch():
    text = "Below is a publication-ready SVG graphic abstract " + "A" * 100
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )
    agent = _painter_agent()

    with pytest.raises(ValueError):
        agent._extract_image_from_response(response)


def test_extract_image_from_response_accepts_png_for_heuristic_branch():
    image_b64 = _image_b64(size=2)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=image_b64))]
    )
    agent = _painter_agent()

    assert agent._extract_image_from_response(response) == image_b64


def _painter_agent():
    from backend.agents.painter_agent import PainterAgent

    painter = object.__new__(PainterAgent)
    painter.session_id = "test"
    return painter


def _painter():
    painter = _painter_agent()
    painter.refresh_runtime_config_if_needed = MagicMock()
    painter._build_graphic_prompt = MagicMock(return_value="prompt")
    return painter


@pytest.mark.asyncio
async def test_painter_process_rejects_non_image_payload():
    painter = _painter()
    painter._generate_image = AsyncMock(
        return_value="Below is a publication-ready SVG graphic abstract"
    )

    result = await painter.process(SimpleNamespace(), "summary")

    assert result["success"] is False
    assert result["graphic_abstract"] is None
    assert "image" in result["error"].lower()


@pytest.mark.asyncio
async def test_painter_process_accepts_real_png_payload():
    painter = _painter()
    painter._generate_image = AsyncMock(return_value=_image_b64())

    result = await painter.process(SimpleNamespace(), "summary")

    assert result["success"] is True
    assert result["graphic_abstract"].image_base64 == _image_b64()


@pytest.mark.asyncio
async def test_painter_revise_rejects_non_image_payload():
    class _Scope:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    painter = _painter()
    painter._build_revision_prompt = MagicMock(return_value="revise prompt")
    painter._build_protocols = MagicMock(return_value=[])
    painter._run_protocol_cascade = AsyncMock(
        return_value="Below is a publication-ready SVG graphic abstract"
    )
    painter._capture_runtime = MagicMock(
        return_value=SimpleNamespace(
            system_prompt="system",
            llm_client=SimpleNamespace(direct_request_scope=lambda: _Scope()),
        )
    )

    with pytest.raises(ValueError, match="image"):
        await painter.revise_graphic_abstract(
            SimpleNamespace(), "aW1hZ2U=", "original", "feedback", [], [], [],
        )
