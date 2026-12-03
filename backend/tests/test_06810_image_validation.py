"""0.68.10: only real PNG/JPEG/GIF/WebP payloads may become graphic abstracts."""
from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.agents import painter_agent
from backend.agents.painter_parts import responses as painter_responses
from backend.models.schemas import AnalysisState
from backend.utils.image_utils import save_graphic_abstract_image
from backend.utils.llm_client_parts.media import (
    VisionPayloadError,
    sniff_image_mime,
    validate_image_payload,
)
from backend.workflow.reporting_parts.graphic_abstract import _validated_graphic_image


def _png_b64() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 30, 30)).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_raw_line_wrapped_and_data_uri_images_are_accepted():
    raw = _png_b64()
    wrapped = "\n".join(raw[i:i + 40] for i in range(0, len(raw), 40))
    for value in (raw, wrapped, f"data:image/png;base64,{raw}"):
        canonical, mime = validate_image_payload(value)
        assert canonical == raw
        assert mime == "image/png"


def test_text_svg_and_unknown_headers_are_rejected():
    prose = "A" * 200  # base64-decodable prose, but not an image
    with pytest.raises(VisionPayloadError):
        validate_image_payload(prose)
    svg = base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>").decode()
    with pytest.raises(VisionPayloadError):
        validate_image_payload(svg)
    with pytest.raises(VisionPayloadError):
        validate_image_payload("")
    assert sniff_image_mime(b"\x00" * 12) is None


def test_painter_extractor_rejects_decodable_text(monkeypatch):
    painter_responses.bind_facade(painter_agent)
    message = SimpleNamespace(content="A" * 200, images=None, role="assistant")
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    with pytest.raises(ValueError, match="Model returned text instead of image"):
        painter_responses._extract_image_from_response(
            SimpleNamespace(session_id="test"), response
        )


def test_review_unavailable_drops_non_image_candidates():
    raw = _png_b64()
    assert _validated_graphic_image(raw) == raw
    assert _validated_graphic_image("not an image") is None


def test_serializer_never_returns_invalid_base64():
    raw = _png_b64()
    valid = {"id": "ga", "prompt": "p", "image_base64": raw,
             "text_diagram": None, "created_at": "2026-01-01T00:00:00"}
    payload = AnalysisState._serialize_graphic_abstract(valid)
    assert payload["image_base64"] == raw
    assert payload["image_invalid"] is False
    invalid = {**valid, "image_base64": "A" * 200}
    payload = AnalysisState._serialize_graphic_abstract(invalid)
    assert payload["image_base64"] is None
    assert payload["image_invalid"] is True


def test_image_writer_refuses_invalid_payload(tmp_path):
    assert save_graphic_abstract_image("A" * 200, tmp_path) is None
    path = save_graphic_abstract_image(_png_b64(), tmp_path)
    assert path and path.endswith("graphic_abstract.jpg")
