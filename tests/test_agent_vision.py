"""Images in the agent chat: preparation, history, message formats and model routing."""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from src.agent.memory import ConversationMemory, build_history
from src.agent.ollama_client import AgentRunner, FallbackTarget, ModelInfo
from src.agent.openrouter_client import OpenRouterChatClient, parse_models, to_openai_messages
from src.agent.vision import (
    Attachment,
    ImageError,
    attach_images,
    cloud_vision_model,
    local_vision_model,
    placeholder,
    prepare_image,
    sniff_mime,
)
from src.ui import agent_chat as sidebar

CONFIG = {
    "openrouter": {
        "base_url": "https://example.invalid/api/v1",
        "fallback_models": ["text/fallback:free"],
        "vision_model": "vision/default:free",
        "vision_fallback_models": ["vision/backup:free"],
    },
    "ollama": {"vision_models": ["qwen3.5"]},
}


def _image_bytes(size: tuple[int, int], fmt: str, mode: str = "RGB") -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, "white").save(out, format=fmt)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


def test_small_png_is_kept_as_is() -> None:
    raw = _image_bytes((300, 200), "PNG")
    att = prepare_image("chart.png", raw)
    assert att.data == raw and att.mime == "image/png"


def test_large_photo_is_shrunk_to_jpeg() -> None:
    att = prepare_image("photo.webp", _image_bytes((4000, 2000), "WEBP"))
    img = Image.open(io.BytesIO(att.data))
    assert att.mime == "image/jpeg" and img.format == "JPEG"
    assert max(img.size) == 1568 and img.size[1] == 784


def test_large_screenshot_with_transparency_stays_png() -> None:
    att = prepare_image("shot.png", _image_bytes((3000, 3000), "PNG", "RGBA"))
    assert att.mime == "image/png"
    assert max(Image.open(io.BytesIO(att.data)).size) == 1568


def test_not_an_image_is_rejected() -> None:
    with pytest.raises(ImageError, match=r"notes\.png"):
        prepare_image("notes.png", b"hello, not an image")


@pytest.mark.parametrize(
    ("fmt", "mime"), [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")]
)
def test_sniff_mime(fmt: str, mime: str) -> None:
    b64 = base64.b64encode(_image_bytes((10, 10), fmt)).decode()
    assert sniff_mime(b64) == mime


# ---------------------------------------------------------------------------
# History: images sent once, then a placeholder
# ---------------------------------------------------------------------------


def _attachment(name: str = "chart.png") -> Attachment:
    return Attachment(name, "image/png", _image_bytes((10, 10), "PNG"))


def test_past_images_become_a_placeholder() -> None:
    messages = [
        {"role": "user", "content": "What is this?", "attachments": [_attachment()]},
        {"role": "assistant", "content": "A price chart of NVDA."},
        {"role": "user", "content": "And now?"},
    ]
    history = build_history(messages, ConversationMemory())
    assert history[0]["content"] == "What is this?\n" + placeholder(["chart.png"])
    assert all("images" not in m for m in history)
    assert messages[0]["attachments"]  # the stored message keeps its images for display


def test_attach_images_targets_the_current_question() -> None:
    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "new"},
    ]
    att = _attachment()
    attach_images(history, [att])
    assert history[-1]["images"] == [att.b64]
    assert "images" not in history[0]


def test_placeholder_plural() -> None:
    assert placeholder(["a.png", "b.png"]) == "[Attached images: a.png, b.png]"


# ---------------------------------------------------------------------------
# OpenRouter: image detection and multimodal message format
# ---------------------------------------------------------------------------


def test_parse_models_flags_image_input() -> None:
    payload = {
        "data": [
            {
                "id": "a/vision:free",
                "supported_parameters": ["tools"],
                "architecture": {"input_modalities": ["text", "image"]},
            },
            {"id": "b/text:free", "supported_parameters": ["tools"]},
        ]
    }
    models = {m.id: m for m in parse_models(payload)}
    assert models["a/vision:free"].supports_images
    assert "🖼️" in models["a/vision:free"].label
    assert not models["b/text:free"].supports_images


def test_openai_messages_carry_images_as_data_urls() -> None:
    att = _attachment()
    out = to_openai_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Read this", "images": [att.b64]},
        ]
    )
    assert out[0] == {"role": "system", "content": "sys"}
    parts = out[1]["content"]
    assert parts[0] == {"type": "text", "text": "Read this"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == f"data:image/png;base64,{att.b64}"


def test_client_fallback_models_can_be_overridden() -> None:
    sdk = SimpleNamespace()
    default = OpenRouterChatClient("k", CONFIG, sdk_client=sdk)
    vision = OpenRouterChatClient("k", CONFIG, sdk_client=sdk, fallback_models=["v/x:free"])
    assert default.fallback_models == ["text/fallback:free"]
    assert vision.fallback_models == ["v/x:free"]


# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------


def test_cloud_vision_model() -> None:
    cfg = CONFIG["openrouter"]
    assert cloud_vision_model("a/vision", {"a/vision": True}, cfg).switched is False
    choice = cloud_vision_model("b/text", {"b/text": False}, cfg)
    assert choice.model == "vision/default:free" and choice.switched
    assert cloud_vision_model("b/text", {}, {}).model == ""


def test_local_vision_model() -> None:
    caps = {"llama3.2": ["completion", "tools"], "gemma3:4b": ["vision"], "qwen3.5:4b": ["vision"]}
    assert not local_vision_model("qwen3.5:4b", caps).switched
    preferred = local_vision_model("llama3.2", caps, ["qwen3.5"])
    assert preferred.model == "qwen3.5:4b" and preferred.switched
    assert local_vision_model("llama3.2", caps).model == "gemma3:4b"
    assert local_vision_model("llama3.2", {"llama3.2": ["tools"]}).model == ""


# ---------------------------------------------------------------------------
# Sidebar routing
# ---------------------------------------------------------------------------

TEXT_LOCAL = ModelInfo("llama3.2", 2.0, capabilities=("completion", "tools"))
VISION_LOCAL = ModelInfo("qwen3.5:4b", 3.4, capabilities=("completion", "vision", "tools"))


def _runner(client: object, model: str, fallback: FallbackTarget | None = None) -> AgentRunner:
    return AgentRunner(
        client=client,  # type: ignore[arg-type]
        model=model,
        tool_prompt="",
        context_prompt_factory=lambda: "",
        label=model,
        fallback=fallback,
    )


def test_route_cloud_text_model_to_vision_model_and_local_vision_fallback() -> None:
    cloud = OpenRouterChatClient("k", CONFIG, sdk_client=SimpleNamespace())
    fb = FallbackTarget(client=object(), model="llama3.2", label="llama")  # type: ignore[arg-type]
    runner = _runner(cloud, "b/text:free", fb)
    notice = sidebar._route_images(
        runner, CONFIG, "k", {"b/text:free": False}, TEXT_LOCAL, [TEXT_LOCAL, VISION_LOCAL]
    )
    assert "sent to vision/default:free" in (notice or "")
    assert runner.model == "vision/default:free"
    assert runner.client.fallback_models == ["vision/backup:free"]
    assert runner.fallback is not None and runner.fallback.model == "qwen3.5:4b"


def test_route_cloud_keeps_vision_model_and_drops_blind_fallback() -> None:
    cloud = OpenRouterChatClient("k", CONFIG, sdk_client=SimpleNamespace())
    fb = FallbackTarget(client=object(), model="llama3.2", label="llama")  # type: ignore[arg-type]
    runner = _runner(cloud, "a/vision:free", fb)
    notice = sidebar._route_images(
        runner, CONFIG, "k", {"a/vision:free": True}, TEXT_LOCAL, [TEXT_LOCAL]
    )
    assert notice == "" and runner.model == "a/vision:free"
    assert runner.fallback is None  # a text-only local model cannot take over


def test_route_local() -> None:
    runner = _runner(object(), "llama3.2")
    notice = sidebar._route_images(runner, CONFIG, None, {}, TEXT_LOCAL, [TEXT_LOCAL, VISION_LOCAL])
    assert runner.model == "qwen3.5:4b" and "sent to qwen3.5:4b" in (notice or "")
    blind = _runner(object(), "llama3.2")
    assert sidebar._route_images(blind, CONFIG, None, {}, TEXT_LOCAL, [TEXT_LOCAL]) is None


def test_read_submission_text_and_files() -> None:
    def upload(name: str, data: bytes) -> SimpleNamespace:
        return SimpleNamespace(name=name, getvalue=lambda: data)

    png = _image_bytes((20, 20), "PNG")
    submitted = SimpleNamespace(text="  What is this? ", files=[upload("a.png", png)])
    text, images = sidebar._read_submission(submitted)
    assert text == "What is this?" and [a.name for a in images] == ["a.png"]
    assert sidebar._read_submission("plain text") == ("plain text", [])
    assert sidebar._read_submission(None) == ("", [])
