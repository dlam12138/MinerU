"""显式 DeepSeek / Qwen OCR 的页选择、协议与取消边界回归。"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable
from email import policy
from email.parser import BytesParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas
from typer.testing import CliRunner

import docvortex.document.pdf.pdfium as pdfium_module
from mineru.backend.ocr import providers
from mineru.backend.ocr.convert import (
    OcrPageResult,
    OcrTextSegment,
    page_segments_to_raw_blocks,
    parse_deepseek_page_text,
)
from mineru.errors import MineruError
from mineru.kit.main import app
from mineru.parser import parse, parse_async

runner = CliRunner()
_Handler = Callable[[httpx.Request], httpx.Response]
_DASHSCOPE_PATH = "/services/aigc/multimodal-generation/generation"


def _make_pdf(path: Path, page_count: int) -> Path:
    """生成每页带可提取文本标记的合成 PDF。"""
    output = io.BytesIO()
    document = Canvas(output, pagesize=(200, 300))
    for page_index in range(page_count):
        document.drawString(20, 260, f"PAGE-{page_index + 1}")
        document.showPage()
    document.save()
    path.write_bytes(output.getvalue())
    return path


def _pdf_page_texts(data: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(data))
    return [(page.extract_text() or "").strip() for page in reader.pages]


def _multipart_file(request: httpx.Request) -> bytes:
    """从真实 multipart 请求中取出名为 file 的 PDF 字节。"""
    content_type = request.headers["content-type"]
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\nMIME-Version: 1.0\r\n\r\n" + request.read()
    )
    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            payload = part.get_payload(decode=True)
            assert isinstance(payload, bytes)
            return payload
    raise AssertionError("multipart request has no file field")


def _install_sync_client(monkeypatch: pytest.MonkeyPatch, handler: _Handler) -> None:
    transport = httpx.MockTransport(handler)

    def create_client(timeout: float) -> httpx.Client:
        return httpx.Client(transport=transport, timeout=timeout)

    monkeypatch.setattr(providers, "_create_sync_client", create_client)


def _install_async_client(monkeypatch: pytest.MonkeyPatch, handler: _Handler) -> None:
    transport = httpx.MockTransport(handler)

    def create_client(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=transport, timeout=timeout)

    monkeypatch.setattr(providers, "_create_async_client", create_client)


def _deepseek_payload(texts: list[str], *, page_count: int | None = None, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "page_count": len(texts) if page_count is None else page_count,
        "pages": [
            {"index": index, "text": text, "finish_reason": finish_reason} for index, text in enumerate(texts)
        ],
    }


def _qwen_payload(
    words_info: list[dict[str, Any]] | None = None,
    *,
    finish_reason: str = "stop",
    content: list[Any] | None = None,
) -> dict[str, Any]:
    if content is None:
        content = [{"ocr_result": {"words_info": [] if words_info is None else words_info}}]
    return {
        "output": {
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {"content": content},
                }
            ]
        }
    }


def _set_deepseek_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(providers.DEEPSEEK_API_KEY_ENV, "test-deepseek-key")


def _set_qwen_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(providers.DASHSCOPE_API_KEY_ENV, "test-dashscope-key")
    monkeypatch.delenv(providers.DASHSCOPE_BASE_URL_ENV, raising=False)


def test_deepseek_parser_supports_hosted_and_official_region_shapes() -> None:
    """区域标签与坐标不进入正文，正文在 ref 内或 det 后都能保留。"""
    hosted = parse_deepseek_page_text("<|ref|>Hosted body<|/ref|><|box|>[[100,200,900,400]]<|/box|>")
    official = parse_deepseek_page_text(
        "<|ref|>title<|/ref|><|det|>[[100,100,900,200]]<|/det|>Quarterly Report\n"
        "<|ref|>text<|/ref|><|det|>[[100,300,900,800]]<|/det|>Revenue increased.\n"
        "<|ref|>image<|/ref|><|det|>[[100,850,900,1200]]<|/det|>"
    )
    fullwidth = parse_deepseek_page_text("<｜ref｜>全角正文<｜/ref｜><｜box｜>[[10,20,300,400]]<｜/box｜>")

    assert [segment.text for segment in hosted] == ["Hosted body"]
    assert [segment.text for segment in official] == ["Quarterly Report", "Revenue increased."]
    assert official[0].bbox == (0.1, 0.1, 0.9, 0.2)
    assert official[1].bbox == (0.1, 0.3, 0.9, 0.8)
    assert [segment.text for segment in fullwidth] == ["全角正文"]
    visible = "".join(segment.text for segment in official)
    for forbidden in ("title", "text", "image", "[[", "100,100"):
        assert forbidden not in visible


def test_deepseek_hosted_box_without_body_preserves_label_named_text() -> None:
    """托管 box 内联形式没有后继正文时，ref 中的 Title/table 是正文而非区域头。"""
    title = parse_deepseek_page_text("<｜ref｜>Title<｜/ref｜><｜box｜>[[52, 40, 948, 96]]<｜/box｜>")
    table = parse_deepseek_page_text("<｜ref｜>table<｜/ref｜><｜box｜>[[52, 40, 948, 96]]<｜/box｜>")

    assert [segment.text for segment in title] == ["Title"]
    assert title[0].bbox == (0.052, 0.04, 0.948, 0.096)
    assert [segment.text for segment in table] == ["table"]
    assert table[0].bbox == (0.052, 0.04, 0.948, 0.096)


def test_deepseek_hosted_box_keeps_ref_body_and_following_text() -> None:
    """托管 box 的 ref 始终是正文，后续普通文本另成一段，不做区域猜测。"""
    mixed = parse_deepseek_page_text(
        "<｜ref｜>Title<｜/ref｜><｜box｜>[[52,40,948,96]]<｜/box｜>\nFurther text"
    )
    same_name = parse_deepseek_page_text("<|ref|>Title<|/ref|><|box|>[[52,40,948,96]]<|/box|>Title")

    assert [segment.text for segment in mixed] == ["Title", "Further text"]
    assert mixed[0].bbox == (0.052, 0.04, 0.948, 0.096)
    assert mixed[1].bbox is None
    assert [segment.text for segment in same_name] == ["Title", "Title"]
    assert same_name[0].bbox == (0.052, 0.04, 0.948, 0.096)
    assert same_name[1].bbox is None


def test_deepseek_det_region_header_with_same_named_body_is_not_dropped() -> None:
    """det 区域头匹配已知标签时丢弃标签，保留同名正文及其区域框。"""
    det_title = parse_deepseek_page_text("<|ref|>Title<|/ref|><|det|>[[52,40,948,96]]<|/det|>Title")
    det_table = parse_deepseek_page_text("<|ref|>table<|/ref|><|det|>[[52,40,948,96]]<|/det|>table")

    assert [segment.text for segment in det_title] == ["Title"]
    assert det_title[0].bbox == (0.052, 0.04, 0.948, 0.096)
    assert [segment.text for segment in det_table] == ["table"]
    assert det_table[0].bbox == (0.052, 0.04, 0.948, 0.096)


def test_deepseek_hosted_title_is_visible_through_sdk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """无后继正文的托管 Title/table 经 SDK 和 Markdown 完整保留。"""
    pdf = _make_pdf(tmp_path / "hosted-title.pdf", 1)
    _set_deepseek_key(monkeypatch)
    page_text = (
        "<｜ref｜>Title<｜/ref｜><｜box｜>[[52, 40, 948, 96]]<｜/box｜>\n"
        "<｜ref｜>table<｜/ref｜><｜box｜>[[52, 120, 948, 200]]<｜/box｜>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_deepseek_payload([page_text]))

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, ocr_provider="deepseek")

    markdown = result.markdown()
    assert "Title" in markdown
    assert "table" in markdown
    assert result.middle_json.pages[0].blocks[0].bbox == (0.052, 0.04, 0.948, 0.2)


def test_mixed_segment_bbox_uses_full_page_and_all_boxed_uses_union() -> None:
    """同块一旦有无定位文本就使用整页范围；全部可信时才使用并集。"""
    mixed = OcrPageResult(
        page_idx=7,
        segments=[OcrTextSegment("boxed", (0.1, 0.1, 0.2, 0.2)), OcrTextSegment("unboxed")],
    )
    mixed_blocks, mixed_page_level = page_segments_to_raw_blocks(mixed)
    assert mixed_page_level is True
    assert mixed_blocks[0]["bbox"] == (0.0, 0.0, 1.0, 1.0)
    assert "unboxed" in mixed_blocks[0]["content"][0]["content"]

    boxed = OcrPageResult(
        page_idx=8,
        segments=[OcrTextSegment("first", (0.1, 0.1, 0.2, 0.2)), OcrTextSegment("second", (0.5, 0.6, 0.9, 0.8))],
    )
    boxed_blocks, boxed_page_level = page_segments_to_raw_blocks(boxed)
    assert boxed_page_level is False
    assert boxed_blocks[0]["bbox"] == (0.1, 0.1, 0.9, 0.8)


def test_deepseek_sdk_uploads_only_selected_pages_and_keeps_original_numbers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """2,r1 只上传第 2、5 页，空白页保持空 PageInfo，无定位文本标页级范围。"""
    pdf = _make_pdf(tmp_path / "five-pages.pdf", 5)
    _set_deepseek_key(monkeypatch)
    uploads: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == providers.DEEPSEEK_ENDPOINT
        assert request.headers["authorization"] == "Bearer test-deepseek-key"
        uploads.append(_multipart_file(request))
        return httpx.Response(200, json=_deepseek_payload(["", "FIFTH"]))

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, page_range="2,r1", ocr_provider="deepseek")

    assert len(uploads) == 1
    assert _pdf_page_texts(uploads[0]) == ["PAGE-2", "PAGE-5"]
    assert [page.page_idx for page in result.middle_json.pages] == [1, 4]
    assert result.middle_json.pages[0].blocks == []
    assert result.middle_json.pages[1].blocks[0].bbox == (0.0, 0.0, 1.0, 1.0)
    assert "FIFTH" in result.markdown()
    assert "mineru" not in result.middle_json.extensions
    assert result.middle_json.extensions["mineru_ocr"] == {
        "provider": "deepseek",
        "page_level_bbox_pages": [4],
    }


def test_deepseek_official_region_labels_are_not_ocr_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """官方 ref 区域标签加 det 坐标后的正文进入 Markdown，标签和坐标不泄漏。"""
    pdf = _make_pdf(tmp_path / "official.pdf", 1)
    _set_deepseek_key(monkeypatch)
    page_text = (
        "<|ref|>title<|/ref|><|det|>[[100,100,900,200]]<|/det|>Quarterly Report\n"
        "<|ref|>text<|/ref|><|det|>[[100,300,900,800]]<|/det|>Revenue increased."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_deepseek_payload([page_text]))

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, ocr_provider="deepseek")

    markdown = result.markdown()
    assert "Quarterly Report" in markdown
    assert "Revenue increased." in markdown
    for forbidden in ("title", "[[", "100,100"):
        assert forbidden not in markdown
    block = result.middle_json.pages[0].blocks[0]
    assert block.bbox == (0.1, 0.1, 0.9, 0.8)
    assert result.middle_json.extensions["mineru_ocr"]["page_level_bbox_pages"] == []


def test_deepseek_mixed_bboxes_mark_the_original_page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """同页部分文本有框、部分无框时使用页级范围并记录原页号。"""
    pdf = _make_pdf(tmp_path / "mixed.pdf", 1)
    _set_deepseek_key(monkeypatch)
    page_text = "<|ref|>boxed<|/ref|><|box|>[[100,200,300,400]]<|/box|>unboxed tail"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_deepseek_payload([page_text]))

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, ocr_provider="deepseek")

    assert "boxed" in result.markdown()
    assert "unboxed tail" in result.markdown()
    assert result.middle_json.pages[0].blocks[0].bbox == (0.0, 0.0, 1.0, 1.0)
    assert result.middle_json.extensions["mineru_ocr"]["page_level_bbox_pages"] == [0]


def test_default_parse_does_not_upload_even_when_keys_exist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """未显式选择 provider 时，已有密钥也不会触发外部 OCR 请求。"""
    source = tmp_path / "table.csv"
    source.write_text("name,value\nalpha,1\n", encoding="utf-8")
    _set_deepseek_key(monkeypatch)
    _set_qwen_key(monkeypatch)

    def forbidden_client(timeout: float) -> httpx.Client:
        del timeout
        raise AssertionError("default parse must not create an OCR HTTP client")

    monkeypatch.setattr(providers, "_create_sync_client", forbidden_client)
    result = parse(source)

    assert "alpha" in result.markdown()


@pytest.mark.parametrize(
    "rewrite_result",
    [
        SimpleNamespace(used_original=True, pdf_bytes=None, retained_page_indices=None, broken_page_indices=[]),
        SimpleNamespace(used_original=False, pdf_bytes=None, retained_page_indices=[], broken_page_indices=[]),
        SimpleNamespace(used_original=False, pdf_bytes=None, retained_page_indices=[1], broken_page_indices=[]),
    ],
)
def test_ocr_rejects_unsafe_rewrite_before_upload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rewrite_result: SimpleNamespace,
) -> None:
    """回退原 PDF、空选页或页数不一致都在任何上传之前失败。"""
    pdf = _make_pdf(tmp_path / "unsafe.pdf", 5)
    _set_deepseek_key(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_deepseek_payload(["unexpected"]))

    _install_sync_client(monkeypatch, handler)
    monkeypatch.setattr(
        pdfium_module,
        "safe_rewrite_pdf_bytes_with_pdfium_result",
        lambda *args, **kwargs: rewrite_result,
    )

    with pytest.raises(MineruError) as exc_info:
        parse(pdf, page_range="2", ocr_provider="deepseek")

    assert exc_info.value.code == "ocr_page_range_unsafe"
    assert calls == 0


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_code"),
    [
        (200, _deepseek_payload(["partial"], finish_reason="length"), "ocr_response_invalid"),
        (200, {"error": {"code": "bad_request"}}, "ocr_response_invalid"),
        (401, {"error": {"code": "invalid_api_key"}}, "invalid_api_key"),
        (200, _deepseek_payload(["only one"], page_count=2), "ocr_response_invalid"),
    ],
)
def test_deepseek_error_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status_code: int,
    payload: dict[str, Any],
    expected_code: str,
) -> None:
    """截断、200 错误体、鉴权失败和页数不符都不能降级为成功。"""
    pdf = _make_pdf(tmp_path / "deepseek-error.pdf", 1)
    _set_deepseek_key(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json=payload)

    _install_sync_client(monkeypatch, handler)
    with pytest.raises(MineruError) as exc_info:
        parse(pdf, ocr_provider="deepseek")

    assert exc_info.value.code == expected_code
    assert calls == 1
    assert "test-deepseek-key" not in str(exc_info.value)


def test_deepseek_accepts_leading_json_whitespace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """官方允许的前导换行是合法 JSON 空白，不应误报非 JSON。"""
    pdf = _make_pdf(tmp_path / "whitespace.pdf", 1)
    _set_deepseek_key(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        body = b"\n\n" + json.dumps(_deepseek_payload(["WHITESPACE OK"])).encode("utf-8")
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, ocr_provider="deepseek")

    assert "WHITESPACE OK" in result.markdown()


@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        (None, providers.DEFAULT_DASHSCOPE_BASE_URL + _DASHSCOPE_PATH),
        ("https://workspace.example/api/v1", "https://workspace.example/api/v1" + _DASHSCOPE_PATH),
    ],
)
def test_qwen_request_shape_and_base_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    base_url: str | None,
    expected_url: str,
) -> None:
    """逐页发送 JPEG Data URL，固定模型/任务/旋转参数并使用配置的 API 根。"""
    pdf = _make_pdf(tmp_path / "qwen.pdf", 1)
    _set_qwen_key(monkeypatch)
    if base_url is not None:
        monkeypatch.setenv(providers.DASHSCOPE_BASE_URL_ENV, base_url)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert "test-dashscope-key" not in str(request.url)
        return httpx.Response(200, json=_qwen_payload([{"text": "Hello Qwen", "rotate_rect": [100, 100, 80, 40, 0]}]))

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, ocr_provider="qwen")

    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == expected_url
    assert request.headers["authorization"] == "Bearer test-dashscope-key"
    body = json.loads(request.content)
    assert body["model"] == providers.QWEN_OCR_MODEL
    assert body["parameters"] == {"ocr_options": {"task": providers.QWEN_OCR_TASK}}
    content = body["input"]["messages"][0]["content"]
    assert content[0]["enable_rotate"] is False
    assert content[0]["image"].startswith("data:image/jpeg;base64,")
    assert "Hello Qwen" in result.markdown()
    assert result.middle_json.pages[0].blocks[0].bbox != (0.0, 0.0, 1.0, 1.0)
    assert result.middle_json.extensions["mineru_ocr"]["page_level_bbox_pages"] == []


@pytest.mark.parametrize(
    ("base_url", "fragment"),
    [
        ("https://workspace.example:bad/api/v1", "HTTP(S) API root"),
        ("https://workspace.example:99999/api/v1", "HTTP(S) API root"),
    ],
)
def test_qwen_rejects_invalid_dashscope_base_urls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    base_url: str,
    fragment: str,
) -> None:
    """配置 URL 端口非法时在发请求前报配置错误。"""
    pdf = _make_pdf(tmp_path / "qwen-base-url.pdf", 1)
    _set_qwen_key(monkeypatch)
    monkeypatch.setenv(providers.DASHSCOPE_BASE_URL_ENV, base_url)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_qwen_payload([{"text": "unexpected"}]))

    _install_sync_client(monkeypatch, handler)
    with pytest.raises(MineruError) as exc_info:
        parse(pdf, ocr_provider="qwen")

    assert exc_info.value.code == "ocr_provider_not_configured"
    assert fragment in str(exc_info.value)
    assert calls == 0


def test_qwen_rejects_dashscope_credentials_embedded_in_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """配置 URL 内嵌用户名或密码时在发请求前报配置错误且不回显凭据。"""
    pdf = _make_pdf(tmp_path / "qwen-credential-url.pdf", 1)
    _set_qwen_key(monkeypatch)
    fake_secret = "not-a-real-dashscope-token"
    monkeypatch.setenv(
        providers.DASHSCOPE_BASE_URL_ENV,
        "https://user:" + fake_secret + "@workspace.example/api/v1",
    )
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_qwen_payload([{"text": "unexpected"}]))

    _install_sync_client(monkeypatch, handler)
    with pytest.raises(MineruError) as exc_info:
        parse(pdf, ocr_provider="qwen")

    assert exc_info.value.code == "ocr_provider_not_configured"
    assert "must not embed credentials" in str(exc_info.value)
    assert fake_secret not in str(exc_info.value)
    assert calls == 0


@pytest.mark.parametrize("failure", ["http", "network"])
def test_qwen_failures_include_original_page_number(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    """第 2 页成功、第 5 页失败时诊断保留最后原页号且不继续请求。"""
    pdf = _make_pdf(tmp_path / "qwen-page-error.pdf", 5)
    _set_qwen_key(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_qwen_payload([{"text": "PAGE TWO"}]))
        if failure == "http":
            return httpx.Response(500, json={"error": {"code": "internal_error"}})
        raise httpx.ConnectError("network blocked", request=request)

    _install_sync_client(monkeypatch, handler)
    with pytest.raises(MineruError) as exc_info:
        parse(pdf, page_range="2,r1", ocr_provider="qwen")

    assert exc_info.value.code == ("ocr_request_failed" if failure == "http" else "remote_unreachable")
    assert "page 5" in str(exc_info.value)
    assert "test-dashscope-key" not in str(exc_info.value)
    assert calls == 2


@pytest.mark.parametrize(
    ("case", "payload", "succeeds"),
    [
        ("explicit_empty", _qwen_payload([]), True),
        ("no_content", _qwen_payload(content=[]), False),
        ("text_only", _qwen_payload(content=[{"text": "not structured"}]), False),
        ("missing_words", _qwen_payload(content=[{"ocr_result": {}}]), False),
        ("truncated", _qwen_payload([{"text": "partial"}], finish_reason="length"), False),
    ],
)
def test_qwen_requires_structured_result_but_allows_explicit_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
    payload: dict[str, Any],
    succeeds: bool,
) -> None:
    """官方明确空 words_info 可用，缺失/畸形/截断响应不得误报空白。"""
    pdf = _make_pdf(tmp_path / f"qwen-{case}.pdf", 1)
    _set_qwen_key(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    _install_sync_client(monkeypatch, handler)
    if succeeds:
        result = parse(pdf, ocr_provider="qwen")
        assert result.middle_json.pages[0].blocks == []
        assert result.middle_json.extensions["mineru_ocr"]["page_level_bbox_pages"] == []
        return

    with pytest.raises(MineruError) as exc_info:
        parse(pdf, ocr_provider="qwen")
    assert exc_info.value.code == "ocr_response_invalid"
    assert "page 1" in str(exc_info.value)


def test_qwen_oversized_image_fails_before_upload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """不可发送的图像在请求前报带原页号的原始图像限制错误。"""
    pdf = _make_pdf(tmp_path / "qwen-large.pdf", 1)
    _set_qwen_key(monkeypatch)
    monkeypatch.setattr(providers, "QWEN_MAX_IMAGE_BYTES", 1)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_qwen_payload([{"text": "unexpected"}]))

    _install_sync_client(monkeypatch, handler)
    with pytest.raises(MineruError) as exc_info:
        parse(pdf, ocr_provider="qwen")

    assert exc_info.value.code == "file_too_large"
    assert "Page 1" in str(exc_info.value)
    assert "original-image" in str(exc_info.value)
    assert calls == 0


def test_qwen_upload_limit_counts_raw_image_not_base64(monkeypatch: pytest.MonkeyPatch) -> None:
    """7 MiB 限制针对原始图像，Base64 膨胀不应把可发送图像误判为超限。"""
    monkeypatch.setattr(providers, "QWEN_MAX_IMAGE_BYTES", 10)
    artifact = SimpleNamespace(data=b"12345678", width=1, height=1)

    data_url = providers._qwen_image_data_url(artifact, page_number=1)

    assert data_url == "data:image/jpeg;base64,MTIzNDU2Nzg="


def test_cli_ocr_provider_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """CLI 显式 provider 走同一 SDK 路径并写出 Markdown。"""
    pdf = _make_pdf(tmp_path / "cli.pdf", 1)
    output = tmp_path / "cli.md"
    _set_deepseek_key(monkeypatch)
    uploads: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        uploads.append(_multipart_file(request))
        return httpx.Response(200, json=_deepseek_payload(["CLI OCR"]))

    _install_sync_client(monkeypatch, handler)
    result = runner.invoke(
        app,
        ["parse", str(pdf), "-o", str(output), "--ocr-provider", "deepseek", "--pages", "1"],
    )

    assert result.exit_code == 0, result.output
    assert output.exists()
    assert "CLI OCR" in output.read_text(encoding="utf-8")
    assert len(uploads) == 1
    assert "--ocr-provider" in runner.invoke(app, ["parse", "--help"]).output


@pytest.mark.parametrize(
    ("extra_args", "fragment"),
    [
        (["--remote"], "--ocr-provider cannot be combined with --remote"),
        (["--remote-url", "http://example.test"], "--ocr-provider cannot be combined with --remote"),
        (["--ocr-mode", "txt"], "--ocr-provider cannot be combined with --ocr-mode txt"),
    ],
)
def test_cli_ocr_provider_conflicts(
    tmp_path: Path,
    extra_args: list[str],
    fragment: str,
) -> None:
    """远程入口和纯文本模式与显式 OCR provider 互斥。"""
    pdf = _make_pdf(tmp_path / "cli-conflict.pdf", 1)
    output = tmp_path / "cli-conflict.md"
    result = runner.invoke(
        app,
        ["parse", str(pdf), "-o", str(output), "--ocr-provider", "deepseek", *extra_args],
    )

    assert result.exit_code == 1
    assert fragment in " ".join(result.output.split())


def test_cli_rejects_unsupported_provider_and_non_pdf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """未知 provider 与非 PDF 输入都在创建 HTTP 客户端前失败。"""
    pdf = _make_pdf(tmp_path / "cli-provider.pdf", 1)
    csv = tmp_path / "cli.csv"
    csv.write_text("name,value\nalpha,1\n", encoding="utf-8")
    output = tmp_path / "cli-invalid.md"
    calls = 0

    def forbidden_client(timeout: float) -> httpx.Client:
        del timeout
        nonlocal calls
        calls += 1
        raise AssertionError("invalid OCR selection must not create a client")

    monkeypatch.setattr(providers, "_create_sync_client", forbidden_client)
    unsupported = runner.invoke(
        app,
        ["parse", str(pdf), "-o", str(output), "--ocr-provider", "other"],
    )
    non_pdf = runner.invoke(
        app,
        ["parse", str(csv), "-o", str(output), "--ocr-provider", "deepseek"],
    )

    assert unsupported.exit_code == 1
    assert "Unsupported OCR provider" in " ".join(unsupported.output.split())
    assert non_pdf.exit_code == 1
    assert "PDF input only" in " ".join(non_pdf.output.split())
    assert calls == 0


def test_async_qwen_entry_sends_every_selected_page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """异步 SDK 与同步入口保持相同的逐页请求和结果页号。"""
    pdf = _make_pdf(tmp_path / "async-qwen.pdf", 2)
    _set_qwen_key(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_qwen_payload([{"text": f"ASYNC PAGE {calls}"}]))

    _install_async_client(monkeypatch, handler)
    result = asyncio.run(parse_async(pdf, ocr_provider="qwen"))

    assert calls == 2
    assert [page.page_idx for page in result.middle_json.pages] == [0, 1]
    markdown = result.markdown()
    assert "ASYNC PAGE 1" in markdown
    assert "ASYNC PAGE 2" in markdown


def test_cancelled_async_qwen_does_not_send_later_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """第一条请求被阻塞时取消任务，释放后不得继续发送第 2、3 页。"""
    pdf = _make_pdf(tmp_path / "cancel-qwen.pdf", 3)
    _set_qwen_key(monkeypatch)

    class _BlockingAsyncClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.post_count = 0
            self.closed = False
            self.first_started = asyncio.Event()
            self.release = asyncio.Event()

        async def __aenter__(self) -> _BlockingAsyncClient:
            return self

        async def __aexit__(self, *exc_info: object) -> bool:
            self.closed = True
            return False

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            del url, kwargs
            self.post_count += 1
            if self.post_count == 1:
                self.first_started.set()
                await self.release.wait()
            return httpx.Response(200, json=_qwen_payload([{"text": "unexpected"}]))

    client = _BlockingAsyncClient()
    monkeypatch.setattr(providers, "_create_async_client", lambda timeout: client)

    async def scenario() -> None:
        task = asyncio.create_task(parse_async(pdf, ocr_provider="qwen"))
        await asyncio.wait_for(client.first_started.wait(), timeout=10)
        task.cancel()
        client.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert client.post_count == 1
    assert client.closed is True


@pytest.mark.parametrize("async_entry", [False, True], ids=["sync", "async"])
def test_qwen_request_key_uses_official_endpoint_despite_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    async_entry: bool,
) -> None:
    """浏览器密钥只允许发往官方 HTTPS 根地址，即使进程配置了其他根地址。"""
    pdf = _make_pdf(tmp_path / "qwen-browser-key.pdf", 1)
    request_key = "browser-request-key"
    monkeypatch.setenv(providers.DASHSCOPE_API_KEY_ENV, "environment-key")
    monkeypatch.setenv(providers.DASHSCOPE_BASE_URL_ENV, "https://workspace.example/api/v1")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert str(request.url) == providers.DEFAULT_DASHSCOPE_BASE_URL + _DASHSCOPE_PATH
        assert request.headers["authorization"] == f"Bearer {request_key}"
        return httpx.Response(200, json=_qwen_payload([{"text": "BROWSER QWEN"}]))

    if async_entry:
        _install_async_client(monkeypatch, handler)
        result = asyncio.run(parse_async(pdf, ocr_provider="qwen", ocr_api_key=request_key))
    else:
        _install_sync_client(monkeypatch, handler)
        result = parse(pdf, ocr_provider="qwen", ocr_api_key=request_key)

    assert len(requests) == 1
    assert "BROWSER QWEN" in result.markdown()


def test_deepseek_request_key_overrides_environment_without_reflecting_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """请求级 DeepSeek 密钥优先于环境变量，诊断信息不回显密钥。"""
    pdf = _make_pdf(tmp_path / "deepseek-browser-key.pdf", 1)
    request_key = "browser-deepseek-key"
    monkeypatch.setenv(providers.DEEPSEEK_API_KEY_ENV, "environment-key")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert str(request.url) == providers.DEEPSEEK_ENDPOINT
        assert request.headers["authorization"] == f"Bearer {request_key}"
        return httpx.Response(200, json=_deepseek_payload(["BROWSER DEEPSEEK"]))

    _install_sync_client(monkeypatch, handler)
    result = parse(pdf, ocr_provider="deepseek", ocr_api_key=request_key)

    assert len(requests) == 1
    assert "BROWSER DEEPSEEK" in result.markdown()
    assert request_key not in result.markdown()


@pytest.mark.parametrize("provider", ["deepseek", "qwen"])
@pytest.mark.parametrize("async_entry", [False, True], ids=["sync", "async"])
def test_blank_request_key_never_falls_back_to_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    async_entry: bool,
) -> None:
    """显式空密钥即使环境已配置也在创建 HTTP 客户端前失败。"""
    pdf = _make_pdf(tmp_path / f"blank-{provider}.pdf", 1)
    monkeypatch.setenv(providers.DEEPSEEK_API_KEY_ENV, "environment-key")
    monkeypatch.setenv(providers.DASHSCOPE_API_KEY_ENV, "environment-key")

    def forbidden_client(timeout: float) -> Any:
        del timeout
        raise AssertionError("blank request key must not create an HTTP client")

    monkeypatch.setattr(providers, "_create_sync_client", forbidden_client)
    monkeypatch.setattr(providers, "_create_async_client", forbidden_client)
    with pytest.raises(MineruError) as exc_info:
        if async_entry:
            asyncio.run(parse_async(pdf, ocr_provider=provider, ocr_api_key="   "))  # type: ignore[arg-type]
        else:
            parse(pdf, ocr_provider=provider, ocr_api_key="   ")  # type: ignore[arg-type]

    assert exc_info.value.code == "ocr_provider_not_configured"
    assert "environment-key" not in str(exc_info.value)


def test_provider_entry_points_reject_blank_request_key_without_environment_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """直接调用提供方入口时，显式空值也不得读取环境密钥或创建客户端。"""
    monkeypatch.setenv(providers.DEEPSEEK_API_KEY_ENV, "environment-key")
    monkeypatch.setenv(providers.DASHSCOPE_API_KEY_ENV, "environment-key")

    def forbidden_sync_client(timeout: float) -> Any:
        del timeout
        raise AssertionError("blank request key must not create a sync client")

    async def forbidden_async_client(timeout: float) -> Any:
        del timeout
        raise AssertionError("blank request key must not create an async client")

    monkeypatch.setattr(providers, "_create_sync_client", forbidden_sync_client)
    monkeypatch.setattr(providers, "_create_async_client", forbidden_async_client)
    calls = (
        lambda: providers.run_deepseek_ocr(b"%PDF-1.4", page_index_map=None, sent_page_count=1, ocr_api_key=""),
        lambda: providers.run_qwen_ocr(b"%PDF-1.4", page_index_map=None, sent_page_count=1, ocr_api_key=""),
        lambda: asyncio.run(
            providers.aio_run_qwen_ocr(b"%PDF-1.4", page_index_map=None, sent_page_count=1, ocr_api_key="")
        ),
    )
    for call in calls:
        with pytest.raises(MineruError) as exc_info:
            call()
        assert exc_info.value.code == "ocr_provider_not_configured"
        assert "environment-key" not in str(exc_info.value)
