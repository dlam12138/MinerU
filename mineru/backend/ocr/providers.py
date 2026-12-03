# Copyright (c) Opendatalab. All rights reserved.
"""DeepSeek 与 DashScope Qwen OCR 的显式 HTTP 接入。"""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse, urlunparse

import httpx
from loguru import logger

from ...errors import EngineError, InvalidRequestError, MineruError
from ...utils.async_utils import run_sync
from .convert import OcrPageResult, parse_deepseek_page_text, parse_qwen_words

if TYPE_CHECKING:
    from docvortex.assets import ImageArtifact

DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"
DEEPSEEK_ENDPOINT = "https://api.deepseek.com/v1/tools/ocr"
DEEPSEEK_PURPOSE = "rich_layout_recognition"
DEEPSEEK_TIMEOUT_SECONDS = 180.0
DEEPSEEK_MAX_FILE_BYTES = 100 * 1024 * 1024
DEEPSEEK_MAX_PAGES = 1000

DASHSCOPE_API_KEY_ENV = "DASHSCOPE_API_KEY"
DASHSCOPE_BASE_URL_ENV = "DASHSCOPE_BASE_URL"
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/api/v1"
DASHSCOPE_OCR_PATH = "/services/aigc/multimodal-generation/generation"
QWEN_OCR_MODEL = "qwen3.5-ocr"
QWEN_OCR_TASK = "advanced_recognition"
QWEN_TIMEOUT_SECONDS = 180.0
QWEN_MAX_IMAGE_BYTES = 7 * 1024 * 1024

_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_DASHSCOPE_IMAGE_MIME = "image/jpeg"


def run_deepseek_ocr(
    pdf_bytes: bytes,
    *,
    page_index_map: list[int] | None,
    sent_page_count: int,
    file_name: str = "document.pdf",
    ocr_api_key: str | None = None,
) -> list[OcrPageResult]:
    """一次上传已按选页重写的 PDF，并按页返回识别文本。"""
    api_key = _require_api_key(DEEPSEEK_API_KEY_ENV, provider="DeepSeek", request_api_key=ocr_api_key)
    if len(pdf_bytes) > DEEPSEEK_MAX_FILE_BYTES:
        raise InvalidRequestError(
            "file_too_large",
            f"DeepSeek OCR accepts at most {DEEPSEEK_MAX_FILE_BYTES // (1024 * 1024)} MiB per request.",
            "input",
        )
    if sent_page_count > DEEPSEEK_MAX_PAGES:
        raise InvalidRequestError(
            "resource_limit",
            f"DeepSeek OCR accepts at most {DEEPSEEK_MAX_PAGES} pages per request.",
            "page_range",
        )
    if sent_page_count <= 0:
        raise InvalidRequestError("invalid_request", "DeepSeek OCR requires at least one PDF page.", "input")

    started_at = time.perf_counter()
    with _create_sync_client(DEEPSEEK_TIMEOUT_SECONDS) as client:
        response = _post(
            client,
            DEEPSEEK_ENDPOINT,
            provider="DeepSeek",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (Path(file_name).name or "document.pdf", pdf_bytes, "application/pdf")},
            data={"purpose": DEEPSEEK_PURPOSE},
        )
    payload = _decode_payload(response, provider="DeepSeek")
    _raise_for_http_status(response.status_code, payload, provider="DeepSeek")
    if payload.get("error") is not None:
        raise EngineError("ocr_response_invalid", "DeepSeek OCR returned an error payload for a successful HTTP response.")

    original_indices = _original_page_indices(page_index_map, sent_page_count)
    pages = _parse_deepseek_payload(payload, sent_page_count=sent_page_count, original_indices=original_indices)
    logger.info(
        "ocr request finished, provider=deepseek, pages={}, elapsed_ms={}",
        sent_page_count,
        round((time.perf_counter() - started_at) * 1000),
    )
    return pages


def run_qwen_ocr(
    pdf_bytes: bytes,
    *,
    page_index_map: list[int] | None,
    sent_page_count: int,
    file_name: str = "document.pdf",
    ocr_api_key: str | None = None,
) -> list[OcrPageResult]:
    """逐页渲染为 JPEG，并按 DashScope 原生多模态协议识别每一页。"""
    api_key = _require_api_key(DASHSCOPE_API_KEY_ENV, provider="Qwen", request_api_key=ocr_api_key)
    # 浏览器提交的密钥只允许发往官方 HTTPS 地址，不复用进程级自定义根地址。
    endpoint = _dashscope_endpoint(use_environment=ocr_api_key is None)
    if sent_page_count <= 0:
        raise InvalidRequestError("invalid_request", "Qwen OCR requires at least one PDF page.", "input")

    original_indices = _original_page_indices(page_index_map, sent_page_count)
    from docvortex.document.pdf import PDFDocument

    started_at = time.perf_counter()
    results: list[OcrPageResult] = []
    with PDFDocument(pdf_bytes) as document:
        if document.page_count != sent_page_count:
            raise InvalidRequestError(
                "ocr_page_range_unsafe",
                "The prepared PDF page count does not match the verified page selection; no pages were sent for OCR.",
                "page_range",
            )
        with _create_sync_client(QWEN_TIMEOUT_SECONDS) as client:
            for position in range(sent_page_count):
                original_page_idx = original_indices[position]
                artifact = document.render_image(position, image_format="jpeg")
                data_url = _qwen_image_data_url(artifact, page_number=original_page_idx + 1)
                response = _post(
                    client,
                    endpoint,
                    provider="Qwen",
                    page_number=original_page_idx + 1,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=_qwen_request_payload(data_url),
                )
                results.append(_qwen_page_result(response, artifact=artifact, original_page_idx=original_page_idx))
    logger.info(
        "ocr request finished, provider=qwen, pages={}, elapsed_ms={}",
        sent_page_count,
        round((time.perf_counter() - started_at) * 1000),
    )
    return results


async def aio_run_qwen_ocr(
    pdf_bytes: bytes,
    *,
    page_index_map: list[int] | None,
    sent_page_count: int,
    file_name: str = "document.pdf",
    ocr_api_key: str | None = None,
) -> list[OcrPageResult]:
    """逐页原生异步请求；取消后不再发起后续页，客户端随上下文关闭。"""
    del file_name  # 请求只携带数据 URL，保留参数以对齐同步入口。
    api_key = _require_api_key(DASHSCOPE_API_KEY_ENV, provider="Qwen", request_api_key=ocr_api_key)
    endpoint = _dashscope_endpoint(use_environment=ocr_api_key is None)
    if sent_page_count <= 0:
        raise InvalidRequestError("invalid_request", "Qwen OCR requires at least one PDF page.", "input")

    original_indices = _original_page_indices(page_index_map, sent_page_count)
    started_at = time.perf_counter()
    results: list[OcrPageResult] = []
    async with _create_async_client(QWEN_TIMEOUT_SECONDS) as client:
        for position in range(sent_page_count):
            original_page_idx = original_indices[position]
            # 渲染仍在受控线程中执行；取消会等待当前页渲染结束，但不会继续下一页。
            artifact = await run_sync(_render_qwen_page, pdf_bytes, position)
            data_url = _qwen_image_data_url(artifact, page_number=original_page_idx + 1)
            response = await _apost(
                client,
                endpoint,
                provider="Qwen",
                page_number=original_page_idx + 1,
                headers={"Authorization": f"Bearer {api_key}"},
                json=_qwen_request_payload(data_url),
            )
            results.append(_qwen_page_result(response, artifact=artifact, original_page_idx=original_page_idx))
    logger.info(
        "ocr request finished, provider=qwen, pages={}, elapsed_ms={}",
        sent_page_count,
        round((time.perf_counter() - started_at) * 1000),
    )
    return results


def _create_sync_client(timeout: float) -> httpx.Client:
    """集中构造同步客户端，便于测试注入传输而不改动全局 httpx。"""
    return httpx.Client(timeout=timeout)


def _create_async_client(timeout: float) -> httpx.AsyncClient:
    """集中构造异步客户端，使取消测试可以控制并在退出时关闭连接。"""
    return httpx.AsyncClient(timeout=timeout)


def _qwen_page_result(
    response: httpx.Response,
    *,
    artifact: ImageArtifact,
    original_page_idx: int,
) -> OcrPageResult:
    """校验单页 Qwen 响应并转换为原始页号下的文本段。"""
    page_number = original_page_idx + 1
    payload = _decode_payload(response, provider="Qwen", page_number=page_number)
    _raise_for_http_status(response.status_code, payload, provider="Qwen", page_number=page_number)
    if payload.get("error") is not None or payload.get("code"):
        raise EngineError(
            "ocr_response_invalid",
            f"Qwen OCR returned an error payload for page {page_number}.",
        )
    words_info = _parse_qwen_payload(payload, page_number=page_number)
    try:
        segments = parse_qwen_words(words_info, width=artifact.width, height=artifact.height)
    except ValueError as exc:
        raise EngineError(
            "ocr_response_invalid",
            f"Qwen OCR returned invalid word geometry for page {page_number}.",
        ) from exc
    return OcrPageResult(page_idx=original_page_idx, segments=segments)


def _qwen_request_payload(data_url: str) -> dict[str, Any]:
    """构造官方原生多模态请求体，固定高级识别任务与关闭旋转。"""
    return {
        "model": QWEN_OCR_MODEL,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "image": data_url,
                            "enable_rotate": False,
                        }
                    ],
                }
            ]
        },
        "parameters": {"ocr_options": {"task": QWEN_OCR_TASK}},
    }


def _qwen_image_data_url(artifact: ImageArtifact, *, page_number: int) -> str:
    """编码前检查原始图像大小，错误信息只带原页号。"""
    if len(artifact.data) >= QWEN_MAX_IMAGE_BYTES:
        raise InvalidRequestError(
            "file_too_large",
            f"Page {page_number} renders to an image that reaches the "
            "DashScope 7 MiB original-image limit; no image was sent for OCR.",
            "input",
        )
    encoded = base64.b64encode(artifact.data)
    return f"data:{_DASHSCOPE_IMAGE_MIME};base64,{encoded.decode('ascii')}"


def _render_qwen_page(pdf_bytes: bytes, position: int) -> ImageArtifact:
    """在受控线程中打开 PDF 并渲染单页，跨线程只返回物化图像数据。"""
    from docvortex.document.pdf import PDFDocument

    with PDFDocument(pdf_bytes) as document:
        return document.render_image(position, image_format="jpeg")


def _parse_deepseek_payload(
    payload: dict[str, Any],
    *,
    sent_page_count: int,
    original_indices: list[int],
) -> list[OcrPageResult]:
    """严格校验整份 DeepSeek 响应，并按原始页号返回每页文本。"""
    page_count = payload.get("page_count")
    if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count != sent_page_count:
        raise EngineError("ocr_response_invalid", "DeepSeek OCR response page_count does not match the uploaded page count.")
    raw_pages = payload.get("pages")
    if not isinstance(raw_pages, list) or len(raw_pages) != sent_page_count:
        raise EngineError("ocr_response_invalid", "DeepSeek OCR response did not include every uploaded page.")

    texts_by_index: dict[int, str] = {}
    for raw_page in raw_pages:
        if not isinstance(raw_page, dict):
            raise EngineError("ocr_response_invalid", "DeepSeek OCR response contains a malformed page.")
        index = raw_page.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < sent_page_count:
            raise EngineError("ocr_response_invalid", "DeepSeek OCR response contains an invalid page index.")
        if index in texts_by_index:
            raise EngineError("ocr_response_invalid", "DeepSeek OCR response contains a duplicate page index.")
        if raw_page.get("finish_reason") != "stop":
            raise EngineError(
                "ocr_response_invalid",
                f"DeepSeek OCR did not finish page {original_indices[index] + 1}; the response may be truncated.",
            )
        page_text = raw_page.get("text")
        if not isinstance(page_text, str):
            raise EngineError(
                "ocr_response_invalid",
                f"DeepSeek OCR response is missing page text for page {original_indices[index] + 1}.",
            )
        texts_by_index[index] = page_text

    if len(texts_by_index) != sent_page_count:
        raise EngineError("ocr_response_invalid", "DeepSeek OCR response did not include every uploaded page.")
    return [
        OcrPageResult(page_idx=original_indices[position], segments=parse_deepseek_page_text(texts_by_index[position]))
        for position in range(sent_page_count)
    ]


def _parse_qwen_payload(payload: dict[str, Any], *, page_number: int) -> list[Any]:
    """读取 Qwen 结构化 words_info，拒绝缺失、文本替代或截断响应。"""
    output = payload.get("output")
    if not isinstance(output, dict):
        raise EngineError("ocr_response_invalid", f"Qwen OCR response is missing output for page {page_number}.")
    choices = output.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise EngineError("ocr_response_invalid", f"Qwen OCR response is missing choices for page {page_number}.")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise EngineError(
            "ocr_response_invalid",
            f"Qwen OCR did not finish page {page_number}; the response may be truncated.",
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        raise EngineError("ocr_response_invalid", f"Qwen OCR response is missing message content for page {page_number}.")
    content = message.get("content")
    if not isinstance(content, list) or not content:
        raise EngineError(
            "ocr_response_invalid",
            f"Qwen OCR response has no structured content for page {page_number}.",
        )

    ocr_result: dict[str, Any] | None = None
    for item in content:
        if not isinstance(item, dict):
            raise EngineError("ocr_response_invalid", f"Qwen OCR response content is malformed for page {page_number}.")
        candidate = item.get("ocr_result")
        if isinstance(candidate, dict):
            ocr_result = candidate
            break
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            raise EngineError(
                "ocr_response_invalid",
                f"Qwen OCR response has text without an ocr_result for page {page_number}.",
            )
        if text is not None and not isinstance(text, str):
            raise EngineError("ocr_response_invalid", f"Qwen OCR response content is malformed for page {page_number}.")
    if ocr_result is None:
        raise EngineError(
            "ocr_response_invalid",
            f"Qwen OCR response is missing ocr_result for page {page_number}.",
        )
    words_info = ocr_result.get("words_info")
    if not isinstance(words_info, list):
        raise EngineError("ocr_response_invalid", f"Qwen OCR response is missing words_info for page {page_number}.")
    return words_info


def _require_api_key(env_name: str, *, provider: str, request_api_key: str | None = None) -> str:
    """读取请求级密钥；显式空值不得回退到环境变量，None 才沿用 CLI/SDK 配置。"""
    if request_api_key is not None:
        value = request_api_key.strip()
        if not value:
            raise InvalidRequestError(
                "ocr_provider_not_configured",
                f"{provider} OCR requires an API key for this request.",
                "ocr_provider",
            )
        return value
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise InvalidRequestError(
            "ocr_provider_not_configured",
            f"{provider} OCR requires {env_name} to be set.",
            "ocr_provider",
        )
    return value


def _original_page_indices(page_index_map: list[int] | None, sent_page_count: int) -> list[int]:
    """生成或校验上传页到原始零基页号的映射。"""
    if page_index_map is None:
        return list(range(sent_page_count))
    if len(page_index_map) != sent_page_count:
        raise InvalidRequestError(
            "ocr_page_range_unsafe",
            "The prepared page selection does not match the PDF pages to send; no pages were sent for OCR.",
            "page_range",
        )
    return list(page_index_map)


def _dashscope_endpoint(*, use_environment: bool = True) -> str:
    """校验 DashScope API 根地址并拼出 OCR 原生接口路径。"""
    configured_base_url = os.environ.get(DASHSCOPE_BASE_URL_ENV, "").strip() if use_environment else ""
    raw_base_url = configured_base_url or DEFAULT_DASHSCOPE_BASE_URL
    try:
        parsed = urlparse(raw_base_url)
        hostname = parsed.hostname
        _ = parsed.port  # 触发 urllib 的端口范围与格式校验。
    except ValueError as exc:
        raise InvalidRequestError(
            "ocr_provider_not_configured",
            f"{DASHSCOPE_BASE_URL_ENV} must be an HTTP(S) API root such as {DEFAULT_DASHSCOPE_BASE_URL}.",
            "ocr_provider",
        ) from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or parsed.query
        or parsed.fragment
    ):
        raise InvalidRequestError(
            "ocr_provider_not_configured",
            f"{DASHSCOPE_BASE_URL_ENV} must be an HTTP(S) API root such as {DEFAULT_DASHSCOPE_BASE_URL}.",
            "ocr_provider",
        )
    if parsed.username is not None or parsed.password is not None:
        raise InvalidRequestError(
            "ocr_provider_not_configured",
            f"{DASHSCOPE_BASE_URL_ENV} must not embed credentials.",
            "ocr_provider",
        )
    path = parsed.path.rstrip("/")
    if not path.endswith(DASHSCOPE_OCR_PATH):
        path = f"{path}{DASHSCOPE_OCR_PATH}"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def _page_suffix(page_number: int | None) -> str:
    """为诊断信息附加可选的原页号。"""
    return f" on page {page_number}" if page_number is not None else ""


def _post(
    client: httpx.Client,
    url: str,
    *,
    provider: str,
    page_number: int | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """发送同步请求，并把网络失败转换为不含请求内容的错误。"""
    try:
        return client.post(url, **kwargs)
    except httpx.TimeoutException as exc:
        raise MineruError(
            "remote_timeout",
            f"{provider} OCR request timed out{_page_suffix(page_number)}.",
        ) from exc
    except httpx.TransportError as exc:
        raise MineruError(
            "remote_unreachable",
            f"{provider} OCR service is unreachable{_page_suffix(page_number)}.",
        ) from exc


async def _apost(
    client: httpx.AsyncClient,
    url: str,
    *,
    provider: str,
    page_number: int | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """发送原生异步请求，并把网络失败转换为不含请求内容的错误。"""
    try:
        return await client.post(url, **kwargs)
    except httpx.TimeoutException as exc:
        raise MineruError(
            "remote_timeout",
            f"{provider} OCR request timed out{_page_suffix(page_number)}.",
        ) from exc
    except httpx.TransportError as exc:
        raise MineruError(
            "remote_unreachable",
            f"{provider} OCR service is unreachable{_page_suffix(page_number)}.",
        ) from exc


def _decode_payload(
    response: httpx.Response,
    *,
    provider: str,
    page_number: int | None = None,
) -> dict[str, Any]:
    """把响应解码为 JSON 对象，非 JSON 或非对象统一报告协议错误。"""
    try:
        payload = response.json()
    except ValueError as exc:
        if response.status_code >= 400:
            _raise_for_http_status(response.status_code, {}, provider=provider, page_number=page_number)
        raise EngineError(
            "ocr_response_invalid",
            f"{provider} OCR returned a non-JSON response{_page_suffix(page_number)}.",
        ) from exc
    if not isinstance(payload, dict):
        raise EngineError(
            "ocr_response_invalid",
            f"{provider} OCR returned an unexpected JSON payload{_page_suffix(page_number)}.",
        )
    return payload


def _raise_for_http_status(
    status_code: int,
    payload: dict[str, Any],
    *,
    provider: str,
    page_number: int | None = None,
) -> None:
    """按 HTTP 状态映射稳定的认证、配额、限流和请求错误码。"""
    if status_code < 400:
        return
    error_code = _extract_error_code(payload)
    code_suffix = f", code={error_code}" if error_code else ""
    message = f"{provider} OCR request failed (HTTP {status_code}{code_suffix}){_page_suffix(page_number)}."
    if status_code in {401, 403}:
        raise MineruError("invalid_api_key", message)
    if status_code == 402:
        raise MineruError("quota_exceeded", message)
    if status_code == 408:
        raise MineruError("remote_timeout", message)
    if status_code == 413:
        raise InvalidRequestError("file_too_large", message, "input")
    if status_code == 429:
        raise MineruError("rate_limit_exceeded", message)
    if 400 <= status_code < 500:
        raise InvalidRequestError("invalid_request", message)
    raise MineruError("ocr_request_failed", message)


def _extract_error_code(payload: dict[str, Any]) -> str:
    """提取可安全进入诊断的简短服务错误码。"""
    error = payload.get("error")
    candidate: Any = None
    if isinstance(error, dict):
        candidate = error.get("code") or error.get("type")
    elif isinstance(error, str):
        candidate = None
    if candidate is None:
        candidate = payload.get("code")
    if isinstance(candidate, str) and _ERROR_CODE_RE.fullmatch(candidate):
        return candidate
    return ""


__all__ = [
    "DASHSCOPE_API_KEY_ENV",
    "DASHSCOPE_BASE_URL_ENV",
    "DASHSCOPE_OCR_PATH",
    "DEFAULT_DASHSCOPE_BASE_URL",
    "DEEPSEEK_API_KEY_ENV",
    "DEEPSEEK_ENDPOINT",
    "DEEPSEEK_MAX_FILE_BYTES",
    "DEEPSEEK_MAX_PAGES",
    "DEEPSEEK_PURPOSE",
    "DEEPSEEK_TIMEOUT_SECONDS",
    "QWEN_MAX_IMAGE_BYTES",
    "QWEN_OCR_MODEL",
    "QWEN_OCR_TASK",
    "QWEN_TIMEOUT_SECONDS",
    "aio_run_qwen_ocr",
    "run_deepseek_ocr",
    "run_qwen_ocr",
]
