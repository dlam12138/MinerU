# Copyright (c) Opendatalab. All rights reserved.
"""外部 OCR 服务到 MinerU 分析结果的编排边界。"""

from __future__ import annotations

from docvortex.schema import DocumentProperties

from ...errors import EngineError, InvalidRequestError
from ...types import MiddleJson, ModelJson, OcrProvider, validate_ocr_provider
from ...utils.async_utils import run_sync
from .convert import OcrPageResult, build_ocr_middle_json
from .providers import aio_run_qwen_ocr, run_deepseek_ocr, run_qwen_ocr


def analyze_pdf_with_ocr(
    file_bytes: bytes,
    *,
    provider: OcrProvider,
    page_index_map: list[int] | None,
    source_properties: DocumentProperties,
    ocr_api_key: str | None = None,
) -> tuple[MiddleJson, ModelJson]:
    """只把已准备好的 PDF 发送给显式选择的服务，不进入本地模型或 LLM 增强。"""
    resolved_provider = _resolve_provider(provider)
    uploaded_page_count = _pdf_page_count(file_bytes)
    original_indices = _validated_page_indices(page_index_map, uploaded_page_count)

    if resolved_provider == "deepseek":
        results = run_deepseek_ocr(
            file_bytes,
            page_index_map=page_index_map,
            sent_page_count=uploaded_page_count,
            ocr_api_key=ocr_api_key,
        )
    else:
        results = run_qwen_ocr(
            file_bytes,
            page_index_map=page_index_map,
            sent_page_count=uploaded_page_count,
            ocr_api_key=ocr_api_key,
        )
    return _build_result(
        results,
        original_indices=original_indices,
        provider=resolved_provider,
        page_index_map=page_index_map,
        source_properties=source_properties,
    )


async def aio_analyze_pdf_with_ocr(
    file_bytes: bytes,
    *,
    provider: OcrProvider,
    page_index_map: list[int] | None,
    source_properties: DocumentProperties,
    ocr_api_key: str | None = None,
) -> tuple[MiddleJson, ModelJson]:
    """异步入口保持与同步入口相同的选页校验和响应完整性要求。"""
    resolved_provider = _resolve_provider(provider)
    uploaded_page_count = await run_sync(_pdf_page_count, file_bytes)
    original_indices = _validated_page_indices(page_index_map, uploaded_page_count)

    if resolved_provider == "deepseek":
        # 单次请求没有后续页；取消时由 run_sync 等待在途请求结束。
        results = await run_sync(
            run_deepseek_ocr,
            file_bytes,
            page_index_map=page_index_map,
            sent_page_count=uploaded_page_count,
            ocr_api_key=ocr_api_key,
        )
    else:
        results = await aio_run_qwen_ocr(
            file_bytes,
            page_index_map=page_index_map,
            sent_page_count=uploaded_page_count,
            ocr_api_key=ocr_api_key,
        )
    return _build_result(
        results,
        original_indices=original_indices,
        provider=resolved_provider,
        page_index_map=page_index_map,
        source_properties=source_properties,
    )


def _resolve_provider(provider: OcrProvider) -> OcrProvider:
    """在内部编排边界再次确认显式 provider 合法且存在。"""
    resolved_provider = validate_ocr_provider(provider)
    if resolved_provider is None:
        raise ValueError("An OCR provider is required for this analysis path")
    return resolved_provider


def _build_result(
    results: list[OcrPageResult],
    *,
    original_indices: list[int],
    provider: OcrProvider,
    page_index_map: list[int] | None,
    source_properties: DocumentProperties,
) -> tuple[MiddleJson, ModelJson]:
    """核对响应页与原始选页一致后构造共享协议结果。"""
    if len(results) != len(original_indices) or [page.page_idx for page in results] != original_indices:
        raise EngineError(
            "ocr_response_invalid",
            "OCR response pages do not match the uploaded page selection.",
        )
    return build_ocr_middle_json(
        results,
        provider=provider,
        page_index_map=page_index_map,
        source_properties=source_properties,
    )


def _pdf_page_count(file_bytes: bytes) -> int:
    """读取待上传 PDF 的实际页数。"""
    from docvortex.document.pdf import PDFDocument

    with PDFDocument(file_bytes) as document:
        return document.page_count


def _validated_page_indices(page_index_map: list[int] | None, uploaded_page_count: int) -> list[int]:
    """校验上传页数与原页映射非空、等长、唯一且严格递增。"""
    if uploaded_page_count <= 0:
        raise InvalidRequestError("invalid_request", "The PDF has no pages to send for OCR.", "input")
    if page_index_map is None:
        return list(range(uploaded_page_count))
    if not page_index_map:
        raise InvalidRequestError(
            "ocr_page_range_unsafe",
            "The prepared page selection is empty; no pages were sent for OCR.",
            "page_range",
        )
    if len(page_index_map) != uploaded_page_count:
        raise InvalidRequestError(
            "ocr_page_range_unsafe",
            "The prepared PDF page count does not match the selected original pages; no pages were sent for OCR.",
            "page_range",
        )
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in page_index_map):
        raise InvalidRequestError(
            "ocr_page_range_unsafe",
            "The prepared page selection contains invalid original page indices.",
            "page_range",
        )
    if len(set(page_index_map)) != len(page_index_map) or any(
        current <= previous for previous, current in zip(page_index_map, page_index_map[1:])
    ):
        raise InvalidRequestError(
            "ocr_page_range_unsafe",
            "The prepared page selection must contain unique, strictly increasing original page indices.",
            "page_range",
        )
    return list(page_index_map)


__all__ = ["aio_analyze_pdf_with_ocr", "analyze_pdf_with_ocr"]
