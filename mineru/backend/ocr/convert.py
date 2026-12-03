# Copyright (c) Opendatalab. All rights reserved.
"""OCR 文本与可信定位到共享文档协议的转换边界。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from docvortex.postprocess.document import model_json_to_middle_json
from docvortex.schema import DocumentMetadata, DocumentProperties, ModelJson, Producer

from ...types import MiddleJson, OcrProvider
from ...version import __version__ as mineru_version

NormalizedBBox = tuple[float, float, float, float]

OCR_EXTENSION_KEY = "mineru_ocr"

_DEEPSEEK_TAG_RE = re.compile(r"<[｜|]([^<>]*?)[｜|]>")
_DEEPSEEK_BOX_RE = re.compile(
    r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,"
    r"\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]"
)
_DEEPSEEK_REGION_LABELS = frozenset(
    {
        "abstract",
        "affiliation",
        "algorithm",
        "aside_text",
        "author",
        "body",
        "caption",
        "chart",
        "code",
        "date",
        "equation",
        "figure",
        "footer",
        "footnote",
        "formula",
        "header",
        "image",
        "index",
        "list",
        "page_footer",
        "page_header",
        "page_number",
        "reference",
        "table",
        "text",
        "title",
    }
)


@dataclass(frozen=True, slots=True)
class OcrTextSegment:
    """一段按服务返回顺序排列的 OCR 文本及其可选定位。"""

    text: str
    bbox: NormalizedBBox | None = None


@dataclass(frozen=True, slots=True)
class OcrPageResult:
    """单页 OCR 结果，page_idx 始终是原始文档的零基页号。"""

    page_idx: int
    segments: list[OcrTextSegment]


def parse_deepseek_page_text(text: str) -> list[OcrTextSegment]:
    """解析 DeepSeek 页面文本，剥离协议标记与区域标签，不输出坐标字面量。

    托管 ``<ref>正文</ref><box>坐标</box>`` 中的 ref 始终按正文保留；只有
    官方推理输出的 ``<ref>title</ref><det>坐标</det>正文`` 才把可识别区域标签
    当作区域头丢弃。
    """
    segments: list[OcrTextSegment] = []
    plain_parts: list[str] = []
    ref_parts: list[str] = []
    box_parts: list[str] = []
    in_ref = False
    in_box = False
    pending_ref: str | None = None
    region_mode = False
    body_bbox: NormalizedBBox | None = None
    last_segment_index: int | None = None
    awaiting_bbox = False

    def add_segment(value: str, bbox: NormalizedBBox | None, *, wait_for_bbox: bool = False) -> None:
        """追加一段正文，并记录是否等待后续坐标框。"""
        nonlocal last_segment_index, awaiting_bbox
        segments.append(OcrTextSegment(text=value, bbox=bbox))
        last_segment_index = len(segments) - 1
        awaiting_bbox = wait_for_bbox

    def resolve_pending_ref(followed_by: str | None) -> None:
        """按后随协议标记决定 ref 是正文还是 det 区域头。"""
        nonlocal pending_ref, region_mode
        if pending_ref is None:
            return
        value = pending_ref.strip()
        pending_ref = None
        if not value:
            return
        if followed_by == "det" and _is_region_label(value):
            region_mode = True
            return
        region_mode = False
        add_segment(value, None, wait_for_bbox=True)

    def flush_plain() -> None:
        """把缓冲的普通文本按当前区域框或页级范围落为一段。"""
        nonlocal body_bbox, awaiting_bbox
        value = "".join(plain_parts).strip()
        plain_parts.clear()
        if not value:
            return
        add_segment(value, body_bbox)
        body_bbox = None
        awaiting_bbox = False

    def close_box() -> None:
        """解析结束的坐标标记，并绑定当前正文或待随正文的区域框。"""
        nonlocal body_bbox, awaiting_bbox, region_mode
        bbox = _parse_deepseek_boxes("".join(box_parts))
        box_parts.clear()
        if bbox is not None:
            if any(part.strip() for part in plain_parts):
                body_bbox = bbox
                flush_plain()
            elif awaiting_bbox and last_segment_index is not None:
                previous = segments[last_segment_index]
                segments[last_segment_index] = OcrTextSegment(text=previous.text, bbox=bbox)
            if region_mode:
                # det 区域标签后的正文可能还在后续标签之后，保留该区域框。
                body_bbox = bbox
        elif any(part.strip() for part in plain_parts):
            flush_plain()
        awaiting_bbox = False
        region_mode = False

    position = 0
    for match in _DEEPSEEK_TAG_RE.finditer(text):
        chunk = text[position : match.start()]
        if chunk:
            if in_box:
                box_parts.append(chunk)
            elif in_ref:
                ref_parts.append(chunk)
            else:
                if pending_ref is not None:
                    if chunk.strip():
                        resolve_pending_ref(None)
                    else:
                        chunk = ""
                if chunk:
                    plain_parts.append(chunk)
        position = match.end()

        tag_name = match.group(1).strip().lower()
        if tag_name == "ref":
            resolve_pending_ref(None)
            flush_plain()
            if in_ref:
                pending_ref = "".join(ref_parts).strip() or None
                ref_parts.clear()
                resolve_pending_ref(None)
            in_ref = True
            ref_parts.clear()
            body_bbox = None
            region_mode = False
            awaiting_bbox = False
        elif tag_name == "/ref":
            if in_ref:
                pending_ref = "".join(ref_parts).strip() or None
                ref_parts.clear()
            in_ref = False
        elif tag_name in {"box", "det"}:
            resolve_pending_ref(tag_name)
            in_box = True
            box_parts.clear()
        elif tag_name in {"/box", "/det"}:
            if in_box:
                close_box()
            in_box = False
        # 其他布局标记没有对应文本语义，直接剥离。

    tail = text[position:]
    if tail:
        if in_box:
            box_parts.append(tail)
        elif in_ref:
            ref_parts.append(tail)
        else:
            if pending_ref is not None:
                if tail.strip():
                    resolve_pending_ref(None)
                else:
                    tail = ""
            if tail:
                plain_parts.append(tail)
    if in_ref:
        pending_ref = "".join(ref_parts).strip() or None
        ref_parts.clear()
        in_ref = False
    resolve_pending_ref(None)
    flush_plain()
    return [segment for segment in segments if segment.text]


def parse_qwen_words(words_info: Any, *, width: int, height: int) -> list[OcrTextSegment]:
    """按服务顺序解析 Qwen 行级文字，无法验证的旋转框保留为无定位文本。"""
    if not isinstance(words_info, list):
        raise ValueError("Qwen OCR response words_info must be a list")
    segments: list[OcrTextSegment] = []
    for item in words_info:
        if not isinstance(item, dict):
            raise ValueError("Qwen OCR response words_info items must be objects")
        text = item.get("text")
        if not isinstance(text, str):
            raise ValueError("Qwen OCR response word text must be a string")
        value = text.strip()
        if not value:
            continue
        segments.append(
            OcrTextSegment(
                text=value,
                bbox=rotate_rect_to_bbox(item.get("rotate_rect"), width=width, height=height),
            )
        )
    return segments


def rotate_rect_to_bbox(value: object, *, width: int, height: int) -> NormalizedBBox | None:
    """把 [cx, cy, w, h, angle] 像素旋转框转换为标准归一化外接框。"""
    if not isinstance(value, (list, tuple)) or len(value) != 5:
        return None
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        numbers.append(number)
    if width <= 0 or height <= 0:
        return None
    center_x, center_y, box_width, box_height, angle = numbers
    if box_width <= 0 or box_height <= 0:
        return None

    radians = math.radians(angle)
    cos_angle = math.cos(radians)
    sin_angle = math.sin(radians)
    half_width = box_width / 2.0
    half_height = box_height / 2.0
    corners = (
        (-half_width, -half_height),
        (half_width, -half_height),
        (half_width, half_height),
        (-half_width, half_height),
    )
    xs = [center_x + dx * cos_angle - dy * sin_angle for dx, dy in corners]
    ys = [center_y + dx * sin_angle + dy * cos_angle for dx, dy in corners]

    x0 = _clamp(min(xs) / width)
    y0 = _clamp(min(ys) / height)
    x1 = _clamp(max(xs) / width)
    y1 = _clamp(max(ys) / height)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def page_segments_to_raw_blocks(page: OcrPageResult) -> tuple[list[dict[str, Any]], bool]:
    """把一页 OCR 文本聚合为单个转写块，并报告是否只能使用页级范围。"""
    text_segments = [segment for segment in page.segments if segment.text.strip()]
    if not text_segments:
        return [], False

    if all(segment.bbox is not None for segment in text_segments):
        boxes = [segment.bbox for segment in text_segments if segment.bbox is not None]
        bbox = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
        page_level_bbox = False
    else:
        # 同块正文只要存在无定位段，块级 bbox 就使用该页真实范围；
        # 否则一个局部框会错误地排除同块中的其余正文。
        bbox = (0.0, 0.0, 1.0, 1.0)
        page_level_bbox = True
    block = {
        "type": "text",
        "bbox": bbox,
        "content": [{"type": "text", "content": "\n".join(segment.text.strip() for segment in text_segments)}],
    }
    return [block], page_level_bbox


def build_ocr_middle_json(
    pages: list[OcrPageResult],
    *,
    provider: OcrProvider,
    page_index_map: list[int] | None,
    source_properties: DocumentProperties,
) -> tuple[MiddleJson, ModelJson]:
    """构造严格 ModelJson，并复用共享确定性后处理生成 MiddleJson。"""
    raw_pages: list[list[dict[str, Any]]] = []
    page_level_bbox_pages: list[int] = []
    for page in pages:
        blocks, page_level_bbox = page_segments_to_raw_blocks(page)
        raw_pages.append(blocks)
        if page_level_bbox:
            page_level_bbox_pages.append(page.page_idx)

    # 云 OCR 没有执行本地 tier，不写入 extensions.mineru 的档位字段。
    extensions = {
        OCR_EXTENSION_KEY: {
            "provider": provider,
            "page_level_bbox_pages": page_level_bbox_pages,
        }
    }
    model_json = ModelJson(
        pages=raw_pages,
        page_index_map=page_index_map or [],
        metadata=DocumentMetadata(
            file_suffix="pdf",
            producer=Producer(name="mineru", version=mineru_version),
            document=source_properties.model_copy(deep=True),
        ),
        extensions=extensions,
    )
    return model_json_to_middle_json(model_json), model_json


def _is_region_label(value: str) -> bool:
    """判断 det 前的 ref 是否命中已知区域标签。"""
    return value.strip().lower() in _DEEPSEEK_REGION_LABELS


def _parse_deepseek_boxes(value: str) -> NormalizedBBox | None:
    """把 0 到 1000 的坐标数组解析并合并为归一化外接框。"""
    boxes: list[NormalizedBBox] = []
    for match in _DEEPSEEK_BOX_RE.finditer(value):
        x0, y0, x1, y1 = (float(raw) for raw in match.groups())
        if not all(math.isfinite(item) and 0.0 <= item <= 1000.0 for item in (x0, y0, x1, y1)):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        boxes.append((x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0))
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _clamp(value: float) -> float:
    """把归一化坐标限制在单个页面范围内。"""
    return min(1.0, max(0.0, value))


__all__ = [
    "NormalizedBBox",
    "OCR_EXTENSION_KEY",
    "OcrPageResult",
    "OcrTextSegment",
    "build_ocr_middle_json",
    "page_segments_to_raw_blocks",
    "parse_deepseek_page_text",
    "parse_qwen_words",
    "rotate_rect_to_bbox",
]
