"""浏览器选择的云端 OCR 在本机 SDK 内的请求级适配。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

from ...parser.base import ParseResult
from ...types import OcrProvider, Tier
from .status import ParseStatusUpdate


class LocalOcrParseClient:
    """只在单次请求内调用 SDK，密钥不写入客户端、任务状态或会话缓存。"""

    async def parse_file(
        self,
        path: Path,
        *,
        tier: str,
        page_range: str,
        ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
        status_callback: Callable[[str | ParseStatusUpdate], None] | None = None,
        ocr_provider: OcrProvider,
        ocr_api_key: str,
    ) -> ParseResult:
        """把已校验的提供方和密钥直接传给本地解析入口，不读取或修改进程环境。"""
        del status_callback  # 云端 SDK 解析没有中间进度，阶段仍由转换服务维护。
        from ...parser import parse_async

        return await parse_async(
            path,
            tier=cast(Tier, tier),
            ocr_mode=ocr_mode,
            page_range=page_range,
            ocr_provider=ocr_provider,
            ocr_api_key=ocr_api_key,
        )


__all__ = ["LocalOcrParseClient"]
