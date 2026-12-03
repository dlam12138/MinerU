"""WebUI 转换业务：输入校验、解析排队、素材持久化和预览准备。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

from loguru import logger

from ...errors import MineruError
from ...filetypes import (
    FLASH_ONLY_PARSE_EXTENSIONS,
    HTML_EXTENSIONS,
    IMAGE_EXTENSIONS,
    MHTML_EXTENSIONS,
    OFFICE_EXTENSIONS,
    PARSEABLE_EXTENSIONS,
    PDF_EXTENSIONS,
)
from ...parser.base import ParseResult
from ...types import OCR_PROVIDERS, OcrProvider, Tier
from .artifacts import RunArtifacts, render_html_preview
from .conversion import (
    ConversionCancelled,
    ConversionFailure,
    ConversionInput,
    ConversionOutcome,
    ConversionOutput,
    ConversionRun,
    ConversionSuccess,
    PreviewPlan,
    await_task_completion,
    run_sync_output,
)
from .document_io import GradioDocumentIO, LocalGradioDocumentIO
from .page_range import validate_max_pages
from .sources import PreparedSource, SessionSources
from .status import (
    STATUS_COMPLETED,
    STATUS_PREPARING_REQUEST,
    STATUS_PROCESSING_OUTPUT,
    STATUS_QUEUED_LOCALLY,
    ParseStatusUpdate,
)
from .windows_credentials import CredentialStore


class ParseClient(Protocol):
    """转换流程所需的最小解析接口，兼容远端与进程内客户端。"""

    async def parse_file(
        self,
        path: Path,
        *,
        tier: str,
        page_range: str,
        ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
        status_callback: Callable[[str | ParseStatusUpdate], None] | None = None,
    ) -> ParseResult:
        """解析输入文件，进度通过回调传递，取消遵守客户端已有执行边界。"""
        ...


class CloudOcrParseClient(Protocol):
    """浏览器云端 OCR 的最小接口；密钥只作为单次调用参数传入。"""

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
        """使用请求级密钥解析原始 PDF，不读取进程环境。"""
        ...


@dataclass(frozen=True)
class _ValidatedInput:
    """保存已校验的源文件、实际档位与请求级云方选择。"""

    source_path: Path
    suffix: str
    tier: Tier
    ocr_provider: OcrProvider | None = None


class ConversionService:
    """执行转换并返回具名结果，不接收 Gradio 请求或生成组件更新。"""

    def __init__(
        self,
        client: ParseClient,
        *,
        tier_choices: Sequence[Tier],
        output_root: Path,
        max_pages: int | None,
        slot: asyncio.Semaphore,
        document_io: GradioDocumentIO | None = None,
        cloud_client: CloudOcrParseClient | None = None,
        credential_store: CredentialStore | None = None,
    ) -> None:
        """显式接收解析能力、产物目录、页数限制和共享执行槽。"""
        validate_max_pages(max_pages)
        self.client = client
        self.cloud_client = cloud_client
        self.credential_store = credential_store
        self.tier_choices = tuple(tier_choices)
        self.output_root = output_root
        self.max_pages = max_pages
        self.slot = slot
        self.document_io = document_io if document_io is not None else LocalGradioDocumentIO()
        self.sources = SessionSources(self.document_io, output_root)

    async def execute(
        self,
        run: ConversionRun,
        inputs: ConversionInput,
        *,
        public_base_url: str,
        ocr_api_key: str | None = None,
        ocr_key_provider: str | None = None,
        allow_saved_key: bool = False,
    ) -> ConversionOutcome:
        """返回成功、失败或取消结果，并在所有退出路径回收后台任务句柄。"""
        try:
            validated = self._validate_input(inputs)
            resolved_api_key = self._resolve_cloud_api_key(
                validated.ocr_provider,
                ocr_api_key,
                ocr_key_provider=ocr_key_provider,
                allow_saved_key=allow_saved_key,
            )
        except ValueError as exc:
            return self._failure(run, str(exc))
        loop = asyncio.get_running_loop()

        def emit(message: str | ParseStatusUpdate) -> None:
            """记录通知实际发生时间，再由事件循环串行更新会话快照。"""
            at = time.monotonic()
            loop.call_soon_threadsafe(lambda: run.publish(message, at=at))

        task = asyncio.create_task(
            self._convert(
                run,
                inputs,
                validated,
                emit,
                public_base_url=public_base_url,
                ocr_api_key=resolved_api_key,
            )
        )
        run.task = task
        try:
            output = await asyncio.shield(task)
            if run.cancelled:
                return ConversionCancelled()
            run.publish(STATUS_COMPLETED)
            return ConversionSuccess(output)
        except asyncio.CancelledError:
            run.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await await_task_completion(task)
            return ConversionCancelled()
        except Exception as exc:
            message = f"{exc.code}: {exc}" if isinstance(exc, MineruError) else str(exc)
            if _cloud_provider_requested(inputs.ocr_provider):
                # 云端失败只记录稳定分类，避免异常栈或请求头进入日志；回执再做凭据脱敏。
                logger.warning(
                    "WebUI cloud OCR failed run_id={} error_type={}",
                    run.run_id,
                    exc.code if isinstance(exc, MineruError) else type(exc).__name__,
                )
                message = _redact_secret(message, resolved_api_key)
            else:
                logger.exception("WebUI conversion failed run_id={}", run.run_id)
            return self._failure(run, message)
        finally:
            run.task = None

    def _validate_input(self, inputs: ConversionInput) -> _ValidatedInput:
        """在进入队列前校验文件、滑块位置和云方可用性。"""
        if not inputs.file_path:
            raise ValueError("No input file")
        source_path = Path(inputs.file_path).resolve()
        if not source_path.is_file():
            raise ValueError("input file does not exist")
        suffix = source_path.suffix.lower().lstrip(".")
        if suffix not in PARSEABLE_EXTENSIONS:
            raise ValueError(f"unsupported file type '.{suffix}'")
        if suffix in FLASH_ONLY_PARSE_EXTENSIONS:
            # 原生文档独立于 PDF/图片滑块，隐藏控件的旧值不能影响提交。
            selected_tier: Tier = "flash"
        else:
            position = inputs.tier_position
            if isinstance(position, bool) or position not in range(len(self.tier_choices)):
                raise ValueError("Invalid tier slider position")
            selected_tier = self.tier_choices[int(position)]
        provider = self._validate_cloud_choice(inputs.ocr_provider, suffix)
        return _ValidatedInput(source_path, suffix, selected_tier, provider)

    def _validate_cloud_choice(self, raw_provider: str, suffix: str) -> OcrProvider | None:
        """云方仅在托管回环中启用，且必须在产生任何上传前校验原始 PDF。"""
        normalized = (raw_provider or "").strip().lower()
        if normalized in {"", "mineru"}:
            return None
        if self.cloud_client is None:
            raise ValueError("Cloud OCR is unavailable in this session.")
        if normalized not in OCR_PROVIDERS:
            raise ValueError("Unsupported OCR provider.")
        if suffix not in PDF_EXTENSIONS:
            raise ValueError("Cloud OCR supports original PDF files only.")
        return cast(OcrProvider, normalized)

    def _resolve_cloud_api_key(
        self,
        provider: OcrProvider | None,
        request_api_key: str | None,
        *,
        ocr_key_provider: str | None,
        allow_saved_key: bool,
    ) -> str | None:
        """非空临时密钥必须属于当前服务；只有本机私有请求才能读取保存值。"""
        if provider is None:
            return None
        if request_api_key is not None and request_api_key.strip():
            if (ocr_key_provider or "").strip().lower() != provider:
                # 切换服务后的旧掩码值不得按新服务发送，留空才允许复用保存值。
                raise ValueError("The OCR provider changed. Enter the API Key again.")
            return request_api_key
        if self.credential_store is None:
            raise ValueError("Enter an API Key for the selected OCR provider.")
        if not allow_saved_key:
            raise ValueError("Saved API Keys are only available from the local WebUI.")
        try:
            saved_key = self.credential_store.load(provider)
        except Exception as exc:
            logger.warning(
                "WebUI saved OCR key read failed provider={} error_type={}",
                provider,
                type(exc).__name__,
            )
            raise ValueError(
                "Could not read the saved API Key. Enter it manually or save it again."
            ) from None
        if saved_key is not None and saved_key.strip():
            return saved_key
        raise ValueError("Enter an API Key for the selected OCR provider.")

    async def _convert(
        self,
        run: ConversionRun,
        inputs: ConversionInput,
        validated: _ValidatedInput,
        emit: Callable[[str | ParseStatusUpdate], None],
        *,
        public_base_url: str,
        ocr_api_key: str | None,
    ) -> ConversionOutput:
        """PDF 和图片在解析排队前获取输入租期，重复解析复用上传阶段的 PDF。"""
        if validated.suffix not in PDF_EXTENSIONS | IMAGE_EXTENSIONS:
            return await self._convert_ready(
                run, inputs, validated, emit, public_base_url=public_base_url, ocr_api_key=ocr_api_key
            )
        prepared, lease = await self.sources.acquire(
            inputs.session_id or run.run_id, validated.source_path, source_id=inputs.source_id
        )
        retained = False
        try:
            output = await self._convert_ready(
                run,
                inputs,
                validated,
                emit,
                public_base_url=public_base_url,
                prepared=prepared,
                ocr_api_key=ocr_api_key,
            )
            retained = not run.cancelled
            return output
        finally:
            await self.sources.release(lease, retain=retained)

    async def _convert_ready(
        self,
        run: ConversionRun,
        inputs: ConversionInput,
        validated: _ValidatedInput,
        emit: Callable[[str | ParseStatusUpdate], None],
        *,
        public_base_url: str,
        prepared: PreparedSource | None = None,
        ocr_api_key: str | None = None,
    ) -> ConversionOutput:
        """同步工作退出前始终持有执行槽，输出完成后只缓存素材路径。"""
        if self.slot.locked():
            run.publish(STATUS_QUEUED_LOCALLY)
        async with self.slot:
            run.publish(STATUS_PREPARING_REQUEST)
            page_text = await run_sync_output(
                self.document_io.effective_page_range,
                prepared.source_path if prepared else validated.source_path,
                inputs.page_range,
                max_pages=self.max_pages,
            )
            parse_path = prepared.parse_path if prepared else validated.source_path
            ocr_mode: Literal["auto", "txt", "ocr"] = (
                "ocr" if validated.suffix in PDF_EXTENSIONS and inputs.force_ocr else "auto"
            )
            if validated.ocr_provider is None:
                result = await self.client.parse_file(
                    parse_path,
                    tier=validated.tier,
                    page_range=page_text,
                    ocr_mode=ocr_mode,
                    status_callback=emit,
                )
            else:
                assert self.cloud_client is not None
                result = await self.cloud_client.parse_file(
                    parse_path,
                    tier=validated.tier,
                    page_range=page_text,
                    ocr_mode=ocr_mode,
                    status_callback=emit,
                    ocr_provider=validated.ocr_provider,
                    ocr_api_key=ocr_api_key or "",
                )
            # 先消费本轮已发出的解析通知，保持阶段和解析耗时的顺序。
            await asyncio.sleep(0)
            run.publish(STATUS_PROCESSING_OUTPUT)
            output_started = time.monotonic()
            artifacts = await run_sync_output(
                self.document_io.persist_parse_result,
                result,
                validated.source_path,
                output_root=self.output_root,
                page_range=page_text,
            )
            artifacts.prepared_source = prepared
            rendered_html = await run_sync_output(render_html_preview, artifacts, public_base_url=public_base_url)
            structured_json = await run_sync_output(artifacts.structured_content_path.read_text, encoding="utf-8")
            run.artifacts = artifacts.as_state()
            logger.debug(
                "WebUI output ready run_id={} artifacts={} elapsed={:.3f}s html_bytes={} json_bytes={} ready_at={:.3f}",
                run.run_id,
                artifacts.root.name,
                time.monotonic() - output_started,
                len(rendered_html.encode("utf-8")),
                len(structured_json.encode("utf-8")),
                time.time(),
            )
            return ConversionOutput(
                artifacts=artifacts,
                html=rendered_html,
                structured_json=structured_json,
                preview=_prepare_preview(validated.suffix, artifacts),
            )

    @staticmethod
    def _failure(run: ConversionRun, message: str) -> ConversionFailure:
        """将最终错误补充到失败快照，保留已有成功和取消终态保护。"""
        run.publish(f"Failed: {message}", final_failure=True)
        return ConversionFailure(message)


def _cloud_provider_requested(raw_provider: str | None) -> bool:
    """只把显式云方提交视为云端失败，默认路径仍沿用原有日志行为。"""
    return (raw_provider or "").strip().lower() not in {"", "mineru"}


def _redact_secret(message: str, secret: str | None) -> str:
    """从展示错误中移除请求密钥及其首尾空白变体。"""
    if not secret:
        return message
    for value in (secret, secret.strip()):
        if value:
            message = message.replace(value, "[redacted]")
    return message


def _prepare_preview(suffix: str, artifacts: RunArtifacts) -> PreviewPlan:
    """仅描述结果预览数据，保留已有 Office、OFD、EPUB 和网页源预览。"""
    if suffix in OFFICE_EXTENSIONS | HTML_EXTENSIONS | MHTML_EXTENSIONS | {"ofd", "epub"}:
        return PreviewPlan(preserve_source=True)
    preview_path = artifacts.prepared_source.preview_pdf_path if artifacts.prepared_source else None
    return PreviewPlan(
        preserve_source=False,
        pdf_path=preview_path,
        image_path=None,
        show_ready_placeholder=preview_path is None,
    )


__all__ = ["CloudOcrParseClient", "ConversionService", "ParseClient"]
