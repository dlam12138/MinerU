"""不构建 Gradio 界面的转换服务行为与结果生命周期回归。"""

from __future__ import annotations

import asyncio
import gc
import json
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from loguru import logger

from mineru.kit.gradio.conversion import (
    ConversionCancelled,
    ConversionFailure,
    ConversionInput,
    ConversionRun,
    ConversionSuccess,
)
from mineru.kit.gradio.conversion_service import ConversionService
from mineru.kit.gradio.status import STATUS_COMPLETED, STATUS_PROCESSING_ON_SERVER, ParseStatusUpdate
from mineru.parser.base import ParseResult
from tests.unittest.test_kit_gradio import _middle_json, _pdf_bytes


class _ParseClient:
    """记录服务实际选择的参数，只通过弱引用观察解析结果生命周期。"""

    def __init__(self, *, cancel: bool = False) -> None:
        """保存可控取消行为与调用记录，不缓存解析结果。"""
        self.cancel = cancel
        self.calls: list[tuple[Path, str, str, str]] = []
        self.result_ref: weakref.ReferenceType[ParseResult] | None = None

    async def parse_file(
        self,
        path: Path,
        *,
        tier: str,
        page_range: str,
        ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
        status_callback: Callable[[str | ParseStatusUpdate], None] | None = None,
    ) -> ParseResult:
        """构造一次性解析结果，避免模拟客户端自身延长结果生命周期。"""
        self.calls.append((path, tier, page_range, ocr_mode))
        if self.cancel:
            raise asyncio.CancelledError
        if status_callback is not None:
            status_callback(STATUS_PROCESSING_ON_SERVER)
        result = ParseResult(middle_json=_middle_json(with_image=False, file_suffix="csv"))
        self.result_ref = weakref.ref(result)
        return result


def test_service_returns_materialized_output_without_retaining_parse_result(tmp_path: Path) -> None:
    """直接转换 CSV，验证实际档位、具名结果和会话缓存均不保留解析树。"""
    source = tmp_path / "source.csv"
    source.write_text("name,value\na,1\n", encoding="utf-8")
    client = _ParseClient()
    run = ConversionRun("direct-conversion")

    async def scenario() -> None:
        """原生格式强制 Flash，忽略 PDF 选页与 OCR，并物化可下载结果。"""
        service = ConversionService(
            client,
            tier_choices=("flash", "basic"),
            output_root=tmp_path / "output",
            max_pages=10,
            slot=asyncio.Semaphore(1),
        )
        outcome = await service.execute(
            run,
            ConversionInput(str(source), 1, "1-3", True),
            public_base_url="https://example.test/mineru",
        )
        assert isinstance(outcome, ConversionSuccess)
        assert client.calls == [(source.resolve(), "flash", "", "auto")]
        output = outcome.output
        assert output.artifacts.middle_json_path.is_file()
        assert output.artifacts.structured_content_path.read_text(encoding="utf-8") == output.structured_json
        assert output.html
        assert output.preview.show_ready_placeholder and not output.preview.preserve_source
        assert output.preview.pdf_path is None and output.preview.image_path is None
        assert run.artifacts == output.artifacts.as_state()
        assert run.task is None and run.state.message == STATUS_COMPLETED
        await asyncio.sleep(0)
        gc.collect()
        assert client.result_ref is not None and client.result_ref() is None

    asyncio.run(scenario())


def test_service_rejects_input_before_waiting_for_slot(tmp_path: Path) -> None:
    """无文件请求直接形成失败结果，不等待已占用的解析槽。"""
    client = _ParseClient()
    run = ConversionRun("invalid-input")

    async def scenario() -> None:
        """使用没有空位的执行槽，确保输入错误不进入排队和解析。"""
        service = ConversionService(
            client,
            tier_choices=("flash",),
            output_root=tmp_path,
            max_pages=None,
            slot=asyncio.Semaphore(0),
        )
        outcome = await asyncio.wait_for(
            service.execute(run, ConversionInput(None, 0, ""), public_base_url="https://example.test"),
            timeout=1,
        )
        assert isinstance(outcome, ConversionFailure) and outcome.message == "No input file"
        assert run.terminal and run.state.message == "Failed: No input file"
        assert run.task is None and run.artifacts is None and not client.calls

    asyncio.run(scenario())


def test_service_returns_cancelled_outcome_and_releases_slot(tmp_path: Path) -> None:
    """解析取消只返回取消结果，不能生成成功素材或留下执行槽。"""
    source = tmp_path / "source.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    run = ConversionRun("cancelled-input")

    async def scenario() -> None:
        """等待客户端取消传播完成后检查任务句柄、素材状态和槽位。"""
        slot = asyncio.Semaphore(1)
        service = ConversionService(
            _ParseClient(cancel=True),
            tier_choices=("flash",),
            output_root=tmp_path / "output",
            max_pages=None,
            slot=slot,
        )
        outcome = await service.execute(run, ConversionInput(str(source), 0, ""), public_base_url="https://example.test")
        assert isinstance(outcome, ConversionCancelled)
        assert run.cancelled and run.task is None and run.artifacts is None
        assert not slot.locked()
        assert not (tmp_path / "output").exists()

    asyncio.run(scenario())


class _CloudParseClient:
    """记录浏览器云方参数，并可注入不含凭据的受控失败。"""

    def __init__(self, *, error: Exception | None = None) -> None:
        """保存失败类型和每次请求的完整参数。"""
        self.error = error
        self.calls: list[tuple[Path, str, str, str, str, str]] = []

    async def parse_file(
        self,
        path: Path,
        *,
        tier: str,
        page_range: str,
        ocr_mode: Literal["auto", "txt", "ocr"] = "auto",
        status_callback: Callable[[str | ParseStatusUpdate], None] | None = None,
        ocr_provider: str,
        ocr_api_key: str,
    ) -> ParseResult:
        """返回一次性 PDF 结果；密钥只保留在测试记录中，不进入结果对象。"""
        self.calls.append((path, tier, page_range, ocr_mode, ocr_provider, ocr_api_key))
        if status_callback is not None:
            status_callback(STATUS_PROCESSING_ON_SERVER)
        if self.error is not None:
            raise self.error
        return ParseResult(middle_json=_middle_json(with_image=False))


def test_service_routes_cloud_request_key_without_persisting_it(tmp_path: Path) -> None:
    """云方选择只把请求级密钥传给单次解析调用，结果、快照和工件均不落盘。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    secret = "browser-secret-value"
    public_client = _ParseClient()
    cloud_client = _CloudParseClient()
    run = ConversionRun("cloud-success")

    async def scenario() -> None:
        """验证默认客户端未被调用，且成功产物不含浏览器密钥。"""
        service = ConversionService(
            public_client,
            tier_choices=("flash",),
            output_root=tmp_path / "output",
            max_pages=None,
            slot=asyncio.Semaphore(1),
            cloud_client=cloud_client,
        )
        outcome = await service.execute(
            run,
            ConversionInput(str(source), 0, "", False, "session", "", "deepseek"),
            public_base_url="https://example.test",
            ocr_api_key=secret,
            ocr_key_provider="deepseek",
        )
        assert isinstance(outcome, ConversionSuccess)
        assert not public_client.calls
        assert len(cloud_client.calls) == 1
        parse_path, tier, page_range, ocr_mode, provider, request_key = cloud_client.calls[0]
        assert parse_path.name == "source.pdf" and "sources" in parse_path.parts
        assert (tier, page_range, ocr_mode, provider, request_key) == ("flash", "", "auto", "deepseek", secret)
        assert secret not in run.snapshot
        assert secret not in run.state.message
        assert secret not in outcome.output.html
        assert secret not in outcome.output.structured_json
        assert secret not in json.dumps(run.artifacts)
        for artifact in (tmp_path / "output").rglob("*"):
            if artifact.is_file():
                assert secret.encode() not in artifact.read_bytes()

    asyncio.run(scenario())


def test_service_redacts_cloud_failure_and_avoids_exception_logging(tmp_path: Path) -> None:
    """云方异常只记录稳定类型，浏览器提示和日志均不包含请求密钥。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    secret = "browser-failure-secret"
    cloud_client = _CloudParseClient(error=RuntimeError(f"upstream rejected {secret}"))
    run = ConversionRun("cloud-failure")
    records: list[object] = []

    async def scenario() -> ConversionFailure:
        """执行受控失败并返回具名结果。"""
        service = ConversionService(
            _ParseClient(),
            tier_choices=("flash",),
            output_root=tmp_path / "output",
            max_pages=None,
            slot=asyncio.Semaphore(1),
            cloud_client=cloud_client,
        )
        outcome = await service.execute(
            run,
            ConversionInput(str(source), 0, "", False, "session", "", "qwen"),
            public_base_url="https://example.test",
            ocr_api_key=secret,
            ocr_key_provider="qwen",
        )
        assert isinstance(outcome, ConversionFailure)
        return outcome

    sink_id = logger.add(records.append, level="DEBUG")
    try:
        outcome = asyncio.run(scenario())
    finally:
        logger.remove(sink_id)
    assert outcome.message == "upstream rejected [redacted]"
    assert secret not in run.snapshot
    assert "[redacted]" in run.snapshot
    for record in records:
        assert secret not in record.record["message"]
        assert record.record["exception"] is None


@pytest.mark.parametrize(
    ("provider", "file_name", "request_key", "cloud_available", "message"),
    [
        ("deepseek", "source.pdf", "browser-key", False, "Cloud OCR is unavailable in this session."),
        ("unknown", "source.pdf", "browser-key", True, "Unsupported OCR provider."),
        ("deepseek", "source.csv", "browser-key", True, "Cloud OCR supports original PDF files only."),
        ("deepseek", "source.pdf", "", True, "Enter an API Key for the selected OCR provider."),
        ("qwen", "source.pdf", "   ", True, "Enter an API Key for the selected OCR provider."),
        ("qwen", "source.pdf", None, True, "Enter an API Key for the selected OCR provider."),
    ],
)
def test_service_rejects_invalid_cloud_requests_before_parse(
    tmp_path: Path,
    provider: str,
    file_name: str,
    request_key: str | None,
    cloud_available: bool,
    message: str,
) -> None:
    """不可用、未知、非 PDF 和空密钥都在获取执行槽或调用解析前失败。"""
    source = tmp_path / file_name
    source.write_bytes(_pdf_bytes() if source.suffix == ".pdf" else b"a,b\n1,2\n")
    public_client = _ParseClient()
    cloud_client = _CloudParseClient() if cloud_available else None
    run = ConversionRun("cloud-invalid")

    async def scenario() -> ConversionFailure:
        """使用已被占用的执行槽，确认校验失败不等待解析资源。"""
        service = ConversionService(
            public_client,
            tier_choices=("flash",),
            output_root=tmp_path / "output",
            max_pages=None,
            slot=asyncio.Semaphore(0),
            cloud_client=cloud_client,
        )
        outcome = await asyncio.wait_for(
            service.execute(
                run,
                ConversionInput(str(source), 0, "", False, "session", "", provider),
                public_base_url="https://example.test",
                ocr_api_key=request_key,
                ocr_key_provider=provider,
            ),
            timeout=1,
        )
        assert isinstance(outcome, ConversionFailure)
        return outcome

    outcome = asyncio.run(scenario())
    assert outcome.message == message
    assert run.state.message == f"Failed: {message}"
    assert not public_client.calls
    assert cloud_client is None or not cloud_client.calls
    assert not (tmp_path / "output").exists()
