"""本机 WebUI 保存云方 API Key 的绑定、复用与请求来源回归。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from mineru.kit.gradio.windows_credentials import CREDENTIAL_TARGETS, CredentialStoreError
from mineru.parser.base import ParseResult
from tests.unittest.test_gradio_cloud_ocr import _application, _block_with_class, _callback, _ticket
from tests.unittest.test_kit_gradio import _middle_json, _pdf_bytes


class _MemoryCredentialStore:
    """记录 WebUI 实际调用的凭据存储替身，可注入不含密钥的失败。"""

    def __init__(
        self,
        values: dict[str, str] | None = None,
        *,
        read_error: Exception | None = None,
        write_error: Exception | None = None,
        delete_error: Exception | None = None,
    ) -> None:
        """保存各服务假值、失败类型和操作记录。"""
        self.values = dict(values or {})
        self.read_error = read_error
        self.write_error = write_error
        self.delete_error = delete_error
        self.reads: list[str] = []
        self.writes: list[tuple[str, str]] = []
        self.deletes: list[str] = []

    def save(self, provider: str, secret: str) -> None:
        """记录显式保存并覆盖该服务的假值。"""
        self.writes.append((provider, secret))
        if self.write_error is not None:
            raise self.write_error
        self.values[provider] = secret

    def load(self, provider: str) -> str | None:
        """记录读取并返回该服务的假值。"""
        self.reads.append(provider)
        if self.read_error is not None:
            raise self.read_error
        return self.values.get(provider)

    def delete(self, provider: str) -> None:
        """记录显式删除并移除该服务的假值。"""
        self.deletes.append(provider)
        if self.delete_error is not None:
            raise self.delete_error
        self.values.pop(provider, None)


def _cloud_client() -> Any:
    """返回一次成功、可检查调用参数的云方解析替身。"""
    return SimpleNamespace(
        parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False)))
    )


def _request(
    *,
    session: str = "saved-key",
    host: str | None = "127.0.0.1:7860",
    origin: str | None = "http://127.0.0.1:7860",
    url: str | None = "http://127.0.0.1:7860/",
    extra_headers: dict[str, str] | None = None,
) -> SimpleNamespace:
    """构造带直接 Host、Origin 和实际协议地址的合成请求。"""
    headers: dict[str, str] = {}
    if host is not None:
        headers["host"] = host
    if origin is not None:
        headers["origin"] = origin
    headers.update(extra_headers or {})
    return SimpleNamespace(session_hash=session, headers=headers, url=url or "")


def _pdf(tmp_path: Path) -> Path:
    """写入一份可被原生 PDF 路径读取的最小文件。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    return source


def _status_text(update: Any) -> str:
    """读取状态组件更新中的可见中英文标记。"""
    return str(update["value"])


def test_saved_keys_are_independent_per_provider_and_cleared_after_save(tmp_path: Path) -> None:
    """显式保存只写入当前服务，成功清空输入且两个服务互不影响。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore()
    app = _application(tmp_path, cloud_client=_cloud_client(), credential_store=store)
    save = _callback(app, "save_ocr_api_key")
    request = _request(session="save-isolation")

    deepseek_key, deepseek_marker, deepseek_status, deepseek_actions = save(
        str(source), "deepseek", "fake-deepseek-value", "deepseek", request
    )
    assert store.writes == [("deepseek", "fake-deepseek-value")]
    assert deepseek_key["value"] == ""
    assert deepseek_marker["value"] == "deepseek"
    assert deepseek_actions["visible"] is True
    assert "已保存" in _status_text(deepseek_status)
    assert "fake-deepseek-value" not in json.dumps(deepseek_status)

    qwen_key, qwen_marker, _, _ = save(str(source), "qwen", "fake-qwen-value", "qwen", request)
    assert store.writes[-1] == ("qwen", "fake-qwen-value")
    assert store.values == {"deepseek": "fake-deepseek-value", "qwen": "fake-qwen-value"}
    assert qwen_key["value"] == "" and qwen_marker["value"] == "qwen"

    save(str(source), "deepseek", "fake-deepseek-replaced", "deepseek", request)
    assert store.writes[-1] == ("deepseek", "fake-deepseek-replaced")
    assert store.values == {"deepseek": "fake-deepseek-replaced", "qwen": "fake-qwen-value"}

    refresh = _callback(app, "refresh_ocr_saved_key_state")
    assert "已保存" in _status_text(refresh(str(source), "deepseek", request)[0])
    assert "已保存" in _status_text(refresh(str(source), "qwen", request)[0])

    clear = _callback(app, "clear_saved_ocr_api_key")
    clear_status, clear_actions = clear(str(source), "qwen", request)
    assert store.deletes == ["qwen"]
    assert store.values == {"deepseek": "fake-deepseek-replaced"}
    assert clear_actions["visible"] is True
    assert "fake-qwen-value" not in _status_text(clear_status)
    assert CREDENTIAL_TARGETS["deepseek"] != CREDENTIAL_TARGETS["qwen"]


def test_saved_key_reuse_and_manual_override_are_request_scoped(tmp_path: Path) -> None:
    """留空复用当前服务保存值，手填只覆盖本次请求且不替换保存值。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore({"deepseek": "saved-deepseek", "qwen": "saved-qwen"})
    cloud_client = _cloud_client()
    app = _application(tmp_path, cloud_client=cloud_client, credential_store=store)
    convert = _callback(app, "convert_ui")

    async def scenario() -> list[dict[str, Any]]:
        """依次执行复用、另一服务、手填覆盖和再次复用。"""
        receipts = []
        receipts.append(
            json.loads(await convert(str(source), 0, "", False, _ticket(1), "deepseek", "", "deepseek", _request()))
        )
        receipts.append(
            json.loads(await convert(str(source), 0, "", False, _ticket(2), "qwen", "", "qwen", _request()))
        )
        receipts.append(
            json.loads(
                await convert(str(source), 0, "", False, _ticket(3), "deepseek", "manual-once", "deepseek", _request())
            )
        )
        receipts.append(
            json.loads(await convert(str(source), 0, "", False, _ticket(4), "deepseek", "", "", _request()))
        )
        return receipts

    receipts = asyncio.run(scenario())
    assert all("Completed" in receipt["outputs"][0] for receipt in receipts)
    keys = [call.kwargs["ocr_api_key"] for call in cloud_client.parse_file.await_args_list]
    assert keys == ["saved-deepseek", "saved-qwen", "manual-once", "saved-deepseek"]
    assert store.reads == ["deepseek", "qwen", "deepseek"]
    assert store.writes == []
    assert store.values == {"deepseek": "saved-deepseek", "qwen": "saved-qwen"}


def test_stale_provider_marker_blocks_save_and_conversion_before_store_or_ocr(tmp_path: Path) -> None:
    """切换服务后残留的旧密钥不能写入新目标，也不能触发保存值读取或云方解析。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore({"qwen": "saved-qwen"})
    cloud_client = _cloud_client()
    app = _application(tmp_path, cloud_client=cloud_client, credential_store=store)
    save = _callback(app, "save_ocr_api_key")
    convert = _callback(app, "convert_ui")
    stale_secret = "fake-stale-deepseek-value"

    key_update, marker_update, status_update, actions_update = save(
        str(source), "qwen", stale_secret, "deepseek", _request(session="stale-save")
    )
    assert store.writes == []
    assert store.values == {"qwen": "saved-qwen"}
    assert key_update["value"] == ""
    assert marker_update["value"] == "qwen"
    assert actions_update["visible"] is True
    assert "OCR 服务已切换" in _status_text(status_update)
    assert stale_secret not in json.dumps(status_update)

    async def scenario() -> dict[str, Any]:
        """用旧服务的非空密钥向新服务提交转换。"""
        return json.loads(
            await convert(
                str(source),
                0,
                "",
                False,
                _ticket(1),
                "qwen",
                stale_secret,
                "deepseek",
                _request(session="stale-convert"),
            )
        )

    receipt = asyncio.run(scenario())
    status_html = receipt["outputs"][0]
    assert "OCR 服务已切换" in status_html
    assert stale_secret not in json.dumps(receipt, ensure_ascii=False)
    cloud_client.parse_file.assert_not_awaited()
    assert store.reads == [] and store.writes == []
    assert store.values == {"qwen": "saved-qwen"}


@pytest.mark.parametrize("marker", ["", "deepseek"])
def test_non_empty_key_requires_current_provider_marker(tmp_path: Path, marker: str) -> None:
    """没有匹配服务标记的非空密钥也不会被接受或回退到保存值。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore({"qwen": "saved-qwen"})
    cloud_client = _cloud_client()
    app = _application(tmp_path, cloud_client=cloud_client, credential_store=store)
    convert = _callback(app, "convert_ui")

    async def scenario() -> dict[str, Any]:
        """执行一次带缺失或不匹配标记的云方提交。"""
        return json.loads(
            await convert(
                str(source),
                0,
                "",
                False,
                _ticket(1),
                "qwen",
                "fake-unbound-value",
                marker,
                _request(session=f"unbound-{marker or 'empty'}"),
            )
        )

    receipt = asyncio.run(scenario())
    assert "OCR 服务已切换" in receipt["outputs"][0]
    cloud_client.parse_file.assert_not_awaited()
    assert store.reads == [] and store.writes == []
    assert store.values == {"qwen": "saved-qwen"}


def test_manual_key_remains_available_without_store_or_loopback_request(tmp_path: Path) -> None:
    """未启用保存或非本机请求仍可显式手填密钥完成一次转换。"""
    source = _pdf(tmp_path)
    cloud_client = _cloud_client()
    app = _application(tmp_path, cloud_client=cloud_client)
    convert = _callback(app, "convert_ui")
    remote = _request(session="manual-remote", host="example.test:7860", origin="http://example.test:7860")

    async def scenario() -> dict[str, Any]:
        """使用非本机合成请求提交手填密钥。"""
        return json.loads(
            await convert(str(source), 0, "", False, _ticket(1), "deepseek", "manual-remote", "deepseek", remote)
        )

    receipt = asyncio.run(scenario())
    assert "Completed" in receipt["outputs"][0]
    assert cloud_client.parse_file.await_args.kwargs["ocr_api_key"] == "manual-remote"


def test_saved_key_reuse_requires_private_local_request(tmp_path: Path) -> None:
    """留空读取保存值只对本机私有请求开放，手填仍不受此限制。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore({"deepseek": "saved-deepseek"})
    cloud_client = _cloud_client()
    app = _application(tmp_path, cloud_client=cloud_client, credential_store=store)
    convert = _callback(app, "convert_ui")
    remote = _request(session="saved-remote", host="example.test:7860", origin="http://example.test:7860")

    async def scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        """先尝试留空复用，再使用显式手填密钥。"""
        blank = json.loads(
            await convert(str(source), 0, "", False, _ticket(1), "deepseek", "", "", remote)
        )
        manual = json.loads(
            await convert(str(source), 0, "", False, _ticket(2), "deepseek", "manual-remote", "deepseek", remote)
        )
        return blank, manual

    blank, manual = asyncio.run(scenario())
    assert "Saved API Keys are only available from the local WebUI." in blank["outputs"][0]
    assert "Completed" in manual["outputs"][0]
    assert store.reads == []
    assert cloud_client.parse_file.await_args.kwargs["ocr_api_key"] == "manual-remote"


def test_saved_key_operation_failures_are_recoverable_and_do_not_leak(tmp_path: Path) -> None:
    """保存、读取和删除失败返回固定提示，不回显系统错误或密钥。"""
    source = _pdf(tmp_path)
    secret = "fake-failure-secret"
    store = _MemoryCredentialStore(
        {"deepseek": "saved-deepseek"},
        read_error=CredentialStoreError(f"read failed without {secret}"),
        write_error=CredentialStoreError(f"write failed without {secret}"),
        delete_error=CredentialStoreError(f"delete failed without {secret}"),
    )
    app = _application(tmp_path, cloud_client=_cloud_client(), credential_store=store)
    refresh = _callback(app, "refresh_ocr_saved_key_state")
    save = _callback(app, "save_ocr_api_key")
    clear = _callback(app, "clear_saved_ocr_api_key")
    convert = _callback(app, "convert_ui")
    request = _request(session="operation-failures")

    read_status, read_actions = refresh(str(source), "deepseek", request)
    assert read_actions["visible"] is True
    assert "无法读取已保存的 API Key" in _status_text(read_status)

    _, _, write_status, write_actions = save(str(source), "deepseek", secret, "deepseek", request)
    assert write_actions["visible"] is True
    assert "无法保存 API Key" in _status_text(write_status)
    assert store.writes == [("deepseek", secret)]

    delete_status, delete_actions = clear(str(source), "deepseek", request)
    assert delete_actions["visible"] is True
    assert "无法清除已保存的 API Key" in _status_text(delete_status)
    assert store.deletes == ["deepseek"]

    async def scenario() -> dict[str, Any]:
        """留空复用已保存值时注入读取失败。"""
        return json.loads(
            await convert(str(source), 0, "", False, _ticket(1), "deepseek", "", "", request)
        )

    records: list[object] = []
    sink_id = logger.add(records.append, level="DEBUG")
    try:
        receipt = asyncio.run(scenario())
    finally:
        logger.remove(sink_id)
    assert "无法读取已保存的 API Key" in receipt["outputs"][0]
    for value in (read_status, write_status, delete_status, receipt):
        assert secret not in json.dumps(value, ensure_ascii=False)
    for record in records:
        assert secret not in record.record["message"]
        assert record.record["exception"] is None


@pytest.mark.parametrize(
    "synthetic_request",
    [
        _request(host="evil.example:7860", origin="http://evil.example:7860", url="http://evil.example:7860/"),
        _request(host="0.0.0.0:7860", origin="http://0.0.0.0:7860", url="http://0.0.0.0:7860/"),
        _request(host="127.0.0.1:7860", origin="http://evil.example:7860"),
        _request(host="127.0.0.1:7860", origin="https://127.0.0.1:7860", url="http://127.0.0.1:7860/"),
        _request(host="127.0.0.1:7860", origin="http://127.0.0.1:9999"),
        _request(host="127.0.0.1:7860", origin="null"),
        _request(host="127.0.0.1:7860", origin="http://127.0.0.1:7860/path"),
        _request(host=None, origin="http://127.0.0.1:7860"),
        _request(host="user@127.0.0.1:7860", origin="http://127.0.0.1:7860"),
        _request(host="127.0.0.1:7860", origin="http://127.0.0.1:7860", url=None),
    ],
)
def test_browser_credential_paths_reject_untrusted_host_or_origin_before_store(
    tmp_path: Path,
    synthetic_request: Any,
) -> None:
    """异常 Host/Origin/协议在读取、写入或删除系统凭据之前全部拒绝。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore({"deepseek": "saved-deepseek"})
    app = _application(tmp_path, cloud_client=_cloud_client(), credential_store=store)
    refresh = _callback(app, "refresh_ocr_saved_key_state")
    save = _callback(app, "save_ocr_api_key")
    clear = _callback(app, "clear_saved_ocr_api_key")

    status, actions = refresh(str(source), "deepseek", synthetic_request)
    assert status.get("visible") is False and actions["visible"] is False
    _, _, save_status, save_actions = save(str(source), "deepseek", "fake-untrusted", "deepseek", synthetic_request)
    assert "仅可通过本机 WebUI 使用" in _status_text(save_status)
    assert save_actions["visible"] is False
    clear_status, clear_actions = clear(str(source), "deepseek", synthetic_request)
    assert "仅可通过本机 WebUI 使用" in _status_text(clear_status)
    assert clear_actions["visible"] is False
    assert store.reads == [] and store.writes == [] and store.deletes == []
    assert store.values == {"deepseek": "saved-deepseek"}


@pytest.mark.parametrize(
    "synthetic_request",
    [
        _request(host="127.0.0.1:7860", origin="http://127.0.0.1:7860", url="http://127.0.0.1:7860/"),
        _request(host="127.0.0.1:7860", origin="https://127.0.0.1:7860", url="https://127.0.0.1:7860/"),
        _request(host="localhost:7860", origin="http://localhost:7860", url="http://localhost:7860/"),
        _request(host="127.0.0.1", origin="http://127.0.0.1", url="http://127.0.0.1/"),
        _request(host="[::1]:7860", origin="http://[::1]:7860", url="http://[::1]:7860/"),
        _request(host="127.0.0.1:7860", origin=None),
        _request(
            host="127.0.0.1:7860",
            origin="http://127.0.0.1:7860",
            extra_headers={"x-forwarded-host": "evil.example:7860"},
            url="http://127.0.0.1:7860/",
        ),
    ],
)
def test_browser_credential_paths_accept_direct_loopback_host_and_origin(
    tmp_path: Path,
    synthetic_request: Any,
) -> None:
    """直接回环 Host、同源同协议 Origin 以及被忽略的转发头保持可用。"""
    source = _pdf(tmp_path)
    store = _MemoryCredentialStore({"deepseek": "saved-deepseek"})
    app = _application(tmp_path, cloud_client=_cloud_client(), credential_store=store)
    refresh = _callback(app, "refresh_ocr_saved_key_state")
    save = _callback(app, "save_ocr_api_key")
    clear = _callback(app, "clear_saved_ocr_api_key")

    status, actions = refresh(str(source), "deepseek", synthetic_request)
    assert "已保存" in _status_text(status) and actions["visible"] is True
    _, marker, save_status, save_actions = save(
        str(source), "deepseek", "fake-trusted", "deepseek", synthetic_request
    )
    assert store.writes == [("deepseek", "fake-trusted")]
    assert marker["value"] == "deepseek" and save_actions["visible"] is True
    assert "已保存" in _status_text(save_status)
    clear(str(source), "deepseek", synthetic_request)
    assert store.deletes == ["deepseek"]
    assert store.reads == ["deepseek"]


def test_saved_key_marker_is_reset_with_control_responses(tmp_path: Path) -> None:
    """radio/file/清除响应原子清空输入并下发当前渲染服务标记。"""
    source = _pdf(tmp_path)
    app = _application(tmp_path, cloud_client=_cloud_client(), credential_store=_MemoryCredentialStore())
    key, marker = _callback(app, "reset_ocr_api_key")(str(source), "deepseek")
    assert key["value"] == "" and key["visible"] is True and marker["value"] == "deepseek"

    provider_update = _callback(app, "update_ocr_api_key_visibility")("qwen")
    assert provider_update[0]["visible"] is True and provider_update[1]["value"] == "qwen"

    _, key_reset, marker_reset = _callback(app, "reset_ocr_cloud_controls")()
    assert key_reset["value"] == "" and marker_reset["value"] == ""


def test_save_and_clear_require_cloud_pdf_and_credential_store(tmp_path: Path) -> None:
    """缺少云方、凭据存储、PDF 或云方服务时保存与清除不可用且不触库。"""
    source = _pdf(tmp_path)
    docx = tmp_path / "source.docx"
    docx.write_bytes(b"native document")
    store = _MemoryCredentialStore({"deepseek": "saved-deepseek"})
    request = _request(session="unavailable")
    cases = [
        (_application(tmp_path / "no-store", cloud_client=_cloud_client()), "deepseek", str(source)),
        (_application(tmp_path / "no-cloud", credential_store=store), "deepseek", str(source)),
        (
            _application(tmp_path / "non-pdf", cloud_client=_cloud_client(), credential_store=store),
            "deepseek",
            str(docx),
        ),
        (
            _application(tmp_path / "mineru", cloud_client=_cloud_client(), credential_store=store),
            "mineru",
            str(source),
        ),
    ]
    for app, provider, file_path in cases:
        key_update, marker_update, save_status, save_actions = _callback(app, "save_ocr_api_key")(
            file_path, provider, "fake-unavailable-key", provider, request
        )
        assert set(key_update) == {"__type__"} and set(marker_update) == {"__type__"}
        assert "当前会话不支持保存 API Key" in _status_text(save_status)
        assert save_actions["visible"] is False
        clear_status, clear_actions = _callback(app, "clear_saved_ocr_api_key")(file_path, provider, request)
        assert "当前会话不支持保存 API Key" in _status_text(clear_status)
        assert clear_actions["visible"] is False
    assert store.reads == [] and store.writes == [] and store.deletes == []
    assert store.values == {"deepseek": "saved-deepseek"}


def test_api_key_and_marker_are_only_inputs_of_explicit_private_events(tmp_path: Path) -> None:
    """密钥与绑定不从击键事件提交，只作为显式保存与转换私有事件的输入。"""
    app = _application(tmp_path, cloud_client=_cloud_client(), credential_store=_MemoryCredentialStore())
    key = _block_with_class(app, "Textbox", "mineru-ocr-api-key")
    marker = _block_with_class(app, "Textbox", "mineru-ocr-key-provider")
    assert marker.value == "" and marker.visible is False
    expected_events = ["convert_ui", "save_ocr_api_key"]
    for component in (key, marker):
        events = [fn for fn in app.fns.values() if component in fn.inputs]
        assert sorted(fn.name for fn in events) == expected_events
        assert all(fn.api_visibility == "private" for fn in events)
        assert all(component not in getattr(fn, "targets", []) for fn in app.fns.values())
