"""浏览器云方 OCR 的控件显隐、凭据隔离与启动条件回归。"""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from typer.testing import CliRunner

from mineru.kit.gradio import app as gradio_app
from mineru.kit.gradio.client import V1ServerCapabilities
from mineru.kit.gradio.conversion import ConversionInput
from mineru.kit.gradio.local_ocr import LocalOcrParseClient
from mineru.kit.gradio.windows_credentials import WindowsCredentialStore
from mineru.kit.main import app as kit_app
from mineru.parser.base import ParseResult
from tests.unittest.test_kit_gradio import _middle_json, _pdf_bytes

runner = CliRunner()


def _application(
    tmp_path: Path,
    *,
    public_client: Any | None = None,
    cloud_client: Any | None = None,
    credential_store: Any | None = None,
) -> Any:
    """构建仅替换解析服务、云方客户端与凭据存储的真实 Gradio 应用。"""
    public_client = public_client or SimpleNamespace(
        parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False)))
    )
    return gradio_app.build_gradio_app(
        public_client,
        V1ServerCapabilities("http://unused.test", ("flash", "standard"), ("zip",), ("file_id",)),
        output_root=tmp_path / "output",
        enable_example=False,
        cloud_client=cloud_client,
        credential_store=credential_store,
    )


def _cloud_client() -> Any:
    """返回一次成功、可检查调用参数的云方解析替身。"""
    return SimpleNamespace(
        parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False)))
    )


def _callback(app: Any, name: str) -> Any:
    """按名称读取事件，避免依赖 Gradio 内部事件编号。"""
    return next(fn.fn for fn in app.fns.values() if fn.name == name)


def _event(app: Any, name: str) -> Any:
    """读取事件本身，用于检查 Gradio 注册的输入组件列表。"""
    return next(fn for fn in app.fns.values() if fn.name == name)


def _ticket(index: int) -> str:
    """生成私有浏览器提交所需的合法任务票据。"""
    return json.dumps({"run_id": f"{index:032x}", "revision": index})


def _block_with_class(app: Any, class_name: str, element_class: str) -> Any:
    """按组件类型与元素类定位云端控件。"""
    return next(
        block
        for block in app.blocks.values()
        if block.__class__.__name__ == class_name and element_class in (block.elem_classes or [])
    )


def test_cloud_controls_follow_pdf_and_reset_without_retaining_hidden_choice(tmp_path: Path) -> None:
    """PDF 才显示云方控件；非 PDF 和清除入口都回到 MinerU、隐藏并清空密钥。"""
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(_pdf_bytes())
    docx = tmp_path / "source.docx"
    docx.write_bytes(b"native document")
    app = _application(tmp_path, cloud_client=_cloud_client())
    provider = _block_with_class(app, "Radio", "mineru-ocr-provider")
    key = _block_with_class(app, "Textbox", "mineru-ocr-api-key")
    assert provider.value == "mineru" and provider.visible is False
    assert key.value == "" and key.type == "password" and key.visible is False

    update_provider = _callback(app, "update_ocr_provider_control")
    pdf_update = update_provider(str(pdf))
    assert pdf_update["visible"] is True
    docx_update = update_provider(str(docx))
    assert docx_update["value"] == "mineru" and docx_update["visible"] is False
    assert update_provider(None)["value"] == "mineru"

    update_key = _callback(app, "update_ocr_api_key_visibility")
    for provider in ("deepseek", "qwen"):
        key_update, binding_update = update_key(provider)
        assert key_update == {"__type__": "update", "value": "", "visible": True}
        assert binding_update == {"__type__": "update", "value": provider}
    key_update, binding_update = update_key("mineru")
    assert key_update == {"__type__": "update", "value": "", "visible": False}
    assert binding_update == {"__type__": "update", "value": ""}

    reset_key = _callback(app, "reset_ocr_api_key")
    assert reset_key(str(docx), "deepseek") == (
        {"__type__": "update", "value": "", "visible": False},
        {"__type__": "update", "value": ""},
    )
    assert reset_key(str(pdf), "deepseek") == (
        {"__type__": "update", "value": "", "visible": True},
        {"__type__": "update", "value": "deepseek"},
    )
    assert reset_key(str(pdf), "mineru")[0]["visible"] is False

    provider_update, key_update, binding_update = _callback(app, "reset_ocr_cloud_controls")()
    assert provider_update == {"__type__": "update", "value": "mineru", "visible": False}
    assert key_update == {"__type__": "update", "value": "", "visible": False}
    assert binding_update == {"__type__": "update", "value": ""}


def test_non_pdf_conversion_uses_mineru_after_cloud_control_reset(tmp_path: Path) -> None:
    """PDF 后更换为原生文档时，重置后的公开路径仍可正常转换且不调用云方。"""
    docx = tmp_path / "source.docx"
    docx.write_bytes(b"native document")
    public_client = SimpleNamespace(
        parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False, file_suffix="docx")))
    )
    cloud_client = _cloud_client()
    app = _application(tmp_path, public_client=public_client, cloud_client=cloud_client)
    convert_ui = _callback(app, "convert_ui")
    request = SimpleNamespace(session_hash="native-after-cloud")

    async def scenario() -> dict[str, Any]:
        """按界面重置后的 MinerU 选择提交原生文档。"""
        receipt = await convert_ui(str(docx), 0, "", False, _ticket(1), "mineru", "", "", request)
        return json.loads(receipt)

    receipt = asyncio.run(scenario())
    assert "Completed" in receipt["outputs"][0]
    public_client.parse_file.assert_awaited_once()
    cloud_client.parse_file.assert_not_awaited()


def test_private_cloud_receipt_and_artifacts_do_not_contain_request_key(tmp_path: Path) -> None:
    """私有 convert_ui 可读取密钥，但回执、任务快照、组件状态和工件均不保留。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    secret = "browser-only-secret"
    public_client = SimpleNamespace(parse_file=AsyncMock())
    cloud_client = _cloud_client()
    app = _application(tmp_path, public_client=public_client, cloud_client=cloud_client)
    convert_ui = _callback(app, "convert_ui")
    request = SimpleNamespace(session_hash="credential-isolation")

    async def scenario() -> tuple[dict[str, Any], Any]:
        """执行一次真实私有回执并返回任务快照对象。"""
        receipt = json.loads(
            await convert_ui(str(source), 0, "", False, _ticket(1), "deepseek", secret, "deepseek", request)
        )
        conversions = inspect.getclosurevars(_callback(app, "convert_handler")).nonlocals["conversions"]
        return receipt, conversions.runs[request.session_hash]

    receipt, run = asyncio.run(scenario())
    kwargs = cloud_client.parse_file.await_args.kwargs
    assert kwargs["ocr_provider"] == "deepseek" and kwargs["ocr_api_key"] == secret
    public_client.parse_file.assert_not_awaited()
    assert secret not in json.dumps(receipt, ensure_ascii=False)
    assert secret not in run.snapshot
    assert secret not in run.state.message
    assert secret not in json.dumps(run.artifacts)
    assert all(block.value is None for block in app.blocks.values() if block.__class__.__name__ == "State")
    for artifact in (tmp_path / "output").rglob("*"):
        if artifact.is_file():
            assert secret.encode() not in artifact.read_bytes()


def test_public_conversion_signature_and_default_client_ignore_cloud_key_fields(tmp_path: Path) -> None:
    """公开转换仍是四输入，默认路径只传既有解析参数，不新增 provider 或密钥参数。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    public_client = SimpleNamespace(
        parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False)))
    )
    app = _application(tmp_path, public_client=public_client)
    public = _event(app, "convert_handler")
    convert_ui = _callback(app, "convert_ui")
    assert len(public.inputs) == 4
    assert {field.name for field in fields(ConversionInput)} == {
        "file_path",
        "tier_position",
        "page_range",
        "force_ocr",
        "session_id",
        "source_id",
        "ocr_provider",
    }
    request = SimpleNamespace(session_hash="default-path")

    asyncio.run(convert_ui(str(source), 0, "", False, _ticket(1), request))
    kwargs = public_client.parse_file.await_args.kwargs
    assert set(kwargs) == {"tier", "page_range", "ocr_mode", "status_callback"}
    assert kwargs["tier"] == "flash" and kwargs["page_range"] == "" and kwargs["ocr_mode"] == "auto"


def test_cloud_api_key_is_not_a_public_or_shared_component_input(tmp_path: Path) -> None:
    """密钥组件只出现在私有浏览器提交的输入列表中，不进入公开事件。"""
    app = _application(tmp_path, cloud_client=_cloud_client())
    key = _block_with_class(app, "Textbox", "mineru-ocr-api-key")
    binding = _block_with_class(app, "Textbox", "mineru-ocr-key-provider")
    public = _event(app, "convert_handler")
    private = _event(app, "convert_ui")
    assert key not in public.inputs
    assert binding not in public.inputs
    assert private.inputs[-2] is key and private.inputs[-1] is binding
    assert len(private.inputs) == 8


@pytest.mark.parametrize(
    ("server_name", "managed", "cloud_enabled", "windows"),
    [
        ("127.0.0.1", True, True, True),
        ("127.2.3.4", True, True, True),
        ("localhost", True, True, True),
        ("::1", True, True, True),
        ("[::1]", True, True, True),
        ("0.0.0.0", True, False, True),
        ("192.168.1.2", True, False, True),
        ("example.test", True, False, True),
        ("127.0.0.1", False, False, True),
        ("127.0.0.1", True, True, False),
    ],
)
def test_launch_enables_cloud_only_for_managed_loopback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    server_name: str,
    managed: bool,
    cloud_enabled: bool,
    windows: bool,
) -> None:
    """托管回环才注入本地 SDK 云方并关闭 share；保存密钥另需 Windows 托管。"""
    capabilities = V1ServerCapabilities("http://unused.test", ("flash", "standard"), ("zip",), ("file_id",))
    client = SimpleNamespace(
        capabilities=capabilities,
        discover=AsyncMock(return_value=capabilities),
        read_runtime_device=AsyncMock(return_value="cpu"),
    )
    server = SimpleNamespace(start=Mock(return_value="http://unused.test"), stop=Mock())
    managed_factory = Mock(return_value=server)
    routed = SimpleNamespace(capabilities=capabilities, read_runtime_device=AsyncMock(return_value="cpu"))
    build = Mock(return_value=SimpleNamespace())
    launch = Mock()
    monkeypatch.setattr(gradio_app, "configure_standard_streams", lambda: None)
    monkeypatch.setattr(gradio_app, "configure_global_log_level", lambda: None)
    monkeypatch.setattr(gradio_app, "ManagedLocalRouter", managed_factory)
    monkeypatch.setattr(gradio_app, "V1ArtifactClient", Mock(return_value=client))
    monkeypatch.setattr(gradio_app, "GradioArtifactClient", Mock(return_value=routed))
    monkeypatch.setattr(gradio_app, "build_gradio_app", build)
    monkeypatch.setattr(gradio_app, "_launch_gradio_app", launch)
    monkeypatch.setattr(gradio_app, "_windows_credentials_supported", lambda: windows)

    gradio_app.launch_gradio(
        api_url=None if managed else "http://remote.test",
        api_key=None,
        server_name=server_name,
        server_port=None,
        output_dir=str(tmp_path),
        enable_example=False,
        enable_api=True,
        tier="auto",
        api_server_concurrency=1,
        api_server_disable_image_analysis=False,
        api_server_preload_models=False,
    )

    cloud_client = build.call_args.kwargs["cloud_client"]
    assert (cloud_client is not None) is cloud_enabled
    assert isinstance(cloud_client, LocalOcrParseClient) is cloud_enabled
    credential_store = build.call_args.kwargs["credential_store"]
    if cloud_enabled and windows:
        assert isinstance(credential_store, WindowsCredentialStore)
    else:
        assert credential_store is None
    assert launch.call_args.kwargs["share"] == (False if cloud_enabled else None)
    if managed:
        server.start.assert_called_once()
        server.stop.assert_called_once()
    else:
        managed_factory.assert_not_called()


def test_is_loopback_host_rejects_listening_or_remote_names() -> None:
    """回环判定只接受明确的本地地址，不能用 localhost 子串或通配监听。"""
    assert all(gradio_app._is_loopback_host(host) for host in ("localhost", "127.0.0.1", "127.9.9.9", "::1", "[::1]"))
    assert not any(
        gradio_app._is_loopback_host(host)
        for host in ("0.0.0.0", "192.168.0.10", "localhost.example.test", "::", "")
    )


@pytest.mark.parametrize(("open_browser", "share"), [(False, None), (True, False)])
def test_launch_app_adds_browser_and_share_flags_only_when_requested(
    tmp_path: Path,
    open_browser: bool,
    share: bool | None,
) -> None:
    """默认启动参数保持原样，打开浏览器和禁用 share 只在明确请求时追加。"""
    translation = object()
    demo = SimpleNamespace(_mineru_kit_launch_kwargs={"i18n": translation, "css": "css", "js": "js"}, launch=Mock())

    gradio_app._launch_gradio_app(
        demo,
        server_name="127.0.0.1",
        server_port=None,
        output_root=tmp_path,
        open_browser=open_browser,
        share=share,
    )

    expected = {
        "i18n": translation,
        "css": "css",
        "js": "js",
        "server_name": "127.0.0.1",
        "server_port": None,
        "allowed_paths": [str(tmp_path)],
    }
    if open_browser:
        expected["inbrowser"] = True
    if share is not None:
        expected["share"] = share
    assert demo.launch.call_args.kwargs == expected


@pytest.mark.parametrize(("args", "expected"), [([], False), (["--open-browser"], True)])
def test_webui_command_forwards_open_browser(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    expected: bool,
) -> None:
    """命令行仅按显式选项传递浏览器打开行为，不改变既有参数协议。"""
    launch = Mock()
    monkeypatch.setattr(gradio_app, "launch_gradio", launch)
    result = runner.invoke(kit_app, ["webui", *args])

    assert result.exit_code == 0, result.output
    assert launch.call_args.kwargs["open_browser"] is expected
