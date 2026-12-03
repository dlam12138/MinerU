"""Windows Credential Manager 封装的布局、签名、生命周期与错误边界回归。"""

from __future__ import annotations

import ctypes
import os
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from mineru.kit.gradio import windows_credentials as credentials


class _FakeCredentialApi:
    """模拟 advapi32 的四条凭据函数，并保留可检查的调用记录。"""

    def __init__(self) -> None:
        """初始化空凭据、错误开关和调用记录。"""
        self.secret = ""
        self.blob_bytes: bytes | None = None
        self.read_error = False
        self.write_error = False
        self.delete_error = False
        self.write_calls: list[Any] = []
        self.read_calls: list[tuple[str, int, int]] = []
        self.delete_calls: list[tuple[str, int, int]] = []
        self.free_calls: list[Any] = []
        self._keepalive: list[Any] = []

    def CredWriteW(self, credential: Any, flags: int) -> int:
        """记录写入结构中的非秘密元数据和原始密钥字节。"""
        item = ctypes.cast(credential, ctypes.POINTER(credentials._CREDENTIALW)).contents
        blob = (
            ctypes.string_at(item.CredentialBlob, item.CredentialBlobSize)
            if item.CredentialBlob and item.CredentialBlobSize
            else b""
        )
        self.write_calls.append(
            SimpleNamespace(
                flags=flags,
                Type=item.Type,
                Persist=item.Persist,
                TargetName=item.TargetName,
                UserName=item.UserName,
                blob=blob,
            )
        )
        return 0 if self.write_error else 1

    def CredReadW(self, target: str, credential_type: int, flags: int, out: Any) -> int:
        """按开关返回不存在或一条保留在内存中的凭据结构。"""
        self.read_calls.append((target, credential_type, flags))
        if self.read_error or self.blob_bytes is None and not self.secret:
            return 0
        blob = self.blob_bytes if self.blob_bytes is not None else self.secret.encode("utf-16-le")
        buffer = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        item = credentials._CREDENTIALW(
            Type=credential_type,
            TargetName=ctypes.c_wchar_p(target),
            CredentialBlobSize=len(blob),
            CredentialBlob=ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)),
        )
        self._keepalive.extend([buffer, item])
        ctypes.cast(out, ctypes.POINTER(ctypes.POINTER(credentials._CREDENTIALW)))[0] = ctypes.pointer(item)
        return 1

    def CredDeleteW(self, target: str, credential_type: int, flags: int) -> int:
        """记录删除目标并按开关报告失败。"""
        self.delete_calls.append((target, credential_type, flags))
        return 0 if self.delete_error else 1

    def CredFree(self, buffer: Any) -> None:
        """记录系统内存释放指针，不执行真实释放。"""
        self.free_calls.append(buffer)


def _fake_dll() -> Any:
    """构造可承载 argtypes/restype 属性的假 DLL 函数集合。"""
    return SimpleNamespace(
        CredWriteW=lambda *args: 1,
        CredReadW=lambda *args: 1,
        CredDeleteW=lambda *args: 1,
        CredFree=lambda *args: None,
    )


def _expected_layout() -> tuple[dict[str, int], int]:
    """按 Win32 CREDENTIALW 的自然对齐规则计算当前解释器的字段偏移。"""
    pointer = ctypes.sizeof(ctypes.c_void_p)

    def aligned(offset: int, boundary: int) -> int:
        """向上取整到指定对齐边界。"""
        return (offset + boundary - 1) // boundary * boundary

    offsets: dict[str, int] = {}
    offset = 0
    offsets["Flags"] = offset
    offset += 4
    offsets["Type"] = offset
    offset += 4
    offset = aligned(offset, pointer)
    offsets["TargetName"] = offset
    offset += pointer
    offsets["Comment"] = offset
    offset += pointer
    offsets["LastWritten"] = offset
    offset += 8
    offsets["CredentialBlobSize"] = offset
    offset += 4
    offset = aligned(offset, pointer)
    offsets["CredentialBlob"] = offset
    offset += pointer
    offsets["Persist"] = offset
    offset += 4
    offsets["AttributeCount"] = offset
    offset += 4
    offsets["Attributes"] = offset
    offset += pointer
    offsets["TargetAlias"] = offset
    offset += pointer
    offsets["UserName"] = offset
    offset += pointer
    return offsets, aligned(offset, pointer)


def test_credentialw_layout_matches_win32_vector_alignment() -> None:
    """CREDENTIALW 字段顺序、偏移和结构大小必须与官方 Win32 定义一致。"""
    expected_offsets, expected_size = _expected_layout()
    actual_offsets = {
        name: getattr(credentials._CREDENTIALW, name).offset for name, _field_type in credentials._CREDENTIALW._fields_
    }
    assert actual_offsets == expected_offsets
    assert ctypes.sizeof(credentials._CREDENTIALW) == expected_size
    assert credentials._CRED_TYPE_GENERIC == 1
    assert credentials._CRED_PERSIST_LOCAL_MACHINE == 2
    assert credentials._ERROR_NOT_FOUND == 1168
    assert credentials._MAX_CREDENTIAL_BLOB_BYTES == 2560


def test_load_advapi32_declares_exact_pointer_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """真实 API 加载只声明本模块使用的函数及完整指针参数类型。"""
    dll = _fake_dll()
    monkeypatch.setattr(credentials, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(credentials.ctypes, "WinDLL", lambda name, use_last_error: dll, raising=False)

    assert credentials._load_advapi32() is dll
    assert dll.CredWriteW.restype is ctypes.c_int
    assert dll.CredReadW.restype is ctypes.c_int
    assert dll.CredDeleteW.restype is ctypes.c_int
    assert dll.CredFree.restype is None
    assert dll.CredWriteW.argtypes[0]._type_ is credentials._CREDENTIALW
    assert dll.CredWriteW.argtypes[1] is ctypes.c_uint32
    assert dll.CredReadW.argtypes[0] is ctypes.c_wchar_p
    assert dll.CredReadW.argtypes[1] is ctypes.c_uint32
    assert dll.CredReadW.argtypes[2] is ctypes.c_uint32
    assert dll.CredReadW.argtypes[3]._type_._type_ is credentials._CREDENTIALW
    assert dll.CredDeleteW.argtypes == (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32)
    assert dll.CredFree.argtypes == (ctypes.c_void_p,)


def test_load_advapi32_rejects_non_windows_without_touching_dll(monkeypatch: pytest.MonkeyPatch) -> None:
    """非 Windows 解释器只在首次实际访问时返回安全不可用错误。"""
    dll_factory = Mock()
    monkeypatch.setattr(credentials, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(credentials.ctypes, "WinDLL", dll_factory, raising=False)
    with pytest.raises(credentials.CredentialStoreError, match="unavailable on this platform"):
        credentials._load_advapi32()
    dll_factory.assert_not_called()


def test_constructor_and_store_use_injected_api_without_system_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """构造不加载 DLL；保存使用注入 API 并以 UTF-16LE 写入固定目标。"""
    loader = Mock(side_effect=AssertionError("must not load system API"))
    monkeypatch.setattr(credentials, "_load_advapi32", loader)
    api = _FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    loader.assert_not_called()

    assert credentials.CREDENTIAL_TARGETS == {
        "deepseek": "MinerU/WebUI/OCR/deepseek",
        "qwen": "MinerU/WebUI/OCR/qwen",
    }
    assert len(set(credentials.CREDENTIAL_TARGETS.values())) == 2

    store.save("deepseek", "fake-saved-value")
    loader.assert_not_called()
    assert len(api.write_calls) == 1
    written = api.write_calls[0]
    assert written.TargetName == "MinerU/WebUI/OCR/deepseek"
    assert written.Type == credentials._CRED_TYPE_GENERIC
    assert written.Persist == credentials._CRED_PERSIST_LOCAL_MACHINE
    assert written.flags == 0 and written.UserName is None
    assert written.blob.decode("utf-16-le") == "fake-saved-value"

    with pytest.raises(credentials.CredentialStoreError, match="empty"):
        store.save("deepseek", "")
    with pytest.raises(credentials.CredentialStoreError, match="too long"):
        store.save("deepseek", "x" * (credentials._MAX_CREDENTIAL_BLOB_BYTES // 2 + 1))
    with pytest.raises(credentials.CredentialStoreError, match="Unsupported OCR provider"):
        store.save("unknown", "fake-saved-value")
    assert len(api.write_calls) == 1


def test_load_returns_secret_and_always_frees_system_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """读取成功复制后释放系统内存，不把指针或原始结构留在存储对象上。"""
    api = _FakeCredentialApi()
    api.secret = "fake-loaded-value"
    store = credentials.WindowsCredentialStore(api=api)

    assert store.load("qwen") == "fake-loaded-value"
    assert api.read_calls == [("MinerU/WebUI/OCR/qwen", credentials._CRED_TYPE_GENERIC, 0)]
    assert len(api.free_calls) == 1 and api.free_calls[0]


def test_load_not_found_and_empty_blob_are_normal(monkeypatch: pytest.MonkeyPatch) -> None:
    """不存在返回 None；空载荷也视为无保存值且仍释放系统内存。"""
    api = _FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: credentials._ERROR_NOT_FOUND)
    api.read_error = True
    assert store.load("deepseek") is None
    assert api.free_calls == []

    api.read_error = False
    api.blob_bytes = b""
    assert store.load("deepseek") is None
    assert len(api.free_calls) == 1


def test_load_reports_safe_errors_and_frees_on_decode_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """系统错误与无法解码的载荷都返回固定消息，且不包含凭据字节。"""
    api = _FakeCredentialApi()
    api.read_error = True
    store = credentials.WindowsCredentialStore(api=api)
    monkeypatch.setattr(credentials.ctypes, "FormatError", lambda code: f"win error {code}", raising=False)
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: 5)
    with pytest.raises(credentials.CredentialStoreError) as error:
        store.load("deepseek")
    assert "could not read" in str(error.value)

    api.read_error = False
    api.blob_bytes = b"\xff"
    with pytest.raises(credentials.CredentialStoreError, match="not readable") as decode_error:
        store.load("deepseek")
    assert "\\xff" not in str(decode_error.value)
    assert len(api.free_calls) == 1


def test_delete_treats_not_found_as_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """删除不存在视为已清除，其它系统错误报告安全消息。"""
    api = _FakeCredentialApi()
    store = credentials.WindowsCredentialStore(api=api)
    monkeypatch.setattr(credentials.ctypes, "FormatError", lambda code: f"win error {code}", raising=False)
    store.delete("deepseek")
    assert api.delete_calls == [("MinerU/WebUI/OCR/deepseek", credentials._CRED_TYPE_GENERIC, 0)]

    api.delete_error = True
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: credentials._ERROR_NOT_FOUND)
    store.delete("deepseek")
    monkeypatch.setattr(credentials.ctypes, "get_last_error", lambda: 5)
    with pytest.raises(credentials.CredentialStoreError, match="could not delete"):
        store.delete("deepseek")


def test_default_store_defers_unavailable_error_until_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认构造不在启动阶段失败或访问系统，首次操作才报告平台不可用。"""
    monkeypatch.setattr(credentials, "sys", SimpleNamespace(platform="linux"))
    store = credentials.WindowsCredentialStore()
    with pytest.raises(credentials.CredentialStoreError, match="unavailable on this platform"):
        store.load("deepseek")
    with pytest.raises(credentials.CredentialStoreError, match="unavailable on this platform"):
        store.save("deepseek", "fake-value")
    with pytest.raises(credentials.CredentialStoreError, match="unavailable on this platform"):
        store.delete("deepseek")


@pytest.mark.skipif(
    os.name != "nt" or os.environ.get("MINERU_TEST_REAL_WINCRED") != "1",
    reason="set MINERU_TEST_REAL_WINCRED=1 on Windows to run a random-target probe",
)
def test_real_windows_credential_roundtrip_uses_random_test_target() -> None:
    """可选真实探针只写随机独立目标和假值，并在 finally 中删除。"""
    target = f"MinerU/WebUI/OCR/test-{uuid.uuid4().hex}"
    secret = f"fake-{uuid.uuid4().hex}"
    store = credentials.WindowsCredentialStore(targets={"deepseek": target})
    try:
        assert store.load("deepseek") is None
        store.save("deepseek", secret)
        assert store.load("deepseek") == secret
        store.delete("deepseek")
        assert store.load("deepseek") is None
    finally:
        store.delete("deepseek")
