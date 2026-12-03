"""Windows Credential Manager 中保存 WebUI 云方 API Key 的薄封装。"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Mapping
from typing import Protocol, cast

from ...types import OcrProvider

_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168
_MAX_CREDENTIAL_BLOB_BYTES = 5 * 512

CREDENTIAL_TARGETS: dict[OcrProvider, str] = {
    "deepseek": "MinerU/WebUI/OCR/deepseek",
    "qwen": "MinerU/WebUI/OCR/qwen",
}


class CredentialStoreError(RuntimeError):
    """凭据管理器不可用或操作失败；消息不包含密钥内容。"""


class CredentialStore(Protocol):
    """WebUI 私有路径使用的密钥存储接口。"""

    def save(self, provider: OcrProvider, secret: str) -> None:
        """保存指定服务的密钥并覆盖旧值。"""
        ...

    def load(self, provider: OcrProvider) -> str | None:
        """读取指定服务的密钥；不存在时返回 None。"""
        ...

    def delete(self, provider: OcrProvider) -> None:
        """删除指定服务的密钥；不存在时视为成功。"""
        ...


class _FILETIME(ctypes.Structure):
    """与 Win32 FILETIME 对齐的时间结构。"""

    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _CREDENTIALW(ctypes.Structure):
    """与 Win32 CREDENTIALW 对齐的凭据结构。"""

    _fields_ = [
        ("Flags", ctypes.c_uint32),
        ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p),
        ("LastWritten", _FILETIME),
        ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p),
        ("UserName", ctypes.c_wchar_p),
    ]


class _WinCredentialApi(Protocol):
    """只声明本模块使用的 Win32 凭据函数。"""

    def CredWriteW(self, credential: ctypes.POINTER[_CREDENTIALW], flags: int) -> int:
        """写入一条通用凭据。"""
        ...

    def CredReadW(
        self,
        target: str,
        credential_type: int,
        flags: int,
        credential: ctypes.POINTER[ctypes.POINTER[_CREDENTIALW]],
    ) -> int:
        """读取一条通用凭据，成功时由调用方释放返回指针。"""
        ...

    def CredDeleteW(self, target: str, credential_type: int, flags: int) -> int:
        """删除一条通用凭据。"""
        ...

    def CredFree(self, buffer: ctypes.c_void_p) -> None:
        """释放 CredReadW 返回的系统内存。"""
        ...


def _load_advapi32() -> _WinCredentialApi:
    """按需加载并声明 Win32 凭据函数签名，导入模块时不触碰系统凭据。"""
    if sys.platform != "win32":
        raise CredentialStoreError("Windows Credential Manager is unavailable on this platform.")
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    api.CredWriteW.argtypes = (ctypes.POINTER(_CREDENTIALW), ctypes.c_uint32)
    api.CredWriteW.restype = ctypes.c_int
    api.CredReadW.argtypes = (
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
    )
    api.CredReadW.restype = ctypes.c_int
    api.CredDeleteW.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32)
    api.CredDeleteW.restype = ctypes.c_int
    api.CredFree.argtypes = (ctypes.c_void_p,)
    api.CredFree.restype = None
    return cast(_WinCredentialApi, api)


def _windows_error(action: str, error: int) -> CredentialStoreError:
    """构造不含凭据内容的系统错误，供界面显示可恢复提示。"""
    detail = ctypes.FormatError(error).strip() if error else ""
    suffix = f" ({detail})" if detail else ""
    return CredentialStoreError(f"Windows Credential Manager could not {action} the saved API Key{suffix}.")


class WindowsCredentialStore:
    """使用 Windows Credential Manager 保存每个云方独立的密钥。"""

    def __init__(
        self,
        *,
        api: _WinCredentialApi | None = None,
        targets: Mapping[OcrProvider, str] | None = None,
    ) -> None:
        """只保存依赖注入对象和目标映射，不在构造阶段访问系统凭据。"""
        self._api = api
        self._targets = dict(targets) if targets is not None else dict(CREDENTIAL_TARGETS)

    def _api_instance(self) -> _WinCredentialApi:
        """首次实际读写时加载系统 API，避免导入或启动阶段产生系统访问。"""
        if self._api is None:
            self._api = _load_advapi32()
        return self._api

    def _target(self, provider: OcrProvider) -> str:
        """返回稳定的服务目标名，未知服务直接拒绝。"""
        try:
            target = self._targets[provider]
        except KeyError:
            raise CredentialStoreError("Unsupported OCR provider.") from None
        if not target:
            raise CredentialStoreError("The credential target is not configured.")
        return target

    def save(self, provider: OcrProvider, secret: str) -> None:
        """把密钥以 UTF-16LE 写入该服务目标，并覆盖旧值。"""
        target = self._target(provider)
        if not secret:
            raise CredentialStoreError("The API Key is empty.")
        blob = secret.encode("utf-16-le")
        if len(blob) > _MAX_CREDENTIAL_BLOB_BYTES:
            raise CredentialStoreError("The API Key is too long for Windows Credential Manager.")
        buffer = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        target_name = ctypes.c_wchar_p(target)
        credential = _CREDENTIALW(
            Flags=0,
            Type=_CRED_TYPE_GENERIC,
            TargetName=target_name,
            Comment=None,
            LastWritten=_FILETIME(),
            CredentialBlobSize=len(blob),
            CredentialBlob=ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)),
            Persist=_CRED_PERSIST_LOCAL_MACHINE,
            AttributeCount=0,
            Attributes=None,
            TargetAlias=None,
            UserName=None,
        )
        if not self._api_instance().CredWriteW(ctypes.byref(credential), 0):
            raise _windows_error("save", ctypes.get_last_error())

    def load(self, provider: OcrProvider) -> str | None:
        """读取并解码该服务目标；不存在时返回 None，系统内存始终释放。"""
        target = self._target(provider)
        api = self._api_instance()
        credential = ctypes.POINTER(_CREDENTIALW)()
        if not api.CredReadW(target, _CRED_TYPE_GENERIC, 0, ctypes.byref(credential)):
            error = ctypes.get_last_error()
            if error == _ERROR_NOT_FOUND:
                return None
            raise _windows_error("read", error)
        raw = b""
        try:
            if not credential:
                return None
            item = credential.contents
            size = int(item.CredentialBlobSize)
            if size <= 0 or not item.CredentialBlob:
                return None
            raw = ctypes.string_at(item.CredentialBlob, size)
        except Exception:
            raise CredentialStoreError("The saved API Key is not readable.") from None
        finally:
            if credential:
                api.CredFree(credential)
        try:
            return raw.decode("utf-16-le") or None
        except UnicodeDecodeError:
            raise CredentialStoreError("The saved API Key is not readable.") from None

    def delete(self, provider: OcrProvider) -> None:
        """删除该服务目标；目标不存在视为已经清除。"""
        target = self._target(provider)
        api = self._api_instance()
        if api.CredDeleteW(target, _CRED_TYPE_GENERIC, 0):
            return
        error = ctypes.get_last_error()
        if error == _ERROR_NOT_FOUND:
            return
        raise _windows_error("delete", error)


__all__ = [
    "CREDENTIAL_TARGETS",
    "CredentialStore",
    "CredentialStoreError",
    "WindowsCredentialStore",
]
