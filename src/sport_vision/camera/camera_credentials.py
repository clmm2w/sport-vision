"""Store camera passwords in the current user's Windows Credential Manager."""

import ctypes
from ctypes import wintypes
import hashlib
import os


DEFAULT_CAMERA = "@sport-vision-default"


def _target(host, port, username):
    endpoint = f"{host.strip().lower()}:{int(port)}\n{username}"
    return "sport-vision/camera/" + hashlib.sha256(endpoint.encode("utf-8")).hexdigest()


def _api():
    if os.name != "nt":
        raise OSError("摄像头密码保存功能需要 Windows 凭据管理器。")

    class Credential(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    api = ctypes.WinDLL("advapi32", use_last_error=True)
    api.CredWriteW.argtypes = [ctypes.POINTER(Credential), wintypes.DWORD]
    api.CredReadW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.POINTER(Credential)),
    ]
    api.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    for name in ("CredWriteW", "CredReadW", "CredDeleteW"):
        getattr(api, name).restype = wintypes.BOOL
    api.CredFree.argtypes = [ctypes.c_void_p]
    api.CredFree.restype = None
    return api, Credential


def load_camera_password(host, port=554, username="admin"):
    if os.name != "nt" or not host:
        return ""
    try:
        target = _target(host, port, username)
    except (TypeError, ValueError):
        return ""
    api, credential_type = _api()
    result = ctypes.POINTER(credential_type)()
    if not api.CredReadW(target, 1, 0, ctypes.byref(result)):
        code = ctypes.get_last_error()
        if code == 1168:  # ERROR_NOT_FOUND
            return ""
        raise OSError(code, "无法读取已保存的摄像头密码。")
    try:
        data = result.contents
        return ctypes.string_at(data.CredentialBlob, data.CredentialBlobSize).decode("utf-16-le")
    finally:
        api.CredFree(result)


def save_camera_password(host, password, port=554, username="admin"):
    if not host or not username or not password:
        raise ValueError("请填写摄像头地址、用户名和密码。")
    api, credential_type = _api()
    encoded = password.encode("utf-16-le")
    blob = (ctypes.c_ubyte * len(encoded)).from_buffer_copy(encoded)
    credential = credential_type()
    credential.Type = 1  # CRED_TYPE_GENERIC
    credential.TargetName = _target(host, port, username)
    credential.Comment = "体育视觉网络摄像头密码"
    credential.CredentialBlobSize = len(encoded)
    credential.CredentialBlob = blob
    credential.Persist = 2  # CRED_PERSIST_LOCAL_MACHINE: this user on this computer.
    credential.UserName = username
    try:
        if not api.CredWriteW(ctypes.byref(credential), 0):
            raise OSError(ctypes.get_last_error(), "无法保存摄像头密码。")
    finally:
        ctypes.memset(blob, 0, len(encoded))


def load_prefill_password(host, port=554, username="admin"):
    """Prefer a device-specific password, then this account's shared default."""
    if not host or not host.strip():
        return ""
    return load_camera_password(host, port, username) or load_camera_password(
        DEFAULT_CAMERA, port, username
    )


def save_default_camera_password(password, port=554, username="admin"):
    save_camera_password(DEFAULT_CAMERA, password, port, username)


def delete_camera_password(host, port=554, username="admin"):
    api, _ = _api()
    if not api.CredDeleteW(_target(host, port, username), 1, 0):
        code = ctypes.get_last_error()
        if code != 1168:
            raise OSError(code, "无法删除已保存的摄像头密码。")
