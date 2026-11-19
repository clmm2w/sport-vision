"""按 DXGI 适配器序号选择独立显卡，与 DirectML 的 device_id 对应。"""

import ctypes
from ctypes import wintypes
import sys
from uuid import UUID


class _AdapterDescription(ctypes.Structure):
    _fields_ = [
        ("Description", wintypes.WCHAR * 128),
        ("VendorId", wintypes.UINT),
        ("DeviceId", wintypes.UINT),
        ("SubSysId", wintypes.UINT),
        ("Revision", wintypes.UINT),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("LuidLow", wintypes.DWORD),
        ("LuidHigh", wintypes.LONG),
        ("Flags", wintypes.UINT),
    ]


def _method(pointer, slot, result, *arguments):
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *arguments)(table[slot])


def list_adapters() -> list[dict]:
    if sys.platform != "win32":
        return []
    factory = ctypes.c_void_p()
    interface = (ctypes.c_ubyte * 16).from_buffer_copy(
        UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    )
    create = ctypes.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    create.restype = ctypes.c_long
    if create(interface, ctypes.byref(factory)) < 0:
        raise RuntimeError("无法枚举显卡，请检查显示驱动。")
    adapters = []
    try:
        enum = _method(factory, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
        for index in range(16):
            adapter = ctypes.c_void_p()
            if enum(factory, index, ctypes.byref(adapter)) < 0:
                break
            try:
                desc = _AdapterDescription()
                if (
                    _method(adapter, 10, ctypes.c_long, ctypes.POINTER(_AdapterDescription))(
                        adapter, ctypes.byref(desc)
                    )
                    >= 0
                    and not desc.Flags & 2
                ):
                    adapters.append(
                        dict(
                            id=index,
                            name=desc.Description,
                            vendor=desc.VendorId,
                            memory=desc.DedicatedVideoMemory,
                        )
                    )
            finally:
                _method(adapter, 2, wintypes.ULONG)(adapter)
    finally:
        _method(factory, 2, wintypes.ULONG)(factory)
    return adapters


def preferred_adapter(adapters: list[dict] | None = None) -> dict:
    adapters = list_adapters() if adapters is None else adapters
    if not adapters:
        raise RuntimeError("没有找到可用的图形适配器。")
    return max(adapters, key=lambda row: (row["memory"], row["vendor"] == 0x10DE))
