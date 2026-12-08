"""Conservative observation of visible packaged-app windows after launch.

Unpackaged apps without a queryable AUMID remain unverified; a successful
Explorer process launch is never reported as proof of the requested app.
"""
import ctypes as C
from ctypes import wintypes as W
import os
import time


def visible_app_windows():
    if os.name != 'nt':
        return {}
    k = C.WinDLL('kernel32', use_last_error=True)
    u = C.WinDLL('user32', use_last_error=True)
    k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    k.OpenProcess.restype = W.HANDLE
    k.CloseHandle.argtypes = [W.HANDLE]
    k.GetApplicationUserModelId.argtypes = [W.HANDLE, C.POINTER(W.UINT), W.LPWSTR]
    u.IsWindowVisible.argtypes = [W.HWND]
    u.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
    callback_type = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    u.EnumWindows.argtypes = [callback_type, W.LPARAM]
    u.EnumChildWindows.argtypes = [W.HWND, callback_type, W.LPARAM]
    found, seen = {}, {}

    def inspect(hwnd, top_window):
        pid = W.DWORD()
        u.GetWindowThreadProcessId(hwnd, C.byref(pid))
        if pid.value not in seen:
            seen[pid.value] = None
            process = k.OpenProcess(0x1000, False, pid.value)
            if not process:
                return
            try:
                size = W.UINT()
                if k.GetApplicationUserModelId(process, C.byref(size), None) != 122 or not 0 < size.value <= 2048:
                    return
                buffer = C.create_unicode_buffer(size.value)
                if k.GetApplicationUserModelId(process, C.byref(size), buffer) == 0:
                    seen[pid.value] = buffer.value
            finally:
                k.CloseHandle(process)
        if seen[pid.value]:
            found.setdefault(top_window, set()).add(seen[pid.value])

    @callback_type
    def child(hwnd, top_window):
        if u.IsWindowVisible(hwnd):
            inspect(hwnd, top_window)
        return True

    @callback_type
    def top(hwnd, _):
        if u.IsWindowVisible(hwnd):
            inspect(hwnd, hwnd)
            u.EnumChildWindows(hwnd, child, hwnd)
        return True

    if not u.EnumWindows(top, 0):
        raise C.WinError(C.get_last_error())
    return found


def visible_app_ids():
    return set().union(*visible_app_windows().values())


def verify_app(app_id, *, timeout=4):
    deadline = time.monotonic()+timeout
    while True:
        if app_id in visible_app_ids():
            return {'requested_app_window_visible': True, 'app_identity_matches_approved_id': True}
        if time.monotonic() >= deadline:
            return {'requested_app_window_visible': False, 'app_identity_matches_approved_id': False}
        time.sleep(.2)
