"""Windows native handles: pin ancestors, deny source writes, no-replace rename.

This backend is Windows-only. The portable policy tests never imply Windows QA.
"""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
import ctypes as C
from ctypes import wintypes as W
import hashlib
import os
from pathlib import Path
from .workspace import SafetyError


def kernel():
    if os.name != 'nt':
        raise OSError('Real execution requires Windows')
    k = C.WinDLL('kernel32', use_last_error=True)
    k.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
    k.CreateFileW.restype = W.HANDLE
    k.CloseHandle.argtypes = [W.HANDLE]
    k.GetFileInformationByHandle.argtypes = [W.HANDLE, C.c_void_p]
    k.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.c_void_p]
    k.WriteFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.c_void_p]
    k.SetFilePointerEx.argtypes = [W.HANDLE, C.c_longlong, C.c_void_p, W.DWORD]
    k.FlushFileBuffers.argtypes = [W.HANDLE]
    k.SetFileInformationByHandle.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    return k


class Info(C.Structure):
    _fields_ = [('attrs', W.DWORD), ('created', W.FILETIME), ('accessed', W.FILETIME),
                ('written', W.FILETIME), ('volume', W.DWORD), ('size_high', W.DWORD),
                ('size_low', W.DWORD), ('links', W.DWORD), ('index_high', W.DWORD), ('index_low', W.DWORD)]


@contextmanager
def handle(path, *, directory=False, create=False, writable=False, rename=False):
    k = kernel()
    access = 0x80 if directory else 0x80000000  # attributes or generic read
    if writable:
        access |= 0x40000000
    if rename:
        access |= 0x10000  # DELETE access, for rename on this handle only
    # Directories allow reads/writes, deny delete so ancestors cannot be swapped.
    # Files deny writers and delete/rename for the lifetime of this handle.
    share = 3 if directory else 1
    flags = 0x00200000 | (0x02000000 if directory else 0)  # OPEN_REPARSE_POINT
    h = k.CreateFileW(str(path), access, share, None, 1 if create else 3, flags, None)
    if h == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        info = Info()
        if not k.GetFileInformationByHandle(h, C.byref(info)):
            raise C.WinError(C.get_last_error())
        if info.attrs & 0x400 or (not directory and (info.attrs & 0x10 or info.links != 1)):
            raise SafetyError('Reparse point, directory or multiply linked file')
        yield h
    finally:
        k.CloseHandle(h)


@contextmanager
def pinned_parents(paths):
    """Lock each ancestor top-down before opening its child; reject reparse points."""
    with ExitStack() as stack:
        parents = {p for path in paths if path for p in Path(path).parents}
        for p in sorted(parents, key=lambda p: (len(p.parts), str(p))):
            stack.enter_context(handle(p, directory=True))
        yield


def read_chunks(h):
    k = kernel()
    buffer = C.create_string_buffer(1024*1024)
    count = W.DWORD()
    while True:
        if not k.ReadFile(h, buffer, len(buffer), C.byref(count), None):
            raise C.WinError(C.get_last_error())
        if not count.value:
            break
        yield buffer.raw[:count.value]


def hash_handle(h):
    digest = hashlib.sha256()
    for block in read_chunks(h):
        digest.update(block)
    return digest.hexdigest()


def rename_handle(h, target):
    # FileRenameInfo, no replace. Windows performs one same-volume rename.
    class Rename(C.Structure):
        _fields_ = [('replace', W.BOOLEAN), ('root', W.HANDLE), ('length', W.DWORD),
                    ('name', W.WCHAR * (len(str(target).encode('utf-16-le')) // 2 + 1))]
    value = Rename()
    value.replace = False
    value.root = None
    value.length = len(str(target).encode('utf-16-le'))
    encoded = str(target).encode('utf-16-le')
    C.memmove(C.addressof(value) + Rename.name.offset, encoded, len(encoded))
    if not kernel().SetFileInformationByHandle(h, 3, C.byref(value), C.sizeof(value)):
        raise C.WinError(C.get_last_error())


class WindowsFiles:
    guard = staticmethod(pinned_parents)

    def perform(self, plan):
        source, target = plan.source, plan.target
        if plan.intent == 'CREATE_FOLDER':
            target.mkdir(exist_ok=False)
            return
        # Retain one source handle through the check and operation. Windows
        # denies writes, replacement and deletion while this handle is live.
        with handle(source, rename=plan.intent != 'COPY_FILE') as src:
            info = Info()
            if not kernel().GetFileInformationByHandle(src, C.byref(info)):
                raise C.WinError(C.get_last_error())
            file_id = (info.index_high << 32) | info.index_low
            if file_id != plan.source_identity[1] or hash_handle(src) != plan.source_identity[-1]:
                raise SafetyError('Source changed since preview')
            if not kernel().SetFilePointerEx(src, 0, None, 0):
                raise C.WinError(C.get_last_error())
            if plan.intent in {'MOVE_FILE', 'RENAME_FILE'}:
                rename_handle(src, target)
                return
            # CREATE_NEW refuses collisions, including concurrently created files.
            with handle(target, create=True, writable=True) as dst:
                written_hash = hashlib.sha256()
                for block in read_chunks(src):
                    count = W.DWORD()
                    if not kernel().WriteFile(dst, block, len(block), C.byref(count), None) or count.value != len(block):
                        raise OSError('Incomplete write; inspect destination before retrying')
                    written_hash.update(block)
                if not kernel().FlushFileBuffers(dst):
                    raise C.WinError(C.get_last_error())
                if written_hash.hexdigest() != plan.source_identity[-1]:
                    raise SafetyError('Source changed; destination requires manual inspection')
