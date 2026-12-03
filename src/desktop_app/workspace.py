"""Approved local workspace inventory. Never follow links or reparse points."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import stat
from contextlib import nullcontext
from src.resolver.er_runtime import Registry, validate_new_name


class SafetyError(ValueError):
    pass


def safe_name(name):
    if not validate_new_name(name) or any(ord(c) == 127 for c in name):
        raise SafetyError('Unsafe Windows name')
    # Windows also reserves superscript COM/LPT device names.
    if name.split('.')[0].upper() in {p+n for p in ('COM', 'LPT') for n in '¹²³'}:
        raise SafetyError('Reserved Windows device name')
    return name


def no_links(path: Path):
    """Inspect lexical ancestors before resolving. Reject Windows reparse points."""
    for p in [*reversed(path.parents), path]:
        if p.exists() or p.is_symlink():
            s = p.lstat()
            if stat.S_ISLNK(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
                raise SafetyError('Links, junctions and reparse points are not allowed')


def approved_root(value):
    p = Path(value)
    if not p.is_absolute() or '..' in p.parts or str(p).startswith(('\\\\', '//')):
        raise SafetyError('Choose an absolute local folder')
    no_links(p)
    p = p.resolve(strict=True)
    if p == Path(p.anchor) or not p.is_dir():
        raise SafetyError('Choose a specific workspace folder, not a whole drive')
    # Avoid approving OS/application directories even if selected accidentally.
    if os.name == 'nt':
        for key in ('WINDIR', 'ProgramFiles', 'ProgramFiles(x86)', 'ProgramData'):
            blocked = os.environ.get(key)
            if blocked and (p == Path(blocked) or p.is_relative_to(Path(blocked))):
                raise SafetyError('System/application folders cannot be workspaces')
    return p


def checked_path(value, roots, *, exists=True):
    p = Path(value)
    if not p.is_absolute() or '..' in p.parts or str(p).startswith(('\\\\', '//')):
        raise SafetyError('Unsafe or non-local path')
    # Validate all components with Windows rules even on non-Windows tests.
    for component in p.parts[1:]:
        safe_name(component)
    no_links(p)
    resolved = p.resolve(strict=exists)
    if not any(resolved.is_relative_to(root) for root in roots):
        raise SafetyError('Path is outside approved roots')
    return resolved


def mutation_target(workspace, intent, args, source):
    if intent == 'RENAME_FILE':
        folder = source.parent
    else:
        folder = workspace.entity_path(args['destination_id'], 'folder')
    name = args.get('new_name')
    return checked_path(folder / (safe_name(name) if name is not None else source.name),
                        workspace.roots, exists=False)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(path, *, content=False):
    s = path.stat()
    result = [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]
    if content:
        if not path.is_file() or s.st_nlink != 1:
            raise SafetyError('Only regular files with one link are supported')
        result.append(digest(path))
    return result


def guarded_walk(root, roots):
    """Enumerate a checked directory while its Windows ancestors are pinned."""
    if os.name == 'nt':
        from .windows_io import pinned_parents
        guard = pinned_parents([root/'_enumeration_anchor_'])
    else:
        guard = nullcontext()
    with guard:
        checked_path(root, roots)
        dirs, files = [], []
        with os.scandir(root) as entries:
            for entry in entries:
                try:
                    p = checked_path(Path(entry.path), roots)
                    if entry.is_dir(follow_symlinks=False):
                        dirs.append(p.name)
                    elif entry.is_file(follow_symlinks=False):
                        files.append(p.name)
                except (ValueError, OSError):
                    continue
        yield root, sorted(dirs), sorted(files)
        for directory in sorted(dirs):
            yield from guarded_walk(root/directory, roots)


class Workspace:
    def __init__(self, roots, app_registry, *, limit=10000):
        self.roots = tuple(approved_root(p) for p in roots)
        self.app_registry = app_registry
        records = list(app_registry.get('entities', []))
        seen = set()
        self.truncated = False
        for root in self.roots:
            for current, dirs, files in guarded_walk(root, self.roots):
                dirs[:] = sorted(d for d in dirs if self._eligible(Path(current)/d))
                for p in [Path(current), *(Path(current)/f for f in sorted(files))]:
                    if str(p) in seen or not self._eligible(p):
                        continue
                    if len(seen) >= limit:
                        self.truncated = True
                        break
                    seen.add(str(p))
                    records.append({'entity_id': 'fs_'+hashlib.sha256(str(p).encode()).hexdigest()[:24],
                                    'entity_type': 'folder' if p.is_dir() else 'file',
                                    'name': p.name, 'aliases': [str(p), str(p.relative_to(root))] if p != root else [str(p)],
                                    'canonical_location': str(p), 'active': True})
                if self.truncated:
                    break
            if self.truncated:
                break
        if not records:
            raise SafetyError('Approve at least one app or a nonempty workspace')
        canonical = json.dumps({'roots': list(map(str, self.roots)), 'records': records}, sort_keys=True)
        self.registry = Registry(records, 'desktop-'+hashlib.sha256(canonical.encode()).hexdigest()[:24])

    def _eligible(self, p):
        try:
            checked_path(p, self.roots)
            return p.is_file() or p.is_dir()
        except (ValueError, OSError):
            return False

    def entity_path(self, eid, kind):
        record = self.registry.by_id.get(eid)
        if not record or record['entity_type'] != kind:
            raise SafetyError('Missing or wrong entity type')
        p = checked_path(record['canonical_location'], self.roots)
        if (kind == 'folder' and not p.is_dir()) or (kind == 'file' and not p.is_file()):
            raise SafetyError('Entity changed type')
        return p
