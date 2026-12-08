"""Single-use, expiring, state-bound execution review. No model score authorizes I/O."""
from __future__ import annotations
from contextlib import nullcontext, ExitStack
from dataclasses import dataclass, asdict
from difflib import SequenceMatcher
import os
from pathlib import Path
import secrets
import time
from src.integration.dry_run import _adapt_proposal
from src.policy.rules import decide, proposal_fingerprint
from src.executor.windows_open_app import prepare_manual_open_app, launch_confirmed_manual_app
from src.integration.windows_apps import discover_start_apps
from .workspace import SafetyError, checked_path, identity, digest, guarded_walk, mutation_target
from .windows_io import WindowsFiles, handle
from .app_verification import verify_app
from src.resolver.er_runtime import normalize


@dataclass(frozen=True)
class Review:
    token: str
    request_id: str
    fingerprint: str
    intent: str
    source: Path | None
    target: Path | None
    source_identity: tuple
    parent_identity: tuple
    query: str | None
    app_name: str | None
    app_id: str | None
    expires: float
    phrase: str

    def preview(self):
        result = asdict(self)
        for field in ('source', 'target'):
            result[field] = str(result[field]) if result[field] else None
        result['warning'] = 'Review exact targets. Verifier scores are research diagnostics only.'
        return result


class ConfirmedExecutor:
    def __init__(self, workspace, *, files=None, inventory=discover_start_apps, clock=time.monotonic):
        self.workspace = workspace
        self.files = files or WindowsFiles()
        self.inventory = inventory
        self.clock = clock
        self._pending = {}

    def cancel_all(self):
        self._pending.clear()

    def prepare(self, proposal, *, allow_copy_move_new_name=False):
        self.cancel_all()
        p = _adapt_proposal(proposal)
        fp = proposal_fingerprint(p)
        decision = decide(p, current_workspace_version=self.workspace.registry.workspace_version,
                          checked_fingerprint=fp,
                          allow_copy_move_new_name=allow_copy_move_new_name)
        if decision.route != 'accept':
            raise SafetyError(decision.reason_code + ': clarify or repeat the request')
        a = proposal['arguments']
        source = target = app_name = app_id = None
        si = pi = ()
        if p.intent == 'OPEN_APP':
            entity = self.workspace.registry.by_id.get(a['app_id'])
            if not entity or entity['entity_type'] != 'app':
                raise SafetyError('App is not approved')
            app_name, app_id = entity['name'], entity['windows_app_id']
            plan = prepare_manual_open_app(app_name, self.workspace.app_registry, self.inventory(),
                                           approved_app_id=app_id)
            if plan['status'] != 'ready_for_manual_confirmation':
                raise SafetyError(plan['reason_code'])
        elif p.intent == 'FIND_FILE':
            query = a['query']
            if len(query) > 255 or not normalize(query).strip() or any(c in query for c in '\\/:*?\x00'):
                raise SafetyError('Search requires a plain filename fragment')
        else:
            if a['source_id']:
                source = self.workspace.entity_path(a['source_id'], 'file')
                if source.stat().st_size > 512*1024*1024:
                    raise SafetyError('This release limits mutations to 512 MiB files')
                with self.files.guard([source]) if os.name == 'nt' else nullcontext():
                    checked_path(source, self.workspace.roots)
                    with handle(source) if os.name == 'nt' else nullcontext():
                        si = tuple(identity(source, content=True))
            target = mutation_target(self.workspace, p.intent, a, source)
            if target.exists() or target.is_symlink():
                raise SafetyError('Destination already exists; overwrites are forbidden')
            if source and source.stat().st_dev != target.parent.stat().st_dev and p.intent == 'MOVE_FILE':
                raise SafetyError('Cross-volume moves are unsupported; use copy and inspect manually')
            pi = tuple(identity(target.parent))
        token = secrets.token_hex(16)
        review = Review(token, p.request_id, fp, p.intent, source, target, si, pi,
                        a['query'], app_name, app_id, self.clock()+120,
                        'CONFIRM '+token[:8].upper())
        self._pending[token] = review
        return review

    def execute(self, token, typed_confirmation, *, automatic_search=False, automatic_open=False):
        # Consume BEFORE validation or OS I/O: failures and duplicates cannot replay.
        plan = self._pending.pop(token, None)
        if plan is None:
            return {'status': 'blocked', 'reason': 'Unknown, cancelled or consumed review'}
        if automatic_open:
            authorized = plan.intent == 'OPEN_APP' and not automatic_search
        elif automatic_search:
            authorized = plan.intent == 'FIND_FILE'
        else:
            authorized = typed_confirmation == plan.phrase
        if not authorized or self.clock() >= plan.expires:
            return {'status': 'blocked', 'reason': 'Confirmation mismatch or expired review'}
        try:
            if plan.intent == 'OPEN_APP':
                current = prepare_manual_open_app(plan.app_name, self.workspace.app_registry, self.inventory(),
                                                  approved_app_id=plan.app_id)
                if current.get('windows_app_id') != plan.app_id:
                    raise SafetyError('App inventory changed')
                result = launch_confirmed_manual_app(current, current.get('confirmation_phrase'))
                # Explorer accepting a launch is NOT proof the requested app opened.
                if result['status'] == 'launch_requested':
                    try:
                        checks = verify_app(plan.app_id)
                    except OSError:
                        checks = {'requested_app_window_visible': False}
                    result['verified_postconditions'] = checks
                    result['status'] = 'success' if all(checks.values()) else 'unverified'
                    result['reason_code'] = 'visible_approved_app' if result['status'] == 'success' else 'window_not_verified'
                    result['reason'] = ('Approved application window observed' if result['status'] == 'success'
                                        else 'Launch submitted, but target window identity could not be verified. Check the desktop.')
                return result
            if plan.intent == 'FIND_FILE':
                return self._search(plan.query)
            with self.files.guard([plan.source, plan.target]):
                self._recheck(plan)
                self.files.perform(plan)
                verified = self._postconditions(plan)
            return {'status': 'success' if all(verified.values()) else 'failed',
                    'operation': plan.intent, 'verified_postconditions': verified,
                    'target': str(plan.target)}
        except (OSError, ValueError) as exc:
            return {'status': 'failed', 'operation': plan.intent,
                    'reason': str(exc), 'target': str(plan.target) if plan.target else None,
                    'warning': 'Inspect source and destination before retrying; partial output may remain.'}

    def _recheck(self, p):
        checked_path(p.target, self.workspace.roots, exists=False)
        if p.target.exists() or p.target.is_symlink():
            raise SafetyError('Destination appeared after preview')
        if tuple(identity(p.target.parent)) != p.parent_identity:
            raise SafetyError('Destination folder changed since preview')
        if p.source:
            checked_path(p.source, self.workspace.roots)
            # Native backend hashes the retained no-reparse source handle; do
            # not read through a pathname between recheck and handle acquisition.
            actual = tuple(identity(p.source, content=os.name != 'nt'))
            expected = p.source_identity if os.name != 'nt' else p.source_identity[:4]
            if actual != expected:
                raise SafetyError('Source changed since preview')

    def _postconditions(self, p):
        with ExitStack() as locks:
            if os.name == 'nt':
                locks.enter_context(handle(p.target, directory=p.intent == 'CREATE_FOLDER'))
                if p.intent == 'COPY_FILE':
                    locks.enter_context(handle(p.source))
            return self._verify_paths(p)

    def _verify_paths(self, p):
        checked_path(p.target, self.workspace.roots)
        if p.intent == 'CREATE_FOLDER':
            return {'folder_exists': p.target.is_dir()}
        checks = {'destination_is_file': p.target.is_file(),
                  'content_matches_preview': digest(p.target) == p.source_identity[-1]}
        if p.intent in {'MOVE_FILE', 'RENAME_FILE'}:
            checks['source_absent'] = not p.source.exists()
        else:
            checks['source_unchanged'] = tuple(identity(p.source, content=True)) == p.source_identity
        return checks

    def _search(self, query):
        query = normalize(query).strip()
        ranked = {}
        visited = 0
        truncated = False
        for root in self.workspace.roots:
            for current, dirs, files in guarded_walk(root, self.workspace.roots):
                dirs[:] = [d for d in dirs if self.workspace._eligible(Path(current) / d)]
                visited += 1 + len(files)
                if visited > 10000:
                    truncated = True
                    break
                for name in files:
                    filename = normalize(name)
                    stem = normalize(Path(name).stem)
                    if query == filename:
                        rank = (0, 0, 'exact')
                    elif query == stem:
                        rank = (1, 0, 'stem')
                    elif query in filename:
                        rank = (2, 0, 'partial')
                    else:
                        if len(query) < 3:
                            continue
                        comparable = filename if '.' in query else stem
                        similarity = SequenceMatcher(None, query, comparable).ratio()
                        if similarity < 0.72:
                            continue
                        rank = (3, -similarity, 'fuzzy')
                    ranked[Path(current) / name] = rank
            if truncated:
                break
        results = []
        for path, rank in sorted(ranked.items(), key=lambda pair: (pair[1], str(pair[0]).casefold())):
            try:
                with self.files.guard([path]) if os.name == "nt" else nullcontext():
                    if checked_path(path, self.workspace.roots) != path or not path.is_file():
                        continue
            except (OSError, SafetyError):
                continue
            if len(results) == 100:
                truncated = True
                break
            results.append({'path': str(path), 'name': path.name, 'match': rank[-1]})
        return {'status': 'success', 'operation': 'FIND_FILE',
                'matches': [item['path'] for item in results if item['match'] != 'fuzzy'],
                'suggestions': [item for item in results if item['match'] == 'fuzzy'],
                'truncated': truncated,
                'verified_postconditions': {'results_checked_inside_approved_roots': True}}
