"""G4 state-aware entity suggestions: approved workspace only, no fuzzy OS actions."""
from __future__ import annotations

import pytest

from src.desktop_app.service import DesktopService
from src.desktop_app.workspace import Workspace
from src.desktop_app.contextual_candidates import contextual_candidates
from src.desktop_app.clarification import complete_proposal
from src.integration.dialogue_manager import DialogueManager
from src.integration.windows_apps import build_registry


class Parser:
    def __init__(self, slots):
        self.slots = slots

    def predict(self, text):
        return {'intent': 'COPY_FILE', 'slots': self.slots}


class Models:
    def __init__(self, parser):
        self.loaded = {'qwen': parser, 'verifier': object()}

    def scorer(self, registry):
        class NoUnresolvedScoring:
            def __init__(self, bound_registry):
                self.registry = bound_registry

            def score(self, *args, **kwargs):
                raise AssertionError('Incomplete proposal must not be scored')
        return NoUnresolvedScoring(registry)


def setup_service(tmp_path, *, source='loca', target='dist', qsource='loka', qtarget='dist'):
    root = tmp_path / 'approved'
    root.mkdir()
    (root / source).write_text('contextual file')
    (root / target).mkdir()
    svc = DesktopService(Models(Parser([
        {'role': 'SOURCE', 'value': qsource},
        {'role': 'DESTINATION', 'value': qtarget},
    ])), {'roots': [str(root)], 'apps': build_registry([])})
    return root, svc


def test_loka_proposes_real_loca_but_never_auto_selects_or_copies(tmp_path):
    root, svc = setup_service(tmp_path)
    first = svc.prepare(text='copy file loka to dist')
    assert first['observation']['asr_result']['recognized_text'] == 'copy file loka to dist'
    assert first['observation']['nlu_result']['nlu']['slots'][0]['value'] == 'loka'
    assert first['observation']['action_proposal']['resolution_status'] == 'missing_fields'
    assert first['review'] is None
    assert first['dialogue']['status'] == 'awaiting_reply'
    assert first['dialogue']['field'] == 'source_id'
    assert first['dialogue']['reason_code'] == 'contextual_approximate_candidates_require_selection'
    assert any(c['name'] == 'loca' for c in first['candidates'])
    assert all(c['entity_id'].startswith('fs_') for c in first['candidates'])
    assert first['trace']['execution']['status'] == 'awaiting_clarification'
    assert svc.executor is None
    assert not (root / 'dist' / 'loca').exists()

    option = next(c['number'] for c in first['candidates'] if c['name'] == 'loca')
    answer = svc.answer_clarification('option ' + {
        1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}[option])
    assert answer['status'] == 'review_ready'
    assert answer['clarified_proposal']['arguments']['source_id'] == next(
        c['entity_id'] for c in first['candidates'] if c['name'] == 'loca')
    assert answer['verification']['q_task'] is None
    assert answer['trace']['verifier']['state'] == 'not_scored_after_clarification'
    assert answer['review']['phrase'].startswith('CONFIRM ')
    assert answer['read_only_os_snapshot']['status'] == 'snapshot_passed'
    assert not (root / 'dist' / 'loca').exists()
    assert svc.execute(answer['review']['token'], 'yes')['status'] == 'blocked'
    assert not (root / 'dist' / 'loca').exists()


def test_nonexistent_or_unapproved_candidate_is_never_invented(tmp_path):
    root, svc = setup_service(tmp_path, source='budget.txt')
    first = svc.prepare(text='copy file loka to dist')
    assert first['review'] is None
    assert first['dialogue']['reason_code'] == 'required_field_unresolved'
    assert first['candidates'] == []
    assert first['dialogue']['field'] == 'source_id'


def test_two_contextual_corrections_require_two_choices_and_new_preview(tmp_path):
    root, svc = setup_service(tmp_path, qtarget='dast')
    first = svc.prepare(text='copy file loka to dast')
    assert first['review'] is None
    assert first['dialogue']['field'] == 'source_id'
    assert first['candidates'][0]['name'] == 'loca'
    second = svc.answer_clarification('option one')
    assert second['status'] == 'awaiting_reply'
    assert second['review'] is None
    assert second['dialogue']['field'] == 'destination_id'
    assert second['candidates'][0]['name'] == 'dist'
    assert svc.executor is None
    third = svc.answer_clarification('option one')
    assert third['status'] == 'review_ready'
    assert third['clarified_proposal']['resolution_status'] == 'complete'
    assert third['review'] is not None
    assert third['verification']['q_task'] is None
    assert not (root / 'dist' / 'loca').exists()


def test_contextual_candidate_wrong_option_never_becomes_answer(tmp_path):
    root, svc = setup_service(tmp_path)
    first = svc.prepare(text='copy file loka to dist')
    assert len(first['candidates']) == 1
    retry = svc.answer_clarification('option five')
    assert retry['status'] == 'awaiting_reply'
    fail = svc.answer_clarification('option five')
    assert fail['status'] == 'cancelled'
    assert svc.executor is None
    assert not (root / 'dist' / 'loca').exists()


def test_direct_injected_selection_still_rejected(tmp_path):
    root, _ = setup_service(tmp_path)
    workspace = Workspace([str(root)], build_registry([]))
    source = next(x for x in workspace.registry.records if x['entity_type'] == 'file')
    proposal = {'schema_version': '0.1', 'request_id': 'request',
                'workspace_version': workspace.registry.workspace_version,
                'intent': 'COPY_FILE',
                'arguments': {'app_id': None, 'source_id': None,
                              'destination_id': None, 'new_name': None, 'query': None},
                'resolution_status': 'missing_fields',
                'missing_fields': ['source_id', 'destination_id'], 'ambiguities': []}
    with pytest.raises(ValueError, match='selection_not_grounded'):
        complete_proposal(workspace, proposal, 'source_id',
                          selected_entity_id=source['entity_id'], allow_partial=True)


def test_stale_workspace_cannot_revalidate_contextual_choice(tmp_path):
    root, svc = setup_service(tmp_path)
    assert svc.prepare(text='copy file loka to dist')['candidates'][0]['name'] == 'loca'
    (root / 'unrelated_new.txt').write_text('registry changed')
    result = svc.answer_clarification('option one')
    assert result['status'] == 'blocked'
    assert result['reason'] == 'stale_or_mismatched_dialogue'
    assert svc.executor is None


def test_parser_omitting_source_mention_does_not_suggest_a_random_file(tmp_path):
    root = tmp_path / 'approved'
    root.mkdir()
    (root / 'loca').write_text('original')
    (root / 'dist').mkdir()
    svc = DesktopService(Models(Parser([{'role':'DESTINATION','value':'dist'}])),
                         {'roots': [str(root)], 'apps': build_registry([])})
    first = svc.prepare(text='copy into dist')
    assert first['dialogue']['field'] == 'source_id'
    assert first['candidates'] == []


def test_compare_mode_has_no_contextual_exec_dialogue(tmp_path):
    root, svc = setup_service(tmp_path)
    svc.config['nlu_mode'] = 'compare_no_execute'
    out = svc.prepare(text='copy file loka to dist')
    assert out['review'] is None
    assert out.get('dialogue') is None
    assert svc.executor is None


def test_contextual_candidates_refuse_nonexistent_field_without_guessing(tmp_path):
    root, svc = setup_service(tmp_path)
    # The function is a read-only ranking aid, never a free-form search API.
    original = svc.prepare(text='copy file loka to dist')
    workspace = Workspace([str(root)], build_registry([]))
    assert contextual_candidates(workspace, original['observation'], 'not_a_field') == ()
    assert contextual_candidates(workspace, original['observation'], 'destination_id') == ()


def test_approved_workspace_excludes_external_file_even_if_name_matches(tmp_path):
    root, svc = setup_service(tmp_path, source='budget.txt')
    outside = tmp_path / 'elsewhere'
    outside.mkdir()
    (outside / 'loca').write_text('not approved')
    first = svc.prepare(text='copy file loka to dist')
    assert first['candidates'] == []
    assert first['review'] is None
    assert not (root / 'dist' / 'loca').exists()


def test_spoken_loka_suggests_real_loca_txt_using_filename_stem(tmp_path):
    root, svc = setup_service(tmp_path, source='loca.txt')
    first = svc.prepare(text='copy file loka to dist')
    assert first['observation']['nlu_result']['nlu']['slots'][0]['value'] == 'loka'
    assert first['observation']['action_proposal']['arguments']['source_id'] is None
    assert first['dialogue']['field'] == 'source_id'
    assert first['dialogue']['reason_code'] == 'contextual_approximate_candidates_require_selection'
    assert [c['name'] for c in first['candidates']] == ['loca.txt']
    assert first['review'] is None
    assert svc.executor is None
    assert not (root / 'dist' / 'loca.txt').exists()
    answer = svc.answer_clarification('option one')
    assert answer['status'] == 'review_ready'
    assert answer['review']['phrase'].startswith('CONFIRM ')
    assert answer['read_only_os_snapshot']['status'] == 'snapshot_passed'
    assert answer['trace']['resolver']['clarification_source'] == 'explicit_user_answer'
    assert not (root / 'dist' / 'loca.txt').exists()
    assert svc.execute(answer['review']['token'], 'yes')['status'] == 'blocked'
    assert not (root / 'dist' / 'loca.txt').exists()


def test_two_real_dist_folders_then_auto_suggest_loca_txt(tmp_path):
    # Reproduces the exact 2026-11-18 microphone trace: two exact dist
    # destinations + missing 'loka' source + actual approved 'loca.txt'.
    root, svc = setup_service(tmp_path, source='loca.txt')
    (root / 'other').mkdir()
    (root / 'other' / 'dist').mkdir()
    first = svc.prepare(text='copy file loka to dist')
    assert first['dialogue']['field'] == 'destination_id'
    assert len(first['candidates']) == 2
    assert [c['name'] for c in first['candidates']] == ['dist', 'dist']
    assert first['review'] is None
    second = svc.answer_clarification('option one')
    assert second['status'] == 'awaiting_reply'
    assert second['dialogue']['field'] == 'source_id'
    assert second['dialogue']['reason_code'] == 'contextual_approximate_candidates_require_selection'
    assert [c['name'] for c in second['candidates']] == ['loca.txt']
    assert svc.executor is None
    third = svc.answer_clarification('option one')
    assert third['status'] == 'review_ready'
    assert third['clarified_proposal']['resolution_status'] == 'complete'
    assert third['review']['phrase'].startswith('CONFIRM ')
    assert not (root / 'dist' / 'loca.txt').exists()
    assert not (root / 'other' / 'dist' / 'loca.txt').exists()


def test_second_question_has_fresh_three_minute_window(tmp_path):
    root, svc = setup_service(tmp_path, source='loca.txt')
    (root / 'other').mkdir()
    (root / 'other' / 'dist').mkdir()
    now = [0.0]
    svc.dialogue = DialogueManager(
        ttl_seconds=180, max_attempts=2, clock=lambda: now[0])
    first = svc.prepare(text='copy file loka to dist')
    assert first['dialogue']['field'] == 'destination_id'
    now[0] = 130.0  # still inside first question's bounded window
    second = svc.answer_clarification('option one')
    assert second['status'] == 'awaiting_reply'
    assert second['dialogue']['field'] == 'source_id'
    assert second['candidates'][0]['name'] == 'loca.txt'
    now[0] = 290.0  # 160 seconds into second question, 290 since original
    third = svc.answer_clarification('option one')
    assert third['status'] == 'review_ready'
    assert third['review']['phrase'].startswith('CONFIRM ')
    assert not (root / 'dist' / 'loca.txt').exists()


def test_three_minute_expiry_still_fails_closed(tmp_path):
    root, svc = setup_service(tmp_path, source='loca.txt')
    now = [0.0]
    svc.dialogue = DialogueManager(
        ttl_seconds=180, max_attempts=2, clock=lambda: now[0])
    first = svc.prepare(text='copy file loka to dist')
    assert first['dialogue']['field'] == 'source_id'
    now[0] = 181.0
    outcome = svc.answer_clarification('option one')
    assert outcome['status'] == 'expired'
    assert outcome['reason'] == 'dialogue_timeout'
    assert outcome['review'] is None
    assert svc.executor is None


def test_two_same_stem_files_remain_separate_user_choices(tmp_path):
    root, svc = setup_service(tmp_path, source='loca.txt')
    (root / 'loca.pdf').write_text('different contents')
    first = svc.prepare(text='copy file loka to dist')
    assert first['dialogue']['field'] == 'source_id'
    assert {c['name'] for c in first['candidates']} == {'loca.txt', 'loca.pdf'}
    assert first['review'] is None
    assert svc.executor is None


def test_move_with_missing_source_slot_offers_ten_relevant_names_and_accepts_spoken_choice(tmp_path):
    root = tmp_path / "approved"
    root.mkdir()
    (root / "inbox").mkdir()
    (root / "Reports").mkdir()
    (root / "Reports" / "random.mp4").write_text("unrelated")
    for index in range(12):
        (root / f"report {index}.txt").write_text("a report")

    class MoveParser:
        def predict(self, text):
            return {"intent": "MOVE_FILE", "slots": [{"role": "DESTINATION", "value": "inbox"}]}

    service = DesktopService(Models(MoveParser()), {"roots": [str(root)], "apps": build_registry([])})
    response = service.prepare(text="Move file report to inbox")
    choices = response["candidates"]
    assert len(choices) == 10
    assert all(row["name"].startswith("report ") for row in choices)
    assert response["review"] is None
    revised = service.answer_clarification("Option ten.")
    assert revised["review"]["target"].endswith(choices[9]["name"])
    assert not any((root / "inbox").iterdir())
