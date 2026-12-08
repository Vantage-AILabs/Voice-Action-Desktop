"""V2 dialogue and argument grounding; real disposable workspaces, fake models."""
from pathlib import Path

import pytest

from src.desktop_app.service import DesktopService
from src.desktop_app.clarification import complete_proposal
from src.desktop_app.workspace import Workspace
from src.integration.windows_apps import build_registry


class Parser:
    def __init__(self, intent, slots):
        self.intent, self.slots = intent, slots
        self.calls = 0

    def predict(self, text):
        self.calls += 1
        return {'intent': self.intent, 'slots': self.slots}


class StubVerifier:
    def __init__(self, registry):
        self.registry = registry
    def score(self, *args, **kwargs):
        raise AssertionError('Unresolved proposal must not request verifier score')


class Models:
    def __init__(self, parser):
        self.loaded = {'qwen': parser, 'verifier': object()}
    def scorer(self, registry):
        return StubVerifier(registry)


def service_for(tmp_path, parser):
    root = tmp_path / 'approved'
    root.mkdir()
    conf = {'roots': [str(root)], 'apps': build_registry([])}
    return root, DesktopService(Models(parser), conf)


def test_missing_destination_requests_explicit_folder_and_prepares_only(tmp_path):
    parser = Parser('COPY_FILE', [{'role': 'SOURCE', 'value': 'a.txt'}])
    root, service = service_for(tmp_path, parser)
    (root / 'a.txt').write_text('data', encoding='utf-8')
    (root / 'dest').mkdir()
    first = service.prepare(text='copy a.txt')
    assert first['review'] is None
    assert first['dialogue']['status'] == 'awaiting_reply'
    assert first['dialogue']['field'] == 'destination_id'
    assert first['trace']['execution']['status'] == 'awaiting_clarification'
    assert service.execute('fake', 'fake')['status'] == 'blocked'
    answer = service.answer_clarification('dest')
    assert answer['status'] == 'review_ready'
    assert answer['review']['token']
    assert answer['clarified_proposal']['arguments']['destination_id']
    assert answer['trace']['verifier']['q_task'] is None
    assert answer['trace']['verifier']['state'] == 'not_scored_after_clarification'
    assert not (root / 'dest' / 'a.txt').exists()
    assert service.execute(answer['review']['token'], 'yes')['status'] == 'blocked'
    assert not (root / 'dest' / 'a.txt').exists()


def test_ambiguous_source_requires_bounded_selection_and_new_preflight(tmp_path):
    parser = Parser('COPY_FILE', [
        {'role': 'SOURCE', 'value': 'report.pdf'},
        {'role': 'DESTINATION', 'value': 'dest'}])
    root, service = service_for(tmp_path, parser)
    (root / 'north').mkdir()
    (root / 'south').mkdir()
    (root / 'north' / 'report.pdf').write_text('north')
    (root / 'south' / 'report.pdf').write_text('south')
    (root / 'dest').mkdir()
    first = service.prepare(text='copy report.pdf to dest')
    assert first['review'] is None
    assert first['dialogue']['field'] == 'source_id'
    assert len(first['candidates']) == 2
    assert first['dialogue']['status'] == 'awaiting_reply'
    assert all(c['number'] in {1, 2} for c in first['candidates'])
    answer = service.answer_clarification('option two')
    assert answer['status'] == 'review_ready'
    assert answer['review']['token']
    assert answer['trace']['resolver']['clarification_source'] == 'explicit_user_answer'
    assert answer['clarified_proposal']['arguments']['source_id'] == first['candidates'][1]['entity_id']
    assert not (root / 'dest' / 'report.pdf').exists()


def test_workspace_change_blocks_old_dialogue(tmp_path):
    parser = Parser('COPY_FILE', [{'role': 'SOURCE', 'value': 'a.txt'}])
    root, service = service_for(tmp_path, parser)
    (root / 'a.txt').write_text('data')
    (root / 'dest').mkdir()
    first = service.prepare(text='copy a.txt')
    assert first['dialogue']['status'] == 'awaiting_reply'
    (root / 'new_file.txt').write_text('changed workspace')
    answer = service.answer_clarification('dest')
    assert answer['status'] == 'blocked'
    assert answer['reason'] == 'stale_or_mismatched_dialogue'
    assert service.executor is None


def test_cancel_prevents_late_answer(tmp_path):
    parser = Parser('COPY_FILE', [{'role': 'SOURCE', 'value': 'a.txt'}])
    root, service = service_for(tmp_path, parser)
    (root / 'a.txt').write_text('data')
    (root / 'dest').mkdir()
    assert service.prepare(text='copy a.txt')['dialogue']['status'] == 'awaiting_reply'
    service.cancel()
    assert service.answer_clarification('dest')['status'] == 'blocked'


def test_create_folder_without_spoken_destination_is_clarified(tmp_path):
    parser = Parser('CREATE_FOLDER', [{'role': 'NEW_NAME', 'value': 'Reports'}])
    root, service = service_for(tmp_path, parser)
    (root / 'dest').mkdir()
    first = service.prepare(text='create folder Reports')
    assert first['dialogue']['field'] == 'destination_id'
    assert first['review'] is None
    out = service.answer_clarification('dest')
    assert out['status'] == 'review_ready'
    assert out['clarified_proposal']['arguments']['new_name'] == 'Reports'
    assert not (root / 'dest' / 'Reports').exists()


def test_failed_exact_answer_does_not_guess_by_fuzziness(tmp_path):
    parser = Parser('COPY_FILE', [{'role': 'SOURCE', 'value': 'a.txt'}])
    root, service = service_for(tmp_path, parser)
    (root / 'a.txt').write_text('data')
    (root / 'destination').mkdir()
    first = service.prepare(text='copy a.txt')
    assert first['review'] is None
    out = service.answer_clarification('destinatoin')  # misspelled
    assert out['status'] == 'blocked'
    assert out['reason'] == 'answer_must_identify_one_approved_entity'
    assert service.executor is None


def test_ambiguous_selection_requires_bound_candidate(tmp_path):
    parser = Parser('COPY_FILE', [
        {'role': 'SOURCE', 'value': 'report.pdf'},
        {'role': 'DESTINATION', 'value': 'dest'}])
    root, service = service_for(tmp_path, parser)
    for label in ('a', 'b'):
        (root / label).mkdir()
        (root / label / 'report.pdf').write_text(label)
    (root / 'dest').mkdir()
    first = service.prepare(text='copy report.pdf to dest')
    assert len(first['candidates']) == 2
    response = service.answer_clarification('option five')
    assert response['status'] == 'awaiting_reply'
    second = service.answer_clarification('option five')
    assert second['status'] == 'cancelled'
    assert service.executor is None


def test_bound_completion_rejects_injected_entity(tmp_path):
    root, service = service_for(tmp_path, Parser('COPY_FILE', []))
    (root / 'dest').mkdir()
    (root / 'a.txt').write_text('data')
    workspace = Workspace([str(root)], build_registry([]))
    proposal = {'schema_version': '0.1', 'request_id': 'r',
                'workspace_version': workspace.registry.workspace_version,
                'intent': 'COPY_FILE',
                'arguments': {'app_id': None, 'source_id': None,
                              'destination_id': None, 'new_name': None, 'query': None},
                'resolution_status': 'ambiguous', 'missing_fields': ['destination_id'],
                'ambiguities': [{'field': 'source_id', 'candidate_ids': [
                    next(x['entity_id'] for x in workspace.registry.records
                         if x['entity_type'] == 'file')]}]}
    with pytest.raises(ValueError, match='selection_not_grounded'):
        complete_proposal(workspace, proposal, 'source_id',
                          selected_entity_id='attacker_forged_id')


def test_two_missing_fields_can_be_clarified_in_order_without_execution(tmp_path):
    parser = Parser('COPY_FILE', [])
    root, service = service_for(tmp_path, parser)
    (root / 'a.txt').write_text('source')
    (root / 'dest').mkdir()
    first = service.prepare(text='copy the file into the folder')
    assert first['review'] is None
    assert first['dialogue']['field'] == 'source_id'

    second = service.answer_clarification('a.txt')
    assert second['status'] == 'awaiting_reply'
    assert second['review'] is None
    assert second['dialogue']['field'] == 'destination_id'
    assert second['trace']['resolver']['status'] == 'missing_fields'
    assert second['trace']['resolver']['arguments']['source_id'] is not None
    assert service.executor is None

    final = service.answer_clarification('dest')
    assert final['status'] == 'review_ready'
    assert final['review']['token']
    assert final['clarified_proposal']['resolution_status'] == 'complete'
    assert final['clarified_proposal']['arguments']['source_id']
    assert final['clarified_proposal']['arguments']['destination_id']
    assert final['trace']['verifier']['q_task'] is None
    assert not (root / 'dest' / 'a.txt').exists()


def test_copy_missing_destination_accepts_clicked_id_and_distinguishes_duplicate_names(tmp_path):
    parser = Parser('COPY_FILE', [{'role': 'SOURCE', 'value': 'notes.txt'}])
    root, service = service_for(tmp_path, parser)
    (root / 'notes.txt').write_text('notes')
    for group in ('east', 'west'):
        (root / group / 'Reports').mkdir(parents=True)

    response = service.prepare(text='Copy notes.txt')
    choices = [row for row in response['candidates'] if row['name'] == 'Reports']
    assert {row['detail'] for row in choices} == {str(root / group / 'Reports') for group in ('east', 'west')}
    retry = service.answer_clarification('Reports')
    assert retry['dialogue']['status'] == 'awaiting_reply'
    response = service.answer_clarification(selected_entity_id=choices[1]['entity_id'])
    assert Path(response['review']['target']) == Path(choices[1]['detail']) / 'notes.txt'
    assert not Path(response['review']['target']).exists()


def test_create_folder_missing_name_then_implicit_destination(tmp_path):
    root, service = service_for(tmp_path, Parser('CREATE_FOLDER', []))
    destination = root / 'Reports'
    destination.mkdir()

    response = service.prepare(text='create a folder')
    assert response['dialogue']['field'] == 'new_name'
    response = service.answer_clarification('Archive')
    assert response['dialogue']['field'] == 'destination_id'
    response = service.answer_clarification(str(destination))
    assert response['review']['target'] == str(destination / 'Archive')
