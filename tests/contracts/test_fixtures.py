from src.shared.contracts import (
    ASRResult,
    SlotSpan,
    ParseResult,
    ActionArguments,
    Ambiguity,
    ActionProposal,
    VerifierResult,
    DecisionResult,
    ExecutionResult,
)

#Whole Pipline Contract Classes Test

def test_complete_copy_flow_fixture():
    asr = ASRResult(
        schema_version="0.1",
        request_id="r001",
        recognized_text="Copy report.pdf to Archive",
        status="ok",
        asr_producer="whisper-large-v3-turbo",
        audio_duration_s=2.4,
        avg_logprob=-0.18,
        no_speech_prob=0.01,
        critical_word_confidence=None,
    )

    parse = ParseResult(
        schema_version="0.1",
        request_id="r001",
        recognized_text=asr.recognized_text,
        intent="COPY_FILE",
        intent_probabilities={
            "COPY_FILE": 0.94,
            "MOVE_FILE": 0.04,
            "RENAME_FILE": 0.02,
        },
        slot_spans=[
            SlotSpan(
                slot_type="SOURCE",
                start=5,
                end=15,
                value="report.pdf",
                confidence=0.96,
            ),
            SlotSpan(
                slot_type="DESTINATION",
                start=19,
                end=26,
                value="Archive",
                confidence=0.91,
            ),
        ],
        missing_fields=[],
        parser_producer="distilbert-desktop-v001",
        status="ok",
    )

    proposal = ActionProposal(
        schema_version="0.1",
        request_id="r001",
        workspace_version="workspace-v001",
        intent="COPY_FILE",
        arguments=ActionArguments(
            source_id="file_12",
            destination_id="folder_04",
        ),
        resolution_status="complete",
    )

    verifier = VerifierResult(
        request_id="r001",
        proposal_fingerprint="proposal-abc123",
        feature_schema_version="0.1",
        producer_config_ids={
            "asr": "whisper-turbo-v001",
            "parser": "distilbert-v001",
            "resolver": "lexical-v001",
        },
        q_sem=0.93,
        q_task=0.86,
        task_head_validated=True,
        model_id="verifier-v001",
        calibration_id="calibration-v001",
        status="ok",
    )

    decision = DecisionResult(
        request_id="r001",
        proposal_fingerprint="proposal-abc123",
        route="accept",
        reason_code="accepted",
        requires_confirmation=True,
        policy_version="policy-v001",
    )

    execution = ExecutionResult(
        request_id="r001",
        execution_id="exec-001",
        proposal_fingerprint="proposal-abc123",
        status="succeeded",
        operation="COPY_FILE",
        affected_ids=["file_12", "folder_04"],
        verified_postconditions={
            "destination_exists": True,
            "content_matches": True,
        },
        index_version="workspace-v002",
    )

    assert asr.status == "ok"
    assert parse.intent == "COPY_FILE"
    assert parse.slot_spans[0].value == "report.pdf"
    assert proposal.arguments.source_id == "file_12"
    assert proposal.arguments.destination_id == "folder_04"
    assert verifier.q_sem == 0.93
    assert decision.route == "accept"
    assert decision.requires_confirmation is True
    assert execution.status == "succeeded"
    
#Missing Feild Test
    
def test_missing_destination_fixture():
    proposal = ActionProposal(
        schema_version="0.1",
        request_id="r002",
        workspace_version="workspace-v001",
        intent="COPY_FILE",
        arguments=ActionArguments(
            source_id="file_12",
            destination_id=None,
        ),
        resolution_status="missing_fields",
        missing_fields=["destination_id"],
    )

    assert proposal.resolution_status == "missing_fields"
    assert "destination_id" in proposal.missing_fields
    assert proposal.arguments.destination_id is None
    
#Ambiguous Entity Test

def test_ambiguous_source_fixture():
    proposal = ActionProposal(
        schema_version="0.1",
        request_id="r003",
        workspace_version="workspace-v001",
        intent="MOVE_FILE",
        arguments=ActionArguments(
            source_id=None,
            destination_id="folder_04",
        ),
        resolution_status="ambiguous",
        ambiguities=[
            Ambiguity(
                field="source_id",
                candidate_ids=["file_12", "file_31"],
            )
        ],
    )

    assert proposal.resolution_status == "ambiguous"
    assert proposal.ambiguities[0].field == "source_id"
    assert len(proposal.ambiguities[0].candidate_ids) == 2

