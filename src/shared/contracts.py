from dataclasses import dataclass, field
from typing import Optional


# Barbod ASR -> Amir NLU Contract Classes


# Stores the ASR output: recognized text, status, producer info, and ASR confidence evidence.
@dataclass
class ASRResult:
    schema_version: str
    request_id: str

    recognized_text: str
    status: str

    asr_producer: str
    audio_duration_s: float

    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    critical_word_confidence: Optional[float] = None


# Represents one detected slot and its exact position inside the recognized text.
@dataclass
class SlotSpan:
    slot_type: str
    start: int
    end: int
    value: str
    confidence: Optional[float] = None


# Stores the NLU result: predicted intent, detected slots, missing fields, and parser information.
@dataclass
class ParseResult:
    schema_version: str
    request_id: str

    recognized_text: str

    intent: Optional[str]
    intent_probabilities: dict[str, float]

    slot_spans: list[SlotSpan] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)

    parser_producer: str = ""
    status: str = "ok"


# Amir NLU + Resolver -> Mansoureh Verifier + Hard Checks Contract Classes


# Stores multiple possible entity IDs when the resolver cannot select one unique target.
@dataclass
class Ambiguity:
    field: str
    candidate_ids: list[str] = field(default_factory=list)

# Stores all action arguments in the same structure used by the JSON Schema.
@dataclass
class ActionArguments:
    app_id: Optional[str] = None
    source_id: Optional[str] = None
    destination_id: Optional[str] = None
    new_name: Optional[str] = None
    query: Optional[str] = None
    
# Stores the resolved action proposed by NLU + Resolver before verification and execution.
@dataclass
class ActionProposal:
    schema_version: str
    request_id: str
    workspace_version: str

    intent: str
    arguments: ActionArguments

    resolution_status: str = "complete"

    missing_fields: list[str] = field(default_factory=list)
    ambiguities: list[Ambiguity] = field(default_factory=list)

    
# Mansoureh Verifier + Policy Contracts Classes
    
# Stores the verifier scores and metadata for one ActionProposal.
@dataclass
class VerifierResult:
    request_id: str
    proposal_fingerprint: str

    feature_schema_version: str
    producer_config_ids: dict[str, str]

    semantic_logit: Optional[float] = None
    task_logit: Optional[float] = None

    q_sem: Optional[float] = None
    q_task: Optional[float] = None

    task_head_validated: bool = False

    missing_mask: list[bool] = field(default_factory=list)

    model_id: str = ""
    calibration_id: str = ""
    status: str = "ok"


# Stores the final routing decision after hard checks and verifier policy.
@dataclass
class DecisionResult:
    request_id: str
    proposal_fingerprint: str

    route: str
    reason_code: str

    clarification_field: Optional[str] = None
    candidate_options: list[str] = field(default_factory=list)

    requires_confirmation: bool = False

    policy_version: str = ""

#Execution Result Contract Classes

# Stores the final result of the actual desktop action after execution and verification.
@dataclass
class ExecutionResult:
    request_id: str
    execution_id: str
    proposal_fingerprint: str

    status: str
    operation: str

    affected_ids: list[str] = field(default_factory=list)

    verified_postconditions: dict[str, bool] = field(default_factory=dict)

    error_code: Optional[str] = None

    start_time: Optional[str] = None
    end_time: Optional[str] = None

    index_version: str = ""