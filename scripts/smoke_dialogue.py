"""Offline dialogue simulation: SYNTHETIC calibration, no model/OS calls.

Run: python -m scripts.smoke_dialogue
"""
from hashlib import sha256
import json

from src.integration.decision_engine import CalibratedBand, assess_dialogue
from src.integration.dialogue_manager import DialogueManager


def main():
    registry = {
        "workspace_version": "synthetic-demo-v1",
        "entities": [
            {"entity_type": "app", "entity_id": "app_chrome",
             "name": "Google Chrome", "active": True},
        ],
    }
    proposal = {
        "schema_version": "0.1", "request_id": "simulated-command-001",
        "workspace_version": registry["workspace_version"], "intent": "OPEN_APP",
        "resolution_status": "complete", "missing_fields": [], "ambiguities": [],
        "arguments": {"app_id": "app_chrome", "source_id": None,
                      "destination_id": None, "new_name": None, "query": None},
    }
    fingerprint = sha256(json.dumps(proposal, sort_keys=True,
                                   separators=(",", ":")).encode()).hexdigest()
    output = {
        "request_id": proposal["request_id"], "action_proposal": proposal,
        "asr_result": {"recognized_text": "Open Chrome", "status": "ok"},
        "decision": {"proposal_fingerprint": fingerprint,
                     "reason_code": "hard_checks_required", "route": "reject"},
        "windows_app_preflight": {"status": "passed", "execution_authorized": False},
        "verifier_state": "calibrated",
        "verifier_result": {
            "request_id": proposal["request_id"],
            "proposal_fingerprint": fingerprint, "status": "calibrated",
            "calibration_id": "SYNTHETIC-NOT-FOR-EXECUTION",
        },
    }
    print("SIMULATION ONLY. No real calibration or OS execution.")
    for band in ("high", "uncertain", "low"):
        signal = CalibratedBand(
            proposal["request_id"], fingerprint,
            "SYNTHETIC-NOT-FOR-EXECUTION", band, validated=True,
        )
        decision = assess_dialogue(
            output, registry=registry, calibrated_band=signal,
        )
        print(f"{band.upper()} => {decision.route}: "
              f"{decision.question or decision.reason_code}")
        if decision.route == "confirm":
            manager = DialogueManager()
            manager.begin(decision)
            reply = manager.reply(
                "Yes", request_id=decision.request_id,
                proposal_fingerprint=decision.proposal_fingerprint,
                current_workspace_version=decision.workspace_version,
            )
            print("VOICE YES =>", json.dumps(reply.to_dict()))
    blocked = assess_dialogue(
        {**output, "verifier_state": "uncalibrated"}, registry=registry,
    )
    print("NO CALIBRATION =>", blocked.route, blocked.reason_code)
    print("All routes keep execution_authorized=False.")


if __name__ == "__main__":
    main()
