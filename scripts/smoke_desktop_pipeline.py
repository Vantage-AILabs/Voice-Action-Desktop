"""Run observational desktop pipeline: text fixture OR saved Control750 ASR JSON.

Does not open applications, read user workspace files, or mutate the desktop.
Run at repository root: python -m scripts.smoke_desktop_pipeline --text "Open Chrome"
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from src.integration.dry_run import DesktopDryRun
from src.nlu.model_backends import DistilBERTT36Backend, Qwen4BQLoRABackend
from src.nlu.unified_runtime import UnifiedNLURuntime
from src.shared.contracts import ASRResult

ROLE_BLEND_SHA256 = "531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--asr-json", type=Path,
                        help="Saved scripts.asr.control750_runtime result.json")
    parser.add_argument("--request-id", default="integration-manual-001")
    parser.add_argument("--registry", type=Path,
                        default=Path("configs/nlu/entity_resolution/registry.json"))
    parser.add_argument("--t36-release-dir", type=Path)
    parser.add_argument("--qwen-adapter-dir", type=Path)
    parser.add_argument("--verifier-release-dir", type=Path)
    parser.add_argument("--verifier-sha256", default=ROLE_BLEND_SHA256)
    parser.add_argument("--dialogue-preview", action="store_true",
                        help="Show non-executing dialogue route (requires no calibration guesswork)")
    parser.add_argument(
        "--windows-preflight", action="store_true",
        help="Read-only check: approved app ID must still exist in current Windows Get-StartApps",
    )
    args = parser.parse_args()

    errors = []
    qwen = distil = verifier = None
    if args.qwen_adapter_dir:
        try:
            qwen = Qwen4BQLoRABackend(args.qwen_adapter_dir)
        except Exception as exc:
            errors.append({"component": "qwen", "error_type": type(exc).__name__})
    if args.t36_release_dir:
        try:
            distil = DistilBERTT36Backend(args.t36_release_dir)
        except Exception as exc:
            errors.append({"component": "t36", "error_type": type(exc).__name__})
    if args.verifier_release_dir:
        try:
            from src.verifier.runtime import SemanticRuntime
            verifier = SemanticRuntime(args.verifier_release_dir, args.verifier_sha256)
        except Exception as exc:
            errors.append({"component": "verifier", "error_type": type(exc).__name__})

    nlu = UnifiedNLURuntime.from_registry(args.registry, qwen=qwen, distilbert=distil)
    pipeline = DesktopDryRun(nlu, verifier=verifier)
    if args.asr_json:
        document = json.loads(args.asr_json.read_text(encoding="utf-8"))
        payload = document.get("asr_result", document)
        asr = ASRResult(**payload)
        result = pipeline.run_asr(asr)
    else:
        result = pipeline.run_text(args.text, request_id=args.request_id)

    if args.windows_preflight:
        from src.integration.windows_apps import discover_start_apps, load_registry
        from src.integration.windows_preflight import check_open_app_preflight
        try:
            installed = discover_start_apps()
            local_registry = load_registry(args.registry)
            result["windows_app_preflight"] = check_open_app_preflight(
                result.get("action_proposal"), local_registry, installed,
            )
        except Exception as exc:
            result["windows_app_preflight"] = {
                "status": "blocked",
                "reason_code": "windows_inventory_unavailable",
                "error_type": type(exc).__name__,
                "execution_authorized": False,
            }

    if args.dialogue_preview:
        from src.integration.decision_engine import assess_dialogue
        try:
            current_registry = json.loads(args.registry.read_text(encoding="utf-8"))
            result["dialogue_decision"] = assess_dialogue(
                result, registry=current_registry,
            ).to_dict()
        except Exception as exc:
            result["dialogue_decision"] = {
                "route": "blocked", "reason_code": "dialogue_preview_unavailable",
                "error_type": type(exc).__name__, "execution_authorized": False,
            }

    # This script NEVER transfers a preflight pass into policy authorization.
    result["execution_authorized"] = False
    result["backend_load_errors"] = errors
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
