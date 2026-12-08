"""Attach Verifier V3.3 to ACTUAL repository modules without changing them.

Run from the repository root, with the V3.3 package alongside/on PYTHONPATH.
No Windows commands are called. Qwen is optional, never loaded by default.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--registry', required=True, help='JSON registry (demo snapshot only)')
    parser.add_argument('--base-verifier-dir', required=True)
    parser.add_argument('--v31-overlay', required=True)
    parser.add_argument('--v31-calibration', required=True)
    parser.add_argument('--input-text', default='Open Notepad')
    parser.add_argument('--request-id', default='research-v33-0001')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--qwen-adapter-dir', default=None, help='Optional, needs CUDA and Qwen base model')
    parser.add_argument('--virtual-inventory-json', default=None,
                        help='Optional synthetic inventory; never OS evidence')
    parser.add_argument('--output-json', default=None)
    args = parser.parse_args()
    project_root = Path(args.project_root).expanduser().resolve()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from src.resolver.er_runtime import Registry, Resolver
    from src.nlu.unified_runtime import UnifiedNLURuntime
    from src.integration.dry_run import DesktopDryRun
    from src.integration.v33 import DualHeadResearchScorer, VirtualInventory, ResearchPipelineV33

    registry = Registry.load_json(args.registry)
    resolver = Resolver(registry)
    virtual_inventory = None
    if args.virtual_inventory_json:
        payload = json.loads(Path(args.virtual_inventory_json).read_text(encoding='utf-8'))
        if set(payload) != {'workspace_version','existing_entity_ids'}:
            raise ValueError('Virtual inventory has invalid schema')
        virtual_inventory = VirtualInventory.for_test(payload['workspace_version'],payload['existing_entity_ids'])
    if args.qwen_adapter_dir:
        from src.nlu.model_backends import Qwen4BQLoRABackend
        backend = Qwen4BQLoRABackend(args.qwen_adapter_dir)
    else:
        # No parser backend -> fail-closed output, not fabricated Qwen predictions.
        backend = None
    nlu = UnifiedNLURuntime(resolver=resolver, qwen=backend)
    scorer = DualHeadResearchScorer.from_release(
        checkpoint_dir=args.base_verifier_dir,
        overlay_path=args.v31_overlay,
        calibration_path=args.v31_calibration,
        registry=registry, virtual_inventory=virtual_inventory, device=args.device,
        expected_base_sha256='531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e',
        expected_overlay_sha256='7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0')
    dry = DesktopDryRun(nlu=nlu, verifier=scorer)
    result = ResearchPipelineV33(dry, scorer).run_text(args.input_text, request_id=args.request_id)
    # Never use the stored research route for executor authorization.
    assert result['execution_authorized'] is False
    if result.get('research_v33'):
        assert result['research_v33']['execution_authorized'] is False
    dest = Path(args.output_json) if args.output_json else None
    if dest:
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))


if __name__ == '__main__':
    main()
