"""Safe CLI smoke: parse text, resolve demo registry, never execute an action."""
import argparse
import json
from pathlib import Path
from src.nlu.unified_runtime import UnifiedNLURuntime
from src.nlu.model_backends import Qwen4BQLoRABackend, DistilBERTT36Backend


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--text', required=True)
    p.add_argument('--request-id', default='manual-smoke-001')
    p.add_argument('--qwen-adapter-dir', type=Path)
    p.add_argument('--t36-release-dir', type=Path)
    p.add_argument('--registry', type=Path, default=Path('configs/nlu/entity_resolution/registry.json'))
    a = p.parse_args()
    qwen = None
    distil = None
    # Bootstrapping may fail on a machine without GPU, so permit T36 CPU fallback.
    boot_errors = []
    if a.qwen_adapter_dir:
        try:
            qwen = Qwen4BQLoRABackend(a.qwen_adapter_dir)
        except Exception as exc:
            boot_errors.append({'backend': 'qwen_4b_qlora', 'error_type': type(exc).__name__})
    if a.t36_release_dir:
        try:
            distil = DistilBERTT36Backend(a.t36_release_dir)
        except Exception as exc:
            boot_errors.append({'backend': 'distilbert_t36', 'error_type': type(exc).__name__})
    runtime = UnifiedNLURuntime.from_registry(a.registry, qwen=qwen, distilbert=distil)
    result = runtime.run(a.text, request_id=a.request_id)
    result['backend_load_errors'] = boot_errors
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()