"""V3 Stage-1 local model fingerprint manifest; no inference or OS actions.

Reads the user's saved local desktop model specs. Writes only artifact basename,
relative filename, SHA-256 and size; never exports private absolute paths,
audio or workspace approvals. A model is not considered fully pinned when its
weights are absent. Qwen base shards are hashed only with --full-qwen-base.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

MODEL_REQUIRED = {
    "qwen": ("adapter_config.json", "adapter_model.safetensors"),
    "distilbert": ("portable_inference.py", "model/model.pt"),
    "verifier": ("model.safetensors", "encoder_config/config.json"),
    "whisper": ("model.bin", "config.json"),
}

def digest_file(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}

def lock_models(config: dict, *, full_qwen_base=False) -> dict:
    result = {
        "schema_version": "v3-stage1-model-lock-1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "local_desktop_config_redacted",
        "nlu_default": "qwen_only",
        "models": {},
    }
    specs = config.get("models", {})
    if not isinstance(specs, dict):
        specs = {}
    for component, required in MODEL_REQUIRED.items():
        spec = specs.get(component) or {}
        if not isinstance(spec, dict):
            spec = {}
        root = Path(spec.get("path") or "")
        configured = bool(spec.get("path")) and root.is_dir()
        entry = {"configured": configured, "required_files_present": False,
                 "device": spec.get("device") if spec.get("device") in ("cpu", "cuda") else None,
                 "files": {}, "missing": []}
        for relative in required:
            path = root / relative
            if not configured or not path.is_file():
                entry["missing"].append(relative)
            else:
                entry["files"][relative] = digest_file(path)
        entry["required_files_present"] = not entry["missing"]
        if component == "verifier":
            for kind in ("overlay", "calibration"):
                filename = spec.get(kind)
                if isinstance(filename, str) and filename and Path(filename).is_file():
                    entry["files"][kind] = digest_file(Path(filename))
                else:
                    entry["missing"].append(kind)
            entry["required_files_present"] = not entry["missing"]
        if component == "qwen":
            base = Path(spec.get("base_path") or "")
            base_ok = bool(spec.get("base_path")) and base.is_dir()
            entry["base_model_dir_present"] = base_ok
            entry["base_weights_fully_hashed"] = bool(full_qwen_base and base_ok)
            if base_ok:
                for relative in ("config.json", "model.safetensors.index.json"):
                    p = base / relative
                    if p.is_file():
                        entry["files"]["base/" + relative] = digest_file(p)
                if full_qwen_base:
                    shards = sorted(base.glob("*.safetensors"))
                    if not shards:
                        entry["base_weights_fully_hashed"] = False
                    for file in shards:
                        entry["files"]["base/" + file.name] = digest_file(file)
            else:
                entry["missing"].append("base_path")
            entry["required_files_present"] = not entry["missing"]
        result["models"][component] = entry
    return result

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    home = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VoiceActionAssistant"
    p.add_argument("--config", type=Path, default=home / "desktop-config.json")
    p.add_argument("--out", type=Path, default=Path("artifacts/local/v3/stage1/model_lock.json"))
    p.add_argument("--full-qwen-base", action="store_true",
                   help="Hash every Qwen base safetensors shard (may require several minutes)")
    args = p.parse_args(argv)
    if not args.config.is_file():
        p.error("Saved desktop model selections not found; load/save models in Model Lab first.")
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("Config is not an object")
    except (ValueError, OSError) as exc:
        p.error("Local config cannot be parsed: " + type(exc).__name__)
    manifest = lock_models(config, full_qwen_base=args.full_qwen_base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("V3 model lock (no inference):")
    for name, entry in manifest["models"].items():
        print(name + ": " + ("required files found" if entry["required_files_present"] else "MISSING FILES")
              + "; SHA-256 files=" + str(len(entry["files"])))
    print("Local redacted manifest written to " + str(args.out))
    print("Do not confuse these file hashes with a verified model inference run.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
