"""Detect and validate the optional CUDA runtime without downloading anything."""
from importlib import import_module
import os
from pathlib import Path
import re
import shutil
import subprocess


class QwenRuntimeError(RuntimeError):
    def __init__(self, category, detail):
        self.category = category
        super().__init__(detail)


def nvidia_diagnostics():
    path = shutil.which("nvidia-smi")
    fallback = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe"
    if not path and os.name == "nt" and fallback.is_file():
        path = str(fallback)
    result = {"gpu_detected": False, "driver_cuda": None}
    if path:
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            summary = subprocess.run([path], capture_output=True, text=True, errors="replace",
                                     timeout=4, check=True, creationflags=flags)
            match = re.search(r"\bCUDA\s+(?:UMD\s+)?Version\s*:\s*(\d+(?:\.\d+)+)",
                              summary.stdout, flags=re.IGNORECASE)
            result["driver_cuda"] = match.group(1) if match else None
            devices = subprocess.run([path, "-L"], capture_output=True, text=True, errors="replace",
                                     timeout=4, check=True, creationflags=flags)
            result["gpu_detected"] = bool(re.search(r"(?m)^GPU \d+:", devices.stdout))
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def require_qwen_cuda():
    try:
        torch = import_module("torch")
        cuda = torch.version.cuda
        ready = bool(cuda and torch.cuda.is_available())
    except (ImportError, OSError, RuntimeError) as exc:
        raise QwenRuntimeError("incompatible_runtime", f"PyTorch CUDA initialization failed: {exc}") from exc
    if not ready:
        if nvidia_diagnostics()["gpu_detected"]:
            detail = "The CUDA runtime cannot use the detected NVIDIA GPU." if cuda else (
                "CPU-only PyTorch is installed. Restart Voice Action after verifying the Full edition and NVIDIA runtime.")
            raise QwenRuntimeError("incompatible_runtime", detail)
        raise QwenRuntimeError("unavailable_hardware", "Qwen requires an accessible NVIDIA CUDA GPU.")
    if torch.cuda.get_device_capability(0) < (6, 0):
        raise QwenRuntimeError("unavailable_hardware", "This NVIDIA GPU lacks the required NF4 capability.")
    try:
        torch.zeros(1, device="cuda:0", dtype=torch.float16).add_(1)
        torch.cuda.synchronize(0)
        import_module("bitsandbytes")
    except (ImportError, OSError, RuntimeError) as exc:
        raise QwenRuntimeError("incompatible_runtime", f"Qwen CUDA/FP16 dependencies could not run: {exc}") from exc
