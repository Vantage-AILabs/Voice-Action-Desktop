"""Use the Qwen pack interpreter with the separately owned CPU application."""
from pathlib import Path
import sys

pack = Path(__file__).resolve().parent
product = pack.parent / "Product"


def main():
    if not (product / "cpu-payload-manifest.json").is_file():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "Install Voice Action Desktop 1.0.4 R2 first.", "Voice Action", 0x10)
        return 1
    sys.path.insert(0, str(product))
    from src.desktop_app.entrypoint import main as desktop_main
    return desktop_main(qwen_models_root=pack / "models")


if __name__ == "__main__":
    raise SystemExit(main())
