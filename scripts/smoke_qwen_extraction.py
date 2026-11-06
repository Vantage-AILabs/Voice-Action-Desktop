
import json
import sys
from pathlib import Path

from src.nlu.qwen_backend import TransformersQwenBackend
from src.nlu.qwen_extractor import QwenExtractor


ROOT = Path(__file__).resolve().parents[1]


def main():
    model_name = "Qwen/Qwen3-0.6B"

    backend = TransformersQwenBackend(model_name)
    extractor = QwenExtractor(
        backend,
        ROOT / "configs/nlu/desktop_labels.json",
    )

    examples = [
        "Open Chrome",
        "Copy notes.txt to Archive",
        "Do not move notes.txt",
    ]

    for text in examples:
        print("\nINPUT:", text)

        try:
            messages = extractor.build_messages(text)
            raw_output = backend.generate(messages)
            
            print("RAW QWEN OUTPUT:")
            print(repr(raw_output))
            
            result = extractor.parse_output(text, raw_output)
            print(json.dumps(result, indent=2))
            
            
        except ValueError as error:
            print("INVALID EXTRACTION:", error)

    print("\nQWEN INFERENCE SMOKE: COMPLETED")
    print("Review predictions manually; this is not a benchmark.")


if __name__ == "__main__":
    main()
