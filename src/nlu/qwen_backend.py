
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer


SUPPORTED_MODELS = {
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-4B-Instruct-2507",
}


class TransformersQwenBackend:
    def __init__(self, model_name, device=None):
        if model_name not in SUPPORTED_MODELS:
            raise ValueError("Unsupported Qwen model.")

        self.model_name = model_name
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
        ).to(self.device)

        self.model.eval()

    def generate(self, messages):
        template_options = {
            "tokenize": False,
            "add_generation_prompt": True,
        }

        # Only Qwen3-0.6B supports this switch.
        if self.model_name == "Qwen/Qwen3-0.6B":
            template_options["enable_thinking"] = False

        prompt = self.tokenizer.apply_chat_template(
            messages,
            **template_options,
        )

        inputs = self.tokenizer(
            [prompt],
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        response_ids = generated[0][
            inputs["input_ids"].shape[-1]:
        ]

        return self.tokenizer.decode(
            response_ids,
            skip_special_tokens=True,
        ).strip()
