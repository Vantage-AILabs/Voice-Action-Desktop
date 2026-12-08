"""Real portable Qwen3-4B QLoRA and DistilBERT T36 inference adapters.

Backends are loaded explicitly. No training, shell, desktop automation, or
implicit download of the project's private model releases occurs here.
"""
from __future__ import annotations

import json
from pathlib import Path

# Reproduces SYSTEM_PROMPT from the audited Qwen 03 training notebook.
SYSTEM_PROMPT = (
    "You are a desktop command parser. Read one English user request and respond with ONLY "
    "a compact JSON object with exactly two keys: intent and slots. "
    "Allowed intent labels: OPEN_APP, FIND_FILE, CREATE_FOLDER, COPY_FILE, MOVE_FILE, "
    "RENAME_FILE, NO_ACTION, OOS. "
    "Each slot must have exactly role and value; role must be one of APP, QUERY, SOURCE, "
    "DESTINATION, NEW_NAME. Copy each value exactly as it appears in the user text. "
    "Do not invent missing arguments, files, folders, application IDs, or paths. "
    "When a requested field is absent, leave that slot out. "
    "Negated or cancelled actions are NO_ACTION with slots []. "
    "Requests unrelated to supported desktop operations are OOS with slots []. "
    "Do not explain, do not use markdown, and do not output any other keys."
)
BASE_MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
BASE_REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'


class Qwen4BQLoRABackend:
    """GPU inference using 4-bit NF4 base plus the released PEFT adapter."""

    def __init__(self, adapter_dir: str | Path, *, base_model=BASE_MODEL, max_new_tokens=160, local_files_only=False, base_model_dir=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel

        if not torch.cuda.is_available():
            raise RuntimeError('Qwen 4B QLoRA 4-bit requires an accessible CUDA GPU')
        self.adapter_dir = Path(adapter_dir)
        config_path = self.adapter_dir / 'adapter_config.json'
        weights_path = self.adapter_dir / 'adapter_model.safetensors'
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError('Qwen adapter directory missing adapter_config.json or safetensors')
        meta = json.loads(config_path.read_text(encoding='utf-8'))
        if meta.get('base_model_name_or_path') != base_model:
            raise ValueError('Adapter was not trained for the specified Qwen base')
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_dir), use_fast=True, local_files_only=local_files_only)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                  bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        base_options = {'revision': BASE_REVISION} if not base_model_dir and base_model == BASE_MODEL else {}
        base = AutoModelForCausalLM.from_pretrained(str(base_model_dir) if base_model_dir else base_model, device_map='auto',
                                                   low_cpu_mem_usage=True, torch_dtype=dtype,
                                                   quantization_config=quant, local_files_only=local_files_only, **base_options)
        self.model = PeftModel.from_pretrained(base, str(self.adapter_dir), is_trainable=False, local_files_only=local_files_only)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def predict(self, text: str) -> str:
        import torch
        tokenized = self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': text}],
            tokenize=True, add_generation_prompt=True, return_tensors='pt')
        # New Transformers returns BatchEncoding, while older versions return Tensor.
        if isinstance(tokenized, torch.Tensor):
            token_ids = tokenized
            attention_mask = torch.ones_like(token_ids)
        elif hasattr(tokenized, 'get'):
            token_ids = tokenized['input_ids']
            attention_mask = tokenized.get('attention_mask')
            if attention_mask is None:
                attention_mask = torch.ones_like(token_ids)
        else:
            raise TypeError('Unsupported tokenizer apply_chat_template return type')
        device = self.model.get_input_embeddings().weight.device
        token_ids = token_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=token_ids, attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id, use_cache=True)
        return self.tokenizer.decode(output[0, token_ids.shape[1]:], skip_special_tokens=True).strip()


class DistilBERTT36Backend:
    """Load data from an extracted T36 release using repository-controlled code."""

    def __init__(self, release_dir: str | Path, *, device='cpu'):
        root = Path(release_dir)
        weights = root / 'model' / 'model.pt'
        if not weights.is_file():
            raise FileNotFoundError('Extracted T36 release must include model/model.pt')
        # The bundle may contain a legacy portable_inference.py. Never execute it.
        # The trusted helper lives in the application source and uses weights_only.
        from src.nlu import t36_portable as module
        self._module = module
        self._model, self._tokenizer = module.load_release(str(root), device=device)

    def predict(self, text: str) -> dict:
        return self._module.predict_text(text, self._model, self._tokenizer)
