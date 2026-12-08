import hashlib
import tempfile
import unittest
from pathlib import Path

from safetensors.torch import save_file
from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

from src.shared.contracts import ActionArguments, ActionProposal, ASRResult, ParseResult, SlotSpan
from src.verifier.model import Verifier
from src.verifier.runtime import SemanticRuntime


class RuntimeTests(unittest.TestCase):
    def test_checkpoint_and_resolved_proposal_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nopen\ncalculator\n")
            tokenizer = DistilBertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(root / "tokenizer")
            config = DistilBertConfig(vocab_size=7, dim=16, hidden_dim=32, n_layers=1, n_heads=2)
            config.save_pretrained(root / "encoder_config")
            checkpoint = root / "model.safetensors"
            save_file(Verifier(DistilBertModel(config)).state_dict(), str(checkpoint))
            expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "checksum"):
                SemanticRuntime(root, "0" * 64)
            runtime = SemanticRuntime(root, expected)

            asr = ASRResult("0.1", "r1", "open calculator", "ok", "asr1", 1.0)
            parse = ParseResult("0.1", "r1", asr.recognized_text, "OPEN_APP", {},
                                [SlotSpan("APP", 5, 15, "calculator")], parser_producer="nlu1")
            proposal = ActionProposal("0.1", "r1", "w1", "OPEN_APP",
                                      ActionArguments(app_id="calc"))
            evidence = {"entity_lookups": [{"field": "app_id", "mention": "calculator",
                        "method": "exact", "resolver_status": "unique_exact",
                        "candidate_ids": ["calc"]}]}
            result = runtime.score(asr, parse, proposal, evidence, resolver_config_id="resolver1")
            self.assertEqual(result.status, "uncalibrated")
            self.assertIsNotNone(result.semantic_logit)
            self.assertIsNone(result.q_sem)
            self.assertIsNone(result.q_task)
            proposal.arguments.app_id = "other"
            result = runtime.score(asr, parse, proposal, evidence, resolver_config_id="resolver1")
            self.assertEqual(result.status, "unscored")
            self.assertIsNone(result.semantic_logit)
