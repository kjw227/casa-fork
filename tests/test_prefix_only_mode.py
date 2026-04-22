from types import SimpleNamespace
import unittest

import torch
from transformers import GenerationConfig

from casa import CARS, LLM
from casa.utils.oracle_logits_processor import OracleLogitsProcessor


class _FakeTokenizer:
    eos_token_id = 0
    eos_token = "<eos>"
    pad_token = None

    def __call__(self, text, return_tensors="pt"):
        del text, return_tensors
        return {"input_ids": torch.tensor([[11, 12]], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=False):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        filtered = []
        for token_id in token_ids:
            if skip_special_tokens and token_id == self.eos_token_id:
                continue
            filtered.append(str(token_id))
        return " ".join(filtered)


class _FakeModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.generation_config = GenerationConfig(
            eos_token_id=0,
            do_sample=True,
            temperature=0.55,
            top_k=17,
        )
        self.last_generate_kwargs = None

    def generate(self, **kwargs):
        self.last_generate_kwargs = kwargs
        input_ids = kwargs["input_ids"]
        logits_processor = kwargs.get("logits_processor")

        cur = input_ids.clone()
        per_step_scores = [
            torch.tensor([[0.0, 2.0, 3.0, -2.0]], dtype=torch.float32),
            torch.tensor([[2.0, -1.0, -1.0, -1.0]], dtype=torch.float32),
        ]
        output_scores = []
        for step_scores in per_step_scores:
            if logits_processor is not None:
                processed_scores = logits_processor(cur, step_scores.clone())
            else:
                processed_scores = step_scores.clone()
            output_scores.append(processed_scores)
            next_token = int(torch.argmax(processed_scores, dim=-1)[0].item())
            cur = torch.cat([cur, torch.tensor([[next_token]], dtype=torch.long)], dim=1)

        return SimpleNamespace(sequences=cur, scores=output_scores)


class PrefixOnlyModeTests(unittest.TestCase):
    def test_oracle_logits_processor_no_grammar_is_identity_without_rejects(self):
        tokenizer = _FakeTokenizer()
        processor = OracleLogitsProcessor(
            tokenizer=tokenizer,
            grammar_constraint=None,
            device=torch.device("cpu"),
        )

        input_ids = torch.tensor([[7]], dtype=torch.long)
        scores = torch.tensor([[0.2, -0.1, 1.3]], dtype=torch.float32)
        processed = processor(input_ids, scores.clone())

        self.assertTrue(torch.equal(processed, scores))
        raw_logprob = processor.generation_ended(torch.tensor([[7, 2]], dtype=torch.long))
        self.assertIsInstance(raw_logprob.item(), float)

    def test_cars_no_grammar_uses_provided_generation_config(self):
        tokenizer = _FakeTokenizer()
        model = _FakeModel()
        llm = LLM(model=model, tokenizer=tokenizer, model_id="fake-model", is_chat_model=False)
        generation_config = GenerationConfig(
            eos_token_id=0,
            do_sample=True,
            temperature=0.42,
            top_k=23,
            max_new_tokens=4,
            stop_strings=["END"],
            return_dict_in_generate=True,
            output_scores=True,
            num_return_sequences=1,
            pad_token_id=0,
        )
        sampler = CARS(
            llm,
            grammar=None,
            max_new_tokens=4,
            generation_config=generation_config,
            generation_tokenizer=tokenizer,
        )

        result = sampler.sample_one(prompt="irrelevant", max_attempts=1)

        self.assertTrue(result.success)
        self.assertEqual(result.text, "2")
        self.assertEqual(result.token_ids, [2, 0])
        self.assertEqual(model.last_generate_kwargs["generation_config"].temperature, 0.42)
        self.assertEqual(model.last_generate_kwargs["generation_config"].top_k, 23)
        self.assertEqual(model.last_generate_kwargs["generation_config"].stop_strings, ["END"])
        self.assertIs(model.last_generate_kwargs["tokenizer"], tokenizer)
        self.assertNotIn("logits_processor", model.last_generate_kwargs)

    def test_no_grammar_rejection_persists_in_trie_across_sample_calls(self):
        tokenizer = _FakeTokenizer()
        model = _FakeModel()
        llm = LLM(model=model, tokenizer=tokenizer, model_id="fake-model", is_chat_model=False)
        generation_config = GenerationConfig(
            eos_token_id=0,
            do_sample=True,
            temperature=0.42,
            top_k=23,
            max_new_tokens=4,
            return_dict_in_generate=True,
            output_scores=True,
            num_return_sequences=1,
            pad_token_id=0,
        )
        sampler = CARS(
            llm,
            grammar=None,
            max_new_tokens=4,
            reject_callback=lambda text: text.strip() == "2",
            generation_config=generation_config,
        )

        first = sampler.sample_one(prompt="irrelevant", max_attempts=2)
        second = sampler.sample_one(prompt="irrelevant", max_attempts=2)

        self.assertTrue(first.success)
        self.assertEqual(first.n_attempts, 2)
        self.assertEqual(first.token_ids, [1, 0])
        self.assertTrue(second.success)
        self.assertEqual(second.n_attempts, 1)
        self.assertEqual(second.token_ids, [1, 0])


if __name__ == "__main__":
    unittest.main()
