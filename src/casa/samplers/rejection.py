import copy
import re
from typing import Callable, List, Optional

import torch
from transformers import GenerationConfig
from transformers.generation.logits_process import (
    InfNanRemoveLogitsProcessor,
    LogitsProcessorList,
)

from casa.samplers.base import BaseSampler, SamplingResult
from casa.utils.helpers import print_progress
from casa.utils.oracle_logits_processor import (
    GrammarViolationError,
    OracleLogitsProcessor,
    OracleRejectionError,
)
from casa.utils.scoring import get_seq_logprob_from_scores


class RS(BaseSampler):
    """Rejection Sampling (RS).

    Basic rejection sampling without learning from rejected samples.
    """

    def __init__(
        self,
        llm,
        grammar,
        max_new_tokens: int = 512,
        verbose: bool = False,
        reject_patterns: Optional[List[re.Pattern]] = None,
        reject_callback: Optional[Callable[[str], bool]] = None,
        ban_accepted_samples: bool = False,
        stop_strings: Optional[List[str]] = None,
        generation_config: Optional[GenerationConfig] = None,
        generation_tokenizer=None,
    ):
        """Initialize RS sampler.

        Args:
            llm: LLM instance.
            grammar: Grammar instance.
            max_new_tokens: Maximum tokens to generate.
            verbose: If True, display progress visualization.
            reject_patterns: Compiled regex patterns for rejection-based negative constraints.
            reject_callback: Generic prefix rejection oracle.
            ban_accepted_samples: If True, mark accepted terminal paths as -inf in the trie.
        """
        super().__init__(llm, grammar, max_new_tokens)
        self.learn_level = 0
        self.constrain_first = False
        self.verbose = verbose
        self.reject_patterns = reject_patterns or []
        self.reject_callback = reject_callback
        self.ban_accepted_samples = ban_accepted_samples
        self.stop_strings = stop_strings
        self.generation_config = copy.deepcopy(generation_config) if generation_config is not None else None
        self.generation_tokenizer = generation_tokenizer
        self._prompt_signature: Optional[tuple[int, ...]] = None
        eos_token_id = getattr(self.llm.model.generation_config, "eos_token_id", None)
        if eos_token_id is None:
            self.eos_token_ids = [self.llm.tokenizer.eos_token_id]
        elif isinstance(eos_token_id, int):
            self.eos_token_ids = [eos_token_id]
        else:
            self.eos_token_ids = list(eos_token_id)
        self.extra_eos_ids = [
            eid for eid in self.eos_token_ids if eid != self.llm.tokenizer.eos_token_id
        ]
        self.logits_processor = OracleLogitsProcessor(
            tokenizer=self.llm.tokenizer,
            grammar_constraint=self.grammar.recognizer if self.grammar is not None else None,
            device=self.llm.device,
            learn_level=self.learn_level,
            constrain_first=self.constrain_first,
            reject_patterns=self.reject_patterns,
            reject_callback=self.reject_callback,
            ban_accepted_samples=self.ban_accepted_samples,
            extra_eos_ids=self.extra_eos_ids,
        )

    def _make_generation_config(self) -> GenerationConfig:
        if self.generation_config is not None:
            return copy.deepcopy(self.generation_config)

        generation_config = copy.deepcopy(self.llm.model.generation_config)
        generation_config.max_new_tokens = self.max_new_tokens
        generation_config.num_return_sequences = 1
        generation_config.do_sample = True
        generation_config.pad_token_id = self.llm.tokenizer.eos_token_id
        generation_config.return_dict_in_generate = True
        generation_config.output_scores = True
        generation_config.stop_strings = self.stop_strings
        return generation_config

    def _filter_generated_text(self, generated_ids):
        token_ids = generated_ids[0].tolist()
        while token_ids and token_ids[-1] in self.eos_token_ids:
            token_ids.pop()
        return self.llm.tokenizer.decode(token_ids, skip_special_tokens=True)

    def _trie_is_pristine(self) -> bool:
        root = self.logits_processor.oracle_trie.root
        return (
            not root.children
            and root.raw_logprob is None
            and root.grammar_log_theta is None
            and root.reject_log_theta is None
        )

    def _can_bypass_logits_processor(self) -> bool:
        return (
            self.grammar is None
            and not self.reject_patterns
            and self.reject_callback is None
            and not self.ban_accepted_samples
            and self._trie_is_pristine()
        )

    def _run_generate(
        self,
        prompt_ids: torch.Tensor,
        generation_config: GenerationConfig,
        logits_processor=None,
    ):
        attention_mask = torch.ones_like(prompt_ids)
        generate_kwargs = {
            "input_ids": prompt_ids,
            "attention_mask": attention_mask,
            "generation_config": generation_config,
        }
        if logits_processor is not None:
            generate_kwargs["logits_processor"] = logits_processor
        if getattr(generation_config, "stop_strings", None):
            generate_kwargs["tokenizer"] = self.generation_tokenizer or self.llm.tokenizer
        return self.llm.model.generate(**generate_kwargs)

    def _build_sampling_result(
        self,
        prompt_ids: torch.Tensor,
        output,
        *,
        raw_logprob: float,
    ) -> SamplingResult:
        output_ids = output.sequences
        generated_ids = output_ids[:, prompt_ids.shape[1]:]
        output_scores = torch.stack(output.scores, dim=1)

        constrained_logprob = get_seq_logprob_from_scores(
            output_scores,
            generated_ids,
            self.eos_token_ids,
        ).item()

        token_ids = generated_ids[0].tolist()
        tokens = [self.llm.tokenizer.decode([tid]) for tid in token_ids]
        text = self._filter_generated_text(generated_ids)

        return SamplingResult(
            tokens=tokens,
            token_ids=token_ids,
            text=text,
            raw_logprob=raw_logprob,
            constrained_logprob=constrained_logprob,
            success=True,
        )

    @staticmethod
    def _prompt_ids_signature(prompt_ids: torch.Tensor) -> tuple[int, ...]:
        if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
            raise ValueError("prompt_ids must have shape (1, sequence_length)")
        return tuple(prompt_ids.detach().cpu().reshape(-1).tolist())

    def close(self) -> None:
        logits_processor = getattr(self, "logits_processor", None)
        self.logits_processor = None
        if logits_processor is not None and hasattr(logits_processor, "close"):
            logits_processor.close()
        self.reject_callback = None
        self.reject_patterns = []
        self._prompt_signature = None
        self.generation_config = None
        self.generation_tokenizer = None

    def _bind_prompt(self, prompt_ids: torch.Tensor) -> None:
        signature = self._prompt_ids_signature(prompt_ids)
        if self._prompt_signature is None:
            self._prompt_signature = signature
            return
        if signature != self._prompt_signature:
            raise ValueError(
                "A rejection sampler instance is bound to one fixed prompt. "
                "Create a new sampler/session when the prompt changes."
            )

    def sample(
        self,
        prompt: str,
        n_samples: int = 1,
        max_attempts: int = 100,
    ) -> List[SamplingResult]:
        """Generate samples using rejection sampling."""
        prompt_ids = self._encode_prompt(prompt)
        results = []

        for sample_idx in range(n_samples):
            result = self.sample_one(prompt_ids=prompt_ids, max_attempts=max_attempts)
            print_progress(
                sample_idx + 1,
                n_samples,
                result.n_attempts,
                max_attempts,
                self.verbose,
                timeout=not result.success,
            )
            if result.success:
                results.append(result)

        return results

    def sample_one(
        self,
        prompt: Optional[str] = None,
        prompt_ids: Optional[torch.Tensor] = None,
        max_attempts: int = 100,
    ) -> SamplingResult:
        """Generate one sample while preserving trie state across calls."""
        if prompt_ids is None:
            if prompt is None:
                raise ValueError("sample_one requires either prompt or prompt_ids")
            prompt_ids = self._encode_prompt(prompt)
        self._bind_prompt(prompt_ids)

        n_attempts = 0
        total_tokens_consumed = 0
        while n_attempts < max_attempts:
            n_attempts += 1
            try:
                result = self._generate_one(prompt_ids)
                total_tokens_consumed += len(result.token_ids)
                result.n_attempts = n_attempts
                result.total_tokens_consumed = total_tokens_consumed
                return result
            except (GrammarViolationError, OracleRejectionError):
                generated_tokens = self.logits_processor.generated_tokens
                total_tokens_consumed += len(generated_tokens) if generated_tokens is not None else 0

        return SamplingResult(
            tokens=[],
            token_ids=[],
            text="",
            raw_logprob=float("-inf"),
            constrained_logprob=None,
            success=False,
            n_attempts=n_attempts,
            total_tokens_consumed=total_tokens_consumed,
        )

    def _generate_one(self, prompt_ids: torch.Tensor) -> SamplingResult:
        """Generate a single sample."""
        generation_config = self._make_generation_config()
        if self._can_bypass_logits_processor():
            output = self._run_generate(prompt_ids, generation_config)
            raw_logprob = get_seq_logprob_from_scores(
                torch.stack(output.scores, dim=1),
                output.sequences[:, prompt_ids.shape[1]:],
                self.eos_token_ids,
            ).item()
            return self._build_sampling_result(
                prompt_ids,
                output,
                raw_logprob=raw_logprob,
            )

        self.logits_processor.reset()
        logits_processor_list = LogitsProcessorList([
            self.logits_processor,
            InfNanRemoveLogitsProcessor(),
        ])
        output = self._run_generate(
            prompt_ids,
            generation_config,
            logits_processor=logits_processor_list,
        )
        raw_logprob = self.logits_processor.generation_ended(output.sequences)
        return self._build_sampling_result(
            prompt_ids,
            output,
            raw_logprob=raw_logprob,
        )


class ARS(RS):
    """Adaptive Rejection Sampling (ARS)."""

    def __init__(
        self,
        llm,
        grammar,
        max_new_tokens: int = 512,
        verbose: bool = False,
        reject_patterns: Optional[List[re.Pattern]] = None,
        reject_callback: Optional[Callable[[str], bool]] = None,
        ban_accepted_samples: bool = False,
        stop_strings: Optional[List[str]] = None,
        generation_config: Optional[GenerationConfig] = None,
        generation_tokenizer=None,
    ):
        super().__init__(
            llm,
            grammar,
            max_new_tokens,
            verbose,
            reject_patterns,
            reject_callback,
            ban_accepted_samples,
            stop_strings,
            generation_config,
            generation_tokenizer,
        )
        self.learn_level = 2
        self.logits_processor.learn_level = self.learn_level


class RSFT(RS):
    """Rejection Sampling with constrained first token."""

    def __init__(
        self,
        llm,
        grammar,
        max_new_tokens: int = 512,
        verbose: bool = False,
        reject_patterns: Optional[List[re.Pattern]] = None,
        reject_callback: Optional[Callable[[str], bool]] = None,
        ban_accepted_samples: bool = False,
        stop_strings: Optional[List[str]] = None,
        generation_config: Optional[GenerationConfig] = None,
        generation_tokenizer=None,
    ):
        super().__init__(
            llm,
            grammar,
            max_new_tokens,
            verbose,
            reject_patterns,
            reject_callback,
            ban_accepted_samples,
            stop_strings,
            generation_config,
            generation_tokenizer,
        )
        self.learn_level = 0
        self.constrain_first = True
        self.logits_processor.learn_level = self.learn_level
        self.logits_processor.constrain_first = self.constrain_first


class CARS(RS):
    """Constrained Adaptive Rejection Sampling (CARS)."""

    def __init__(
        self,
        llm,
        grammar,
        max_new_tokens: int = 512,
        verbose: bool = False,
        reject_patterns: Optional[List[re.Pattern]] = None,
        reject_callback: Optional[Callable[[str], bool]] = None,
        ban_accepted_samples: bool = False,
        stop_strings: Optional[List[str]] = None,
        generation_config: Optional[GenerationConfig] = None,
        generation_tokenizer=None,
    ):
        super().__init__(
            llm,
            grammar,
            max_new_tokens,
            verbose,
            reject_patterns,
            reject_callback,
            ban_accepted_samples,
            stop_strings,
            generation_config,
            generation_tokenizer,
        )
        self.learn_level = 3
        self.constrain_first = True
        self.logits_processor.learn_level = self.learn_level
        self.logits_processor.constrain_first = self.constrain_first
