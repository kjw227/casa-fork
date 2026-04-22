import re
import time
import torch
import xgrammar
from typing import Callable, Optional
from transformers.generation.logits_process import LogitsProcessor

from casa.utils.oracle_trie import Trie


class GrammarViolationError(ValueError):
    """Raised when generation violates the grammar recognizer."""


class OracleRejectionError(ValueError):
    """Raised when the learned rejection oracle rejects a prefix."""


class OracleLogitsProcessor(LogitsProcessor):
    """Logits processor that enforces grammar constraints using an oracle trie.
    
    This processor maintains a trie structure to track previously sampled sequences
    and their probabilities, enabling adaptive rejection sampling with grammar constraints.
    
    Args:
        tokenizer: The tokenizer associated with the model.
        grammar_constraint: Grammar constraint object from xgrammar.
        device: Device to run computations on.
        learn_level: Learning level (1-3) controlling constraint application.
        constrain_first: Whether to constrain the first token.
    """
    
    def __init__(
        self,
        tokenizer,
        grammar_constraint,
        device: torch.device,
        learn_level: int = 3,
        constrain_first: bool = False,
        reject_patterns: Optional[list[re.Pattern]] = None,
        reject_callback: Optional[Callable[[str], bool]] = None,
        ban_accepted_samples: bool = False,
        extra_eos_ids: Optional[list[int]] = None,
    ):
        self.tokenizer = tokenizer
        self.grammar_constraint = grammar_constraint
        self.learn_level = learn_level
        self.constrain_first = constrain_first
        self.device = device
        self.reject_patterns = reject_patterns or []
        self.reject_callback = reject_callback
        self.ban_accepted_samples = ban_accepted_samples
        self.extra_eos_ids = extra_eos_ids or []
        self.has_grammar = grammar_constraint is not None
        
        self.oracle_trie = Trie()
        self.current_index: Optional[int] = None
        self.reset()
    
    def reset(self) -> None:
        """Reset the processor state for a new generation."""
        if self.has_grammar:
            self.grammar_constraint.reset()
        self.generate_start_index: Optional[int] = None
        self.generated_tokens: Optional[torch.Tensor] = None
        self.oracle_node = self.oracle_trie.root
        self.oracle_node_depth = 0
        self.logits_process_time = 0.0

    def close(self) -> None:
        """Release task-local trie and prefix-tracking state."""
        trie = getattr(self, "oracle_trie", None)
        if trie is not None:
            trie.clear()
        self.oracle_trie = None
        self.oracle_node = None
        self.generated_tokens = None
        self.current_index = None
        self.generate_start_index = None
        self.reject_callback = None
        self.reject_patterns = []
        self.grammar_constraint = None
        self.extra_eos_ids = []
        self.has_grammar = False
        self.oracle_node_depth = 0
    
    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """Process logits to enforce grammar constraints.
        
        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            scores: Raw logits of shape (batch_size, vocab_size).
            
        Returns:
            Adjusted logits with grammar constraints applied.
        """
        start_time = time.time()
        
        self._set_generated_tokens(input_ids)
        is_root = len(self.generated_tokens) == 0
        
        # Grammar invalidity is never learned into the CARS trie. It should
        # already be prevented by token masking; if we still see it, fail this
        # internal attempt without mutating the persistent reject state.
        if self.has_grammar and not self.grammar_constraint.try_advance_token_ids(self.generated_tokens):
            self._grammar_failed()

        self._check_reject_oracle()

        # Enter appropriate trie node (possibly creating it)
        if not is_root:
            assert len(self.generated_tokens) == self.oracle_node_depth + 1
            last_token = self.generated_tokens[-1].item()
            if last_token not in self.oracle_node.children:
                self.oracle_node.create_child(last_token)
            self.oracle_node = self.oracle_node.children[last_token]
            self.oracle_node_depth += 1
        
        # If this is a new oracle node, compute its data
        if self.oracle_node.raw_logprob is None:
            self.oracle_node.raw_logprob = torch.log_softmax(scores, dim=-1).cpu()
            self.oracle_node.grammar_log_theta = torch.zeros(1, scores.size(1))
            self.oracle_node.reject_log_theta = torch.zeros(1, scores.size(1))
            if self.has_grammar:
                acceptance = self.grammar_constraint.filter_vocab()
                grammar_vocab_size = self.grammar_constraint.ll_tokenizer.vocab_size
                xgrammar.apply_token_bitmask_inplace(
                    self.oracle_node.grammar_log_theta,
                    acceptance,
                    vocab_size=grammar_vocab_size,
                )
                if grammar_vocab_size < self.oracle_node.grammar_log_theta.shape[1]:
                    self.oracle_node.grammar_log_theta[0, grammar_vocab_size:] = float("-inf")
                if self.extra_eos_ids and self.grammar_constraint.ll_matcher.is_accepting():
                    for eid in self.extra_eos_ids:
                        if eid < grammar_vocab_size and eid < self.oracle_node.grammar_log_theta.shape[1]:
                            self.oracle_node.grammar_log_theta[0, eid] = 0.0

        # Grammar masking is local token masking; adaptive CARS updates are
        # tracked separately in reject_log_theta.
        scores = scores.clone()
        scores += self._combined_log_theta(self.oracle_node).to(
            self.device,
            non_blocking=True,
        )
        
        self.logits_process_time += time.time() - start_time
        return scores
    
    def _set_generated_tokens(self, input_ids: torch.LongTensor) -> None:
        """Extract and store the generated tokens from input_ids."""
        assert len(input_ids) == 1, "Batch size must be 1"
        
        if self.generate_start_index is None:
            self.generate_start_index = input_ids.size(1)
        
        self.generated_tokens = input_ids[0, self.generate_start_index:]

    def _decoded_generated_text(self) -> str:
        """Decode the current generated prefix."""
        assert self.generated_tokens is not None
        return self.tokenizer.decode(self.generated_tokens.tolist(), skip_special_tokens=True)

    def _check_reject_oracle(self) -> None:
        """Reject the current prefix if any learned-constraint oracle fires."""
        if self.generated_tokens is None or len(self.generated_tokens) == 0:
            return

        text = self._decoded_generated_text()
        for pattern in self.reject_patterns:
            if pattern.search(text):
                print(
                    f"  [regex-reject] /{pattern.pattern}/ matched at token "
                    f"{len(self.generated_tokens)}: ...{text[-60:]!r}"
                )
                self._reject_current_prefix()

        if self.reject_callback is not None and self.reject_callback(text):
            self._reject_current_prefix()

    @staticmethod
    def _combined_log_theta(node) -> torch.Tensor:
        assert node.grammar_log_theta is not None
        assert node.reject_log_theta is not None
        return node.grammar_log_theta + node.reject_log_theta

    def _ban_current_path(self) -> None:
        """Mark the current token choice as impossible and propagate up the trie."""
        assert self.generated_tokens is not None
        assert len(self.generated_tokens) == self.oracle_node_depth + 1
        if self.learn_level >= 1:
            assert self.oracle_node.reject_log_theta is not None
            self.oracle_node.reject_log_theta[0, self.generated_tokens[-1]] = -float("inf")
            self._recompute_in_trie()

    def _reject_current_prefix(self) -> None:
        """Reject the current prefix, optionally learning it into the trie."""
        self._ban_current_path()
        raise OracleRejectionError(f"Generation rejected at tokens: {self.generated_tokens}")

    def _grammar_failed(self) -> None:
        """Abort this attempt without mutating persistent CARS state."""
        raise GrammarViolationError(
            f"Generation violated grammar at tokens: {self.generated_tokens}"
        )
    
    def _recompute_in_trie(self) -> None:
        """Propagate updated reject mass up the trie after a rejection."""
        node = self.oracle_node
        depth = self.oracle_node_depth
        
        while depth > 0:
            new_log_theta = torch.logsumexp(
                node.raw_logprob[0] + self._combined_log_theta(node)[0],
                dim=0,
            )
            depth -= 1
            node = node.parent
            assert node.reject_log_theta is not None
            node.reject_log_theta[0, self.generated_tokens[depth]] = new_log_theta
    
    def generation_ended(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Finalize generation and return the log probability.
        
        Args:
            input_ids: Final input token IDs.
            
        Returns:
            Log probability of the generated sequence.
            
        Raises:
            ValueError: If the generated sequence violates grammar constraints.
        """
        self._set_generated_tokens(input_ids)
        assert len(self.generated_tokens) == self.oracle_node_depth + 1

        # Grammar invalidity is never learned into the persistent reject trie.
        if self.has_grammar and not self.grammar_constraint.try_advance_token_ids(self.generated_tokens):
            self._grammar_failed()

        self._check_reject_oracle()

        # Check for proper termination
        if self.has_grammar and self.generated_tokens[-1] != self.tokenizer.eos_token_id:
            if not self.grammar_constraint.ll_matcher.is_accepting():
                self._grammar_failed()
        
        raw_logprob = self.get_logprob()

        if self.ban_accepted_samples:
            self._ban_current_path()

        return raw_logprob
    
    def get_logprob(self) -> torch.Tensor:
        """Calculate the total log probability of the generated sequence.
        
        Returns:
            Sum of log probabilities for all generated tokens.
        """
        assert len(self.generated_tokens) == self.oracle_node_depth + 1
        
        logprobs = []
        node = self.oracle_node
        depth = self.oracle_node_depth
        
        while depth >= 0:
            logprobs.append(node.raw_logprob[0, self.generated_tokens[depth]])
            depth -= 1
            node = node.parent
        
        return torch.tensor(logprobs).flip(0).sum()
