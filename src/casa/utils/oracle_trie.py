import torch
from typing import Optional, Dict


class TrieNode:
    """Node in a trie structure for tracking token sequences.
    
    Attributes:
        parent: Parent node in the trie.
        children: Dictionary mapping token IDs to child nodes.
        raw_logprob: Raw log probabilities from the model for this node.
        grammar_log_theta: Cached grammar-mask adjustment for this prefix.
        reject_log_theta: Persistent CARS adjustment learned from rejected subtrees.
    """
    
    def __init__(self, parent: Optional['TrieNode'] = None):
        self.parent = parent
        self.children: Dict[int, 'TrieNode'] = {}
        self.raw_logprob: Optional[torch.Tensor] = None
        self.grammar_log_theta: Optional[torch.Tensor] = None
        self.reject_log_theta: Optional[torch.Tensor] = None

    def clear_payload(self) -> None:
        self.raw_logprob = None
        self.grammar_log_theta = None
        self.reject_log_theta = None
    
    def create_child(self, token_id: int) -> 'TrieNode':
        """Create a child node for the given token ID.
        
        Args:
            token_id: The token ID for the new child node.
            
        Returns:
            The newly created child node.
            
        Raises:
            AssertionError: If a child with this token_id already exists.
        """
        assert token_id not in self.children, f"Child node for token {token_id} already exists"
        self.children[token_id] = TrieNode(parent=self)
        return self.children[token_id]


class Trie:
    """Trie structure for efficient oracle-based sampling."""
    
    def __init__(self):
        self.root = TrieNode()

    def clear(self) -> None:
        nodes = [self.root]
        while nodes:
            node = nodes.pop()
            nodes.extend(node.children.values())
            node.clear_payload()
            node.children.clear()
            node.parent = None
        self.root = TrieNode()
