"""
Token counting utilities for different LLM models
"""

import tiktoken
from typing import Optional, Dict, Any, Union
import logging

logger = logging.getLogger(__name__)


class TokenCounter:
    """Utility class for counting tokens in text"""
    
    # Model to encoding mapping
    MODEL_ENCODINGS = {
        "gpt-4": "cl100k_base",
        "gpt-4o": "cl100k_base", 
        "gpt-4o-mini": "cl100k_base",
        "gpt-3.5-turbo": "cl100k_base",
        "text-davinci-003": "p50k_base",
        "text-davinci-002": "p50k_base",
        "code-davinci-002": "p50k_base",
    }
    
    def __init__(self):
        self._encodings: Dict[str, Any] = {}
    
    def _get_encoding(self, model: str) -> Any:
        """Get tiktoken encoding for a model"""
        encoding_name = self.MODEL_ENCODINGS.get(model, "cl100k_base")
        
        if encoding_name not in self._encodings:
            try:
                self._encodings[encoding_name] = tiktoken.get_encoding(encoding_name)
            except Exception as e:
                logger.warning(f"Could not load encoding {encoding_name}: {e}")
                # Fallback to cl100k_base
                self._encodings[encoding_name] = tiktoken.get_encoding("cl100k_base")
        
        return self._encodings[encoding_name]
    
    def count_tokens(self, text: str, model: str = "gpt-4o") -> int:
        """Count tokens in text for a specific model"""
        if not text:
            return 0
        
        try:
            encoding = self._get_encoding(model)
            return len(encoding.encode(text))
        except Exception as e:
            logger.error(f"Error counting tokens: {e}")
            # Rough estimation: ~4 characters per token
            return len(text) // 4
    
    def count_message_tokens(self, messages: list, model: str = "gpt-4o") -> int:
        """Count tokens in a list of messages (ChatML format)"""
        if not messages:
            return 0
        
        try:
            encoding = self._get_encoding(model)
            
            num_tokens = 0
            for message in messages:
                # Every message follows <|start|>{role/name}\n{content}<|end|\n
                num_tokens += 4
                
                for key, value in message.items():
                    if isinstance(value, str):
                        num_tokens += len(encoding.encode(value))
                    if key == "name":  # If there's a name, the role is omitted
                        num_tokens += -1  # Role is always required and always 1 token
            
            num_tokens += 2  # Every reply is primed with <|start|>assistant
            return num_tokens
            
        except Exception as e:
            logger.error(f"Error counting message tokens: {e}")
            # Rough estimation
            total_text = " ".join([str(msg.get("content", "")) for msg in messages])
            return len(total_text) // 4
    
    def estimate_completion_tokens(self, max_tokens: Optional[int] = None) -> int:
        """Estimate completion tokens based on max_tokens parameter"""
        if max_tokens is None:
            return 100  # Default estimation
        return min(max_tokens, 4096)  # Cap at reasonable limit


# Global token counter instance
token_counter = TokenCounter()