"""
Cost calculation utilities for LLM API usage
"""

from typing import Optional, Dict, Any
from ..config.settings import config
import logging

logger = logging.getLogger(__name__)


class CostCalculator:
    """Utility class for calculating LLM API costs"""
    
    def __init__(self):
        self.pricing_cache = {}
    
    def calculate_cost(
        self, 
        model: str, 
        input_tokens: int, 
        output_tokens: int
    ) -> float:
        """
        Calculate the cost for LLM API usage
        
        Args:
            model: The LLM model name
            input_tokens: Number of input/prompt tokens
            output_tokens: Number of output/completion tokens
            
        Returns:
            Cost in USD
        """
        try:
            # Normalize model name for pricing lookup
            normalized_model = self._normalize_model_name(model)
            
            # Get pricing from config
            pricing = config.token_pricing.get(normalized_model)
            if not pricing:
                logger.warning(f"No pricing found for model {model}, using gpt-4 pricing")
                pricing = config.token_pricing["gpt-4"]
            
            # Calculate costs (pricing is per 1K tokens)
            input_cost = (input_tokens / 1000) * pricing["input"]
            output_cost = (output_tokens / 1000) * pricing["output"]
            
            total_cost = input_cost + output_cost
            
            logger.debug(
                f"Cost calculation for {model}: "
                f"Input: {input_tokens} tokens (${input_cost:.6f}), "
                f"Output: {output_tokens} tokens (${output_cost:.6f}), "
                f"Total: ${total_cost:.6f}"
            )
            
            return round(total_cost, 6)
            
        except Exception as e:
            logger.error(f"Error calculating cost: {e}")
            return 0.0
    
    def _normalize_model_name(self, model: str) -> str:
        """Normalize model name for pricing lookup"""
        # Handle Azure OpenAI deployment names
        model_lower = model.lower()
        
        if "gpt-4o-mini" in model_lower:
            return "gpt-4o-mini"
        elif "gpt-4o" in model_lower:
            return "gpt-4o"
        elif "gpt-4" in model_lower:
            return "gpt-4"
        elif "gpt-3.5" in model_lower or "gpt-35" in model_lower:
            return "gpt-3.5-turbo"
        else:
            return model
    
    def estimate_monthly_cost(
        self, 
        model: str, 
        avg_input_tokens: int, 
        avg_output_tokens: int, 
        requests_per_day: int
    ) -> Dict[str, float]:
        """
        Estimate monthly costs based on usage patterns
        
        Args:
            model: The LLM model name
            avg_input_tokens: Average input tokens per request
            avg_output_tokens: Average output tokens per request
            requests_per_day: Average requests per day
            
        Returns:
            Dictionary with daily, weekly, and monthly cost estimates
        """
        try:
            cost_per_request = self.calculate_cost(model, avg_input_tokens, avg_output_tokens)
            
            daily_cost = cost_per_request * requests_per_day
            weekly_cost = daily_cost * 7
            monthly_cost = daily_cost * 30
            
            return {
                "cost_per_request": cost_per_request,
                "daily_cost": daily_cost,
                "weekly_cost": weekly_cost,
                "monthly_cost": monthly_cost,
                "model": model,
                "avg_input_tokens": avg_input_tokens,
                "avg_output_tokens": avg_output_tokens,
                "requests_per_day": requests_per_day
            }
            
        except Exception as e:
            logger.error(f"Error estimating monthly cost: {e}")
            return {}
    
    def get_pricing_info(self, model: str) -> Optional[Dict[str, float]]:
        """Get pricing information for a model"""
        normalized_model = self._normalize_model_name(model)
        return config.token_pricing.get(normalized_model)


# Global cost calculator instance
cost_calculator = CostCalculator()