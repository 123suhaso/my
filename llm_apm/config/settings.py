"""
Configuration settings for LLM-APM package
"""

from typing import Optional, Dict, Any

# Import BaseSettings and validator in a way that works with pydantic v1 and v2
try:
    # pydantic v1 (and some v2 compatibility builds)
    from pydantic import BaseSettings, validator  # type: ignore
except Exception:
    # pydantic v2: BaseSettings moved to pydantic-settings package
    from pydantic_settings import BaseSettings  # type: ignore
    from pydantic import validator  # type: ignore


class LLMAPMConfig(BaseSettings):
    """Configuration class for LLM-APM settings"""
    
    # Monitoring settings
    enable_monitoring: bool = True
    sampling_rate: float = 1.0  # 100% by default
    metrics_endpoint: str = "/metrics"
    
    # PostgreSQL settings (⚡ now required from .env)
    postgresql_host: str
    postgresql_port: int
    postgresql_database: str
    postgresql_username: str
    postgresql_password: str
    
    # Prometheus settings
    prometheus_port: int = 8000
    prometheus_host: str = "0.0.0.0"
    
    # Token pricing (per 1K tokens)
    token_pricing: Dict[str, Dict[str, float]] = {
        "gpt-4o": {"input": 0.005, "output": 0.015},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015}
    }
    
    # Alert thresholds
    error_rate_threshold: float = 0.05  # 5%
    latency_threshold_ms: int = 3000    # 3 seconds
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    @validator('sampling_rate')
    def validate_sampling_rate(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('sampling_rate must be between 0.0 and 1.0')
        return v
    
    @property
    def postgresql_url(self) -> str:
        """Build PostgreSQL connection URL"""
        return f"postgresql://{self.postgresql_username}:{self.postgresql_password}@{self.postgresql_host}:{self.postgresql_port}/{self.postgresql_database}"
    
    def get_token_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate token cost for a specific model"""
        if model not in self.token_pricing:
            # Default to GPT-4 pricing if model not found
            model = "gpt-4"
        
        pricing = self.token_pricing[model]
        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        
        return input_cost + output_cost
    
    class Config:
        env_file = ".env"
        env_prefix = "LLM_APM_"
        case_sensitive = False


# Global config instance
config = LLMAPMConfig()
