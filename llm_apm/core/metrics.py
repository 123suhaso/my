"""
Metrics collection and calculation for LLM monitoring
"""

import time
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from ..utils.token_counter import token_counter
from ..utils.cost_calculator import cost_calculator
import logging

logger = logging.getLogger(__name__)


@dataclass
class RequestMetrics:
    """Data class for storing request metrics"""
    # Required identifiers
    request_id: str
    timestamp: datetime

    # Latency metrics (defaults provided to avoid dataclass ordering issues)
    total_latency_ms: float = 0.0
    preprocessing_ms: float = 0.0
    llm_api_call_ms: float = 0.0
    postprocessing_ms: float = 0.0
    metrics_export_ms: float = 0.0

    # Unaccounted time (the difference between total and sum(steps))
    unaccounted_ms: float = 0.0

    # Token metrics (give defaults so dataclass fields with defaults follow)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    # Cost metrics
    estimated_cost_usd: float = 0.0

    # Request details (make model/endpoint optional with defaults to simplify creation)
    model: str = "unknown"
    endpoint: str = "unknown"
    user_id: Optional[str] = None
    session_id: Optional[str] = None

    # Error tracking
    error: bool = False
    error_message: Optional[str] = None
    error_type: Optional[str] = None

    # HTTP details
    status_code: int = 200
    request_size_bytes: int = 0
    response_size_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        data = asdict(self)
        # Convert datetime to ISO string
        if isinstance(data.get('timestamp'), datetime):
            data['timestamp'] = data['timestamp'].isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RequestMetrics':
        """Create from dictionary"""
        if isinstance(data.get('timestamp'), str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)


class MetricsCollector:
    """Collects and aggregates metrics for LLM requests"""

    def __init__(self):
        self.metrics_history: List[RequestMetrics] = []
        self.current_metrics: Dict[str, Any] = {}

    def create_request_metrics(
        self,
        request_id: str,
        model: str,
        endpoint: str,
        prompt: str = "",
        response: str = "",
        max_tokens: Optional[int] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> RequestMetrics:
        """Create initial request metrics object"""

        # Count tokens
        try:
            input_tokens = token_counter.count_tokens(prompt, model)
        except Exception:
            input_tokens = 0

        try:
            output_tokens = token_counter.count_tokens(response, model) if response else 0
        except Exception:
            output_tokens = 0

        total_tokens = input_tokens + output_tokens

        # Calculate cost
        try:
            estimated_cost = cost_calculator.calculate_cost(model, input_tokens, output_tokens)
        except Exception:
            estimated_cost = 0.0

        return RequestMetrics(
            request_id=request_id,
            timestamp=datetime.now(timezone.utc),
            total_latency_ms=0.0,
            preprocessing_ms=0.0,
            llm_api_call_ms=0.0,
            postprocessing_ms=0.0,
            metrics_export_ms=0.0,
            unaccounted_ms=0.0,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
            model=model,
            endpoint=endpoint,
            user_id=user_id,
            session_id=session_id,
            request_size_bytes=len(prompt.encode('utf-8')) if prompt else 0,
            response_size_bytes=len(response.encode('utf-8')) if response else 0
        )

    def update_metrics(self, metrics: RequestMetrics, **updates):
        """Update metrics with new values"""
        for key, value in updates.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)

        # Recalculate cost if tokens changed
        if 'input_tokens' in updates or 'output_tokens' in updates:
            try:
                metrics.estimated_cost_usd = cost_calculator.calculate_cost(
                    metrics.model,
                    metrics.input_tokens,
                    metrics.output_tokens
                )
            except Exception:
                pass
            metrics.total_tokens = metrics.input_tokens + metrics.output_tokens

    def add_metrics(self, metrics: RequestMetrics):
        """Add completed metrics to history"""
        self.metrics_history.append(metrics)

        # Keep only last 10000 requests in memory
        if len(self.metrics_history) > 10000:
            self.metrics_history = self.metrics_history[-5000:]

    def get_aggregated_metrics(self, time_window_minutes: int = 60) -> Dict[str, Any]:
        """Get aggregated metrics for a time window"""
        cutoff_time = datetime.now(timezone.utc).timestamp() - (time_window_minutes * 60)

        recent_metrics = [
            m for m in self.metrics_history
            if m.timestamp.timestamp() > cutoff_time
        ]

        if not recent_metrics:
            return {
                "time_window_minutes": time_window_minutes,
                "total_requests": 0,
                "error_rate": 0.0,
                "avg_latency_ms": 0.0,
                "avg_cost_usd": 0.0,
                "total_tokens": 0,
                "total_cost_usd": 0.0
            }

        total_requests = len(recent_metrics)
        error_count = sum(1 for m in recent_metrics if m.error)
        error_rate = error_count / total_requests if total_requests > 0 else 0.0

        avg_latency = sum(m.total_latency_ms for m in recent_metrics) / total_requests
        avg_cost = sum(m.estimated_cost_usd for m in recent_metrics) / total_requests
        total_tokens = sum(m.total_tokens for m in recent_metrics)
        total_cost = sum(m.estimated_cost_usd for m in recent_metrics)

        # Step breakdown averages
        avg_preprocessing = sum(m.preprocessing_ms for m in recent_metrics) / total_requests
        avg_llm_call = sum(m.llm_api_call_ms for m in recent_metrics) / total_requests
        avg_postprocessing = sum(m.postprocessing_ms for m in recent_metrics) / total_requests
        avg_metrics_export = sum(m.metrics_export_ms for m in recent_metrics) / total_requests
        avg_unaccounted = sum(m.unaccounted_ms for m in recent_metrics) / total_requests

        return {
            "time_window_minutes": time_window_minutes,
            "total_requests": total_requests,
            "error_count": error_count,
            "error_rate": error_rate,
            "avg_latency_ms": avg_latency,
            "avg_cost_usd": avg_cost,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "step_breakdown": {
                "avg_preprocessing_ms": avg_preprocessing,
                "avg_llm_api_call_ms": avg_llm_call,
                "avg_postprocessing_ms": avg_postprocessing,
                "avg_metrics_export_ms": avg_metrics_export,
                "avg_unaccounted_ms": avg_unaccounted
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics by model"""
        model_stats = {}

        for metrics in self.metrics_history:
            model = metrics.model
            if model not in model_stats:
                model_stats[model] = {
                    "request_count": 0,
                    "total_tokens": 0,
                    "total_cost": 0.0,
                    "total_latency": 0.0,
                    "error_count": 0
                }

            stats = model_stats[model]
            stats["request_count"] += 1
            stats["total_tokens"] += metrics.total_tokens
            stats["total_cost"] += metrics.estimated_cost_usd
            stats["total_latency"] += metrics.total_latency_ms
            if metrics.error:
                stats["error_count"] += 1

        # Calculate averages
        for model, stats in model_stats.items():
            if stats["request_count"] > 0:
                stats["avg_latency_ms"] = stats["total_latency"] / stats["request_count"]
                stats["avg_cost_usd"] = stats["total_cost"] / stats["request_count"]
                stats["error_rate"] = stats["error_count"] / stats["request_count"]
            else:
                stats["avg_latency_ms"] = 0.0
                stats["avg_cost_usd"] = 0.0
                stats["error_rate"] = 0.0

        return model_stats

    def clear_old_metrics(self, days_to_keep: int = 7):
        """Clear metrics older than specified days"""
        cutoff_time = datetime.now(timezone.utc).timestamp() - (days_to_keep * 24 * 60 * 60)

        self.metrics_history = [
            m for m in self.metrics_history
            if m.timestamp.timestamp() > cutoff_time
        ]

        logger.info(f"Cleared metrics older than {days_to_keep} days")


# Global metrics collector instance
metrics_collector = MetricsCollector()
