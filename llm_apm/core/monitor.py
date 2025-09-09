"""
Main monitoring class for LLM applications
"""

import uuid
import logging
import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from .timer import StepTimer
from .metrics import MetricsCollector, RequestMetrics
from ..config.settings import config
from ..storage.base import BaseStorage
from ..exporters.prometheus import PrometheusExporter
import random

logger = logging.getLogger(__name__)


class LLMMonitor:
    """
    Main monitoring class for LLM applications
    """

    def __init__(
        self,
        storage: Optional[BaseStorage] = None,
        exporter: Optional[PrometheusExporter] = None,
        sampling_rate: float = None
    ):
        self.storage = storage
        self.exporter = exporter
        self.sampling_rate = sampling_rate or config.sampling_rate
        self.metrics_collector = MetricsCollector()

        # Start Prometheus exporter only if configured to start a standalone server
        try:
            if self.exporter and getattr(self.exporter, "start_http_server_flag", False):
                self.exporter.start()
        except Exception as e:
            logger.warning(f"Could not start exporter server: {e}")

        logger.info(f"LLM Monitor initialized with sampling rate: {self.sampling_rate}")

    def should_sample(self) -> bool:
        """Determine if current request should be sampled based on sampling rate"""
        return random.random() < self.sampling_rate

    def start_request_monitoring(
        self,
        endpoint: str,
        model: str,
        prompt: str = "",
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> 'RequestMonitor':
        """Start monitoring a new LLM request"""
        if not self.should_sample():
            logger.debug("Request not sampled, skipping monitoring")
            return RequestMonitor(None, None, sample=False)

        request_id = request_id or str(uuid.uuid4())

        # Create initial metrics
        metrics = self.metrics_collector.create_request_metrics(
            request_id=request_id,
            model=model,
            endpoint=endpoint,
            prompt=prompt,
            user_id=user_id,
            session_id=session_id
        )

        return RequestMonitor(self, metrics)

    def record_request(self, metrics: RequestMetrics):
        """Record completed request metrics and measure export/storage time"""

        try:
            # ensure timestamp set to completion time
            metrics.timestamp = datetime.now(timezone.utc)

            # Add to in-memory collection (fast)
            self.metrics_collector.add_metrics(metrics)

            # Measure exporter and storage time (exporter returns duration seconds)
            total_export_seconds = 0.0

            # If exporter exists, call it and get its duration
            if self.exporter:
                try:
                    exporter_duration = self.exporter.record_request(metrics)
                    if isinstance(exporter_duration, (int, float)):
                        total_export_seconds += float(exporter_duration)
                except Exception as e:
                    logger.error(f"Exporter.record_request failed: {e}", exc_info=True)

            # Measure storage time separately (and add it to export time if you want combined)
            if self.storage:
                try:
                    start_s = time.perf_counter()
                    self.storage.store_metrics(metrics)
                    end_s = time.perf_counter()
                    storage_seconds = end_s - start_s
                    total_export_seconds += storage_seconds
                except Exception as e:
                    logger.error(f"Storage.store_metrics failed: {e}", exc_info=True)

            # Set metrics.metrics_export_ms to combined exporter+storage time in milliseconds
            try:
                metrics.metrics_export_ms = total_export_seconds * 1000.0
            except Exception:
                metrics.metrics_export_ms = 0.0

            # If exporter exists and the exporter did not observe metrics.metrics_export_ms
            # (the exporter already observed before we set metrics.metrics_export_ms),
            # we record the final export duration into the metrics_export_duration histogram explicitly:
            try:
                if self.exporter and getattr(self.exporter, "metrics_export_duration", None) is not None:
                    labels = {'model': metrics.model, 'endpoint': metrics.endpoint}
                    try:
                        # observe combined export time (seconds)
                        self.exporter.metrics_export_duration.labels(**labels).observe(metrics.metrics_export_ms / 1000.0)
                    except Exception:
                        # if direct label access fails, ignore
                        pass
            except Exception:
                pass

            logger.debug(f"Recorded metrics for request {metrics.request_id} (export_ms={metrics.metrics_export_ms:.2f})")

        except Exception as e:
            logger.error(f"Failed to record request metrics: {e}", exc_info=True)

    def get_metrics_summary(self, time_window_minutes: int = 60) -> Dict[str, Any]:
        """Get aggregated metrics summary"""
        return self.metrics_collector.get_aggregated_metrics(time_window_minutes)

    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics by model"""
        return self.metrics_collector.get_model_stats()

    def shutdown(self):
        """Shutdown the monitor and cleanup resources"""
        try:
            if self.exporter:
                try:
                    self.exporter.shutdown()
                except Exception as e:
                    logger.error(f"Error shutting down exporter: {e}")
            if self.storage:
                try:
                    self.storage.close()
                except Exception as e:
                    logger.error(f"Error closing storage: {e}")
            logger.info("LLM Monitor shutdown completed")
        except Exception as e:
            logger.error(f"Error during monitor shutdown: {e}", exc_info=True)


class RequestMonitor:
    """
    Context manager for monitoring individual LLM requests
    """

    def __init__(self, monitor: Optional[LLMMonitor], metrics: Optional[RequestMetrics], sample: bool = True):
        self.monitor = monitor
        self.metrics = metrics
        self.step_timer = StepTimer() if sample else None
        self.sample = sample
        self._error_occurred = False

    def __enter__(self):
        if self.sample and self.step_timer:
            self.step_timer.start_overall()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.sample:
            return

        try:
            if self.step_timer and self.metrics:
                # Stop overall timer to ensure timers are cleaned up. We won't use its wall-clock
                # value for total_latency_ms — instead we will compute total as the sum of step durations.
                try:
                    # stop_overall returns seconds; we call it to finalize timers
                    self.step_timer.stop_overall()
                except Exception:
                    # defensive: ignore errors stopping overall
                    pass

                # Read step durations (milliseconds)
                steps = self.step_timer.get_all_steps()
                preprocessing_ms = steps.get("preprocessing", 0.0)
                llm_api_call_ms = steps.get("llm_api_call", 0.0)
                postprocessing_ms = steps.get("postprocessing", 0.0)
                metrics_export_ms = steps.get("metrics_export", self.metrics.metrics_export_ms or 0.0)

                # Set step durations on metrics
                self.metrics.preprocessing_ms = preprocessing_ms
                self.metrics.llm_api_call_ms = llm_api_call_ms
                self.metrics.postprocessing_ms = postprocessing_ms
                # Keep any metrics_export_ms that was set by monitor.record_request (it may be overwritten later)
                self.metrics.metrics_export_ms = metrics_export_ms

                # **NEW BEHAVIOUR**: set total_latency_ms as the exact sum of measured steps
                measured_sum = (
                    (preprocessing_ms or 0.0) +
                    (llm_api_call_ms or 0.0) +
                    (postprocessing_ms or 0.0) +
                    (metrics_export_ms or 0.0)
                )
                self.metrics.total_latency_ms = measured_sum

                # Since total is derived from steps, unaccounted is zero
                self.metrics.unaccounted_ms = 0.0

                # Handle errors
                if exc_type is not None or self._error_occurred:
                    self.metrics.error = True
                    self.metrics.error_message = str(exc_val) if exc_val else "Unknown error"
                    self.metrics.error_type = exc_type.__name__ if exc_type else "UnknownError"
                    self.metrics.status_code = getattr(self.metrics, "status_code", 500)

                # Finalize timestamp (overwrite with completion time)
                self.metrics.timestamp = datetime.now(timezone.utc)

                # Record the metrics (LLMMonitor.record_request will measure exporter/storage time
                # and may overwrite metrics.metrics_export_ms with the measured value; it will also re-observe export histogram)
                if self.monitor:
                    try:
                        self.monitor.record_request(self.metrics)
                    except Exception as e:
                        logger.error(f"Failed to record metrics in monitor: {e}", exc_info=True)

        except Exception as e:
            logger.error(f"Error in RequestMonitor cleanup: {e}", exc_info=True)

    def start_step(self, step_name: str):
        """Start timing a specific step"""
        if self.sample and self.step_timer:
            self.step_timer.start_step(step_name)

    def stop_current_step(self):
        """Stop timing the current step"""
        if self.sample and self.step_timer:
            return self.step_timer.stop_current_step()
        return None

    def update_tokens(self, input_tokens: int = None, output_tokens: int = None):
        """Update token counts"""
        if not self.sample or not self.metrics:
            return

        if input_tokens is not None:
            self.metrics.input_tokens = input_tokens
        if output_tokens is not None:
            self.metrics.output_tokens = output_tokens

        self.metrics.total_tokens = self.metrics.input_tokens + self.metrics.output_tokens

        # Recalculate cost
        try:
            from ..utils.cost_calculator import cost_calculator
            self.metrics.estimated_cost_usd = cost_calculator.calculate_cost(
                self.metrics.model,
                self.metrics.input_tokens,
                self.metrics.output_tokens
            )
        except Exception:
            pass

    def update_response(self, response: str, status_code: int = 200):
        """Update response details"""
        if not self.sample or not self.metrics:
            return

        self.metrics.response_size_bytes = len(response.encode('utf-8'))
        self.metrics.status_code = status_code

        # Count output tokens from response
        try:
            from ..utils.token_counter import token_counter
            output_tokens = token_counter.count_tokens(response, self.metrics.model)
            self.update_tokens(output_tokens=output_tokens)
        except Exception:
            pass

    def record_error(self, error: Exception, status_code: int = 500):
        """Record an error that occurred during processing"""
        if not self.sample or not self.metrics:
            return

        self._error_occurred = True
        self.metrics.error = True
        self.metrics.error_message = str(error)
        self.metrics.error_type = type(error).__name__
        self.metrics.status_code = status_code

        logger.error(f"Request {self.metrics.request_id} failed: {error}")

    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics as dictionary"""
        if not self.sample or not self.metrics:
            return {"error": True, "message": "Not sampled"}

        # Get current step timings
        if self.step_timer:
            steps = self.step_timer.get_all_steps()
        else:
            steps = {}

        # Calculate total as sum of steps (so it matches __exit__ behaviour)
        measured_sum = (
            steps.get("preprocessing", 0.0) +
            steps.get("llm_api_call", 0.0) +
            steps.get("postprocessing", 0.0) +
            steps.get("metrics_export", 0.0)
        )

        return {
            "request_id": self.metrics.request_id,
            "total_latency_ms": measured_sum,
            "steps": {
                "preprocessing_ms": steps.get("preprocessing", 0.0),
                "llm_api_call_ms": steps.get("llm_api_call", 0.0),
                "postprocessing_ms": steps.get("postprocessing", 0.0),
                "metrics_export_ms": steps.get("metrics_export", 0.0)
            },

            "tokens_used": self.metrics.total_tokens,
            "estimated_cost_usd": self.metrics.estimated_cost_usd,
            "error": self.metrics.error
        }


# Global monitor instance (will be initialized by middleware)
global_monitor: Optional[LLMMonitor] = None


def get_global_monitor() -> Optional[LLMMonitor]:
    """Get the global monitor instance"""
    return global_monitor


def set_global_monitor(monitor: LLMMonitor):
    """Set the global monitor instance"""
    global global_monitor
    global_monitor = monitor
