"""
Prometheus metrics exporter for LLM monitoring
"""

import logging
import time
from typing import Dict, Any, Optional
from prometheus_client import (
    Counter, Histogram, Gauge, CollectorRegistry, generate_latest, REGISTRY, start_http_server
)
from ..core.metrics import RequestMetrics
from ..config.settings import config
import threading

logger = logging.getLogger(__name__)


class PrometheusExporter:
    """Prometheus metrics exporter for LLM applications"""

    def __init__(
        self,
        registry: Optional[CollectorRegistry] = None,
        port: Optional[int] = None,
        host: Optional[str] = None,
        start_http_server_flag: bool = True,
    ):
        """
        start_http_server_flag: when True start a background prometheus_client HTTP server.
                                when False do not start a standalone server (FastAPI will serve /metrics).
        IMPORTANT:
         - When embedding into FastAPI (serving /metrics from FastAPI), set start_http_server_flag=False.
         - When start_http_server_flag=False we create an isolated CollectorRegistry to avoid
           duplicate metric registration in the global REGISTRY.
        """
        # If the user explicitly passes a registry, use it.
        # If not provided:
        #  - If start_http_server_flag is True we use the global REGISTRY (so the standalone server serves it).
        #  - If False we create a private CollectorRegistry to avoid duplicating metrics in the global registry.
        if registry is not None:
            self.registry = registry
        else:
            if start_http_server_flag:
                # Standalone server will use global registry
                self.registry = REGISTRY
            else:
                # Use private registry to avoid duplicate metric registration when FastAPI serves /metrics
                self.registry = CollectorRegistry()

        self.port = port or getattr(config, "prometheus_port", None)
        self.host = host or getattr(config, "prometheus_host", "0.0.0.0")
        self.start_http_server_flag = start_http_server_flag
        self.server_thread = None

        # Create metrics (guarded against duplicate registration by using self.registry)
        self._create_metrics()

    def _create_metrics(self):
        """Create Prometheus metrics using the configured registry"""

        # Request counters
        self.request_total = Counter(
            'llm_requests_total',
            'Total number of LLM requests',
            ['model', 'endpoint', 'status'],
            registry=self.registry
        )

        self.request_errors_total = Counter(
            'llm_request_errors_total',
            'Total number of LLM request errors',
            ['model', 'endpoint', 'error_type'],
            registry=self.registry
        )

        # Latency metrics
        self.request_duration = Histogram(
            'llm_request_duration_seconds',
            'LLM request duration in seconds',
            ['model', 'endpoint'],
            buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, float('inf')),
            registry=self.registry
        )

        # Step-wise latency metrics
        self.preprocessing_duration = Histogram(
            'llm_preprocessing_duration_seconds',
            'LLM preprocessing duration in seconds',
            ['model', 'endpoint'],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, float('inf')),
            registry=self.registry
        )

        self.llm_api_call_duration = Histogram(
            'llm_api_call_duration_seconds',
            'LLM API call duration in seconds',
            ['model', 'endpoint'],
            buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, float('inf')),
            registry=self.registry
        )

        self.postprocessing_duration = Histogram(
            'llm_postprocessing_duration_seconds',
            'LLM postprocessing duration in seconds',
            ['model', 'endpoint'],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, float('inf')),
            registry=self.registry
        )

        self.metrics_export_duration = Histogram(
            'llm_metrics_export_duration_seconds',
            'LLM metrics export duration in seconds',
            ['model', 'endpoint'],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, float('inf')),
            registry=self.registry
        )

        # Token metrics
        self.tokens_total = Counter(
            'llm_tokens_total',
            'Total number of tokens processed',
            ['model', 'endpoint', 'type'],  # type: input, output
            registry=self.registry
        )

        self.tokens_per_request = Histogram(
            'llm_tokens_per_request',
            'Number of tokens per request',
            ['model', 'endpoint', 'type'],
            buckets=(10, 50, 100, 500, 1000, 2000, 4000, 8000, float('inf')),
            registry=self.registry
        )

        # Cost metrics
        self.cost_total = Counter(
            'llm_cost_total_usd',
            'Total cost in USD',
            ['model', 'endpoint'],
            registry=self.registry
        )

        self.cost_per_request = Histogram(
            'llm_cost_per_request_usd',
            'Cost per request in USD',
            ['model', 'endpoint'],
            buckets=(0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, float('inf')),
            registry=self.registry
        )

        # Current active requests
        self.active_requests = Gauge(
            'llm_active_requests',
            'Number of currently active LLM requests',
            ['model', 'endpoint'],
            registry=self.registry
        )

        # Model usage metrics
        self.model_usage = Counter(
            'llm_model_usage_total',
            'Total usage per model',
            ['model'],
            registry=self.registry
        )

        # Error rate gauge (updated periodically)
        self.error_rate = Gauge(
            'llm_error_rate',
            'Current error rate (0-1)',
            ['model', 'endpoint'],
            registry=self.registry
        )

        # Response size metrics
        self.response_size_bytes = Histogram(
            'llm_response_size_bytes',
            'Response size in bytes',
            ['model', 'endpoint'],
            buckets=(100, 500, 1000, 5000, 10000, 50000, 100000, float('inf')),
            registry=self.registry
        )

        logger.info("Prometheus metrics created successfully (registry=%s)", "global" if self.registry is REGISTRY else "private")

    def start(self):
        """Start Prometheus HTTP server only if flag is True"""
        if not getattr(self, "start_http_server_flag", False):
            logger.info("PrometheusExporter configured not to start a standalone HTTP server.")
            return

        # Basic guard: avoid starting the exporter on the same port as the main app (common misconfig)
        app_port = getattr(config, "app_port", None)
        if app_port and self.port and app_port == self.port:
            logger.warning("PrometheusExporter configured to use same port as application (%s). Not starting standalone server to avoid conflict.", self.port)
            return

        try:
            if self.server_thread is None or not self.server_thread.is_alive():
                # Use a daemon thread so it doesn't block process shutdown
                self.server_thread = threading.Thread(
                    target=start_http_server,
                    args=(self.port, self.host),
                    daemon=True
                )
                self.server_thread.start()
                logger.info(f"Prometheus server started on {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to start Prometheus server: {e}")

    def record_request(self, metrics: RequestMetrics) -> float:
        """
        Record request metrics in Prometheus.

        Returns:
            duration_seconds: float - how long (seconds) it took to record metrics
        """
        t0 = time.perf_counter()
        try:
            labels = {
                'model': metrics.model,
                'endpoint': metrics.endpoint
            }

            # Record request
            status = 'error' if metrics.error else 'success'
            try:
                self.request_total.labels(**labels, status=status).inc()
            except Exception:
                pass

            # Record error if applicable
            if metrics.error:
                try:
                    self.request_errors_total.labels(
                        **labels,
                        error_type=metrics.error_type or 'unknown'
                    ).inc()
                except Exception:
                    pass

            # Record latency metrics (convert from ms to seconds)
            try:
                self.request_duration.labels(**labels).observe(metrics.total_latency_ms / 1000.0)
                self.preprocessing_duration.labels(**labels).observe(metrics.preprocessing_ms / 1000.0)
                self.llm_api_call_duration.labels(**labels).observe(metrics.llm_api_call_ms / 1000.0)
                self.postprocessing_duration.labels(**labels).observe(metrics.postprocessing_ms / 1000.0)
                # metrics_export_duration will be observed by monitor after setting metrics.metrics_export_ms
            except Exception:
                pass

            # Record token metrics
            try:
                self.tokens_total.labels(**labels, type='input').inc(metrics.input_tokens)
                self.tokens_total.labels(**labels, type='output').inc(metrics.output_tokens)
                self.tokens_per_request.labels(**labels, type='input').observe(metrics.input_tokens)
                self.tokens_per_request.labels(**labels, type='output').observe(metrics.output_tokens)
            except Exception:
                pass

            # Record cost metrics
            try:
                self.cost_total.labels(**labels).inc(metrics.estimated_cost_usd)
                self.cost_per_request.labels(**labels).observe(metrics.estimated_cost_usd)
            except Exception:
                pass

            # Record model usage
            try:
                self.model_usage.labels(model=metrics.model).inc()
            except Exception:
                pass

            # Record response size
            try:
                if metrics.response_size_bytes > 0:
                    self.response_size_bytes.labels(**labels).observe(metrics.response_size_bytes)
            except Exception:
                pass

            # If metrics.metrics_export_ms is already populated, record it into histogram
            try:
                if getattr(metrics, "metrics_export_ms", None) is not None:
                    self.metrics_export_duration.labels(**labels).observe(metrics.metrics_export_ms / 1000.0)
            except Exception:
                pass

            logger.debug(f"Recorded Prometheus metrics for request {metrics.request_id}")

        except Exception as e:
            logger.error(f"Failed to record Prometheus metrics: {e}", exc_info=True)
        finally:
            t1 = time.perf_counter()
            return t1 - t0  # seconds

    def increment_active_requests(self, model: str, endpoint: str):
        """Increment active requests counter"""
        try:
            self.active_requests.labels(model=model, endpoint=endpoint).inc()
        except Exception as e:
            logger.error(f"Failed to increment active requests: {e}")

    def decrement_active_requests(self, model: str, endpoint: str):
        """Decrement active requests counter"""
        try:
            self.active_requests.labels(model=model, endpoint=endpoint).dec()
        except Exception as e:
            logger.error(f"Failed to decrement active requests: {e}")

    def update_error_rate(self, model: str, endpoint: str, error_rate: float):
        """Update error rate gauge"""
        try:
            self.error_rate.labels(model=model, endpoint=endpoint).set(error_rate)
        except Exception as e:
            logger.error(f"Failed to update error rate: {e}")

    def get_metrics(self) -> str:
        """Get current metrics in Prometheus format"""
        try:
            return generate_latest(self.registry).decode('utf-8')
        except Exception as e:
            logger.error(f"Failed to generate metrics: {e}")
            return ""

    def shutdown(self):
        """Shutdown the exporter"""
        try:
            logger.info("Prometheus exporter shutdown")
        except Exception as e:
            logger.error(f"Error during Prometheus exporter shutdown: {e}")


# Global exporter instance helpers (unchanged)
global_exporter: Optional[PrometheusExporter] = None


def get_global_exporter() -> Optional[PrometheusExporter]:
    """Get the global Prometheus exporter instance"""
    return global_exporter


def set_global_exporter(exporter: PrometheusExporter):
    """Set the global Prometheus exporter instance"""
    global global_exporter
    global_exporter = exporter
