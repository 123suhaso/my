"""
FastAPI middleware for LLM Application Performance Monitoring
"""

import logging
from typing import Callable, Optional
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from ..core.monitor import LLMMonitor, set_global_monitor, get_global_monitor
from ..storage.postgresql import PostgreSQLStorage, create_storage_from_config
from ..exporters.prometheus import PrometheusExporter, set_global_exporter, get_global_exporter
from ..config.settings import config
import uuid
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class LLMAPMMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware for automatic LLM monitoring

    This middleware automatically tracks all requests to monitored endpoints
    and provides comprehensive performance metrics.
    """

    def __init__(
        self,
        app,
        monitor: Optional[LLMMonitor] = None,
        storage: Optional[PostgreSQLStorage] = None,
        exporter: Optional[PrometheusExporter] = None,
        enable_storage: bool = True,
        enable_prometheus: bool = True,
        monitored_endpoints: Optional[list] = None
    ):
        super().__init__(app)

        # Initialize storage if enabled
        if enable_storage and storage is None:
            try:
                storage = create_storage_from_config()
                logger.info("PostgreSQL storage initialized from config")
            except Exception as e:
                logger.warning(f"Failed to initialize PostgreSQL storage: {e}")
                storage = None

        # Initialize Prometheus exporter if enabled
        if enable_prometheus:
            try:
                # If the caller supplied an exporter, prefer that.
                if exporter is not None:
                    # Use provided exporter instance (ensure it's registered globally)
                    set_global_exporter(exporter)
                    logger.info("Using provided Prometheus exporter instance")
                else:
                    # If a global exporter already exists, reuse it to avoid duplicate registration
                    existing = get_global_exporter()
                    if existing is not None:
                        exporter = existing
                        logger.info("Using existing global Prometheus exporter")
                    else:
                        # Create a new exporter but DO NOT start the standalone HTTP server here.
                        # FastAPI will serve /metrics (or whichever endpoint you configure).
                        exporter = PrometheusExporter(start_http_server_flag=False)
                        set_global_exporter(exporter)
                        logger.info("Prometheus exporter initialized (served via FastAPI)")
            except Exception as e:
                logger.warning(f"Failed to initialize Prometheus exporter: {e}")
                exporter = None

        # Initialize monitor (if provided, use it; otherwise construct one)
        try:
            self.monitor = monitor or LLMMonitor(storage=storage, exporter=exporter)
            set_global_monitor(self.monitor)
        except Exception as e:
            # If monitor initialization fails, log and set to None (middleware will continue without sampling)
            logger.error(f"Failed to initialize LLMMonitor: {e}")
            self.monitor = None

        # Endpoints to monitor (if None, monitor all)
        self.monitored_endpoints = monitored_endpoints or ["/generate"]

        logger.info(f"LLM APM Middleware initialized, monitoring endpoints: {self.monitored_endpoints}")

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and add monitoring"""

        # Short-circuit: only monitor configured endpoints
        if not self._should_monitor_endpoint(request.url.path):
            logger.debug(f"Endpoint not monitored: {request.url.path}")
            return await call_next(request)

        # Request identifiers / context
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        user_id = request.headers.get("x-user-id")
        session_id = request.headers.get("x-session-id")

        # Start monitoring (may return a RequestMonitor that's a no-op if not sampled)
        request_monitor = None
        try:
            if self.monitor:
                request_monitor = self.monitor.start_request_monitoring(
                    endpoint=request.url.path,
                    model="unknown",  # endpoints or handler can update actual model
                    prompt="",
                    user_id=user_id,
                    session_id=session_id,
                    request_id=request_id
                )
            else:
                logger.debug("No monitor available; skipping request monitoring")
        except Exception as e:
            # If monitor construction fails, log and continue without monitoring
            logger.error(f"Failed to start request monitoring: {e}")
            request_monitor = None

        # expose monitor on request.state for handlers to use
        if request_monitor is not None:
            request.state.llm_monitor = request_monitor
        request.state.request_id = request_id

        exporter = get_global_exporter()
        # increment active requests in exporter (if exporter is active and this monitor is sampled)
        try:
            if exporter and getattr(request_monitor, "sample", False) and getattr(request_monitor, "metrics", None):
                exporter.increment_active_requests(model=request_monitor.metrics.model or "unknown", endpoint=request.url.path)
        except Exception as e:
            logger.debug(f"Could not increment active_requests metric: {e}")

        # Use context manager so RequestMonitor.__enter__/__exit__ run
        try:
            if request_monitor is not None:
                logger.debug(f"Entering request monitor context: request_id={request_id}, sampled={getattr(request_monitor, 'sample', False)}")
                with request_monitor:
                    response = await call_next(request)
            else:
                # No monitoring available — just forward the request
                response = await call_next(request)

            # If exporter present and request_monitor sampled, update active requests and maybe record status
            try:
                if exporter and getattr(request_monitor, "sample", False) and getattr(request_monitor, "metrics", None):
                    # decrement active requests
                    exporter.decrement_active_requests(model=request_monitor.metrics.model or "unknown", endpoint=request.url.path)
            except Exception as e:
                logger.debug(f"Could not decrement active_requests metric: {e}")

            return response

        except Exception as e:
            # Record error to monitor (if available)
            try:
                if request_monitor is not None:
                    request_monitor.record_error(e)
            except Exception as rec_err:
                logger.debug(f"Failed to record error in request_monitor: {rec_err}")

            # Decrement active requests to keep metrics consistent
            try:
                if exporter and getattr(request_monitor, "sample", False) and getattr(request_monitor, "metrics", None):
                    exporter.decrement_active_requests(model=request_monitor.metrics.model or "unknown", endpoint=request.url.path)
            except Exception:
                pass

            # re-raise so FastAPI's exception handling proceeds
            raise

    def _should_monitor_endpoint(self, path: str) -> bool:
        """Check if endpoint should be monitored"""
        if not self.monitored_endpoints:
            return True
        # allow partial matching (e.g., '/generate' will match '/generate' and '/generate/v2')
        return any(endpoint in path for endpoint in self.monitored_endpoints)


def add_metrics_endpoint(app, path: str = None):
    """Add Prometheus metrics endpoint to FastAPI app"""
    endpoint_path = path or getattr(config, "metrics_endpoint", "/metrics")

    @app.get(endpoint_path)
    async def metrics():
        """Prometheus metrics endpoint"""
        try:
            exporter = get_global_exporter()
            if exporter:
                metrics_data = exporter.get_metrics()
                return Response(
                    content=metrics_data,
                    media_type="text/plain; version=0.0.4; charset=utf-8"
                )
            else:
                # exporter not initialized
                return JSONResponse(
                    content={"error": "Prometheus exporter not available"},
                    status_code=503
                )
        except Exception as e:
            logger.error(f"Failed to serve metrics: {e}")
            return JSONResponse(
                content={"error": "Failed to retrieve metrics", "detail": str(e)},
                status_code=500
            )


def add_health_endpoint(app, path: str = "/health"):
    """Add health check endpoint to FastAPI app"""

    @app.get(path)
    async def health():
        """Health check endpoint"""
        try:
            monitor = get_global_monitor()
            health_status = {
                "status": "healthy",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "components": {
                    "monitor": "healthy" if monitor else "unavailable",
                    "storage": "unknown",
                    "exporter": "unknown"
                }
            }

            # Check storage health
            if monitor and monitor.storage:
                try:
                    healthy = monitor.storage.health_check()
                    health_status["components"]["storage"] = "healthy" if healthy else "unhealthy"
                    if not healthy:
                        health_status["status"] = "degraded"
                except Exception:
                    health_status["components"]["storage"] = "error"
                    health_status["status"] = "degraded"

            exporter = get_global_exporter()
            if exporter:
                health_status["components"]["exporter"] = "healthy"
            else:
                health_status["components"]["exporter"] = "unavailable"

            status_code = 200 if health_status["status"] == "healthy" else 503
            return JSONResponse(content=health_status, status_code=status_code)

        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return JSONResponse(
                content={
                    "status": "error",
                    "error": str(e),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                },
                status_code=500
            )


def add_monitoring_endpoints(app):
    """Add all monitoring endpoints to FastAPI app"""
    # add metrics endpoint using config.metrics_endpoint if available
    add_metrics_endpoint(app, path=getattr(config, "metrics_endpoint", "/metrics"))
    add_health_endpoint(app, path="/health")

    @app.get("/llm-apm/status")
    async def monitoring_status():
        """Get monitoring system status and statistics"""
        try:
            monitor = get_global_monitor()
            if not monitor:
                return JSONResponse(content={"error": "Monitor not available"}, status_code=503)

            # Get recent metrics summary and model stats
            summary = monitor.get_metrics_summary(time_window_minutes=60)
            model_stats = monitor.get_model_stats()

            return JSONResponse(content={
                "status": "active",
                "config": {
                    "sampling_rate": getattr(config, "sampling_rate", None),
                    "metrics_endpoint": getattr(config, "metrics_endpoint", "/metrics")
                },
                "recent_metrics": summary,
                "model_statistics": model_stats,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

        except Exception as e:
            logger.error(f"Failed to get monitoring status: {e}")
            return JSONResponse(content={"error": str(e)}, status_code=500)
