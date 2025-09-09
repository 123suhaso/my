"""
LLM Application Performance Monitoring (LLM-APM)

A comprehensive monitoring solution for LLM-powered applications with real-time
performance tracking, step-wise latency analysis, and cost optimization insights.

Features:
- Real-time latency and step-wise elapsed time tracking
- Token usage monitoring and cost calculation
- Prometheus metrics export
- PostgreSQL storage for historical data
- Grafana dashboard integration
- Error detection and alerting
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .core.monitor import LLMMonitor
from .core.decorators import step
from .middleware.fastapi import LLMAPMMiddleware
from .exporters.prometheus import PrometheusExporter
from .storage.postgresql import PostgreSQLStorage
from .config.settings import LLMAPMConfig

__all__ = [
    "LLMMonitor",
    "step", 
    "LLMAPMMiddleware",
    "PrometheusExporter", 
    "PostgreSQLStorage",
    "LLMAPMConfig"
]