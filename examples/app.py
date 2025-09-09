"""
FastAPI application with LLM-APM monitoring integration

This example shows how to integrate llm-apm with a FastAPI application
for comprehensive monitoring of LLM API calls.
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime

from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
import uvicorn

# Azure OpenAI imports (ensure you have the correct library installed)
# If you're using the new azure/openai SDK, change accordingly.
from openai import AsyncAzureOpenAI

# LLM-APM imports
from llm_apm import LLMMonitor, step
from llm_apm.middleware.fastapi import LLMAPMMiddleware, add_monitoring_endpoints
from llm_apm.storage.postgresql import create_storage_from_config
from llm_apm.exporters.prometheus import PrometheusExporter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")

# Validate required environment variables
if not all([AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT]):
    raise ValueError("Missing required Azure OpenAI environment variables")

# Initialize Azure OpenAI client
client = AsyncAzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# Pydantic models
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 150
    temperature: Optional[float] = 0.7
    user_id: Optional[str] = None
    session_id: Optional[str] = None

class GenerateResponse(BaseModel):
    response: str
    metrics: Dict[str, Any]

# Create FastAPI app
app = FastAPI(
    title="LLM Application with APM",
    description="FastAPI application with integrated LLM Application Performance Monitoring",
    version="1.0.0"
)

# Initialize LLM-APM components
try:
    # Initialize PostgreSQL storage
    storage = create_storage_from_config()
    logger.info("PostgreSQL storage initialized")
except Exception as e:
    logger.warning(f"Failed to initialize PostgreSQL storage: {e}")
    storage = None

# Initialize Prometheus exporter but DO NOT start a standalone server (FastAPI will serve /metrics)
# Initialize Prometheus exporter but DO NOT start a standalone server (FastAPI will serve /metrics)
try:
    exporter = PrometheusExporter(start_http_server_flag=False)
    from llm_apm.exporters.prometheus import set_global_exporter
    set_global_exporter(exporter)
    logger.info("Prometheus exporter initialized (no standalone server)")
except Exception as e:
    logger.warning(f"Failed to initialize Prometheus exporter: {e}")
    exporter = None

# Initialize LLM Monitor (force sampling for testing)
monitor = LLMMonitor(storage=storage, exporter=exporter)


# Initialize LLM Monitor

# Add LLM-APM middleware
app.add_middleware(
    LLMAPMMiddleware,
    monitor=monitor,
    storage=storage,            # pass the storage object (or None)
    exporter=exporter,         # pass same exporter here (or None)
    enable_storage=storage is not None,
    enable_prometheus=exporter is not None,
    # monitored_endpoints=["/generate"]
)

# Add monitoring endpoints (this will add /metrics, /health, /llm-apm/status)
add_monitoring_endpoints(app)


@step("preprocessing")
async def preprocess_request(request: GenerateRequest) -> Dict[str, Any]:
    """Preprocess the incoming request"""
    if not request.prompt or len(request.prompt.strip()) == 0:
        raise ValueError("Prompt cannot be empty")

    if request.max_tokens and (request.max_tokens < 1 or request.max_tokens > 4000):
        raise ValueError("max_tokens must be between 1 and 4000")

    if request.temperature and (request.temperature < 0 or request.temperature > 2):
        raise ValueError("temperature must be between 0 and 2")

    formatted_prompt = request.prompt.strip()

    return {
        "formatted_prompt": formatted_prompt,
        "max_tokens": request.max_tokens or 150,
        "temperature": request.temperature or 0.7,
        "user_id": request.user_id,
        "session_id": request.session_id
    }


@step("llm_api_call")
async def call_azure_openai(processed_data: Dict[str, Any]) -> Dict[str, Any]:
    """Make the actual LLM API call to Azure OpenAI"""
    try:
        response = await client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "user", "content": processed_data["formatted_prompt"]}
            ],
            max_tokens=processed_data["max_tokens"],
            temperature=processed_data["temperature"]
        )

        # NOTE: adapt this extraction based on actual SDK response structure
        content = response.choices[0].message.content
        usage = response.usage

        return {
            "content": content,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens
            },
            "model": getattr(response, "model", AZURE_OPENAI_DEPLOYMENT),
            "finish_reason": response.choices[0].finish_reason
        }

    except Exception as e:
        logger.error(f"Azure OpenAI API call failed: {e}")
        raise HTTPException(status_code=500, detail=f"LLM API call failed: {str(e)}")


@step("postprocessing")
async def postprocess_response(api_response: Dict[str, Any], request_monitor) -> Dict[str, Any]:
    """Post-process the LLM response"""
    content = api_response["content"]
    usage = api_response["usage"]

    if request_monitor and getattr(request_monitor, "sample", False) and getattr(request_monitor, "metrics", None):
        request_monitor.update_tokens(
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"]
        )
        request_monitor.update_response(content)

    return {
        "processed_content": content,
        "token_usage": usage,
        "model_used": api_response.get("model", AZURE_OPENAI_DEPLOYMENT),
        "finish_reason": api_response.get("finish_reason")
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest, fastapi_request: Request):
    """
    Generate text using LLM with comprehensive monitoring
    """
    request_monitor = getattr(fastapi_request.state, 'llm_monitor', None)
    request_id = getattr(fastapi_request.state, 'request_id', 'unknown')

    try:
        if request_monitor and request_monitor.sample and request_monitor.metrics:
            request_monitor.metrics.model = AZURE_OPENAI_DEPLOYMENT
            from llm_apm.utils.token_counter import token_counter
            input_tokens = token_counter.count_tokens(request.prompt, AZURE_OPENAI_DEPLOYMENT)
            request_monitor.update_tokens(input_tokens=input_tokens)

        request_monitor.start_step("preprocessing")
        processed_data = await preprocess_request(request)
        request_monitor.stop_current_step()

        request_monitor.start_step("llm_api_call")
        api_response = await call_azure_openai(processed_data)
        request_monitor.stop_current_step()

        request_monitor.start_step("postprocessing")
        final_response = await postprocess_response(api_response, request_monitor)
        request_monitor.stop_current_step()

        request_monitor.start_step("metrics_export")
        current_metrics = request_monitor.get_current_metrics()
        request_monitor.stop_current_step()

        response_data = GenerateResponse(
            response=final_response["processed_content"],
            metrics=current_metrics
        )

        logger.info(f"Successfully processed request {request_id}")
        return response_data

    except ValueError as e:
        if request_monitor:
            request_monitor.record_error(e, status_code=400)
        raise HTTPException(status_code=400, detail=str(e))

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Unexpected error in generate endpoint: {e}")
        if request_monitor:
            request_monitor.record_error(e, status_code=500)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/")
async def root():
    """Root endpoint with basic information"""
    return {
        "message": "LLM Application with Performance Monitoring",
        "version": "1.0.0",
        "endpoints": {
            "/generate": "Generate text using LLM",
            "/metrics": "Prometheus metrics",
            "/health": "Health check",
            "/llm-apm/status": "Monitoring status"
        },
        "model": AZURE_OPENAI_DEPLOYMENT,
        "monitoring": {
            "enabled": True,
            "storage": storage is not None,
            "prometheus": exporter is not None
        }
    }


@app.on_event("startup")
async def startup_event():
    """Application startup event"""
    logger.info("Starting LLM application with APM monitoring")
    logger.info(f"Using Azure OpenAI model: {AZURE_OPENAI_DEPLOYMENT}")
    logger.info(f"PostgreSQL storage: {'enabled' if storage else 'disabled'}")
    logger.info(f"Prometheus metrics: {'enabled' if exporter else 'disabled'}")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event"""
    logger.info("Shutting down LLM application")
    if monitor:
        monitor.shutdown()


# Error handlers
@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    request_monitor = getattr(request.state, 'llm_monitor', None)
    if request_monitor:
        request_monitor.record_error(exc, status_code=500)

    logger.error(f"Unhandled exception: {exc}")
    return {
        "error": "Internal server error",
        "detail": str(exc),
        "timestamp": datetime.utcnow().isoformat()
    }


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
