"""
Decorators for step-wise tracking in LLM applications
"""

import functools
import time
from typing import Any, Callable, Optional
from contextvars import ContextVar
from .timer import Timer
import logging

logger = logging.getLogger(__name__)

# Context variable to store current step timer
current_step_timer: ContextVar[Optional[dict]] = ContextVar('current_step_timer', default=None)


def step(step_name: str):
    """
    Decorator to track execution time of a specific step
    
    Args:
        step_name: Name of the step to track
    
    Usage:
        @llm_apm.step("preprocessing")
        def preprocess_input(data):
            # Your preprocessing logic
            return processed_data
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            timer = Timer()
            timer.start()
            
            # Get current context
            context = current_step_timer.get() or {}
            context[step_name] = {"start_time": timer.start_time, "timer": timer}
            current_step_timer.set(context)
            
            try:
                result = func(*args, **kwargs)
                duration_ms = timer.stop() * 1000
                
                # Update context with duration
                context[step_name].update({
                    "duration_ms": duration_ms,
                    "success": True,
                    "error": None
                })
                current_step_timer.set(context)
                
                logger.debug(f"Step '{step_name}' completed in {duration_ms:.2f}ms")
                return result
                
            except Exception as e:
                duration_ms = timer.stop() * 1000
                
                # Update context with error
                context[step_name].update({
                    "duration_ms": duration_ms,
                    "success": False,
                    "error": str(e)
                })
                current_step_timer.set(context)
                
                logger.error(f"Step '{step_name}' failed after {duration_ms:.2f}ms: {e}")
                raise
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            timer = Timer()
            timer.start()
            
            # Get current context
            context = current_step_timer.get() or {}
            context[step_name] = {"start_time": timer.start_time, "timer": timer}
            current_step_timer.set(context)
            
            try:
                result = await func(*args, **kwargs)
                duration_ms = timer.stop() * 1000
                
                # Update context with duration
                context[step_name].update({
                    "duration_ms": duration_ms,
                    "success": True,
                    "error": None
                })
                current_step_timer.set(context)
                
                logger.debug(f"Step '{step_name}' completed in {duration_ms:.2f}ms")
                return result
                
            except Exception as e:
                duration_ms = timer.stop() * 1000
                
                # Update context with error
                context[step_name].update({
                    "duration_ms": duration_ms,
                    "success": False,
                    "error": str(e)
                })
                current_step_timer.set(context)
                
                logger.error(f"Step '{step_name}' failed after {duration_ms:.2f}ms: {e}")
                raise
        
        # Return appropriate wrapper based on function type
        if hasattr(func, '__code__') and func.__code__.co_flags & 0x80:  # CO_COROUTINE
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


def get_current_step_metrics() -> dict:
    """Get metrics for all tracked steps in current context"""
    context = current_step_timer.get() or {}
    
    metrics = {}
    for step_name, step_data in context.items():
        if "duration_ms" in step_data:
            metrics[f"{step_name}_ms"] = step_data["duration_ms"]
        else:
            # Step is still running
            timer = step_data.get("timer")
            if timer:
                metrics[f"{step_name}_ms"] = timer.elapsed_ms
    
    return metrics


def clear_step_context():
    """Clear the current step tracking context"""
    current_step_timer.set(None)


class StepTracker:
    """Class-based step tracker for more complex scenarios"""
    
    def __init__(self):
        self.steps = {}
        self.start_time = None
        
    def start_tracking(self):
        """Start overall tracking"""
        self.start_time = time.perf_counter()
        self.steps.clear()
    
    def track_step(self, step_name: str):
        """Context manager for tracking a step"""
        return StepContext(self, step_name)
    
    def add_step_duration(self, step_name: str, duration_ms: float, success: bool = True, error: str = None):
        """Manually add step duration"""
        self.steps[step_name] = {
            "duration_ms": duration_ms,
            "success": success,
            "error": error,
            "timestamp": time.time()
        }
    
    def get_step_metrics(self) -> dict:
        """Get all step metrics"""
        metrics = {}
        for step_name, step_data in self.steps.items():
            metrics[f"{step_name}_ms"] = step_data["duration_ms"]
        return metrics
    
    def get_total_duration(self) -> float:
        """Get total duration since start_tracking was called"""
        if self.start_time is None:
            return 0.0
        return (time.perf_counter() - self.start_time) * 1000
    
    def reset(self):
        """Reset the tracker"""
        self.steps.clear()
        self.start_time = None


class StepContext:
    """Context manager for step tracking"""
    
    def __init__(self, tracker: StepTracker, step_name: str):
        self.tracker = tracker
        self.step_name = step_name
        self.timer = Timer()
    
    def __enter__(self):
        self.timer.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_ms = self.timer.stop() * 1000
        success = exc_type is None
        error = str(exc_val) if exc_val else None
        
        self.tracker.add_step_duration(
            self.step_name, 
            duration_ms, 
            success, 
            error
        )
        
        if exc_type:
            logger.error(f"Step '{self.step_name}' failed after {duration_ms:.2f}ms: {exc_val}")
        else:
            logger.debug(f"Step '{self.step_name}' completed in {duration_ms:.2f}ms")