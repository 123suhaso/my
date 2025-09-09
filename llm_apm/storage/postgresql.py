"""
PostgreSQL storage implementation for LLM metrics
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional
from sqlalchemy import create_engine, Column, String, Integer, Float, Boolean, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy import func, and_
import uuid

from .base import BaseStorage
from ..core.metrics import RequestMetrics
from ..config.settings import config

logger = logging.getLogger(__name__)

Base = declarative_base()


class MetricsRecord(Base):
    """SQLAlchemy model for metrics storage"""
    __tablename__ = 'llm_metrics'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(String(255), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    
    # Latency metrics
    total_latency_ms = Column(Float, nullable=False)
    preprocessing_ms = Column(Float, default=0.0)
    llm_api_call_ms = Column(Float, default=0.0)
    postprocessing_ms = Column(Float, default=0.0)
    metrics_export_ms = Column(Float, default=0.0)
    
    # Token metrics
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    
    # Cost metrics
    estimated_cost_usd = Column(Float, default=0.0)
    
    # Request details
    model = Column(String(100), nullable=False, index=True)
    endpoint = Column(String(255), nullable=False)
    user_id = Column(String(255), index=True)
    session_id = Column(String(255), index=True)
    
    # Error tracking
    error = Column(Boolean, default=False, index=True)
    error_message = Column(Text)
    error_type = Column(String(100))
    
    # HTTP details
    status_code = Column(Integer, default=200)
    request_size_bytes = Column(Integer, default=0)
    response_size_bytes = Column(Integer, default=0)
    
    def to_request_metrics(self) -> RequestMetrics:
        """Convert database record to RequestMetrics object"""
        return RequestMetrics(
            request_id=self.request_id,
            timestamp=self.timestamp,
            total_latency_ms=self.total_latency_ms,
            preprocessing_ms=self.preprocessing_ms,
            llm_api_call_ms=self.llm_api_call_ms,
            postprocessing_ms=self.postprocessing_ms,
            metrics_export_ms=self.metrics_export_ms,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd,
            model=self.model,
            endpoint=self.endpoint,
            user_id=self.user_id,
            session_id=self.session_id,
            error=self.error,
            error_message=self.error_message,
            error_type=self.error_type,
            status_code=self.status_code,
            request_size_bytes=self.request_size_bytes,
            response_size_bytes=self.response_size_bytes
        )
    
    @classmethod
    def from_request_metrics(cls, metrics: RequestMetrics) -> 'MetricsRecord':
        """Create database record from RequestMetrics object"""
        return cls(
            request_id=metrics.request_id,
            timestamp=metrics.timestamp,
            total_latency_ms=metrics.total_latency_ms,
            preprocessing_ms=metrics.preprocessing_ms,
            llm_api_call_ms=metrics.llm_api_call_ms,
            postprocessing_ms=metrics.postprocessing_ms,
            metrics_export_ms=metrics.metrics_export_ms,
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
            total_tokens=metrics.total_tokens,
            estimated_cost_usd=metrics.estimated_cost_usd,
            model=metrics.model,
            endpoint=metrics.endpoint,
            user_id=metrics.user_id,
            session_id=metrics.session_id,
            error=metrics.error,
            error_message=metrics.error_message,
            error_type=metrics.error_type,
            status_code=metrics.status_code,
            request_size_bytes=metrics.request_size_bytes,
            response_size_bytes=metrics.response_size_bytes
        )


class PostgreSQLStorage(BaseStorage):
    """PostgreSQL implementation of metrics storage"""
    
    def __init__(self, connection_url: Optional[str] = None):
        self.connection_url = connection_url or config.postgresql_url
        self.engine = None
        self.SessionLocal = None
        self._initialize_db()
    
    def _initialize_db(self):
        """Initialize database connection and create tables"""
        try:
            self.engine = create_engine(
                self.connection_url,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                echo=False  # Set to True for SQL debugging
            )
            
            # Create tables
            Base.metadata.create_all(bind=self.engine)
            
            # Create session factory
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            
            logger.info("PostgreSQL storage initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL storage: {e}")
            raise
    
    def _get_session(self) -> Session:
        """Get database session"""
        if not self.SessionLocal:
            raise RuntimeError("Database not initialized")
        return self.SessionLocal()
    
    def store_metrics(self, metrics: RequestMetrics) -> bool:
        """Store request metrics in PostgreSQL"""
        session = self._get_session()
        try:
            record = MetricsRecord.from_request_metrics(metrics)
            session.add(record)
            session.commit()
            
            logger.debug(f"Stored metrics for request {metrics.request_id}")
            return True
            
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to store metrics: {e}")
            return False
        finally:
            session.close()
    
    def get_metrics(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 1000
    ) -> List[RequestMetrics]:
        """Retrieve metrics within time range"""
        session = self._get_session()
        try:
            query = session.query(MetricsRecord)
            
            if start_time:
                query = query.filter(MetricsRecord.timestamp >= start_time)
            if end_time:
                query = query.filter(MetricsRecord.timestamp <= end_time)
            
            records = query.order_by(MetricsRecord.timestamp.desc()).limit(limit).all()
            return [record.to_request_metrics() for record in records]
            
        except Exception as e:
            logger.error(f"Failed to retrieve metrics: {e}")
            return []
        finally:
            session.close()
    
    def get_aggregated_metrics(self, time_window_minutes: int = 60) -> Dict[str, Any]:
        """Get aggregated metrics for time window"""
        session = self._get_session()
        try:
            cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=time_window_minutes)
            
            # Basic aggregations
            result = session.query(
                func.count(MetricsRecord.id).label('total_requests'),
                func.count(func.nullif(MetricsRecord.error, False)).label('error_count'),
                func.avg(MetricsRecord.total_latency_ms).label('avg_latency_ms'),
                func.avg(MetricsRecord.estimated_cost_usd).label('avg_cost_usd'),
                func.sum(MetricsRecord.total_tokens).label('total_tokens'),
                func.sum(MetricsRecord.estimated_cost_usd).label('total_cost_usd'),
                func.avg(MetricsRecord.preprocessing_ms).label('avg_preprocessing_ms'),
                func.avg(MetricsRecord.llm_api_call_ms).label('avg_llm_api_call_ms'),
                func.avg(MetricsRecord.postprocessing_ms).label('avg_postprocessing_ms'),
                func.avg(MetricsRecord.metrics_export_ms).label('avg_metrics_export_ms')
            ).filter(MetricsRecord.timestamp >= cutoff_time).first()
            
            if not result or result.total_requests == 0:
                return {
                    "time_window_minutes": time_window_minutes,
                    "total_requests": 0,
                    "error_count": 0,
                    "error_rate": 0.0,
                    "avg_latency_ms": 0.0,
                    "avg_cost_usd": 0.0,
                    "total_tokens": 0,
                    "total_cost_usd": 0.0,
                    "step_breakdown": {
                        "avg_preprocessing_ms": 0.0,
                        "avg_llm_api_call_ms": 0.0,
                        "avg_postprocessing_ms": 0.0,
                        "avg_metrics_export_ms": 0.0
                    },
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
            
            error_rate = (result.error_count or 0) / result.total_requests if result.total_requests > 0 else 0.0
            
            return {
                "time_window_minutes": time_window_minutes,
                "total_requests": result.total_requests,
                "error_count": result.error_count or 0,
                "error_rate": error_rate,
                "avg_latency_ms": float(result.avg_latency_ms or 0.0),
                "avg_cost_usd": float(result.avg_cost_usd or 0.0),
                "total_tokens": int(result.total_tokens or 0),
                "total_cost_usd": float(result.total_cost_usd or 0.0),
                "step_breakdown": {
                    "avg_preprocessing_ms": float(result.avg_preprocessing_ms or 0.0),
                    "avg_llm_api_call_ms": float(result.avg_llm_api_call_ms or 0.0),
                    "avg_postprocessing_ms": float(result.avg_postprocessing_ms or 0.0),
                    "avg_metrics_export_ms": float(result.avg_metrics_export_ms or 0.0)
                },
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to get aggregated metrics: {e}")
            return {}
        finally:
            session.close()
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics by model"""
        session = self._get_session()
        try:
            results = session.query(
                MetricsRecord.model,
                func.count(MetricsRecord.id).label('request_count'),
                func.sum(MetricsRecord.total_tokens).label('total_tokens'),
                func.sum(MetricsRecord.estimated_cost_usd).label('total_cost'),
                func.avg(MetricsRecord.total_latency_ms).label('avg_latency'),
                func.count(func.nullif(MetricsRecord.error, False)).label('error_count')
            ).group_by(MetricsRecord.model).all()
            
            model_stats = {}
            for result in results:
                error_rate = (result.error_count or 0) / result.request_count if result.request_count > 0 else 0.0
                
                model_stats[result.model] = {
                    "request_count": result.request_count,
                    "total_tokens": int(result.total_tokens or 0),
                    "total_cost": float(result.total_cost or 0.0),
                    "avg_latency_ms": float(result.avg_latency or 0.0),
                    "error_count": result.error_count or 0,
                    "error_rate": error_rate,
                    "avg_cost_usd": float(result.total_cost or 0.0) / result.request_count if result.request_count > 0 else 0.0
                }
            
            return model_stats
            
        except Exception as e:
            logger.error(f"Failed to get model stats: {e}")
            return {}
        finally:
            session.close()
    
    def cleanup_old_data(self, days_to_keep: int = 30) -> int:
        """Clean up old metrics data"""
        session = self._get_session()
        try:
            cutoff_time = datetime.now(timezone.utc) - timedelta(days=days_to_keep)
            
            deleted_count = session.query(MetricsRecord).filter(
                MetricsRecord.timestamp < cutoff_time
            ).delete()
            
            session.commit()
            logger.info(f"Cleaned up {deleted_count} old metrics records")
            return deleted_count
            
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to cleanup old data: {e}")
            return 0
        finally:
            session.close()
    
    def get_time_series_data(
        self, 
        start_time: datetime, 
        end_time: datetime, 
        interval_minutes: int = 5
    ) -> List[Dict[str, Any]]:
        """Get time series data for dashboard visualization"""
        session = self._get_session()
        try:
            # PostgreSQL specific time bucketing
            time_bucket = func.date_trunc('minute', 
                func.to_timestamp(
                    (func.extract('epoch', MetricsRecord.timestamp) / (interval_minutes * 60)).cast(Integer) * (interval_minutes * 60)
                )
            ).label('time_bucket')
            
            results = session.query(
                time_bucket,
                func.count(MetricsRecord.id).label('request_count'),
                func.avg(MetricsRecord.total_latency_ms).label('avg_latency_ms'),
                func.avg(MetricsRecord.estimated_cost_usd).label('avg_cost_usd'),
                func.sum(MetricsRecord.total_tokens).label('total_tokens'),
                func.count(func.nullif(MetricsRecord.error, False)).label('error_count')
            ).filter(
                and_(
                    MetricsRecord.timestamp >= start_time,
                    MetricsRecord.timestamp <= end_time
                )
            ).group_by(time_bucket).order_by(time_bucket).all()
            
            time_series = []
            for result in results:
                error_rate = (result.error_count or 0) / result.request_count if result.request_count > 0 else 0.0
                
                time_series.append({
                    "timestamp": result.time_bucket.isoformat(),
                    "request_count": result.request_count,
                    "avg_latency_ms": float(result.avg_latency_ms or 0.0),
                    "avg_cost_usd": float(result.avg_cost_usd or 0.0),
                    "total_tokens": int(result.total_tokens or 0),
                    "error_count": result.error_count or 0,
                    "error_rate": error_rate
                })
            
            return time_series
            
        except Exception as e:
            logger.error(f"Failed to get time series data: {e}")
            return []
        finally:
            session.close()
    
    def health_check(self) -> bool:
        """Check if PostgreSQL storage is healthy"""
        try:
            session = self._get_session()
            # Simple query to test connection
            session.execute("SELECT 1")
            session.close()
            return True
        except Exception as e:
            logger.error(f"PostgreSQL health check failed: {e}")
            return False
    
    def close(self):
        """Close database connections"""
        try:
            if self.engine:
                self.engine.dispose()
            logger.info("PostgreSQL storage connections closed")
        except Exception as e:
            logger.error(f"Error closing PostgreSQL storage: {e}")


def create_storage_from_config() -> PostgreSQLStorage:
    """Create PostgreSQL storage from configuration"""
    return PostgreSQLStorage(config.postgresql_url)