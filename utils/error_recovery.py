"""
Error recovery and retry logic for critical operations.
"""
import time
import logging
import threading
from typing import Callable, Any, Optional, Dict
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class RetryPolicy:
    """Configurable retry policy with backoff."""
    
    def __init__(self, max_attempts: int = 3, 
                 base_delay: float = 1.0,
                 max_delay: float = 30.0,
                 exponential: bool = True):
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential = exponential
    
    def get_delay(self, attempt: int) -> float:
        """Calculate delay for current attempt."""
        if self.exponential:
            delay = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        else:
            delay = min(self.base_delay * attempt, self.max_delay)
        return delay

class ErrorRecovery:
    """
    Manages error recovery for critical operations with:
    - Configurable retry policies
    - Circuit breaker pattern
    - Health monitoring
    - Automatic failover
    """
    
    def __init__(self):
        self._lock = threading.Lock()
        self._circuit_breakers = {}
        self._health_checks = {}
        self._retry_policies = {}
        self._fallbacks = {}
        
        # Default policies
        self._setup_defaults()
    
    def _setup_defaults(self):
        """Configure default retry policies."""
        self._retry_policies.update({
            'camera': RetryPolicy(
                max_attempts=5,
                base_delay=0.5,
                max_delay=5.0
            ),
            'whatsapp': RetryPolicy(
                max_attempts=3,
                base_delay=1.0,
                max_delay=10.0
            ),
            'detection': RetryPolicy(
                max_attempts=3,
                base_delay=0.1,
                max_delay=1.0
            )
        })
    
    def register_health_check(self, name: str, 
                            check_func: Callable[[], bool],
                            interval: float = 5.0):
        """Register a health check for a component."""
        with self._lock:
            self._health_checks[name] = {
                'func': check_func,
                'interval': interval,
                'last_check': None,
                'healthy': True
            }
    
    def register_fallback(self, name: str, 
                         fallback_func: Callable[..., Any]):
        """Register a fallback function for a component."""
        with self._lock:
            self._fallbacks[name] = fallback_func
    
    def is_healthy(self, name: str) -> bool:
        """Check if component is healthy, running check if needed."""
        with self._lock:
            if name not in self._health_checks:
                return True  # Assume healthy if no check registered
            
            check = self._health_checks[name]
            now = datetime.now()
            
            # Run check if interval elapsed
            if (check['last_check'] is None or
                (now - check['last_check']).total_seconds() >= check['interval']):
                try:
                    check['healthy'] = check['func']()
                    check['last_check'] = now
                except Exception as e:
                    logger.error(f"Health check failed for {name}: {e}")
                    check['healthy'] = False
            
            return check['healthy']
    
    def execute_with_recovery(self, name: str, func: Callable,
                            *args, **kwargs) -> Any:
        """Execute function with retry and circuit breaker."""
        if not self.is_healthy(name):
            logger.warning(f"{name} circuit breaker open, using fallback")
            return self._handle_fallback(name, *args, **kwargs)
        
        policy = self._retry_policies.get(name)
        if not policy:
            return func(*args, **kwargs)
        
        last_error = None
        for attempt in range(1, policy.max_attempts + 1):
            try:
                result = func(*args, **kwargs)
                self._record_success(name)
                return result
            
            except Exception as e:
                last_error = e
                logger.warning(
                    f"{name} attempt {attempt}/{policy.max_attempts} failed: {e}"
                )
                
                if attempt < policy.max_attempts:
                    delay = policy.get_delay(attempt)
                    time.sleep(delay)
                    continue
                
                # Max attempts reached
                self._record_failure(name)
                return self._handle_fallback(name, *args, **kwargs)
        
        raise last_error
    
    def _record_success(self, name: str):
        """Record successful operation."""
        with self._lock:
            if name in self._circuit_breakers:
                self._circuit_breakers[name]['failures'] = 0
    
    def _record_failure(self, name: str):
        """Record failed operation."""
        with self._lock:
            if name not in self._circuit_breakers:
                self._circuit_breakers[name] = {
                    'failures': 0,
                    'last_failure': None
                }
            
            breaker = self._circuit_breakers[name]
            breaker['failures'] += 1
            breaker['last_failure'] = datetime.now()
    
    def _handle_fallback(self, name: str, *args, **kwargs) -> Any:
        """Execute fallback if available."""
        fallback = self._fallbacks.get(name)
        if fallback:
            try:
                return fallback(*args, **kwargs)
            except Exception as e:
                logger.error(f"Fallback for {name} failed: {e}")
                raise
        raise RuntimeError(f"No fallback available for {name}")

class ResourceManager:
    """
    Manages critical resources with proper cleanup and recovery:
    - Camera connection
    - Alert subsystems
    - Network services
    """
    
    def __init__(self):
        self.recovery = ErrorRecovery()
        self._resources = {}
        self._lock = threading.Lock()
    
    def register_resource(self, name: str, 
                         setup_func: Callable[[], Any],
                         cleanup_func: Callable[[Any], None],
                         health_check: Optional[Callable[[Any], bool]] = None):
        """Register a managed resource."""
        with self._lock:
            self._resources[name] = {
                'instance': None,
                'setup': setup_func,
                'cleanup': cleanup_func,
                'health_check': health_check
            }
    
    def get_resource(self, name: str) -> Any:
        """Get or initialize a resource."""
        with self._lock:
            if name not in self._resources:
                raise KeyError(f"Resource {name} not registered")
            
            resource = self._resources[name]
            
            # Initialize if needed
            if resource['instance'] is None:
                try:
                    resource['instance'] = self.recovery.execute_with_recovery(
                        name,
                        resource['setup']
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize {name}: {e}")
                    raise
            
            # Check health if check exists
            if (resource['health_check'] and 
                not resource['health_check'](resource['instance'])):
                self.cleanup_resource(name)
                return self.get_resource(name)  # Retry
            
            return resource['instance']
    
    def cleanup_resource(self, name: str):
        """Cleanup a specific resource."""
        with self._lock:
            if name not in self._resources:
                return
            
            resource = self._resources[name]
            if resource['instance'] is not None:
                try:
                    resource['cleanup'](resource['instance'])
                except Exception as e:
                    logger.error(f"Error cleaning up {name}: {e}")
                finally:
                    resource['instance'] = None
    
    def cleanup_all(self):
        """Cleanup all resources."""
        with self._lock:
            for name in list(self._resources.keys()):
                self.cleanup_resource(name)