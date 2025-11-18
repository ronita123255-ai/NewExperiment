"""
Resource cleanup manager for ensuring proper cleanup of all resources.
"""

import cv2
import threading
from typing import List, Any, Callable
from contextlib import ExitStack

class CleanupManager:
    """
    Manages cleanup of all system resources to prevent memory leaks.
    """
    def __init__(self):
        self._resources = []
        self._lock = threading.Lock()
        
    def register(self, resource: Any, cleanup_method: str = None, cleanup_func: Callable = None):
        """
        Register a resource for cleanup.
        
        Args:
            resource: The resource to clean up
            cleanup_method: Name of the cleanup method on the resource
            cleanup_func: Optional custom cleanup function
        """
        with self._lock:
            self._resources.append((resource, cleanup_method, cleanup_func))
            
    def cleanup(self):
        """
        Clean up all registered resources safely.
        Handles exceptions individually to ensure all cleanups are attempted.
        """
        with self._lock:
            # Process resources in reverse order (LIFO)
            while self._resources:
                resource, method_name, cleanup_func = self._resources.pop()
                try:
                    if cleanup_func is not None:
                        cleanup_func(resource)
                    elif method_name is not None:
                        if hasattr(resource, method_name):
                            getattr(resource, method_name)()
                    # Special case for cv2.VideoCapture
                    elif isinstance(resource, cv2.VideoCapture):
                        resource.release()
                except Exception as e:
                    print(f"Error during cleanup of {resource}: {str(e)}")
                    
    def __enter__(self):
        """Support context manager protocol."""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Clean up when exiting context."""
        self.cleanup()