"""
Thread-safe logging with buffered writes and rotation.
"""
import os
import logging
import threading
import queue
import time
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Optional

class AsyncRotatingFileHandler(RotatingFileHandler):
    """Thread-safe file handler with buffered writes."""
    
    def __init__(self, filename, mode='a', maxBytes=0, backupCount=0, 
                 encoding=None, delay=False):
        super().__init__(filename, mode, maxBytes, backupCount, encoding, delay)
        self.queue = queue.Queue(maxsize=1000)  # Buffer up to 1000 messages
        self.writer_thread = threading.Thread(
            target=self._writer_loop,
            daemon=True
        )
        self.stop_event = threading.Event()
        self.writer_thread.start()
    
    def emit(self, record):
        """Queue record for async writing."""
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            # If queue full, drop oldest message
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(record)
            except:
                pass
    
    def _writer_loop(self):
        """Background thread that writes queued records."""
        while not self.stop_event.is_set():
            try:
                record = self.queue.get(timeout=0.1)
                super().emit(record)
                self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in log writer: {e}")
    
    def close(self):
        """Flush queue and stop writer thread."""
        self.stop_event.set()
        try:
            while not self.queue.empty():
                record = self.queue.get_nowait()
                super().emit(record)
                self.queue.task_done()
        except:
            pass
        if self.writer_thread.is_alive():
            self.writer_thread.join(timeout=1.0)
        super().close()

class LoggingManager:
    """Centralized logging with async writes and rotation."""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # Configure root logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Create handlers
        self.handlers = {}
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Setup different log files for different purposes."""
        handlers = {
            'detection': {
                'filename': 'detection.log',
                'maxBytes': 5 * 1024 * 1024,  # 5MB
                'backupCount': 5
            },
            'alerts': {
                'filename': 'alerts.log',
                'maxBytes': 2 * 1024 * 1024,  # 2MB
                'backupCount': 3
            },
            'errors': {
                'filename': 'errors.log',
                'maxBytes': 1 * 1024 * 1024,  # 1MB
                'backupCount': 3
            }
        }
        
        for name, config in handlers.items():
            handler = AsyncRotatingFileHandler(
                filename=os.path.join(self.log_dir, config['filename']),
                maxBytes=config['maxBytes'],
                backupCount=config['backupCount']
            )
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            ))
            self.handlers[name] = handler
    
    def get_logger(self, name: str) -> logging.Logger:
        """Get a logger with appropriate handlers."""
        logger = logging.getLogger(name)
        
        # Add handlers based on logger name
        if 'detection' in name.lower():
            logger.addHandler(self.handlers['detection'])
        elif 'alert' in name.lower():
            logger.addHandler(self.handlers['alerts'])
        
        # Always add error handler
        logger.addHandler(self.handlers['errors'])
        
        return logger
    
    def cleanup(self):
        """Close all handlers properly."""
        for handler in self.handlers.values():
            try:
                handler.close()
            except:
                pass