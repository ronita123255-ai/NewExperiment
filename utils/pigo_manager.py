"""
Efficient Pigo integration with smart failback.
"""
import os
import ctypes
import numpy as np
import threading
import logging
from typing import Optional, Tuple, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class PigoLandmarks:
    """Pigo landmark detection results."""
    left_eye_x: int = 0
    left_eye_y: int = 0
    right_eye_x: int = 0
    right_eye_y: int = 0
    mouth_left_x: int = 0
    mouth_left_y: int = 0
    mouth_right_x: int = 0
    mouth_right_y: int = 0
    nose_x: int = 0
    nose_y: int = 0
    success: int = 0

class PigoManager:
    """
    Efficient Pigo integration with:
    - Smart failback logic
    - Result caching
    - Performance monitoring
    - Adaptive switching
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self._lock = threading.Lock()
        
        # Pigo state
        self.pigo_available = False
        self._libpigo = None
        self._detect_landmarks_func = None
        
        # Caching
        self._last_frame_hash = None
        self._last_result: Optional[PigoLandmarks] = None
        
        # Performance tracking
        self._pigo_success_rate = 1.0  # Start optimistic
        self._consecutive_failures = 0
        self._total_attempts = 0
        self._successful_attempts = 0
        
        # Initialize
        self._init_pigo()
    
    def _init_pigo(self):
        """Initialize Pigo with proper error handling."""
        try:
            # Look for library in multiple locations
            lib_paths = [
                './libpigo.so',
                os.path.join(os.path.dirname(__file__), 'libpigo.so'),
                '/usr/local/lib/libpigo.so',
                '/usr/lib/libpigo.so'
            ]
            
            for path in lib_paths:
                if os.path.exists(path):
                    try:
                        self._libpigo = ctypes.cdll.LoadLibrary(path)
                        break
                    except Exception as e:
                        logger.debug(f"Failed to load {path}: {e}")
                        continue
            
            if not self._libpigo:
                logger.warning("Pigo library not found")
                return
            
            # Setup function
            self._detect_landmarks_func = self._libpigo.DetectLandmarks
            self._detect_landmarks_func.argtypes = [
                ctypes.POINTER(ctypes.c_ubyte),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(PigoLandmarks)
            ]
            self._detect_landmarks_func.restype = ctypes.c_int
            
            self.pigo_available = True
            logger.info("Pigo initialized successfully")
            
        except Exception as e:
            logger.warning(f"Pigo initialization failed: {e}")
            self.pigo_available = False
    
    def should_use_pigo(self, frame_width: int) -> bool:
        """
        Determine if Pigo should be used based on:
        - Previous success rate
        - Frame size
        - System load
        """
        if not self.pigo_available:
            return False
        
        # Skip if recent performance is poor
        if self._pigo_success_rate < 0.5:
            return False
        
        # Skip for very large frames
        if frame_width > 1280:
            return False
        
        # Check system load
        try:
            import psutil
            if psutil.cpu_percent() > 80:
                return False
        except ImportError:
            pass
        
        return True
    
    def detect_landmarks(self, gray_frame: np.ndarray) -> Optional[PigoLandmarks]:
        """
        Detect landmarks with caching and performance tracking.
        """
        if not self.pigo_available:
            return None
        
        # Check frame hash for cache hit
        current_hash = hash(gray_frame.tobytes())
        with self._lock:
            if current_hash == self._last_frame_hash:
                return self._last_result
        
        # Ensure contiguous array
        if not gray_frame.flags['C_CONTIGUOUS']:
            gray_frame = np.ascontiguousarray(gray_frame)
        
        try:
            # Prepare landmark struct
            landmarks = PigoLandmarks()
            h, w = gray_frame.shape[:2]
            
            # Get frame buffer
            buf = gray_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
            
            # Detect landmarks
            result = self._detect_landmarks_func(buf, w, h, ctypes.byref(landmarks))
            
            self._total_attempts += 1
            
            if result == 0 and landmarks.success:
                self._successful_attempts += 1
                self._consecutive_failures = 0
                
                # Cache successful result
                with self._lock:
                    self._last_frame_hash = current_hash
                    self._last_result = landmarks
                
                # Update success rate
                self._update_success_rate()
                
                return landmarks
            else:
                self._consecutive_failures += 1
                self._update_success_rate()
                return None
            
        except Exception as e:
            logger.error(f"Pigo detection error: {e}")
            self._consecutive_failures += 1
            self._update_success_rate()
            return None
    
    def _update_success_rate(self):
        """Update success rate with exponential moving average."""
        if self._total_attempts < 1:
            return
        
        current_rate = self._successful_attempts / self._total_attempts
        alpha = 0.1  # Smoothing factor
        
        self._pigo_success_rate = (
            (1 - alpha) * self._pigo_success_rate +
            alpha * current_rate
        )
        
        # Reset counters periodically
        if self._total_attempts > 1000:
            self._total_attempts = int(self._total_attempts * 0.1)
            self._successful_attempts = int(self._successful_attempts * 0.1)
        
        # Disable if consistently failing
        if self._consecutive_failures > 50:
            logger.warning("Pigo disabled due to consecutive failures")
            self.pigo_available = False
    
    def get_metrics(self) -> Dict:
        """Get performance metrics."""
        return {
            'success_rate': self._pigo_success_rate,
            'total_attempts': self._total_attempts,
            'consecutive_failures': self._consecutive_failures
        }