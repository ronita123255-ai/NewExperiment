"""
Optimized frame processing with caching and skip logic.
"""

# Try to import psutil but don't fail if not available
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    # Default to processing every frame if psutil not available
import cv2
import numpy as np
import threading
import psutil
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from collections import deque

@dataclass
class FrameMetrics:
    """Cached frame processing results."""
    ear: float = 0.0
    mar: float = 0.0
    lip_distance: float = 0.0
    head_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    landmarks: Optional[np.ndarray] = None
    timestamp: float = 0.0

class FrameProcessor:
    """
    Optimized frame processing with:
    - Frame conversion caching
    - Adaptive skip logic
    - Metric smoothing
    - Auto-calibration
    """
    def __init__(self, config: Dict):
        self.config = config
        self._lock = threading.Lock()
        
        # Caching
        self._last_gray = None
        self._last_rgb = None
        self._last_metrics: Optional[FrameMetrics] = None
        self._frame_hashes = {}  # Store frame hashes separately
        
        # Calibration
        self._ear_baseline = deque(maxlen=300)  # 10 seconds @ 30fps
        self._mar_baseline = deque(maxlen=90)   # 3 seconds
        self._calibrated = False
        
        # Skip logic
        self._process_every_n = 1
        self._frame_count = 0
        self._skip_threshold = 0.8  # Skip if CPU > 80%
        
        # Smoothing
        self._ear_history = deque(maxlen=3)
        self._mar_history = deque(maxlen=3)
        
        # Performance tracking
        self._process_times = deque(maxlen=30)
    
    def should_process_frame(self) -> bool:
        """Determine if frame should be processed based on load."""
        self._frame_count += 1
        
        # Always process during calibration
        if not self._calibrated:
            return True
        
            # Check CPU load and adjust skip rate if psutil is available
            if HAS_PSUTIL:
                try:
                    cpu_percent = psutil.cpu_percent()
                    if cpu_percent > self._skip_threshold * 100:
                        self._process_every_n = min(self._process_every_n + 1, 5)
                    else:
                        self._process_every_n = max(self._process_every_n - 1, 1)
                except Exception:
                    pass  # Default to current skip rate on error
            else:
                # No psutil, use fixed skip rate
                self._process_every_n = 1
                
        return self._frame_count % self._process_every_n == 0
    
    def get_frame_conversions(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cache and return frame conversions with proper memory management."""
        current_hash = hash(frame.tobytes())
        
        with self._lock:
            if (self._last_gray is not None and 
                current_hash == self._frame_hashes.get('last_frame')):
                return self._last_gray.copy(), self._last_rgb.copy()
            
            # Clear old cached frames to prevent memory leaks
            if self._last_gray is not None:
                del self._last_gray
            if self._last_rgb is not None:
                del self._last_rgb
            
            # Convert only once and ensure memory is properly managed
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Store hash in our dictionary
                self._frame_hashes['last_frame'] = current_hash
                
                # Store deep copies to prevent memory leaks
                self._last_gray = gray.copy()
                self._last_rgb = rgb.copy()
                
                # Return copies to ensure original cached data isn't modified
                return gray, rgb
            except Exception as e:
                print(f"Error in frame conversion: {str(e)}")
                raise  # Re-raise to allow proper error handling
                # Ensure cleanup on error
                if 'gray' in locals(): del gray
                if 'rgb' in locals(): del rgb
                return None, None
    
    def update_baseline(self, ear: float, mar: float):
        """Update baseline metrics for calibration."""
        self._ear_baseline.append(ear)
        self._mar_baseline.append(mar)
        
    def cleanup(self):
        """Release all resources and clear cached data."""
        with self._lock:
            # Clear cached frames
            if self._last_gray is not None:
                del self._last_gray
                self._last_gray = None
            if self._last_rgb is not None:
                del self._last_rgb
                self._last_rgb = None
            
            # Clear metric history
            self._ear_history.clear()
            self._mar_history.clear()
            self._process_times.clear()
            self._ear_baseline.clear()
            self._mar_baseline.clear()
            
            # Reset state
            self._calibrated = False
            self._frame_count = 0
            self._process_every_n = 1
            
    def __enter__(self):
        """Context manager entry."""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()
        self._mar_baseline.append(mar)
        
        # Mark calibrated after collecting enough samples
        if (len(self._ear_baseline) == self._ear_baseline.maxlen and
            len(self._mar_baseline) == self._mar_baseline.maxlen):
            self._calibrated = True
            
            # Calculate adaptive thresholds
            ear_mean = np.mean(self._ear_baseline)
            ear_std = np.std(self._ear_baseline)
            mar_mean = np.mean(self._mar_baseline)
            mar_std = np.std(self._mar_baseline)
            
            # Update thresholds (2 std below mean for EAR, 2 std above for MAR)
            self.config['EAR_THRESHOLD'] = ear_mean - (2 * ear_std)
            self.config['MAR_THRESHOLD'] = mar_mean + (2 * mar_std)
    
    def smooth_metrics(self, metrics: FrameMetrics) -> FrameMetrics:
        """Apply smoothing to reduce jitter."""
        self._ear_history.append(metrics.ear)
        self._mar_history.append(metrics.mar)
        
        # Simple moving average
        metrics.ear = sum(self._ear_history) / len(self._ear_history)
        metrics.mar = sum(self._mar_history) / len(self._mar_history)
        
        return metrics
    
    def track_performance(self, process_time: float):
        """Track processing time for adaptive skip logic."""
        self._process_times.append(process_time)
        
        # Adjust skip logic based on moving average
        avg_time = np.mean(self._process_times)
        target_time = 1.0 / 30  # Target 30 FPS
        
        if avg_time > target_time:
            self._skip_threshold = max(self._skip_threshold - 0.05, 0.6)
        else:
            self._skip_threshold = min(self._skip_threshold + 0.05, 0.9)
    
    def get_cached_metrics(self) -> Optional[FrameMetrics]:
        """Get last computed metrics (thread-safe)."""
        with self._lock:
            return self._last_metrics
    
    def update_cached_metrics(self, metrics: FrameMetrics):
        """Update cached metrics (thread-safe)."""
        with self._lock:
            self._last_metrics = metrics
    
    def optimize_display(self, frame: np.ndarray, metrics: Dict) -> np.ndarray:
        """Optimize UI rendering."""
        # Create overlay once
        overlay = np.zeros_like(frame)
        
        # Batch text rendering
        texts = [
            (f"EAR: {metrics['ear']:.3f}", (10, 30)),
            (f"MAR: {metrics['mar']:.3f}", (10, 60)),
            (f"PERCLOS: {metrics['perclos']:.1f}%", (10, 90)),
            (f"Events: {metrics['drowsy_events']}", (10, 120)),
            (f"Yawns: {metrics['yawns']}", (10, 150))
        ]
        
        # Single call to draw all text
        for text, pos in texts:
            cv2.putText(overlay, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (255, 255, 255), 2)
        
        # Single alpha blend
        alpha = 0.8
        return cv2.addWeighted(frame, alpha, overlay, 1-alpha, 0)