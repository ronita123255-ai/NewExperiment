"""
Core detection system with proper thread safety and resource management.
"""
import cv2
import numpy as np
import threading
import queue
import time
from datetime import datetime
from collections import deque
import logging
from typing import Optional, Tuple, Dict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DriverMonitoringSystem:
    """
    Thread-safe driver monitoring system that handles:
    - Camera frame capture in producer thread
    - Face/landmark detection in consumer thread
    - Alert management with proper resource cleanup
    - Metrics computation and state tracking
    """
    def __init__(self, config: Dict):
        # Configuration
        self.config = config
        
        # Thread synchronization
        self._lock = threading.Lock()  # Protects shared state
        self._frame_queue = queue.Queue(maxsize=2)  # Only keep latest frames
        self._stop_event = threading.Event()
        
        # Capture thread
        self._capture_thread = None
        self._camera: Optional[cv2.VideoCapture] = None
        
        # Detection state (protected by lock)
        self._detection_active = False
        self._alert_active = False
        self._ear_value = 0.0
        self._mar_value = 0.0
        self._perclos = 0.0
        self._lip_distance = 0.0
        
        # Counters and history (protected by lock)
        self._closed_eyes_frames = 0
        self._yawn_frames = 0
        self._total_drowsy_events = 0
        self._total_yawns = 0
        self._eye_state_history = deque(maxlen=config.get('PERCLOS_WINDOW', 180))
        self._mar_baseline_history = deque(maxlen=config.get('MAR_BASELINE_FRAMES', 90))
        
        # Alert threads (managed with proper cleanup)
        self._alert_threads = []
        
    def start(self):
        """Start monitoring with proper thread initialization."""
        if self._detection_active:
            logger.warning("Detection already running")
            return False
            
        try:
            # Initialize camera with fallback
            self._camera = self._init_camera()
            if not self._camera or not self._camera.isOpened():
                raise RuntimeError("Failed to initialize camera")
            
            # Start capture thread
            self._stop_event.clear()
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                daemon=True
            )
            self._capture_thread.start()
            
            with self._lock:
                self._detection_active = True
            
            logger.info("Detection system started successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start detection: {e}")
            self.cleanup()
            return False
    
    def stop(self):
        """Stop all threads and cleanup resources safely."""
        self._stop_event.set()
        
        if self._capture_thread:
            self._capture_thread.join(timeout=1.0)
        
        self.cleanup()
        
        with self._lock:
            self._detection_active = False
    
    def cleanup(self):
        """Release resources with proper error handling."""
        # Camera cleanup
        if self._camera:
            try:
                self._camera.release()
            except Exception as e:
                logger.error(f"Error releasing camera: {e}")
            finally:
                self._camera = None
        
        # Clear queues
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break
        
        # Stop alert threads
        for thread in self._alert_threads:
            if thread.is_alive():
                try:
                    thread.join(timeout=0.5)
                except Exception as e:
                    logger.error(f"Error stopping alert thread: {e}")
        self._alert_threads.clear()
    
    def _init_camera(self) -> Optional[cv2.VideoCapture]:
        """Initialize camera with fallback options."""
        camera_indexes = [
            self.config.get('CAMERA_INDEX', 0),
            0,  # Fallback to default
            -1  # Last resort
        ]
        
        for idx in camera_indexes:
            try:
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    # Set resolution if specified
                    if 'FRAME_WIDTH' in self.config:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 
                               self.config['FRAME_WIDTH'])
                    if 'FRAME_HEIGHT' in self.config:
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,
                               self.config['FRAME_HEIGHT'])
                    logger.info(f"Camera initialized on index {idx}")
                    return cap
            except Exception as e:
                logger.warning(f"Failed to open camera {idx}: {e}")
                continue
        
        return None
    
    def _capture_loop(self):
        """Camera capture thread with frame dropping."""
        while not self._stop_event.is_set():
            if not self._camera or not self._camera.isOpened():
                logger.error("Camera disconnected")
                break
                
            try:
                ret, frame = self._camera.read()
                if not ret:
                    logger.warning("Failed to capture frame")
                    time.sleep(0.1)
                    continue
                
                # Drop frames if queue full (keep only latest)
                if self._frame_queue.full():
                    try:
                        self._frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                self._frame_queue.put(frame)
                
            except Exception as e:
                logger.error(f"Capture error: {e}")
                break
    
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Thread-safe frame access."""
        try:
            return self._frame_queue.get_nowait()
        except queue.Empty:
            return None
    
    def update_detection_state(self, ear: float, mar: float, 
                             lip_dist: float, is_drowsy: bool):
        """Thread-safe state update with proper locking."""
        with self._lock:
            self._ear_value = ear
            self._mar_value = mar
            self._lip_distance = lip_dist
            
            # Update drowsiness state
            if is_drowsy:
                self._closed_eyes_frames += 1
                if (self._closed_eyes_frames >= 
                    self.config.get('DROWSINESS_FRAMES', 15)):
                    if not self._alert_active:
                        self._alert_active = True
                        self._total_drowsy_events += 1
            else:
                self._closed_eyes_frames = 0
                if self._alert_active:
                    self._alert_active = False
    
    def get_metrics(self) -> Dict:
        """Thread-safe access to current metrics."""
        with self._lock:
            return {
                'ear': self._ear_value,
                'mar': self._mar_value,
                'lip_distance': self._lip_distance,
                'perclos': self._perclos,
                'drowsy_events': self._total_drowsy_events,
                'yawns': self._total_yawns,
                'alert_active': self._alert_active
            }
    
    def is_alert_active(self) -> bool:
        """Thread-safe check if alert is active."""
        with self._lock:
            return self._alert_active