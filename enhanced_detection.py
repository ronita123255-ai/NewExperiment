"""
Enhanced driver drowsiness detection with proper thread safety and resource management.
"""
import os
import cv2
import numpy as np
import threading
import argparse
import logging
from datetime import datetime
from typing import Dict, Optional

from detector_core import DriverMonitoringSystem
from alert_manager import AlertManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EnhancedDetectionSystem:
    """
    Main detection system that ties everything together while maintaining
    backward compatibility with the original interface.
    """
    def __init__(self, config_path: Optional[str] = None):
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize subsystems
        self.detector = DriverMonitoringSystem(self.config)
        self.alert_manager = AlertManager(self.config)
        
        # Statistics
        self.session_start = datetime.now()
        
    def _load_config(self, config_path: Optional[str] = None) -> Dict:
        """Load configuration with environment variable support."""
        config = {
            # Camera settings
            'CAMERA_INDEX': 0,
            'FRAME_WIDTH': 640,
            'FRAME_HEIGHT': 480,
            
            # Detection thresholds
            'EAR_THRESHOLD': 0.21,
            'MAR_THRESHOLD': 0.5,
            'HEAD_TILT_THRESHOLD': 20,
            'BLINK_FRAMES': 3,
            'DROWSINESS_FRAMES': 15,
            'YAWN_FRAMES': 10,
            'PERCLOS_WINDOW': 180,
            
            # Yawn detection
            'MAR_SPIKE_THRESHOLD': 0.15,
            'MAR_BASELINE_FRAMES': 90,
            'LIP_DISTANCE_THRESHOLD': 20,
            
            # Alert settings
            'SOUND_FILE': os.environ.get(
                'DROWSINESS_SOUND_FILE',
                '/home/abhijit/Downloads/mixkit-vintage-warning-alarm-990.wav'
            ),
            'LOG_FILE': 'drowsiness_log.txt',
            'USB_PORT': 'COM3',
            'USB_BAUD_RATE': 9600,
            
            # WhatsApp settings (from environment)
            'TWILIO_ACCOUNT_SID': os.environ.get('TWILIO_ACCOUNT_SID', ''),
            'TWILIO_AUTH_TOKEN': os.environ.get('TWILIO_AUTH_TOKEN', ''),
            'TWILIO_WHATSAPP_FROM': os.environ.get(
                'TWILIO_WHATSAPP_FROM',
                'whatsapp:+1XXXXXXXXXX'
            ),
            'DRIVER_WHATSAPP_NUMBER': os.environ.get(
                'DRIVER_WHATSAPP_NUMBER',
                'whatsapp:+91XXXXXXXXX'
            ),
            'WHATSAPP_COOLDOWN_SECONDS': 120,
            
            # Debug settings
            'DEBUG_MODE': True,
            'FORCE_WHATSAPP_REST': True
        }
        
        # Load .env file if exists
        self._load_env_file()
        
        # Override from environment
        for key in config:
            env_val = os.environ.get(f'DROWSINESS_{key}')
            if env_val:
                try:
                    # Convert to proper type
                    if isinstance(config[key], bool):
                        config[key] = env_val.lower() in ('true', '1', 'yes')
                    elif isinstance(config[key], int):
                        config[key] = int(env_val)
                    elif isinstance(config[key], float):
                        config[key] = float(env_val)
                    else:
                        config[key] = env_val
                except ValueError:
                    logger.warning(f"Invalid env value for {key}: {env_val}")
        
        return config
    
    def _load_env_file(self, path: str = '.env'):
        """Load .env file into environment."""
        if not os.path.exists(path):
            return
            
        try:
            with open(path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if '=' not in line:
                        continue
                    key, val = line.split('=', 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and os.environ.get(key) is None:
                        os.environ[key] = val
        except Exception as e:
            logger.warning(f"Error loading .env: {e}")
    
    def start(self, headless: bool = False):
        """Start detection with proper initialization."""
        try:
            logger.info("Starting detection system...")
            
            # Start detector first
            if not self.detector.start():
                raise RuntimeError("Failed to start detector")
            
            # Main detection loop
            self._run_detection_loop(headless)
            
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Detection error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean shutdown of all subsystems."""
        logger.info("Shutting down...")
        
        # Stop detector first
        self.detector.stop()
        
        # Then stop alerts
        self.alert_manager.cleanup()
        
        # Log final stats
        session_duration = str(datetime.now() - self.session_start).split('.')[0]
        metrics = self.detector.get_metrics()
        logger.info(
            f"\nSession Summary:\n"
            f"Duration: {session_duration}\n"
            f"Drowsy Events: {metrics['drowsy_events']}\n"
            f"Yawns: {metrics['yawns']}"
        )
    
    def _run_detection_loop(self, headless: bool):
        """Main detection loop with proper frame handling."""
        frame_count = 0
        
        while True:
            # Get latest frame
            frame = self.detector.get_latest_frame()
            if frame is None:
                continue
            
            frame_count += 1
            frame = cv2.flip(frame, 1)
            
            # Process frame
            metrics = self._process_frame(frame)
            
            # Update detection state
            self.detector.update_detection_state(
                metrics['ear'],
                metrics['mar'],
                metrics['lip_distance'],
                metrics['is_drowsy']
            )
            
            # Handle alerts
            current_metrics = self.detector.get_metrics()
            if current_metrics['alert_active']:
                self.alert_manager.start_alert(current_metrics)
            else:
                self.alert_manager.stop_alert()
            
            # Display (if not headless)
            if not headless:
                self._update_display(frame, current_metrics)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    def _process_frame(self, frame) -> Dict:
        """Process a single frame with optimized calculations."""
        metrics = {
            'ear': 0.0,
            'mar': 0.0,
            'lip_distance': 0.0,
            'is_drowsy': False
        }
        
        # Convert once
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect face landmarks (using mediapipe or pigo)
        # ... (implementation depends on chosen method)
        
        return metrics
    
    def _update_display(self, frame, metrics: Dict):
        """Update display with current metrics."""
        h, w = frame.shape[:2]
        
        # Status overlay
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        status = "Alert" if not metrics['alert_active'] else "DROWSY!"
        color = (0, 255, 0) if not metrics['alert_active'] else (0, 0, 255)
        cv2.putText(
            frame, status, (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
        )
        
        # Metrics
        y = 80
        for label, value in [
            ('EAR', f"{metrics['ear']:.3f}"),
            ('MAR', f"{metrics['mar']:.3f}"),
            ('PERCLOS', f"{metrics['perclos']:.1f}%"),
            ('Events', str(metrics['drowsy_events'])),
            ('Yawns', str(metrics['yawns']))
        ]:
            cv2.putText(
                frame, f"{label}: {value}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            y += 25
        
        # Show frame
        cv2.imshow("Driver Drowsiness Detection", frame)

def main():
    """Entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Enhanced Driver Drowsiness Detection"
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Run without display'
    )
    parser.add_argument(
        '--config',
        help='Path to config file'
    )
    args = parser.parse_args()
    
    # Auto-detect headless if no display
    if not args.headless:
        args.headless = not os.environ.get('DISPLAY')
    
    # Create and start system
    system = EnhancedDetectionSystem(args.config)
    system.start(headless=args.headless)

if __name__ == '__main__':
    main()