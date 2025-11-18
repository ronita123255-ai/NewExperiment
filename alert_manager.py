"""
Alert subsystem manager with proper thread pooling and resource management.
"""
import threading
import queue
import time
import platform
import subprocess
import logging
from typing import Optional, Dict, List
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

logger = logging.getLogger(__name__)

class AlertManager:
    """
    Manages all alert subsystems with proper thread safety and resource cleanup:
    - Sound alerts with proper thread pooling
    - WhatsApp alerts with rate limiting
    - USB relay control with safe cleanup
    """
    def __init__(self, config: Dict):
        self.config = config
        
        # Thread synchronization
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        
        # Alert state
        self._alert_active = False
        self._last_whatsapp_time = None
        
        # Thread pool for alert handlers
        self._alert_pool = ThreadPoolExecutor(
            max_workers=3,  # sound, whatsapp, relay
            thread_name_prefix="alert_worker"
        )
        self._active_futures: List = []
        
        # Sound state
        self._sound_playing = False
        self._sound_thread = None
        
        # Relay state
        self._relay_active = False
        self._serial_conn = None
        
        # Initialize subsystems
        self._init_sound()
        self._init_relay()
    
    def _init_sound(self):
        """Initialize sound system based on platform."""
        self._sound_file = self.config.get('SOUND_FILE')
        if not self._sound_file:
            logger.warning("No sound file configured")
            return
            
        if not platform.system() == "Windows":
            # Test aplay on Linux
            try:
                subprocess.run(
                    ['aplay', '--version'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            except Exception as e:
                logger.error(f"Sound system not available: {e}")
    
    def _init_relay(self):
        """Initialize USB relay with error handling."""
        if not self.config.get('USE_USB_RELAY'):
            return
            
        try:
            import serial
            port = self.config.get('USB_PORT', 'COM3')
            baud = self.config.get('USB_BAUD_RATE', 9600)
            self._serial_conn = serial.Serial(port, baud, timeout=1)
            time.sleep(0.1)  # Brief init delay
            logger.info(f"USB Relay connected on {port}")
        except Exception as e:
            logger.error(f"Failed to initialize relay: {e}")
            self._serial_conn = None
    
    def start_alert(self, metrics: Dict):
        """
        Activate all configured alerts with proper thread management.
        """
        with self._lock:
            if self._alert_active:
                return  # Already alerting
            self._alert_active = True
        
        # Sound alert in thread pool
        if self._sound_file:
            future = self._alert_pool.submit(
                self._sound_alert_worker
            )
            self._active_futures.append(future)
        
        # WhatsApp alert in thread pool
        future = self._alert_pool.submit(
            self._whatsapp_alert_worker,
            metrics
        )
        self._active_futures.append(future)
        
        # Relay control in thread pool
        if self._serial_conn:
            future = self._alert_pool.submit(
                self._relay_control_worker,
                True  # turn on
            )
            self._active_futures.append(future)
    
    def stop_alert(self):
        """Stop all alerts with proper cleanup."""
        with self._lock:
            if not self._alert_active:
                return
            self._alert_active = False
        
        # Signal sound thread to stop
        self._stop_event.set()
        
        # Turn off relay
        if self._serial_conn:
            self._alert_pool.submit(
                self._relay_control_worker,
                False  # turn off
            )
        
        # Wait for active alerts to finish
        for future in self._active_futures:
            try:
                future.result(timeout=1.0)
            except Exception as e:
                logger.error(f"Error stopping alert: {e}")
        self._active_futures.clear()
        
        self._stop_event.clear()
    
    def cleanup(self):
        """Release all resources with proper error handling."""
        self.stop_alert()
        
        # Shutdown thread pool
        self._alert_pool.shutdown(wait=True)
        
        # Close relay connection
        if self._serial_conn:
            try:
                self._relay_control_worker(False)  # ensure off
                self._serial_conn.close()
            except Exception as e:
                logger.error(f"Error closing relay: {e}")
            finally:
                self._serial_conn = None
    
    def _sound_alert_worker(self):
        """Sound alert thread with proper resource handling."""
        if platform.system() == "Windows":
            self._sound_alert_windows()
        else:
            self._sound_alert_linux()
    
    def _sound_alert_windows(self):
        """Windows-specific sound playback."""
        try:
            import winsound
            while not self._stop_event.is_set():
                if self._sound_file and os.path.exists(self._sound_file):
                    winsound.PlaySound(
                        self._sound_file,
                        winsound.SND_FILENAME
                    )
                else:
                    winsound.Beep(2500, 500)
                time.sleep(0.1)
        except Exception as e:
            logger.error(f"Windows sound error: {e}")
    
    def _sound_alert_linux(self):
        """Linux sound playback using aplay."""
        while not self._stop_event.is_set():
            try:
                if self._sound_file and os.path.exists(self._sound_file):
                    subprocess.run(
                        ['aplay', self._sound_file],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Linux sound error: {e}")
                break
    
    def _relay_control_worker(self, turn_on: bool):
        """Thread-safe relay control."""
        if not self._serial_conn:
            return
            
        try:
            cmd = b'A01' if turn_on else b'A00'
            self._serial_conn.write(cmd)
            with self._lock:
                self._relay_active = turn_on
            logger.info(f"Relay {'ON' if turn_on else 'OFF'}")
        except Exception as e:
            logger.error(f"Relay control error: {e}")
    
    def _whatsapp_alert_worker(self, metrics: Dict):
        """Send WhatsApp alert with rate limiting."""
        current_time = datetime.now()
        
        with self._lock:
            if self._last_whatsapp_time:
                elapsed = (current_time - self._last_whatsapp_time).total_seconds()
                if elapsed < self.config.get('WHATSAPP_COOLDOWN_SECONDS', 120):
                    logger.debug(f"WhatsApp cooldown active ({elapsed:.1f}s)")
                    return
        
        try:
            # Construct alert message
            message = self._format_whatsapp_message(metrics)
            
            # Send via REST API (fallback) or SDK
            success = self._send_whatsapp_message(message)
            
            if success:
                with self._lock:
                    self._last_whatsapp_time = current_time
                logger.info("WhatsApp alert sent successfully")
        except Exception as e:
            logger.error(f"WhatsApp alert error: {e}")
    
    def _format_whatsapp_message(self, metrics: Dict) -> str:
        """Format alert message with metrics."""
        return f"""🚨 DRIVER IS SLEEPING! 🚨
Time: {datetime.now().strftime('%I:%M:%S %p')}
EAR: {metrics.get('ear', 0.0):.3f}
PERCLOS: {metrics.get('perclos', 0.0):.1f}%
Total Events: {metrics.get('drowsy_events', 0)}
"""
    
    def _send_whatsapp_message(self, message: str) -> bool:
        """Send WhatsApp message with fallback to REST API."""
        # Try SDK first
        try:
            from twilio.rest import Client
            client = Client(
                self.config['TWILIO_ACCOUNT_SID'],
                self.config['TWILIO_AUTH_TOKEN']
            )
            response = client.messages.create(
                from_=self.config['TWILIO_WHATSAPP_FROM'],
                body=message,
                to=self.config['DRIVER_WHATSAPP_NUMBER']
            )
            return True
        except ImportError:
            logger.debug("Twilio SDK not available, using REST")
        except Exception as e:
            logger.error(f"Twilio SDK error: {e}")
        
        # Fallback to REST API
        try:
            import requests
            url = f"https://api.twilio.com/2010-04-01/Accounts/{self.config['TWILIO_ACCOUNT_SID']}/Messages.json"
            data = {
                'From': self.config['TWILIO_WHATSAPP_FROM'],
                'To': self.config['DRIVER_WHATSAPP_NUMBER'],
                'Body': message
            }
            response = requests.post(
                url,
                data=data,
                auth=(
                    self.config['TWILIO_ACCOUNT_SID'],
                    self.config['TWILIO_AUTH_TOKEN']
                ),
                timeout=10
            )
            return 200 <= response.status_code < 300
        except Exception as e:
            logger.error(f"REST fallback error: {e}")
            return False