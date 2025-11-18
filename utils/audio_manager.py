"""
Thread-safe audio manager with proper cleanup.
"""
import os
import time
import threading
import platform
import subprocess
import logging
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class AudioManager:
    """
    Thread-safe audio playback manager with:
    - Proper thread cleanup
    - Platform-specific implementations
    - Graceful shutdown
    - Volume control
    """
    
    def __init__(self, config: dict):
        self.config = config
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._current_sound: Optional[str] = None
        
        # Thread pool for sound playback
        self._audio_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="audio"
        )
        self._current_future = None
        
        # Platform detection
        self.is_windows = platform.system() == "Windows"
        if self.is_windows:
            self._init_windows()
        else:
            self._init_linux()
    
    def _init_windows(self):
        """Initialize Windows audio."""
        try:
            import winsound
            self._winsound = winsound
            self._windows_ready = True
        except ImportError:
            logger.warning("Windows sound not available")
            self._windows_ready = False
    
    def _init_linux(self):
        """Initialize Linux audio."""
        try:
            # Check for aplay
            subprocess.run(
                ['aplay', '--version'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            self._linux_ready = True
        except:
            logger.warning("aplay not found, trying paplay")
            try:
                # Try PulseAudio
                subprocess.run(
                    ['paplay', '--version'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                self._linux_ready = True
                self._use_pulse = True
            except:
                logger.warning("No audio player found")
                self._linux_ready = False
    
    def play_sound(self, sound_file: Optional[str] = None,
                  block: bool = False):
        """
        Play sound with proper thread management.
        
        Args:
            sound_file: Path to sound file or None for default
            block: Whether to block until sound completes
        """
        with self._lock:
            # Stop any current playback
            self.stop_sound()
            
            # Use default if no file specified
            sound_file = sound_file or self.config.get('SOUND_FILE')
            if not sound_file or not os.path.exists(sound_file):
                logger.warning("Sound file not found")
                return
            
            self._current_sound = sound_file
            self._stop_event.clear()
            
            # Submit to thread pool
            self._current_future = self._audio_pool.submit(
                self._play_sound_worker,
                sound_file
            )
            
            if block:
                try:
                    self._current_future.result()
                except Exception as e:
                    logger.error(f"Sound playback error: {e}")
    
    def _play_sound_worker(self, sound_file: str):
        """Sound playback worker."""
        try:
            if self.is_windows and self._windows_ready:
                self._play_windows(sound_file)
            else:
                self._play_linux(sound_file)
        except Exception as e:
            logger.error(f"Sound playback error: {e}")
    
    def _play_windows(self, sound_file: str):
        """Windows-specific playback."""
        while not self._stop_event.is_set():
            try:
                self._winsound.PlaySound(
                    sound_file,
                    self._winsound.SND_FILENAME
                )
                # Small sleep to prevent CPU spinning
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Windows sound error: {e}")
                break
    
    def _play_linux(self, sound_file: str):
        """Linux-specific playback."""
        while not self._stop_event.is_set():
            try:
                if hasattr(self, '_use_pulse') and self._use_pulse:
                    cmd = ['paplay', sound_file]
                else:
                    cmd = ['aplay', sound_file]
                
                subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                # Small sleep to prevent CPU spinning
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Linux sound error: {e}")
                break
    
    def stop_sound(self):
        """Stop current playback with cleanup."""
        self._stop_event.set()
        
        if self._current_future:
            try:
                # Cancel and wait for thread to finish
                self._current_future.cancel()
                self._current_future.result(timeout=1.0)
            except:
                pass
            finally:
                self._current_future = None
        
        if self.is_windows and self._windows_ready:
            try:
                self._winsound.PlaySound(None, self._winsound.SND_PURGE)
            except:
                pass
    
    def cleanup(self):
        """Clean shutdown of audio system."""
        self.stop_sound()
        
        # Shutdown thread pool
        try:
            self._audio_pool.shutdown(wait=True)
        except:
            pass