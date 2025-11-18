#!/usr/bin/env python3
# drowsiness_detection.py - Pigo-integrated full script
# Enhanced with thread-safe utilities and optimized processing

# Camera configuration
CAMERA_INDEX = 0  # Default camera index
FRAME_WIDTH = 640  # Default frame width
FRAME_HEIGHT = 480  # Default frame height
# Display scale multiplier for preview window (set after imports)

import cv2
import numpy as np
import os
import threading
import time
import argparse
from datetime import datetime
from collections import deque
import platform
import traceback
import ctypes
import logging

# Import enhanced utilities
from utils.logging_manager import LoggingManager
from utils.frame_processor import FrameProcessor
from utils.error_recovery import ErrorRecovery, ResourceManager
from utils.audio_manager import AudioManager
from utils.pigo_manager import PigoManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Display scale multiplier for preview window (read from env)
DISPLAY_SCALE = float(os.environ.get('DISPLAY_SCALE', '1.5'))

# Optional libraries with graceful fallbacks
try:
    import tkinter as tk
    from tkinter import messagebox
    USE_TK = True
except:
    USE_TK = False

try:
    import face_recognition
    USE_FACE_RECOG = True
except:
    USE_FACE_RECOG = False

try:
    import mediapipe as mp
    USE_MEDIAPIPE = True
    USE_HANDS_ADDON = True  # Enable hands detection feature
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_hands_addon = mp.solutions.hands  # Initialize MediaPipe Hands
except:
    USE_MEDIAPIPE = False
    USE_HANDS_ADDON = False

try:
    if platform.system() == "Windows":
        import winsound
        import serial
        USE_USB_RELAY = True
    else:
        import subprocess
        USE_USB_RELAY = False
except:
    USE_USB_RELAY = False

# WhatsApp Integration
try:
    from twilio.rest import Client
    USE_WHATSAPP = True
    print("✅ Twilio library loaded successfully")
except ImportError:
    USE_WHATSAPP = False
    print("❌ Twilio not installed. Install with: pip install twilio")

# ========================== Pigo Shared Library Setup ===========================
# (This block attempts to load a Go-compiled shared library named libpigo.so
#  and provides a get_pigo_landmarks(gray_frame) wrapper.)

class PigoLandmarks(ctypes.Structure):
    _fields_ = [
        ('left_eye_x', ctypes.c_int),
        ('left_eye_y', ctypes.c_int),
        ('right_eye_x', ctypes.c_int),
        ('right_eye_y', ctypes.c_int),
        ('mouth_left_x', ctypes.c_int),
        ('mouth_left_y', ctypes.c_int),
        ('mouth_right_x', ctypes.c_int),
        ('mouth_right_y', ctypes.c_int),
        ('nose_x', ctypes.c_int),
        ('nose_y', ctypes.c_int),
        ('success', ctypes.c_int),
    ]

USE_PIGO = False
detect_landmarks = None
libpigo = None

try:
    # Try to load shared library from current directory first
    lib_path_candidates = [
        './libpigo.so',
        os.path.join(os.path.dirname(__file__), 'libpigo.so') if '__file__' in globals() else './libpigo.so'
    ]
    loaded = False
    for p in lib_path_candidates:
        if os.path.exists(p):
            try:
                libpigo = ctypes.cdll.LoadLibrary(p)
                loaded = True
                break
            except Exception:
                continue
    if not loaded:
        # attempt to load by name and rely on LD_LIBRARY_PATH
        libpigo = ctypes.cdll.LoadLibrary('libpigo.so')
    detect_landmarks = libpigo.DetectLandmarks
    detect_landmarks.argtypes = [ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int, ctypes.c_int, ctypes.POINTER(PigoLandmarks)]
    detect_landmarks.restype = ctypes.c_int
    USE_PIGO = True
    print("✅ Pigo shared library loaded. Pigo detection enabled.")
except Exception as e:
    USE_PIGO = False
    libpigo = None
    detect_landmarks = None
    print(f"⚠️ Pigo shared library not loaded (optional). Error: {e}")

def get_pigo_landmarks(gray_frame):
    """
    Pass a grayscale image to Pigo shared lib wrapper.
    Returns a PigoLandmarks instance on success or None.
    """
    if not USE_PIGO or detect_landmarks is None:
        return None
    try:
        landmarks = PigoLandmarks()
        h, w = gray_frame.shape[:2]
        # ensure contiguous bytes in row-major
        buf = gray_frame.copy().ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        rv = detect_landmarks(buf, w, h, ctypes.byref(landmarks))
        # Convention: rv == 0 and landmarks.success == 1 indicates success
        if rv == 0 and getattr(landmarks, 'success', 0):
            return landmarks
        else:
            return None
    except Exception as e:
        if DEBUG_MODE:
            print(f"[PIGO] Exception calling Pigo detect: {e}")
        return None

# ==================== CONFIGURATION ====================

# Detection thresholds
EAR_THRESHOLD = 0.21
MAR_THRESHOLD = 0.5  # Not used - we detect spikes instead
HEAD_TILT_THRESHOLD = 20
BLINK_FRAMES = 3
DROWSINESS_FRAMES = 12
YAWN_FRAMES = 10  # Reduced from 20 for faster detection
PERCLOS_WINDOW = 180

# YAWN SPIKE DETECTION - NEW
MAR_SPIKE_THRESHOLD = 0.15  # Yawn = MAR increases by 0.15 from baseline
MAR_BASELINE_FRAMES = 90  # Build baseline from last 90 frames (3 seconds)

# NEW: LIP DISTANCE METHOD (Research-based, more reliable)
LIP_DISTANCE_THRESHOLD = 20  # Pixels - when lips are >20px apart = YAWN

# Alert settings
SOUND_FILE = '/home/abhijit/Downloads/mixkit-vintage-warning-alarm-990.wav'
LOG_FILE = 'drowsiness_log.txt'
USB_PORT = 'COM3'
USB_BAUD_RATE = 9600

# WhatsApp Configuration
# (Environment loading helper included in original)
def _load_local_env(path='.env'):
    """Load simple KEY=VALUE lines from a .env file into os.environ if not set."""
    try:
        if not os.path.exists(path):
            return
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
    except Exception:
        pass

_load_local_env('.env')

TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID', '')
TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '')
TWILIO_WHATSAPP_FROM = os.getenv('TWILIO_WHATSAPP_FROM', 'whatsapp:+1XXXXXXXXXX')
DRIVER_WHATSAPP_NUMBER = os.getenv('DRIVER_WHATSAPP_NUMBER', 'whatsapp:+91XXXXXXXXX')
WHATSAPP_COOLDOWN_SECONDS = 120

# Debug mode
DEBUG_MODE = True
FORCE_WHATSAPP_REST = True

# ==================== WHATSAPP ALERT SYSTEM ====================
class WhatsAppAlertSystem:
    """Sends WhatsApp alerts via Twilio when driver is sleeping"""
    
    def __init__(self):
        print("\n" + "="*70)
        print("INITIALIZING WHATSAPP ALERT SYSTEM")
        print("="*70)

        self.enabled = USE_WHATSAPP or FORCE_WHATSAPP_REST
        self.client = None
        self.last_alert_time = None
        self.cooldown_seconds = WHATSAPP_COOLDOWN_SECONDS

        if not self.enabled:
            print("❌ Twilio library not available and REST fallback disabled")
            print("="*70 + "\n")
            return

        print(f"📱 Account SID: {TWILIO_ACCOUNT_SID[:20]}...")
        print(f"📞 From: {TWILIO_WHATSAPP_FROM}")
        print(f"📞 To: {DRIVER_WHATSAPP_NUMBER}")

        try:
            print("\n🔄 Creating Twilio client...")
            if USE_WHATSAPP:
                self.client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                print("✅ Twilio client created successfully!")
            else:
                self.client = None
                print("⚠️ Twilio SDK not available; will use REST fallback if needed.")
            print("\nℹ️ Twilio client initialized. Skipping automatic startup test.")
        except Exception as e:
            print(f"\n❌ FAILED to initialize Twilio!")
            print(f"Error: {e}")
            traceback.print_exc()
            if not FORCE_WHATSAPP_REST:
                self.enabled = False
            print("="*70 + "\n")

    def _rest_send_message(self, from_, to, body):
        url = f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_ACCOUNT_SID}/Messages.json"
        data = {
            'From': from_,
            'To': to,
            'Body': body
        }
        try:
            import requests
            if DEBUG_MODE:
                print("   ℹ️ Using requests library for REST POST to Twilio")
            resp = requests.post(url, data=data, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN), timeout=10)
            if resp.status_code >= 200 and resp.status_code < 300:
                try:
                    return resp.json()
                except Exception:
                    return {'status_code': resp.status_code, 'text': resp.text}
            else:
                raise Exception(f"Twilio REST error: {resp.status_code} {resp.text}")
        except Exception as e:
            if DEBUG_MODE:
                print(f"   ⚠️ requests failed or unavailable for REST send: {e}")
            try:
                from urllib import parse, request
                data_enc = parse.urlencode(data).encode()
                req = request.Request(url, data=data_enc)
                import base64
                credentials = f"{TWILIO_ACCOUNT_SID}:{TWILIO_AUTH_TOKEN}"
                b64 = base64.b64encode(credentials.encode()).decode()
                req.add_header('Authorization', f'Basic {b64}')
                with request.urlopen(req, timeout=10) as res:
                    text = res.read().decode()
                    try:
                        import json
                        return json.loads(text)
                    except Exception:
                        return {'status_code': res.getcode(), 'text': text}
            except Exception as e2:
                raise Exception(f"REST fallback failed: {e2}")
    
    def send_test_message(self):
        if not self.enabled or not self.client:
            return False
        
        try:
            print("   📤 Sending test message...")
            message = self.client.messages.create(
                from_=TWILIO_WHATSAPP_FROM,
                body="✅ TEST MESSAGE\n\nDriver Drowsiness Detection System is starting up!\n\nIf you see this, WhatsApp alerts are working! 🎉",
                to=DRIVER_WHATSAPP_NUMBER
            )
            print(f"\n   ✅✅✅ TEST MESSAGE SENT! ✅✅✅")
            print(f"   Message SID: {message.sid}")
            print(f"   Status: {message.status}")
            print(f"\n   📱 CHECK YOUR WHATSAPP NOW!")
            print("="*70 + "\n")
            try:
                input("Press ENTER when ready...")
            except:
                print("Auto-continuing in 5 seconds...")
                time.sleep(5)
            return True
        except Exception as e:
            print(f"\n   ❌❌❌ TEST MESSAGE FAILED! ❌❌❌")
            print(f"   Error: {e}\n")
            traceback.print_exc()
            print("\n" + "="*70 + "\n")
            return False
    
    def send_drowsiness_alert(self, ear_value, perclos, total_events=None, total_yawns=None, session_duration=None, force=False):
        if DEBUG_MODE:
            print(f"\n🚨 WHATSAPP ALERT TRIGGERED!")
            print(f"   EAR: {ear_value:.3f}")
            print(f"   PERCLOS: {perclos:.1f}%")
        
        if not self.enabled:
            if DEBUG_MODE:
                print("   ❌ WhatsApp not enabled - skipping")
            return False
        
        if not self.client and DEBUG_MODE:
            print("   ⚠️ Twilio client not initialized; will attempt REST fallback if configured")
        
        current_time = datetime.now()
        if self.last_alert_time and not force:
            elapsed = (current_time - self.last_alert_time).total_seconds()
            if elapsed < self.cooldown_seconds:
                if DEBUG_MODE:
                    print(f"   ⏸️ Cooldown: Last alert {int(elapsed)}s ago (need {self.cooldown_seconds}s)")
                return False
        elif force and DEBUG_MODE:
            print("   ⚡ Force send requested — skipping cooldown")
        
        try:
            stats_text = ""
            if total_events is not None or total_yawns is not None or session_duration is not None:
                stats_text = "\n\n📊 Session stats:\n"
                if total_events is not None:
                    stats_text += f"- Drowsy events: {total_events}\n"
                if total_yawns is not None:
                    stats_text += f"- Yawns: {total_yawns}\n"
                if session_duration is not None:
                    stats_text += f"- Session duration: {session_duration}\n"

            alert_message = f"""🚨🚨🚨 *Baba Bachao!!! Driver ঘুমাচ্ছে* 🚨🚨🚨

⚠️ *CRITICAL ALERT* ⚠️

🕐 *Time:* {current_time.strftime('%I:%M:%S %p')}
👁️ *Eye Status (EAR):* {ear_value:.3f}
📊 *Drowsiness Level (PERCLOS):* {perclos:.1f}%{stats_text}

⛔ *IMMEDIATE ACTION REQUIRED!*
Driver কাকু কে গাড়ি থামাতে বলো...Chokhe mukhe ektu jol diye, কোথাও একটা দাঁড়িয়ে চা খেয়ে নিতে bolo...বাবা Nahole ami more jabo 😫😖😭😞 Baba আমাকে বাঁচাও please 🥺🥺🥺

😫 Baba Tumi Kothay 😫"""

            print(f"   📤 Sending WhatsApp message...")
            if self.client:
                message = self.client.messages.create(
                    from_=TWILIO_WHATSAPP_FROM,
                    body=alert_message,
                    to=DRIVER_WHATSAPP_NUMBER
                )
                if DEBUG_MODE:
                    print("   ✅ WHATSAPP ALERT SENT via SDK")
                    try:
                        print(f"   Message SID: {message.sid}")
                        print(f"   Status: {getattr(message, 'status', 'unknown')}")
                    except Exception:
                        pass
            else:
                resp = self._rest_send_message(TWILIO_WHATSAPP_FROM, DRIVER_WHATSAPP_NUMBER, alert_message)
                if DEBUG_MODE:
                    print("   ✅ WHATSAPP ALERT SENT via REST")
                    try:
                        if isinstance(resp, dict) and 'sid' in resp:
                            print(f"   Message SID: {resp.get('sid')}")
                    except Exception:
                        pass

            self.last_alert_time = current_time
            try:
                with open(LOG_FILE, 'a') as _lf:
                    _lf.write(f"{datetime.now().isoformat(sep=' ', timespec='seconds')} - WhatsApp alert sent (EAR={ear_value:.3f}, PERCLOS={perclos:.1f}%, Events={total_events}, Yawns={total_yawns})\n")
            except Exception:
                pass

            print("\n")
            return True
            
        except Exception as e:
            print(f"   ❌ WhatsApp alert FAILED!")
            print(f"   Error: {e}\n")
            traceback.print_exc()
            return False
    
    def send_session_summary(self, total_events, total_yawns, session_duration):
        if not self.enabled or not self.client:
            return
        
        try:
            summary = f"""📊 *Session Summary*

Total Drowsiness Events: {total_events}
Total Yawns Detected: {total_yawns}
Session Duration: {session_duration}

System has been shut down.
Stay safe! 🚗"""
            message = self.client.messages.create(
                from_=TWILIO_WHATSAPP_FROM,
                body=summary,
                to=DRIVER_WHATSAPP_NUMBER
            )
            print(f"📱 Session summary sent: {message.sid}")
        except Exception as e:
            print(f"❌ Summary failed: {e}")

# ==================== USB RELAY CONTROLLER ====================
class USBRelayController:
    """Controls USB relay module for alert light"""
    def __init__(self, port=USB_PORT, baud_rate=USB_BAUD_RATE):
        self.relay_active = False
        self.serial_conn = None
        if USE_USB_RELAY:
            try:
                import serial
                self.serial_conn = serial.Serial(port, baud_rate, timeout=1)
                time.sleep(2)
                print(f"✅ USB Relay connected on {port}")
            except Exception as e:
                print(f"⚠️ USB Relay failed: {e}")
                self.serial_conn = None
    
    def turn_on(self):
        if self.serial_conn and not self.relay_active:
            try:
                self.serial_conn.write(b'A01')
                self.relay_active = True
                print("[RELAY] Light ON")
            except Exception as e:
                print(f"Relay ON error: {e}")
    
    def turn_off(self):
        if self.serial_conn and self.relay_active:
            try:
                self.serial_conn.write(b'A00')
                self.relay_active = False
                print("[RELAY] Light OFF")
            except Exception as e:
                print(f"Relay OFF error: {e}")
    
    def close(self):
        if self.serial_conn:
            self.turn_off()
            try:
                self.serial_conn.close()
            except:
                pass

# ==================== SOUND ALERT CONTROLLER ====================
class SoundAlertController:
    """Manages sound alerts with proper start/stop control"""
    def __init__(self, sound_file=SOUND_FILE):
        self.sound_file = sound_file
        self.is_playing = False
        self.stop_flag = threading.Event()
        self.play_thread = None
    
    def play(self):
        if not self.is_playing:
            self.is_playing = True
            self.stop_flag.clear()
            self.play_thread = threading.Thread(target=self._play_loop, daemon=True)
            self.play_thread.start()
            print("[SOUND] Alert started")
    
    def stop(self):
        if self.is_playing:
            self.is_playing = False
            self.stop_flag.set()
            if platform.system() == "Windows":
                try:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except:
                    pass
            print("[SOUND] Alert stopped")
    
    def _play_loop(self):
        while not self.stop_flag.is_set():
            try:
                if os.path.exists(self.sound_file):
                    if platform.system() == "Windows":
                        winsound.PlaySound(self.sound_file, winsound.SND_FILENAME)
                    else:
                        subprocess.run(['aplay', self.sound_file], 
                                     stdout=subprocess.DEVNULL, 
                                     stderr=subprocess.DEVNULL)
                else:
                    if platform.system() == "Windows":
                        winsound.Beep(2500, 500)
                # small sleep so loop does not hog CPU
                time.sleep(0.1)
            except Exception as e:
                print(f"Sound error: {e}")
                break

# ==================== CALCULATION FUNCTIONS ====================
def eye_aspect_ratio(eye):
    """
    Original MediaPipe-based EAR computation: expects an array of 6 points for eye.
    (Kept unchanged)
    """
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    ear = (A + B) / (2.0 * C + 1e-6)
    return ear

def mouth_aspect_ratio(mouth):
    """
    Original MAR computation using 12 mouth points (kept unchanged)
    """
    A = np.linalg.norm(mouth[2] - mouth[10])
    B = np.linalg.norm(mouth[4] - mouth[8])
    C = np.linalg.norm(mouth[0] - mouth[6])
    mar = (A + B) / (2.0 * C + 1e-6)
    return mar

def calculate_lip_distance(landmarks_np):
    """
    MediaPipe landmarks version: use upper (13) and lower (14) lip indices
    """
    upper_lip = landmarks_np[13]
    lower_lip = landmarks_np[14]
    lip_distance = abs(upper_lip[1] - lower_lip[1])
    return lip_distance

# PIGO-SPECIFIC APPROXIMATE METRICS (compatible with original thresholds)
def _pigo_eye_ear_from_centers(left_eye, right_eye, mouth_left, mouth_right):
    """
    Approximate EAR using center-to-center ratio:
    EAR ≈ (inter-eye distance) / (mouth width)
    This normalizes to face width and keeps EAR in small ratio space similar to MediaPipe EAR.
    """
    left = np.array(left_eye, dtype=np.float32)
    right = np.array(right_eye, dtype=np.float32)
    mouth_l = np.array(mouth_left, dtype=np.float32)
    mouth_r = np.array(mouth_right, dtype=np.float32)
    eye_dist = np.linalg.norm(left - right) + 1e-6
    mouth_width = np.linalg.norm(mouth_l - mouth_r) + 1e-6
    ear = eye_dist / mouth_width
    return float(ear)

def _pigo_mar_from_mouth_corners(mouth_left, mouth_right, nose=None):
    """
    Approximate MAR as vertical mouth separation normalized by mouth width:
    MAR ≈ lip_vertical_distance / mouth_width
    """
    ml = np.array(mouth_left, dtype=np.float32)
    mr = np.array(mouth_right, dtype=np.float32)
    mouth_width = np.linalg.norm(ml - mr) + 1e-6
    # We don't have explicit upper/lower lip from Pigo corners; approximate height as small fraction of width
    vertical_est = abs(ml[1] - mr[1])
    mar = vertical_est / mouth_width
    return float(mar)

def _pigo_lip_distance_from_corners(mouth_left, mouth_right):
    """
    Use vertical coordinate difference between mouth left/right as proxy
    (Not perfect, but works given Pigo's limited points)
    """
    ml = np.array(mouth_left, dtype=np.float32)
    mr = np.array(mouth_right, dtype=np.float32)
    # The vertical distance of mouth corners is not exactly upper/lower lip,
    # but in many cases mouth corners move vertically when mouth opens/smiles/yawns.
    # We'll take absolute Y-difference as a simple proxy. Alternatively, user can provide
    # a Pigo build that includes actual upper/lower lip points.
    return float(abs(ml[1] - mr[1]))

def calculate_head_pose(landmarks, frame_shape):
    h, w = frame_shape[:2]
    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0)
    ])
    focal_length = w
    center = (w/2, h/2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4,1))
    image_points = np.array(landmarks, dtype=np.float64)
    success, rotation_vec, translation_vec = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat = cv2.hconcat((rotation_mat, translation_vec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch, yaw, roll = euler_angles.flatten()[:3]
    return pitch, yaw, roll

def calculate_perclos(eye_states, window_size=PERCLOS_WINDOW):
    if len(eye_states) < window_size:
        return 0.0
    recent_states = list(eye_states)[-window_size:]
    closed_count = sum(1 for state in recent_states if state)
    perclos = (closed_count / window_size) * 100
    return perclos

# ==================== MAIN DETECTION SYSTEM ====================
def show_alert_popup():
    if USE_TK:
        root = tk.Tk()
        root.withdraw()
        try:
            messagebox.showwarning("⚠️ DROWSINESS ALERT", 
                                 "WAKE UP! You are showing signs of drowsiness!")
        except:
            print("DROWSINESS ALERT!")
        finally:
            root.destroy()

def list_available_cameras():
    """List all available camera devices."""
    available_cameras = []
    for i in range(10):  # Check first 10 indexes
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_cameras.append(i)
            cap.release()
    return available_cameras

def main(headless=False):
    global CAMERA_INDEX
    # Decide display availability based on the caller's headless flag and runtime test
    display_available = False
    if not headless:
        try:
            # Quick test to see if OpenCV GUI is usable
            cv2.namedWindow("__dd_test__", cv2.WINDOW_NORMAL)
            cv2.destroyWindow("__dd_test__")
            display_available = True
            print("✅ Display backend appears available")
        except Exception as e:
            print(f"⚠️ Display init failed: {e}")
            print("Running in headless mode")
            headless = True
    
    session_start = datetime.now()
    
    # Initialize hand status buffer for hands-on-wheel detection
    hand_status_buffer_addon = deque(maxlen=30)  # Store last 30 frames of hand status
    
    print("\n" + "="*70)
    print("DRIVER DROWSINESS DETECTION SYSTEM - ENHANCED YAWN DETECTION (PIGO INTEGRATED)")
    print("="*70)
    
    # Initialize controllers
    print("Initializing system components...\n")
    sound_controller = SoundAlertController()
    relay_controller = USBRelayController()
    whatsapp_alert = WhatsAppAlertSystem()
    
    # Initialize frame processor for memory-safe video capture
    print("\nInitializing camera...")
    
    # Try different camera indices if default fails
    camera_found = False
    # Try to open the camera with V4L2 backend
    try:
        video_capture = cv2.VideoCapture()
        video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('Y', 'U', 'Y', 'V'))
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        video_capture.set(cv2.CAP_PROP_FPS, 30)

        if video_capture.open('/dev/video0', cv2.CAP_V4L2):
            camera_found = True
            print("✅ Camera initialized with V4L2 backend")
        else:
            # fallback to default index 0
            video_capture.release()
            video_capture = cv2.VideoCapture(0)
            if video_capture.isOpened():
                camera_found = True
                CAMERA_INDEX = 0
                print("✅ Camera initialized with default backend")
    except Exception as e:
        print(f"Error initializing camera: {e}")
    
    if not camera_found:
        print("❌ ERROR: No working camera found")
        return
        
    # Configure camera
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    # Initialize frame processor
    from utils.frame_processor import FrameProcessor
    frame_processor = FrameProcessor({
        'width': FRAME_WIDTH,
        'height': FRAME_HEIGHT,
        'camera_index': CAMERA_INDEX
    })
    
    # Verify camera stream
    ret, test_frame = video_capture.read()
    if not ret or test_frame is None:
        print("❌ ERROR: Camera opened but can't read frames")
        return
        
    print("✅ Camera initialized and working")
    
    print("✅ Camera initialized")
    
    # Initialize face detection (MediaPipe) - still used as fallback
    face_mesh = None
    if USE_MEDIAPIPE:
        try:
            face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            print("✅ MediaPipe face detection initialized")
        except Exception as e:
            print(f"❌ MediaPipe failed: {e}")
    
    # State tracking
    closed_eyes_frame_count = 0
    yawn_frame_count = 0
    closed_start_time = None
    alert_active = False
    eye_state_history = deque(maxlen=PERCLOS_WINDOW)
    
    # YAWN DETECTION - Dual method: Spike-based (MAR) + Distance-based (Lip)
    yawn_in_progress = False
    mar_baseline_history = deque(maxlen=MAR_BASELINE_FRAMES)  # Track baseline MAR
    frame_counter = 0  # For periodic debug output
    
    total_drowsy_events = 0
    total_yawns = 0
    
    # Print system status
    print("\n" + "="*70)
    print("SYSTEM ACTIVE - MONITORING STARTED")
    print("="*70)
    print("📹 Camera: Active")
    print("🎵 Sound Alerts: Active")
    print(f"📱 WhatsApp Alerts: {'✅ Active' if whatsapp_alert.enabled else '❌ Inactive'}")
    print("🥱 Yawn Detection: Dual Method (MAR Spike + Lip Distance)")
    print("\n💡 TIP: Open your mouth WIDE - watch console for [YAWN] messages")
    print("Press 'q' to quit\n")
    # Prepare single consolidated display window (create once)
    window_name = "Driver Drowsiness Detection System"
    # Default display size (may be overridden when window initialized)
    display_width = FRAME_WIDTH
    display_height = FRAME_HEIGHT
    if display_available and not headless:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            # Determine screen size (prefer tkinter if available)
            try:
                if USE_TK:
                    root = tk.Tk()
                    root.withdraw()
                    screen_w = root.winfo_screenwidth()
                    screen_h = root.winfo_screenheight()
                    root.destroy()
                else:
                    # Fallback to scaled frame size
                    screen_w = int(FRAME_WIDTH * DISPLAY_SCALE)
                    screen_h = int(FRAME_HEIGHT * DISPLAY_SCALE)
            except Exception:
                screen_w = int(FRAME_WIDTH * DISPLAY_SCALE)
                screen_h = int(FRAME_HEIGHT * DISPLAY_SCALE)

            # store display size for per-frame resizing
            display_width = screen_w
            display_height = screen_h

            # Choose a windowed display size (do NOT force fullscreen).
            # Use DISPLAY_SCALE but cap to screen size and a max sensible window (1280x720 by default)
            try:
                target_w = int(FRAME_WIDTH * DISPLAY_SCALE)
                target_h = int(FRAME_HEIGHT * DISPLAY_SCALE)
                # Cap to screen size
                target_w = min(target_w, screen_w)
                target_h = min(target_h, screen_h)
                # Cap to a sane maximum so overlay remains readable (don't grow unbounded)
                MAX_W, MAX_H = 1280, 720
                target_w = min(target_w, MAX_W)
                target_h = min(target_h, MAX_H)
                display_width = target_w
                display_height = target_h

                # Resize window to the chosen windowed size (no fullscreen)
                try:
                    cv2.resizeWindow(window_name, display_width, display_height)
                except Exception:
                    pass
                # Use WINDOW_NORMAL so that user can move/resize if needed
                try:
                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                except Exception:
                    pass
                print(f"✅ Main display window '{window_name}' initialized (windowed {display_width}x{display_height})")
            except Exception as e:
                print(f"⚠️ Failed to set window size: {e}")
        except Exception as e:
            print(f"⚠️ Failed to initialize main display window: {e}")
            display_available = False
            headless = True

    try:
        while True:
            # Use memory-safe frame processor
            if frame_processor.should_process_frame():
                ret, frame = video_capture.read()
                if not ret:
                    print("Warning: Frame capture failed")
                    time.sleep(0.1)
                    continue
                
                frame_counter += 1
                frame = cv2.flip(frame, 1)
                
                # Get optimized frame conversions with proper memory management
                gray, rgb_frame = frame_processor.get_frame_conversions(frame)
                if gray is None or rgb_frame is None:
                    print("Warning: Frame processing failed")
                    continue
                    
                # Resize frame to display size so overlays map to fullscreen
                try:
                    frame = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_LINEAR)
                except Exception:
                    # fallback to original size
                    pass
                h, w = frame.shape[:2]
                
                # Process hands detection if enabled
                if USE_HANDS_ADDON and 'hands_detector_addon' in locals():
                    try:
                        hands_results_addon = hands_detector_addon.process(rgb_frame)
                        hands_on = hands_on_wheel_addon(hands_results_addon, w, h)
                        hand_status_buffer_addon.append(hands_on)
                        if sum(hand_status_buffer_addon) < int(0.6 * hand_status_buffer_addon.maxlen):
                            print("[HANDS] Warning: Hands not on wheel")
                    except Exception as e:
                        if DEBUG_MODE:
                            print(f"[HANDS] Detection error: {e}")
            else:
                # Skip frame processing for performance optimization
                continue
            
            status = "Monitoring..."
            color = (0, 255, 255)
            ear_value = 0.0
            mar_value = 0.0
            lip_dist = 0.0
            head_tilt = 0.0
            perclos = 0.0

            used_pigo_this_frame = False

            # ==================== PIGO FEATURE DETECTION FIRST (if available) ====================
            if USE_PIGO:
                pigo_landmarks = get_pigo_landmarks(gray)
                if pigo_landmarks is not None:
                    used_pigo_this_frame = True
                    # extract points
                    left_eye = (pigo_landmarks.left_eye_x, pigo_landmarks.left_eye_y)
                    right_eye = (pigo_landmarks.right_eye_x, pigo_landmarks.right_eye_y)
                    mouth_left = (pigo_landmarks.mouth_left_x, pigo_landmarks.mouth_left_y)
                    mouth_right = (pigo_landmarks.mouth_right_x, pigo_landmarks.mouth_right_y)
                    nose = (pigo_landmarks.nose_x, pigo_landmarks.nose_y)

                    # Compute approximate metrics using Pigo points (normalized)
                    try:
                        ear_value = _pigo_eye_ear_from_centers(left_eye, right_eye, mouth_left, mouth_right)
                        mar_value = _pigo_mar_from_mouth_corners(mouth_left, mouth_right, nose)
                        lip_dist = _pigo_lip_distance_from_corners(mouth_left, mouth_right)
                    except Exception as e:
                        if DEBUG_MODE:
                            print(f"[PIGO] Metric calc error: {e}")
                        ear_value, mar_value, lip_dist = 0.0, 0.0, 0.0

                    # HEAD POSE: We do a rough head tilt estimate using eyes and nose if possible
                    try:
                        # approximate 2D head tilt (difference in vertical location between eyes/nose)
                        eye_center_y = (left_eye[1] + right_eye[1]) / 2.0
                        nose_y = nose[1]
                        head_tilt = abs((eye_center_y - nose_y) / (h + 1e-6)) * 100.0  # scaled degrees-like value
                    except Exception:
                        head_tilt = 0.0

                    # DROWSINESS DETECTION
                    eyes_closed = ear_value < EAR_THRESHOLD
                    head_nodding = head_tilt > HEAD_TILT_THRESHOLD

                    # Memory-efficient fixed-size history using deque
                    eye_state_history.append(eyes_closed)
                    # Size already managed by deque maxlen parameter
                    # No need for manual cleanup
                    perclos = calculate_perclos(eye_state_history)

                    if eyes_closed:
                        if closed_start_time is None:
                            closed_start_time = time.time()
                        closed_eyes_frame_count += 1
                        if DEBUG_MODE:
                            print(f"[PIGO] 👁️ Eyes closed: {closed_eyes_frame_count}/{DROWSINESS_FRAMES} | EAR: {ear_value:.3f}")
                        if closed_eyes_frame_count >= DROWSINESS_FRAMES:
                            status = "⚠️ DROWSINESS DETECTED!"
                            color = (0, 0, 255)
                            if not alert_active:
                                alert_active = True
                                total_drowsy_events += 1
                                print(f"\n{'='*70}")
                                print(f"🚨 DROWSINESS ALERT #{total_drowsy_events} (Pigo)")
                                print(f"{'='*70}")
                                print(f"Time: {datetime.now().strftime('%I:%M:%S %p')}")
                                print(f"EAR: {ear_value:.3f}")
                                print(f"PERCLOS: {perclos:.1f}%")
                                print(f"{'='*70}\n")
                                # Trigger all alerts
                                sound_controller.play()
                                relay_controller.turn_on()
                                threading.Thread(target=show_alert_popup, daemon=True).start()
                                session_duration_str = str(datetime.now() - session_start).split('.')[0]
                                threading.Thread(
                                    target=whatsapp_alert.send_drowsiness_alert,
                                    args=(ear_value, perclos, total_drowsy_events, total_yawns, session_duration_str, True),
                                    daemon=True
                                ).start()
                        else:
                            status = f"Eyes Closing... ({closed_eyes_frame_count}/{DROWSINESS_FRAMES})"
                            color = (0, 165, 255)
                    else:
                        # Eyes open - stop alerts
                        if closed_start_time is not None:
                            duration = time.time() - closed_start_time
                            if duration > 0.5:
                                ts = datetime.now().isoformat(sep=' ', timespec='seconds')
                                entry = f"{ts} - Eyes closed for {duration:.2f}s, PERCLOS: {perclos:.1f}%\n"
                                try:
                                    with open(LOG_FILE, 'a') as f:
                                        f.write(entry)
                                    if DEBUG_MODE:
                                        print(f"[LOG] {entry.strip()}")
                                except Exception as e:
                                    print(f"Log error: {e}")
                            closed_start_time = None
                            closed_eyes_frame_count = 0
                        if alert_active:
                            alert_active = False
                            sound_controller.stop()
                            relay_controller.turn_off()
                            print("✅ Driver awake - All alerts stopped\n")
                        status = "Awake"
                        color = (0, 255, 0)

                    # Pigo-based yawn detection (dual method still applied):
                    if not yawn_in_progress:
                        mar_baseline_history.append(mar_value)

                    mar_yawn_detected = False
                    if len(mar_baseline_history) >= 30:
                        mar_baseline = np.median(list(mar_baseline_history))
                        mar_spike = mar_value - mar_baseline
                        mar_yawn_detected = mar_spike > MAR_SPIKE_THRESHOLD

                    lip_yawn_detected = lip_dist > LIP_DISTANCE_THRESHOLD

                    if frame_counter % 30 == 0 and DEBUG_MODE:
                        mar_status = "🥱 MAR" if mar_yawn_detected else "😐 MAR"
                        lip_status = "🥱 LIP" if lip_yawn_detected else "😐 LIP"
                        print(f"[PIGO YAWN DEBUG] Lip: {lip_dist:.1f}px {lip_status} | MAR: {mar_value:.3f} {mar_status}")

                    is_yawning = lip_yawn_detected or mar_yawn_detected

                    if is_yawning:
                        yawn_frame_count += 1
                        if yawn_frame_count == 1:
                            method = "LIP DISTANCE" if lip_yawn_detected else "MAR SPIKE"
                            print(f"👄 [MOUTH OPENED - {method}!] Lip: {lip_dist:.1f}px | MAR: {mar_value:.3f}")
                        if yawn_frame_count >= YAWN_FRAMES:
                            status += " + YAWNING"
                            color = (0, 140, 255)
                            if not yawn_in_progress:
                                yawn_in_progress = True
                                total_yawns += 1
                                detection_method = "LIP" if lip_yawn_detected else "MAR"
                                print(f"\n{'='*70}")
                                print(f"🥱 YAWN #{total_yawns} COUNTED! (Detected by: {detection_method} - Pigo)")
                                print(f"{'='*70}")
                                print(f"Lip Distance (proxy): {lip_dist:.1f} pixels (threshold: {LIP_DISTANCE_THRESHOLD})")
                                print(f"MAR Value (proxy): {mar_value:.3f}")
                                print(f"Duration: {yawn_frame_count} frames ({yawn_frame_count/30:.2f} seconds)")
                                print(f"{'='*70}\n")
                        else:
                            status += " + YAWNING"
                            color = (0, 140, 255)
                            if yawn_frame_count % 5 == 0 and DEBUG_MODE:
                                print(f"👄 [YAWNING...] {yawn_frame_count}/{YAWN_FRAMES} frames | Lip: {lip_dist:.1f}px")
                    else:
                        if yawn_frame_count > 0:
                            print(f"👄 [MOUTH CLOSED] Yawn lasted {yawn_frame_count} frames | Lip: {lip_dist:.1f}px")
                        yawn_frame_count = 0
                        yawn_in_progress = False

                    # HEAD NODDING (approx)
                    if head_nodding and not eyes_closed:
                        status += " + HEAD NODDING"
                        if DEBUG_MODE:
                            print(f"[HEAD] Abnormal pose (approx): {head_tilt:.1f}")
                else:
                    # Pigo available but no detection this frame: fallback to MediaPipe below
                    used_pigo_this_frame = False

            # ==================== MEDIA PIPE / FACE RECOG FALLBACK ====================
            if (not used_pigo_this_frame) and (face_mesh is not None):
                # Process with MediaPipe (existing, unchanged logic)
                results = face_mesh.process(rgb_frame)
                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0]
                    
                    landmarks_coords = []
                    for lm in face_landmarks.landmark:
                        landmarks_coords.append([lm.x * w, lm.y * h])
                    landmarks_np = np.array(landmarks_coords)

                    # EYE ASPECT RATIO
                    left_eye = landmarks_np[[33, 160, 158, 133, 153, 144]]
                    right_eye = landmarks_np[[263, 387, 385, 362, 380, 373]]
                    
                    left_ear = eye_aspect_ratio(left_eye)
                    right_ear = eye_aspect_ratio(right_eye)
                    ear_value = (left_ear + right_ear) / 2.0
                    
                    # MOUTH ASPECT RATIO (kept for compatibility)
                    mouth_points = landmarks_np[[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]]
                    mar_value = mouth_aspect_ratio(mouth_points)
                    
                    # LIP DISTANCE (NEW - Primary yawn detector)
                    lip_dist = calculate_lip_distance(landmarks_np)
                    
                    # HEAD POSE
                    try:
                        pose_points = [
                            landmarks_coords[1],
                            landmarks_coords[152],
                            landmarks_coords[33],
                            landmarks_coords[263],
                            landmarks_coords[61],
                            landmarks_coords[291]
                        ]
                        pitch, yaw, roll = calculate_head_pose(pose_points, frame.shape)
                        head_tilt = abs(pitch)
                    except:
                        head_tilt = 0.0
                    
                    # DROWSINESS DETECTION
                    eyes_closed = ear_value < EAR_THRESHOLD
                    head_nodding = head_tilt > HEAD_TILT_THRESHOLD
                    
                    eye_state_history.append(eyes_closed)
                    perclos = calculate_perclos(eye_state_history)
                    
                    if eyes_closed:
                        if closed_start_time is None:
                            closed_start_time = time.time()
                        closed_eyes_frame_count += 1
                        
                        if DEBUG_MODE:
                            print(f"👁️ Eyes closed: {closed_eyes_frame_count}/{DROWSINESS_FRAMES} frames | EAR: {ear_value:.3f}")
                        
                        if closed_eyes_frame_count >= DROWSINESS_FRAMES:
                            status = "⚠️ DROWSINESS DETECTED!"
                            color = (0, 0, 255)
                            
                            if not alert_active:
                                alert_active = True
                                total_drowsy_events += 1
                                
                                print(f"\n{'='*70}")
                                print(f"🚨 DROWSINESS ALERT #{total_drowsy_events}")
                                print(f"{'='*70}")
                                print(f"Time: {datetime.now().strftime('%I:%M:%S %p')}")
                                print(f"EAR: {ear_value:.3f}")
                                print(f"PERCLOS: {perclos:.1f}%")
                                print(f"{'='*70}\n")
                                
                                # Trigger all alerts
                                sound_controller.play()
                                relay_controller.turn_on()
                                threading.Thread(target=show_alert_popup, daemon=True).start()
                                
                                # Send WhatsApp alert
                                session_duration_str = str(datetime.now() - session_start).split('.')[0]
                                threading.Thread(
                                    target=whatsapp_alert.send_drowsiness_alert,
                                    args=(ear_value, perclos, total_drowsy_events, total_yawns, session_duration_str, True),
                                    daemon=True
                                ).start()
                        else:
                            status = f"Eyes Closing... ({closed_eyes_frame_count}/{DROWSINESS_FRAMES})"
                            color = (0, 165, 255)
                    
                    else:
                        # Eyes open - stop alerts
                        if closed_start_time is not None:
                            duration = time.time() - closed_start_time
                            if duration > 0.5:
                                ts = datetime.now().isoformat(sep=' ', timespec='seconds')
                                entry = f"{ts} - Eyes closed for {duration:.2f}s, PERCLOS: {perclos:.1f}%\n"
                                try:
                                    with open(LOG_FILE, 'a') as f:
                                        f.write(entry)
                                    if DEBUG_MODE:
                                        print(f"[LOG] {entry.strip()}")
                                except Exception as e:
                                    print(f"Log error: {e}")
                            
                            closed_start_time = None
                            closed_eyes_frame_count = 0
                        
                        if alert_active:
                            alert_active = False
                            sound_controller.stop()
                            relay_controller.turn_off()
                            print("✅ Driver awake - All alerts stopped\n")
                        
                        status = "Awake"
                        color = (0, 255, 0)
                    
                    # ===== DUAL YAWN DETECTION SYSTEM =====
                    # Method 1: MAR Spike Detection (original)
                    if not yawn_in_progress:
                        mar_baseline_history.append(mar_value)
                    
                    mar_yawn_detected = False
                    if len(mar_baseline_history) >= 30:
                        mar_baseline = np.median(list(mar_baseline_history))
                        mar_spike = mar_value - mar_baseline
                        mar_yawn_detected = mar_spike > MAR_SPIKE_THRESHOLD
                    
                    # Method 2: Lip Distance Detection (NEW - Primary)
                    lip_yawn_detected = lip_dist > LIP_DISTANCE_THRESHOLD
                    
                    # Debug output every second
                    if frame_counter % 30 == 0:
                        mar_status = "🥱 MAR" if mar_yawn_detected else "😐 MAR"
                        lip_status = "🥱 LIP" if lip_yawn_detected else "😐 LIP"
                        print(f"[YAWN DEBUG] Lip: {lip_dist:.1f}px {lip_status} | MAR: {mar_value:.3f} {mar_status}")
                    
                    # Yawn detected if EITHER method triggers (OR logic for best coverage)
                    is_yawning = lip_yawn_detected or mar_yawn_detected
                    
                    if is_yawning:
                        yawn_frame_count += 1
                        
                        # Print when mouth first opens
                        if yawn_frame_count == 1:
                            method = "LIP DISTANCE" if lip_yawn_detected else "MAR SPIKE"
                            print(f"👄 [MOUTH OPENED - {method}!] Lip: {lip_dist:.1f}px | MAR: {mar_value:.3f}")
                        
                        if yawn_frame_count >= YAWN_FRAMES:
                            status += " + YAWNING"
                            color = (0, 140, 255)
                            
                            # Count yawn only once
                            if not yawn_in_progress:
                                yawn_in_progress = True
                                total_yawns += 1
                                detection_method = "LIP" if lip_yawn_detected else "MAR"
                                print(f"\n{'='*70}")
                                print(f"🥱 YAWN #{total_yawns} COUNTED! (Detected by: {detection_method})")
                                print(f"{'='*70}")
                                print(f"Lip Distance: {lip_dist:.1f} pixels (threshold: {LIP_DISTANCE_THRESHOLD})")
                                print(f"MAR Value: {mar_value:.3f}")
                                print(f"Duration: {yawn_frame_count} frames ({yawn_frame_count/30:.2f} seconds)")
                                print(f"{'='*70}\n")
                        else:
                            status += " + YAWNING"
                            color = (0, 140, 255)
                            # Print progress every 5 frames
                            if yawn_frame_count % 5 == 0:
                                print(f"👄 [YAWNING...] {yawn_frame_count}/{YAWN_FRAMES} frames | Lip: {lip_dist:.1f}px")
                    else:
                        # Mouth closed
                        if yawn_frame_count > 0:
                            print(f"👄 [MOUTH CLOSED] Yawn lasted {yawn_frame_count} frames | Lip: {lip_dist:.1f}px")
                        yawn_frame_count = 0
                        yawn_in_progress = False
                    
                    # HEAD NODDING
                    if head_nodding and not eyes_closed:
                        status += " + HEAD NODDING"
                        if DEBUG_MODE:
                            print(f"[HEAD] Abnormal pose: {head_tilt:.1f}°")
                else:
                    # No detection (MediaPipe) - keep monitoring state but reset some counters if needed
                    # If neither Pigo nor MediaPipe detected, consider marking as 'No face' optionally
                    if DEBUG_MODE and not used_pigo_this_frame:
                        print("[INFO] No face detected this frame.")
            # End face detection sections

            # DISPLAY
                # (Removed transient small preview) consolidate display to main window below
            
            # Draw top status bar and metrics with spacing tuned to display size
            try:
                scale_factor = max(0.9, DISPLAY_SCALE * (display_height / float(FRAME_HEIGHT)))
            except Exception:
                scale_factor = max(0.9, DISPLAY_SCALE)

            # Top banner: make it smaller so it doesn't dominate the view
            top_h = int(0.10 * display_height)
            cv2.rectangle(frame, (0, 0), (w, top_h), (0, 0, 0), -1)

            # Status (centered, readable) - auto-fit so it never overflows
            status_font = 1.05 * scale_factor
            status_thickness = max(2, int(2 * scale_factor))
            (txt_w, txt_h), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, status_font, status_thickness)
            # reduce font until it fits within 92% of width
            attempt = 0
            while txt_w > int(0.92 * w) and attempt < 6:
                status_font *= 0.88
                (txt_w, txt_h), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, status_font, status_thickness)
                attempt += 1
            status_x = max(8, (w - txt_w) // 2)
            status_y = int(top_h * 0.7)
            # small shadow + main text for crisper look (small offset to avoid blurring)
            cv2.putText(frame, status, (status_x + 1, status_y + 1), cv2.FONT_HERSHEY_SIMPLEX, status_font, (0, 0, 0), status_thickness + 1, cv2.LINE_AA)
            cv2.putText(frame, status, (status_x, status_y), cv2.FONT_HERSHEY_SIMPLEX, status_font, (0, 255, 0), status_thickness, cv2.LINE_AA)

            # Prepare metrics text lines
            metrics_lines = [
                f"EAR: {ear_value:.3f}",
                f"MAR: {mar_value:.3f}",
                f"Lip: {lip_dist:.1f}px",
                f"PERCLOS: {perclos:.1f}%",
                f"Head: {head_tilt:.1f}deg"
            ]

            metrics_font = 0.9 * scale_factor
            metrics_th = max(1, int(1 + scale_factor))
            # compute max text dimensions to size the metrics box
            max_w_text = 0
            max_h_text = 0
            for ln in metrics_lines:
                (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, metrics_font, metrics_th)
                max_w_text = max(max_w_text, tw)
                max_h_text = max(max_h_text, th)

            line_h = int(max_h_text * 1.55)
            box_padding = int(10 * scale_factor)
            metrics_x = int(24 * scale_factor)
            metrics_start_y = top_h + box_padding + max_h_text

            # Metrics box bounds
            box_x0 = max(8, metrics_x - box_padding)
            box_y0 = top_h + int(6 * scale_factor)
            box_x1 = min(box_x0 + max_w_text + box_padding * 2, w - 8)
            box_y1 = min(box_y0 + line_h * len(metrics_lines) + box_padding * 2, h - 8)

            # (Removed metrics background rectangle) draw text directly over frame

            # Draw each metric line with small black shadow then white text
            for i, ln in enumerate(metrics_lines):
                y = box_y0 + box_padding + (i + 1) * line_h - int(line_h * 0.25)
                # small shadow
                cv2.putText(frame, ln, (metrics_x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, metrics_font, (0, 0, 0), metrics_th + 1, cv2.LINE_AA)
                cv2.putText(frame, ln, (metrics_x, y), cv2.FONT_HERSHEY_SIMPLEX, metrics_font, (255, 255, 255), metrics_th, cv2.LINE_AA)

            # Counts - place in a separate, non-overlapping box just above the bottom edge
            counts_lines = [f"Drowsy Events: {total_drowsy_events}", f"Yawns: {total_yawns}"]
            counts_font = 0.95 * scale_factor
            counts_th = max(1, int(1 + scale_factor))
            max_w_counts = 0
            max_h_counts = 0
            for ln in counts_lines:
                (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, counts_font, counts_th)
                max_w_counts = max(max_w_counts, tw)
                max_h_counts = max(max_h_counts, th)

            counts_box_w = max_w_counts + box_padding * 2
            counts_box_h = int(max_h_counts * 1.8) * len(counts_lines) + box_padding
            counts_box_x0 = box_x0  # align with metrics box left edge to avoid overlap
            counts_box_x1 = min(counts_box_x0 + counts_box_w, w - 8)
            counts_box_y1 = h - int(8 * scale_factor)
            counts_box_y0 = counts_box_y1 - counts_box_h

            # Ensure counts box does not overlap metrics box. Prefer placing below metrics box if space,
            # otherwise place to the right.
            if counts_box_y0 <= box_y1 + int(8 * scale_factor):
                # try placing below metrics box
                new_y0 = box_y1 + int(8 * scale_factor)
                new_y1 = new_y0 + counts_box_h
                if new_y1 + 8 < h:
                    counts_box_y0 = new_y0
                    counts_box_y1 = new_y1
                else:
                    # place to the right
                    counts_box_x0 = min(box_x1 + int(12 * scale_factor), w - counts_box_w - 8)
                    counts_box_x1 = min(counts_box_x0 + counts_box_w, w - 8)
                    counts_box_y0 = box_y0
                    counts_box_y1 = counts_box_y0 + counts_box_h

            # (Removed counts background rectangle) draw counts text directly over frame

            for i, ln in enumerate(counts_lines):
                y = counts_box_y0 + box_padding + int((i + 1) * max_h_counts * 1.6)
                cv2.putText(frame, ln, (counts_box_x0 + 6, y + 1), cv2.FONT_HERSHEY_SIMPLEX, counts_font, (0, 0, 0), counts_th + 1, cv2.LINE_AA)
                cv2.putText(frame, ln, (counts_box_x0 + 6, y), cv2.FONT_HERSHEY_SIMPLEX, counts_font, (255, 255, 255), counts_th, cv2.LINE_AA)
            
            if alert_active:
                # Scaled alert box on top-right
                box_w = int(220 * scale_factor)
                box_h = int(60 * scale_factor)
                box_x0 = w - box_w - int(10 * scale_factor)
                box_y0 = int(10 * scale_factor)
                box_x1 = w - int(10 * scale_factor)
                box_y1 = box_y0 + box_h
                cv2.rectangle(frame, (box_x0, box_y0), (box_x1, box_y1), (0, 0, 255), -1)
                alert_font = 1.0 * scale_factor
                alert_th = max(2, int(2 * scale_factor))
                cv2.putText(frame, "ALERT!", (box_x0 + int(10 * scale_factor), box_y0 + int(40 * scale_factor)),
                           cv2.FONT_HERSHEY_SIMPLEX, alert_font, (255, 255, 255), alert_th)
            
            if not headless:
                try:
                    # Show frame in the single main window
                    cv2.imshow(window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\n[EXIT] User pressed 'q' to quit")
                        break
                except Exception as e:
                    print(f"❌ Display error: {e}")
                    # fallback to headless if display fails
                    headless = True
                    display_available = False
                    cv2.destroyAllWindows()
            else:
                # headless: don't block on GUI calls; allow external stop
                if False:
                    break
    
    except KeyboardInterrupt:
        print('\n[EXIT] Interrupted by user')
    
    finally:
        print("\n[CLEANUP] Shutting down...")
        # Use cleanup manager for robust resource release
        from utils.cleanup_manager import CleanupManager
        try:
            with CleanupManager() as cleanup:
                # Register all resources for cleanup
                cleanup.register(sound_controller, 'stop')
                cleanup.register(relay_controller, 'close')
                cleanup.register(video_capture)  # VideoCapture handled specially
                # Only attempt to destroy OpenCV windows if not running headless
                try:
                    if not headless:
                        cleanup.register(None, cleanup_func=lambda _: cv2.destroyAllWindows())
                except NameError:
                    # headless may not be defined in this scope - skip registering
                    pass
                if face_mesh:
                    cleanup.register(face_mesh, 'close')
                if frame_processor:
                    cleanup.register(frame_processor, 'cleanup')
        except Exception as e:
            print(f"Error during cleanup: {e}")
        
        session_end = datetime.now()
        session_duration = str(session_end - session_start).split('.')[0]
        
        try:
            whatsapp_alert.send_session_summary(total_drowsy_events, total_yawns, session_duration)
        except Exception:
            pass
        
        print("[EXIT] System stopped successfully")
        print(f"\n📊 Final Stats:")
        print(f"   Drowsy Events: {total_drowsy_events}")
        print(f"   Yawns: {total_yawns}")
        print(f"   Duration: {session_duration}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true', help='Run without opening GUI windows')
    args = parser.parse_args()
    # Auto-detect headless if DISPLAY is not set in the environment
    env_headless = False
    try:
        import os
        if not os.environ.get('DISPLAY'):
            env_headless = True
    except Exception:
        env_headless = True

    main(headless=(args.headless or env_headless))


# ======================== ADD-ON ENHANCEMENT BLOCKS (START HERE) ========================

from collections import deque

# Head nod: Buffer & detector
head_pitch_buffer_addon = deque(maxlen=90)
def detect_prolonged_nodding_addon(buffer, down_thresh=22, frames_thresh=45):
    return sum(1 for p in buffer if p > down_thresh) > frames_thresh

# MediaPipe Hands (Hands-on-wheel) - for ADD-ON only
try:
    import mediapipe as mp_addon
    mp_hands_addon = mp_addon.solutions.hands
    USE_HANDS_ADDON = True
except ImportError:
    USE_HANDS_ADDON = False

hand_status_buffer_addon = deque(maxlen=60)
def hands_on_wheel_addon(hands_results, w, h):
    if not hands_results or not hands_results.multi_hand_landmarks:
        return False
    zones = []
    for hand_landmarks in hands_results.multi_hand_landmarks:
        cx = int(sum([lm.x for lm in hand_landmarks.landmark])/21 * w)
        cy = int(sum([lm.y for lm in hand_landmarks.landmark])/21 * h)
        if w*0.18 < cx < w*0.4 and cy < h*0.85:
            zones.append('left')
        if w*0.6 < cx < w*0.85 and cy < h*0.85:
            zones.append('right')
    return 'left' in zones and 'right' in zones

# Audio (mic-based yawn detection)
try:
    import sounddevice as sd_addon
    import queue as queue_addon
    audio_queue_addon = queue_addon.Queue()
    AUDIO_ADDON = True
except ImportError:
    AUDIO_ADDON = False
    audio_queue_addon = None

def audio_callback_addon(indata, frames, time, status):
    if AUDIO_ADDON:
        audio_queue_addon.put(indata.copy())

# Dummy audio yawn detection
def detect_yawn_audio_block_addon(block):
    # Use MFCC+ML classifier here for real use
    return False

def start_audio_thread_addon():
    if not AUDIO_ADDON: return
    def _thread():
        with sd_addon.InputStream(samplerate=16000, blocksize=1600, channels=1, callback=audio_callback_addon):
            while True:
                time.sleep(0.1)
    threading.Thread(target=_thread, daemon=True).start()

# ===================== ADD-ON HOOKS (call from main loop) =====================

def apply_frame_addons(pitch=None, status_str=None, color_val=None):
    """Apply optional add-on processing for a single frame.

    Call this from the main loop after computing `pitch`, `status`, and `color`.
    Returns (status, color).
    """
    status_local = status_str or ""
    color_local = color_val or (0, 255, 255)

    # Head nod detection
    if pitch is not None:
        try:
            head_pitch_buffer_addon.append(pitch)
            if detect_prolonged_nodding_addon(head_pitch_buffer_addon):
                status_local += " + NODDING"
                color_local = (100, 0, 128)
        except Exception:
            pass

    # Hands detector is initialized in main if enabled; processing must happen in main where frame is available.
    return status_local, color_local

# Initialize hands detector at start of main (main will create `hands_detector_addon` when appropriate)
if USE_HANDS_ADDON:
    try:
        hands_detector_addon = mp_hands_addon.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
    except Exception:
        USE_HANDS_ADDON = False

# Display test removed from add-on block. The main entrypoint is at the top of the file.

def update_status(status, color=(180, 0, 180)):
    if sum(hand_status_buffer_addon) < int(0.6 * hand_status_buffer_addon.maxlen):
        status += " + HAND OFF WHEEL"
        color = (180, 0, 180)
    return status, color

# At the start of your main (just after app initialization):
if AUDIO_ADDON:
    start_audio_thread_addon()

# At every frame, add this to incorporate audio (mic) yawning:
if AUDIO_ADDON:
    yawn_audio_detected = False
    while not audio_queue_addon.empty():
        block = audio_queue_addon.get()
        if detect_yawn_audio_block_addon(block):
            yawn_audio_detected = True
    if yawn_audio_detected:
        status += " + AUDIO YAWN"
        color = (0, 120, 255)

# ========================== END OF ADD-ON ENHANCEMENT BLOCKS ==========================
# Robust cleanup helper
def safe_cleanup(sound_controller, relay_controller, video_capture, face_mesh=None, hands_detector=None):
    try: sound_controller.stop()
    except Exception as e: print(f'cleanup error: {e}')
    try: relay_controller.close()
    except Exception as e: print(f'cleanup error: {e}')
    try: video_capture.release()
    except Exception as e: print(f'cleanup error: {e}')
    try: import cv2; cv2.destroyAllWindows()
    except Exception as e: print(f'cleanup error: {e}')
    try: 
        if face_mesh: face_mesh.close()
    except Exception as e: print(f'cleanup error: {e}')
    try: 
        if hands_detector: hands_detector.close()
    except Exception as e: print(f'cleanup error: {e}')
    

    



# End of file  