import cv2
import os
import sys
import numpy as np

def main():
    # Set display
    os.environ['DISPLAY'] = ':0'
    os.environ['OPENCV_VIDEOIO_DEBUG'] = '1'
    os.environ['OPENCV_LOG_LEVEL'] = 'DEBUG'
    
    print("Starting camera test with X11...")
    
    # List available cameras
    available_cameras = []
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_cameras.append(i)
            cap.release()
    
    if not available_cameras:
        print("No cameras found!")
        return
        
    print(f"Found cameras at indices: {available_cameras}")
    
    # Try first available camera
    camera_idx = available_cameras[0]
    print(f"\nTesting camera {camera_idx}...")
    
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_idx}")
        return
        
    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Create window
    window_name = "Camera Test (Press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame")
                break
                
            # Flip frame for natural mirror effect
            frame = cv2.flip(frame, 1)
            
            # Add overlay
            cv2.putText(frame, "Camera Test", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow(window_name, frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quit requested")
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"Error: {str(e)}")
    finally:
        print("\nCleaning up...")
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()