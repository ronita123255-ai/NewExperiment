import cv2
import numpy as np
import os
import sys
import time

def main():
    # Try to use GTK backend for display
    os.environ.pop('QT_QPA_PLATFORM', None)  # Remove Qt backend
    os.environ['GTK_PATH'] = '/usr/lib/x86_64-linux-gnu/gtk-3.0'
    
    print("Starting camera test with GTK backend...")
    
    # Initialize camera with V4L2 backend explicitly
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print("Error: Could not open camera!")
        sys.exit(1)
    
    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Create window
    window_name = "Camera Test (GTK)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)
    
    frame_count = 0
    start_time = time.time()
    last_fps_update = 0
    fps = 0
    
    print("\nCamera active - Press 'q' to quit, 'r' to reset window")
    
    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Update FPS counter every second
            frame_count += 1
            current_time = time.time()
            if current_time - last_fps_update >= 1.0:
                fps = frame_count / (current_time - start_time)
                last_fps_update = current_time
            
            # Add overlay
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show frame
            try:
                cv2.imshow(window_name, frame)
            except Exception as e:
                print(f"Display error: {e}")
                break
            
            # Handle key events
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quit requested")
                break
            elif key == ord('r'):
                print("Resetting window")
                cv2.destroyWindow(window_name)
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 640, 480)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        elapsed_time = time.time() - start_time
        print(f"\nProcessed {frame_count} frames in {elapsed_time:.1f} seconds")
        print(f"Average FPS: {frame_count/elapsed_time:.1f}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()