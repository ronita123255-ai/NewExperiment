import cv2
import numpy as np
import os
import time

def main():
    # Set X11 display
    os.environ['DISPLAY'] = ':0'
    
    print("Starting camera test (headless build)...")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera!")
        return
        
    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Create window
    window_name = "Camera Test (X11)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    print("\nCamera is active.")
    print("If you can't see the window:")
    print("1. Make sure you're in a graphical session")
    print("2. Try running: export DISPLAY=:0")
    print("3. Check if X11 forwarding is enabled")
    print("\nPress 'q' to quit, 'r' to reset window")
    
    frame_count = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame")
            break
            
        # Mirror effect
        frame = cv2.flip(frame, 1)
        
        # Add overlay
        frame_count += 1
        fps = frame_count / (time.time() - start_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show frame
        try:
            cv2.imshow(window_name, frame)
        except Exception as e:
            print(f"Display error: {e}")
            break
            
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            cv2.destroyWindow(window_name)
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    # Print stats
    elapsed_time = time.time() - start_time
    print(f"\nProcessed {frame_count} frames in {elapsed_time:.1f} seconds")
    print(f"Average FPS: {frame_count/elapsed_time:.1f}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Try running: xhost +local:$USER")