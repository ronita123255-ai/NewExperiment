import cv2
import os
import sys
import numpy as np
import time

def main():
    # Set environment variables for display
    os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
    os.environ['OPENCV_VIDEOIO_DEBUG'] = '1'
    
    print("Starting camera test...")
    
    # Initialize camera
    print("Opening camera 0...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera!")
        return
        
    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Create window
    print("Creating window...")
    window_name = "Camera Test"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    
    print("\nCamera is now active. Press 'q' to quit.")
    print("If you can't see the window, try:")
    print("1. Ensure you're running in a graphical environment")
    print("2. Check if your camera is enabled")
    print("3. Try running: v4l2-ctl --list-devices")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to grab frame")
                break
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Add frame information
            frame_count += 1
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time
            
            # Add overlay text
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display the frame
            cv2.imshow(window_name, frame)
            
            # Check for 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nQuitting...")
                break
                
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {str(e)}")
    finally:
        # Clean up
        print("Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        
        # Print statistics
        elapsed_time = time.time() - start_time
        if frame_count > 0:
            print(f"\nStatistics:")
            print(f"Frames captured: {frame_count}")
            print(f"Average FPS: {frame_count/elapsed_time:.1f}")

if __name__ == "__main__":
    main()