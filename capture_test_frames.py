import cv2
import numpy as np
import os
import time
from datetime import datetime

def main():
    print("Starting camera capture test...")
    
    # Create output directory
    output_dir = "camera_test_output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera!")
        return
        
    # Configure camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\nCapturing 10 test frames...")
    
    try:
        for i in range(10):
            ret, frame = cap.read()
            if not ret:
                print(f"Error capturing frame {i+1}")
                continue
                
            # Add timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{output_dir}/frame_{i+1}_{timestamp}.jpg"
            
            # Add overlay
            cv2.putText(frame, f"Frame {i+1}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, timestamp, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Save frame
            cv2.imwrite(filename, frame)
            print(f"Saved frame {i+1} to {filename}")
            time.sleep(0.5)  # Wait between frames
            
    finally:
        # Cleanup
        cap.release()
        
    print("\nTest complete!")
    print(f"Check the {output_dir} directory for captured frames.")
    print("You can view them with any image viewer.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {str(e)}")