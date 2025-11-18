import cv2
import os
import sys
import numpy as np

def main():
    # Try different display backends
    backends = ['xcb', 'wayland', 'offscreen']
    
    for backend in backends:
        print(f"\nTrying {backend} backend...")
        os.environ['QT_QPA_PLATFORM'] = backend
        
        try:
            # Initialize camera
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Could not open camera")
                continue
                
            # Create window
            window_name = f"Camera Test - {backend} (Press 'q' to quit)"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
            # Read a few frames
            for _ in range(30):  # Try for 30 frames
                ret, frame = cap.read()
                if not ret:
                    print("Could not read frame")
                    break
                    
                # Add some text
                cv2.putText(frame, f"Backend: {backend}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Show frame
                cv2.imshow(window_name, frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print(f"Success with {backend} backend!")
                    cap.release()
                    cv2.destroyAllWindows()
                    return backend
                    
            cap.release()
            cv2.destroyAllWindows()
            
        except Exception as e:
            print(f"Error with {backend} backend: {e}")
            continue
    
    print("\nNo working display backend found!")
    return None

if __name__ == "__main__":
    working_backend = main()
    if working_backend:
        print(f"\nUse this in your code:")
        print(f"os.environ['QT_QPA_PLATFORM'] = '{working_backend}'")
        
        # Save the working backend
        with open('display_backend.txt', 'w') as f:
            f.write(working_backend)