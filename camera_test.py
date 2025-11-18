import cv2
import os
import sys

def main():
    # Force OpenCV to use GTK backend
    os.environ['QT_QPA_PLATFORM'] = 'xcb'
    
    print("Starting camera test...")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)  # Try camera index 0
    
    if not cap.isOpened():
        print("Error: Could not open camera!")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Create window
    window_name = "Camera Test (Press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame!")
            break
            
        # Add some text
        cv2.putText(frame, "Camera Test", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow(window_name, frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Test complete.")

if __name__ == "__main__":
    main()