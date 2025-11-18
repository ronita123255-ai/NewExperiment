import cv2
import sys
import os

# Force OpenCV to use GTK backend
os.environ['QT_QPA_PLATFORM'] = 'xcb'

def test_camera(camera_index):
    print(f"Testing camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return False
        
    # Try to read a frame
    ret, frame = cap.read()
    if not ret:
        print(f"Error: Could not read frame from camera {camera_index}")
        cap.release()
        return False
        
    # Display info
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Camera {camera_index} info:")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    
    # Show test window
    window_name = f"Camera {camera_index} Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    print("\nPress 'q' to quit, 's' to select this camera")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Show frame
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            selected = False
            break
        elif key == ord('s'):
            selected = True
            break
    
    cap.release()
    cv2.destroyAllWindows()
    return selected

def main():
    # Try cameras 0-9
    print("Searching for cameras...")
    selected_camera = None
    
    for i in range(10):
        if test_camera(i):
            selected_camera = i
            break
    
    if selected_camera is not None:
        print(f"\nSelected camera {selected_camera}")
        with open('selected_camera.txt', 'w') as f:
            f.write(str(selected_camera))
    else:
        print("\nNo camera selected")

if __name__ == "__main__":
    main()