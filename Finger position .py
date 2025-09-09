import cv2
import mediapipe as mp
import numpy as np
import time

class HandDetector:
    def __init__(self, mode=False, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        """
        Initialize the HandDetector
        
        Args:
            mode: Static image mode (False for video stream)
            max_hands: Maximum number of hands to detect
            detection_confidence: Minimum detection confidence
            tracking_confidence: Minimum tracking confidence
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Hand landmark names for reference
        self.landmark_names = [
            'WRIST',
            'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
            'INDEX_FINGER_MCP', 'INDEX_FINGER_PIP', 'INDEX_FINGER_DIP', 'INDEX_FINGER_TIP',
            'MIDDLE_FINGER_MCP', 'MIDDLE_FINGER_PIP', 'MIDDLE_FINGER_DIP', 'MIDDLE_FINGER_TIP',
            'RING_FINGER_MCP', 'RING_FINGER_PIP', 'RING_FINGER_DIP', 'RING_FINGER_TIP',
            'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
        ]
        
        # Finger tip and pip landmark IDs
        self.tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        self.pip_ids = [3, 6, 10, 14, 18]  # Corresponding PIP joints
    
    def find_hands(self, img, draw=True, draw_landmarks=True):
        """
        Find hands in the image
        
        Args:
            img: Input image
            draw: Whether to draw hand connections
            draw_landmarks: Whether to draw landmark points
            
        Returns:
            img: Image with drawings (if enabled)
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        
        if self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                if draw:
                    # Draw hand connections
                    self.mp_draw.draw_landmarks(
                        img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                
                if draw_landmarks:
                    # Draw individual landmarks with numbers
                    for id, landmark in enumerate(hand_landmarks.landmark):
                        h, w, c = img.shape
                        cx, cy = int(landmark.x * w), int(landmark.y * h)
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                        cv2.putText(img, str(id), (cx-10, cy-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
        
        return img
    
    def find_position(self, img, hand_no=0, draw=True):
        """
        Find positions of hand landmarks
        
        Args:
            img: Input image
            hand_no: Hand number (0 for first hand, 1 for second)
            draw: Whether to draw landmark points
            
        Returns:
            landmark_list: List of landmark positions [id, x, y]
        """
        landmark_list = []
        
        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                my_hand = self.results.multi_hand_landmarks[hand_no]
                
                for id, landmark in enumerate(my_hand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(landmark.x * w), int(landmark.y * h)
                    landmark_list.append([id, cx, cy])
                    
                    if draw:
                        cv2.circle(img, (cx, cy), 7, (255, 0, 0), cv2.FILLED)
        
        return landmark_list
    
    def fingers_up(self, landmark_list):
        """
        Determine which fingers are up
        
        Args:
            landmark_list: List of landmark positions
            
        Returns:
            fingers: List of 1s and 0s for each finger (1 = up, 0 = down)
        """
        fingers = []
        
        if len(landmark_list) != 0:
            # Thumb (special case - check x coordinate)
            if landmark_list[self.tip_ids[0]][1] > landmark_list[self.tip_ids[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)
            
            # Other four fingers (check y coordinate)
            for id in range(1, 5):
                if landmark_list[self.tip_ids[id]][2] < landmark_list[self.pip_ids[id]][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)
        
        return fingers
    
    def find_distance(self, p1, p2, img, landmark_list, draw=True):
        """
        Find distance between two landmarks
        
        Args:
            p1, p2: Landmark IDs
            img: Input image
            landmark_list: List of landmark positions
            draw: Whether to draw the connection
            
        Returns:
            length: Distance between the two points
            img: Image with drawings
            [x1, y1, x2, y2, cx, cy]: Coordinates
        """
        if len(landmark_list) != 0:
            x1, y1 = landmark_list[p1][1], landmark_list[p1][2]
            x2, y2 = landmark_list[p2][1], landmark_list[p2][2]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            if draw:
                cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
                cv2.circle(img, (cx, cy), 8, (255, 0, 255), cv2.FILLED)
            
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            return length, img, [x1, y1, x2, y2, cx, cy]
        
        return 0, img, [0, 0, 0, 0, 0, 0]

def main():
    """
    Main function to run the hand detection system
    """
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)  # Width
    cap.set(4, 720)   # Height
    
    # Initialize hand detector
    detector = HandDetector(detection_confidence=0.75, tracking_confidence=0.75)
    
    # For FPS calculation
    prev_time = 0
    
    print("Hand Detection & Landmark Tracking Started!")
    print("Press 'q' to quit")
    print("Press 's' to toggle landmark numbers")
    print("Press 'c' to toggle connections")
    
    show_landmarks = True
    show_connections = True
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read from webcam")
            break
        
        # Flip image horizontally for mirror effect
        img = cv2.flip(img, 1)
        
        # Find hands
        img = detector.find_hands(img, draw=show_connections, draw_landmarks=show_landmarks)
        
        # Get landmark positions for the first hand
        landmark_list = detector.find_position(img, draw=False)
        
        # Display information if hand is detected
        if len(landmark_list) != 0:
            # Count fingers up
            fingers = detector.fingers_up(landmark_list)
            total_fingers = fingers.count(1)
            
            # Display finger count
            cv2.putText(img, f'Fingers: {total_fingers}', (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display finger status
            finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
            for i, (finger, status) in enumerate(zip(finger_names, fingers)):
                color = (0, 255, 0) if status else (0, 0, 255)
                cv2.putText(img, f'{finger}: {"Up" if status else "Down"}', 
                           (50, 100 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Display landmark count
            cv2.putText(img, f'Landmarks: {len(landmark_list)}', (50, 270), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # Calculate and display FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(img, f'FPS: {int(fps)}', (img.shape[1] - 150, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        # Display instructions
        cv2.putText(img, "Press 'q' to quit, 's' for landmarks, 'c' for connections", 
                   (10, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show the image
        cv2.imshow("Hand Detection & Landmark Tracking", img)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            show_landmarks = not show_landmarks
            print(f"Landmark numbers: {'ON' if show_landmarks else 'OFF'}")
        elif key == ord('c'):
            show_connections = not show_connections
            print(f"Hand connections: {'ON' if show_connections else 'OFF'}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

# Additional utility functions
def analyze_hand_gesture(landmark_list):
    """
    Analyze hand gesture based on landmark positions
    
    Args:
        landmark_list: List of landmark positions
        
    Returns:
        gesture: Detected gesture name
    """
    if len(landmark_list) == 0:
        return "No hand detected"
    
    detector = HandDetector()
    fingers = detector.fingers_up(landmark_list)
    total_fingers = fingers.count(1)
    
    # Simple gesture recognition
    if total_fingers == 0:
        return "Fist"
    elif total_fingers == 1 and fingers[1] == 1:
        return "Pointing"
    elif total_fingers == 2 and fingers[1] == 1 and fingers[2] == 1:
        return "Peace/Victory"
    elif total_fingers == 5:
        return "Open Hand"
    elif fingers[0] == 1 and fingers[4] == 1 and sum(fingers[1:4]) == 0:
        return "Rock and Roll"
    else:
        return f"{total_fingers} fingers up"

def get_hand_info(landmark_list):
    """
    Get detailed information about the detected hand
    
    Args:
        landmark_list: List of landmark positions
        
    Returns:
        info: Dictionary with hand information
    """
    if len(landmark_list) == 0:
        return {"status": "No hand detected"}
    
    # Calculate hand bounding box
    x_coords = [lm[1] for lm in landmark_list]
    y_coords = [lm[2] for lm in landmark_list]
    
    bbox = {
        "x_min": min(x_coords),
        "x_max": max(x_coords),
        "y_min": min(y_coords),
        "y_max": max(y_coords)
    }
    
    # Calculate hand center
    center_x = (bbox["x_min"] + bbox["x_max"]) // 2
    center_y = (bbox["y_min"] + bbox["y_max"]) // 2
    
    # Calculate hand size
    hand_width = bbox["x_max"] - bbox["x_min"]
    hand_height = bbox["y_max"] - bbox["y_min"]
    
    detector = HandDetector()
    fingers = detector.fingers_up(landmark_list)
    
    return {
        "status": "Hand detected",
        "landmarks_count": len(landmark_list),
        "fingers_up": fingers,
        "total_fingers": fingers.count(1),
        "gesture": analyze_hand_gesture(landmark_list),
        "bounding_box": bbox,
        "center": (center_x, center_y),
        "dimensions": (hand_width, hand_height),
        "wrist_position": (landmark_list[0][1], landmark_list[0][2])
    }

if __name__ == "__main__":
    main()
