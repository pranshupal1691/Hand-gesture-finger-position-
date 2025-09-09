import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from HandDetector import HandDetector

class AdvancedHandTracker:
    def __init__(self):
        self.detector = HandDetector()
        self.trajectory = deque(maxlen=50)  # Store finger trajectory
        self.gesture_history = deque(maxlen=10)
        
    def track_finger_trajectory(self, img, landmark_list, finger_tip_id=8):
        """Track the trajectory of a specific finger tip"""
        if len(landmark_list) != 0:
            tip_x, tip_y = landmark_list[finger_tip_id][1], landmark_list[finger_tip_id][2]
            self.trajectory.append((tip_x, tip_y))
            
            # Draw trajectory
            for i in range(1, len(self.trajectory)):
                cv2.line(img, self.trajectory[i-1], self.trajectory[i], (0, 255, 255), 2)
        
        return img
    
    def detect_pinch_gesture(self, landmark_list):
        """Detect pinch gesture between thumb and index finger"""
        if len(landmark_list) != 0:
            # Get thumb tip and index finger tip positions
            thumb_tip = landmark_list[4]
            index_tip = landmark_list[8]
            
            # Calculate distance
            distance = np.sqrt((thumb_tip[1] - index_tip[1])**2 + 
                             (thumb_tip[2] - index_tip[2])**2)
            
            return distance < 40  # Threshold for pinch detection
        return False
    
    def analyze_hand_orientation(self, landmark_list):
        """Analyze hand orientation based on wrist and middle finger"""
        if len(landmark_list) != 0:
            wrist = landmark_list[0]
            middle_tip = landmark_list[12]
            
            # Calculate angle
            angle = np.arctan2(middle_tip[2] - wrist[2], middle_tip[1] - wrist[1])
            angle_degrees = np.degrees(angle)
            
            return angle_degrees
        return 0

def demo_advanced_features():
    """Demo of advanced hand tracking features"""
    cap = cv2.VideoCapture(0)
    tracker = AdvancedHandTracker()
    
    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = cv2.flip(img, 1)
        img = tracker.detector.find_hands(img)
        landmark_list = tracker.detector.find_position(img, draw=False)
        
        if len(landmark_list) != 0:
            # Track finger trajectory
            img = tracker.track_finger_trajectory(img, landmark_list)
            
            # Detect pinch gesture
            is_pinching = tracker.detect_pinch_gesture(landmark_list)
            pinch_text = "PINCHING" if is_pinching else "NOT PINCHING"
            color = (0, 255, 0) if is_pinching else (0, 0, 255)
            cv2.putText(img, pinch_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Show hand orientation
            orientation = tracker.analyze_hand_orientation(landmark_list)
            cv2.putText(img, f'Orientation: {int(orientation)}°', (50, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        cv2.imshow("Advanced Hand Tracking", img)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    demo_advanced_features()
