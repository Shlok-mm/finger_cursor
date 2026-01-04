import cv2
import mediapipe as mp
import pyautogui
import ctypes
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Initialize webcam
cap = cv2.VideoCapture(0)

# Get screen size
screen_width, screen_height = pyautogui.size()

# Set the window to full screen
cv2.namedWindow('Finger Cursor', cv2.WINDOW_FULLSCREEN)

# Set colors for dots and lines (magenta)
dot_color = (255, 0, 255)  # Magenta for dots (in BGR format)
line_color = (255, 0, 255)  # Magenta for lines (in BGR format)

# Set a flag to perform "Windows + Tab" action when two hands are shown
gesture_performed = False

# Detect when both hands are visible
def check_two_hands_visible(results):
    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
        return True
    return False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a later selfie-view display
    frame = cv2.flip(frame, 1)

    # Convert the BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe Hands
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        # Check if two hands are detected for gesture
        if check_two_hands_visible(results) and not gesture_performed:
            pyautogui.hotkey('win', 'tab')  # Perform Windows + Tab gesture
            gesture_performed = True
            time.sleep(1)  # Prevent repeat actions too quickly
        
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks on the frame (using custom colors)
            for connection in mp_hands.HAND_CONNECTIONS:
                start_idx, end_idx = connection
                start_landmark = hand_landmarks.landmark[start_idx]
                end_landmark = hand_landmarks.landmark[end_idx]
                start = int(start_landmark.x * frame.shape[1]), int(start_landmark.y * frame.shape[0])
                end = int(end_landmark.x * frame.shape[1]), int(end_landmark.y * frame.shape[0])
                cv2.line(frame, start, end, line_color, 2)  # Draw the connection lines with magenta color

            # Get the index finger tip landmark (landmark 8)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            height, width, _ = frame.shape

            # Convert the normalized position to pixel coordinates
            x = int(index_finger_tip.x * width)
            y = int(index_finger_tip.y * height)

            # Move the cursor to the index finger tip position
            cursor_x = int(index_finger_tip.x * screen_width)
            cursor_y = int(index_finger_tip.y * screen_height)
            pyautogui.moveTo(cursor_x, cursor_y)

            # Draw a circle at the index finger tip with magenta color
            cv2.circle(frame, (x, y), 10, dot_color, -1)

    # Display the frame
    cv2.imshow('Finger Cursor', frame)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
