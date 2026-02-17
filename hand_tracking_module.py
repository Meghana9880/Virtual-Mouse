"""
Hand Tracking Module
Based on MediaPipe
"""

import cv2
import mediapipe as mp
import math

class HandDetector:
    """
    Finds Hands in a BGR image.
    """

    def __init__(self, static_mode=False, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        """
        Initializes the HandDetector.
        :param static_mode: bool, if True, detection runs on every image. Slower.
        :param max_hands: int, maximum number of hands to detect.
        :param detection_confidence: float, minimum detection confidence.
        :param tracking_confidence: float, minimum tracking confidence.
        """
        self.static_mode = static_mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        # Initialize MediaPipe Hands solution
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Landmark indices for the tips of the fingers
        self.tip_ids = [4, 8, 12, 16, 20]

    def find_hands(self, img, draw=True):
        """
        Finds hands in a BGR image and draws landmarks.
        :param img: BGR image.
        :param draw: bool, whether to draw landmarks on the image.
        :return: Image with or without drawn landmarks.
        """
        # Convert BGR image to RGB for MediaPipe
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Process the image to find hands
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks:
            for hand_lms in self.results.multi_hand_landmarks:
                if draw:
                    # Draw landmarks and connections
                    self.mp_draw.draw_landmarks(img, hand_lms, self.mp_hands.HAND_CONNECTIONS)
        return img

    def find_position(self, img, hand_num=0, draw=True):
        """
        Finds the pixel coordinates of landmarks for a specific hand.
        :param img: Image to find landmarks in.
        :param hand_num: int, index of the hand to find landmarks for.
        :param draw: bool, whether to draw circles on landmarks.
        :return: list, list of [id, x, y] for each landmark.
        """
        self.lm_list = []
        if self.results.multi_hand_landmarks:
            # Select the specified hand
            if len(self.results.multi_hand_landmarks) > hand_num:
                my_hand = self.results.multi_hand_landmarks[hand_num]
                h, w, c = img.shape
                for lm_id, lm in enumerate(my_hand.landmark):
                    # Convert normalized coordinates to pixel coordinates
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.lm_list.append([lm_id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
            
        return self.lm_list

    def fingers_up(self):
        """
        Checks which fingers are extended.
        Assumes a "standard" upright hand orientation.
        :return: list, array of 5 elements (Thumb, Index, Middle, Ring, Pinky)
                 1 if finger is up, 0 if down.
        """
        fingers = []
        
        if not self.lm_list:
            return []

        # --- Thumb ---
        # Checks if the thumb tip's x-coordinate is to the *left* of the joint below it
        # (This logic assumes a right hand, flipped horizontally)
        # If hand is a left hand, this logic might need to be reversed (lm_list[4][1] > lm_list[3][1])
        if self.lm_list[self.tip_ids[0]][1] < self.lm_list[self.tip_ids[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # --- Other 4 Fingers ---
        # Check if the tip's y-coordinate is *above* the joint 2 landmarks below it
        for i in range(1, 5): # For Index, Middle, Ring, Pinky
            if self.lm_list[self.tip_ids[i]][2] < self.lm_list[self.tip_ids[i] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
                
        return fingers

    def find_distance(self, p1_id, p2_id, img, draw=True, r=15, t=3):
        """
        Finds the distance between two landmarks.
        :param p1_id: int, landmark index for the first point.
        :param p2_id: int, landmark index for the second point.
        :param img: Image to draw on.
        :param draw: bool, whether to draw visualizations.
        :param r: int, radius of circles.
        :param t: int, thickness of line.
        :return: (float: length, img: image, list: [x1, y1, x2, y2, cx, cy])
        """
        if not self.lm_list:
            return 0, img, []

        # Get coordinates
        x1, y1 = self.lm_list[p1_id][1], self.lm_list[p1_id][2]
        x2, y2 = self.lm_list[p2_id][1], self.lm_list[p2_id][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Calculate distance
        length = math.hypot(x2 - x1, y2 - y1)
        
        info = [x1, y1, x2, y2, cx, cy]

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)
            cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (cx, cy), r, (0, 0, 255), cv2.FILLED)

        return length, img, info

