import cv2
import numpy as np
import hand_tracking_module as htm
import pyautogui
import time

##########################
# Settings
##########################
WEBCAM_WIDTH, WEBCAM_HEIGHT = 640, 480
FRAME_RATE = 30
FRAME_PADDING = 100  # A "dead zone" buffer at the edges of the webcam frame
SMOOTHING = 3        # LOWER = FASTER/JITTERY, HIGHER = SLOWER/SMOOTHER
CLICK_DIST_THRESHOLD = 35 # Increased threshold slightly for new click gestures
##########################

# --- NEW GESTURE DEFINITIONS ---
# [Thumb, Index, Middle, Ring, Pinky]
# 1.  [0, 1, 0, 0, 0] (Index):          Movement
# 2.  [0, 1, 1, 0, 0] (Index+Middle):   Drag (Hold)
# 3.  [1, 1, 0, 0, 0] (Index+Thumb):    Right Click
# 4.  [0, 0, 0, 0, 1] (Pinky):          Left Click
# 5.  [0, 0, 0, 1, 0] (Ring):           Double Click
# 6.  [0, 1, 1, 1, 0] (3 Fingers):      Task Switcher (Alt+Tab)
# 7.  [1, 1, 1, 1, 1] (All 5):          Scroll Up / Volume Up
# 8.  [0, 1, 1, 1, 1] (4 Fingers):      Scroll Down / Volume Down
# 9.  [1, 0, 0, 0, 1] (Shaka):          Toggle Mode (Mouse/Media)
# 10. [0, 0, 0, 0, 0] (Fist):           Pause
##########################


def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    cap.set(3, WEBCAM_WIDTH)
    cap.set(4, WEBCAM_HEIGHT)

    # Initialize Hand Detector
    detector = htm.HandDetector(max_hands=1, detection_confidence=0.7, tracking_confidence=0.5)

    # Get screen size
    screen_width, screen_height = pyautogui.size()

    # --- State Variables ---
    prev_loc_x, prev_loc_y = 0, 0
    curr_loc_x, curr_loc_y = 0, 0

    # Mode and Action
    mode = "mouse"
    current_action = ""
    is_dragging = False

    # Debounce/Lock variables for instant actions
    click_lock = False
    rclick_lock = False
    double_click_lock = False
    task_switch_lock = False
    scroll_up_lock = False
    scroll_down_lock = False
    mode_switch_lock = False

    prev_time = 0

    try:
        while True:
            # 1. Read webcam frame
            success, img = cap.read()
            if not success:
                print("Warning: Skipping empty frame.")
                continue
            img = cv2.flip(img, 1)

            # 2. Find hand landmarks and get finger status
            img = detector.find_hands(img)
            lm_list = detector.find_position(img, draw=False)
            fingers = []
            if len(lm_list) != 0:
                fingers = detector.fingers_up()
            
            # Reset current action string
            current_action = ""

            # Draw the control "dead zone"
            cv2.rectangle(img, (FRAME_PADDING, FRAME_PADDING), 
                          (WEBCAM_WIDTH - FRAME_PADDING, WEBCAM_HEIGHT - FRAME_PADDING),
                          (255, 0, 255), 2)

            # 3. --- GESTURE LOGIC ---
            if len(fingers) != 0:
                # Get coordinates for relevant landmarks
                x_index, y_index = lm_list[8][1], lm_list[8][2]

                # --- UNIVERSAL GESTURES (Work in any mode) ---
                
                # Gesture: Fist [0, 0, 0, 0, 0] -> PAUSE
                if fingers == [0, 0, 0, 0, 0]:
                    current_action = "Paused"
                    # If we were dragging, drop it
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False
                
                # Gesture: Shaka [1, 0, 0, 0, 1] -> TOGGLE MODE
                elif fingers == [1, 0, 0, 0, 1] and not mode_switch_lock:
                    if mode == "mouse":
                        mode = "media"
                    else:
                        mode = "mouse"
                    current_action = f"Mode: {mode.upper()}"
                    mode_switch_lock = True
                
                # --- MOUSE MODE ---
                elif mode == "mouse":
                    
                    # Gesture: Index [0, 1, 0, 0, 0] -> MOVE
                    if fingers == [0, 1, 0, 0, 0]:
                        current_action = "Move"
                        x_mouse = np.interp(x_index, (FRAME_PADDING, WEBCAM_WIDTH - FRAME_PADDING), (0, screen_width))
                        y_mouse = np.interp(y_index, (FRAME_PADDING, WEBCAM_HEIGHT - FRAME_PADDING), (0, screen_height))
                        curr_loc_x = prev_loc_x + (x_mouse - prev_loc_x) / SMOOTHING
                        curr_loc_y = prev_loc_y + (y_mouse - prev_loc_y) / SMOOTHING
                        pyautogui.moveTo(curr_loc_x, curr_loc_y)
                        prev_loc_x, prev_loc_y = curr_loc_x, curr_loc_y
                        cv2.circle(img, (x_index, y_index), 12, (255, 0, 255), cv2.FILLED)

                    # Gesture: Index+Middle [0, 1, 1, 0, 0] -> DRAG
                    elif fingers == [0, 1, 1, 0, 0]:
                        length, img, _ = detector.find_distance(8, 12, img, r=8, t=2)
                        if length < CLICK_DIST_THRESHOLD:
                            if not is_dragging:
                                pyautogui.mouseDown()
                                print("DRAG START")
                                is_dragging = True
                            
                            current_action = "Dragging"
                            # Move while dragging (use index finger)
                            x_mouse = np.interp(x_index, (FRAME_PADDING, WEBCAM_WIDTH - FRAME_PADDING), (0, screen_width))
                            y_mouse = np.interp(y_index, (FRAME_PADDING, WEBCAM_HEIGHT - FRAME_PADDING), (0, screen_height))
                            curr_loc_x = prev_loc_x + (x_mouse - prev_loc_x) / SMOOTHING
                            curr_loc_y = prev_loc_y + (y_mouse - prev_loc_y) / SMOOTHING
                            pyautogui.moveTo(curr_loc_x, curr_loc_y)
                            prev_loc_x, prev_loc_y = curr_loc_x, curr_loc_y
                            cv2.circle(img, (x_index, y_index), 12, (0, 255, 0), cv2.FILLED)
                    
                    # Gesture: Index+Thumb [1, 1, 0, 0, 0] -> RIGHT CLICK
                    elif fingers == [1, 1, 0, 0, 0] and not rclick_lock:
                        length, img, _ = detector.find_distance(4, 8, img, r=8, t=2)
                        if length < CLICK_DIST_THRESHOLD:
                            current_action = "Right Click"
                            pyautogui.click(button='right')
                            print("RIGHT CLICK")
                            rclick_lock = True

                    # Gesture: Pinky [0, 0, 0, 0, 1] -> LEFT CLICK
                    elif fingers == [0, 0, 0, 0, 1] and not click_lock:
                        current_action = "Left Click"
                        pyautogui.click(button='left')
                        print("LEFT CLICK")
                        click_lock = True
                    
                    # Gesture: Ring [0, 0, 0, 1, 0] -> DOUBLE CLICK
                    elif fingers == [0, 0, 0, 1, 0] and not double_click_lock:
                        current_action = "Double Click"
                        pyautogui.doubleClick()
                        print("DOUBLE CLICK")
                        double_click_lock = True

                    # Gesture: 3 Fingers [0, 1, 1, 1, 0] -> TASK SWITCHER
                    elif fingers == [0, 1, 1, 1, 0] and not task_switch_lock:
                        current_action = "Task Switch (Alt-Tab)"
                        pyautogui.hotkey('alt', 'tab')
                        print("TASK SWITCH")
                        task_switch_lock = True
                    
                    # Gesture: 5 Fingers [1, 1, 1, 1, 1] -> SCROLL UP
                    elif fingers == [1, 1, 1, 1, 1] and not scroll_up_lock:
                        current_action = "Scroll Up"
                        pyautogui.scroll(100) # Scroll up
                        print("SCROLL UP")
                        scroll_up_lock = True
                    
                    # Gesture: 4 Fingers [0, 1, 1, 1, 1] -> SCROLL DOWN
                    elif fingers == [0, 1, 1, 1, 1] and not scroll_down_lock:
                        current_action = "Scroll Down"
                        pyautogui.scroll(-100) # Scroll down
                        print("SCROLL DOWN")
                        scroll_down_lock = True
                    
                    # --- CATCH-ALL (for "Drop") ---
                    else:
                        if is_dragging:
                            pyautogui.mouseUp()
                            is_dragging = False
                            current_action = "Drop"
                            print("DRAG END (DROP)")
                
                # --- MEDIA MODE ---
                elif mode == "media":
                    
                    # Gesture: 5 Fingers [1, 1, 1, 1, 1] -> VOLUME UP
                    if fingers == [1, 1, 1, 1, 1] and not scroll_up_lock:
                        current_action = "Volume Up"
                        pyautogui.press('volumeup')
                        print("VOLUME UP")
                        scroll_up_lock = True

                    # Gesture: 4 Fingers [0, 1, 1, 1, 1] -> VOLUME DOWN
                    elif fingers == [0, 1, 1, 1, 1] and not scroll_down_lock:
                        current_action = "Volume Down"
                        pyautogui.press('volumedown')
                        print("VOLUME DOWN")
                        scroll_down_lock = True
                    
                    # Gesture: Pinky [0, 0, 0, 0, 1] -> PLAY/PAUSE
                    elif fingers == [0, 0, 0, 0, 1] and not click_lock:
                        current_action = "Play/Pause"
                        pyautogui.press('playpause')
                        print("PLAY/PAUSE")
                        click_lock = True
                    
                    else:
                        current_action = "Media Mode" # Default text
                
                # --- 4. Reset All Locks ---
                # (This prevents spamming instant actions)
                if fingers != [1, 1, 0, 0, 0]: rclick_lock = False
                if fingers != [0, 0, 0, 0, 1]: click_lock = False
                if fingers != [0, 0, 0, 1, 0]: double_click_lock = False
                if fingers != [0, 1, 1, 1, 0]: task_switch_lock = False
                if fingers != [1, 0, 0, 0, 1]: mode_switch_lock = False
                if fingers != [1, 1, 1, 1, 1]: scroll_up_lock = False
                if fingers != [0, 1, 1, 1, 1]: scroll_down_lock = False

            # 5. --- VISUAL FEEDBACK ---
            # Draw a background box
            cv2.rectangle(img, (10, 10), (300, 100), (0, 0, 0), -1) # Solid black box
            cv2.addWeighted(img[10:100, 10:300], 0.5, img[10:100, 10:300], 0.5, 0, img[10:100, 10:300]) # Make it 50% transparent

            # Display FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            cv2.putText(img, f'FPS: {int(fps)}', (20, 40), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
            
            # Display Mode and Action
            cv2.putText(img, f'Mode: {mode.upper()}', (20, 65), cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 0), 2)
            cv2.putText(img, f'Action: {current_action}', (20, 90), cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 255), 2)

            # 6. Display the image
            cv2.imshow("Virtual Mouse", img)

            # Exit condition
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Release resources
        print("Shutting down...")
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

