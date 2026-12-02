import time
import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# ---------------- Settings ----------------
CAM_W, CAM_H = 640, 480
CAMERA_INDEX = None     # None = pick from a menu at startup; set a number (0, 1, ...) to skip the menu
MAX_CAMERAS_TO_SCAN = 6 # how many camera slots to probe
MARGIN = 100            # px border of the camera frame that is "dead" (lets you reach screen edges)
SMOOTHING = 0.25        # 0..1, lower = smoother but laggier

# Left click / grab: thumb + INDEX pinch
PINCH_ON = 0.30         # pinch starts when normalized distance drops below this
PINCH_OFF = 0.40        # pinch ends when it rises above this (hysteresis stops flicker)
HOLD_TIME = 0.35        # seconds of pinching before it becomes a "grab" (mouse down)

# Right click: thumb + MIDDLE pinch
RIGHT_ON = 0.30
RIGHT_OFF = 0.40
RIGHT_COOLDOWN = 0.5    # seconds between right clicks

# Scroll: thumb + RING pinch, then move your hand up / down
SCROLL_ON = 0.30
SCROLL_OFF = 0.40
SCROLL_GAIN = 3000      # bigger = faster scrolling (120 units ~ one mouse-wheel notch on Windows)
SCROLL_DEADZONE = 0.002 # ignore tiny hand jitter (fraction of frame height per frame)
SCROLL_INVERT = False   # True flips direction (hand up = page down, like a touchscreen)

# Pause / resume: hold a closed fist
FIST_HOLD = 0.8         # seconds to hold the fist to toggle pause

LOST_GRACE = 0.25       # seconds of lost tracking tolerated before a grab is dropped
# ------------------------------------------

pyautogui.PAUSE = 0          # no built-in delay after each call
pyautogui.FAILSAFE = True    # slam the real mouse into a screen corner to abort
SCREEN_W, SCREEN_H = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)


def camera_names():
    # Optional: real device names on Windows (pip install pygrabber).
    # Without it the cameras are just listed as "Camera 0", "Camera 1", ...
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception:
        return []


def find_cameras():
    names = camera_names()
    found = []
    for i in range(MAX_CAMERAS_TO_SCAN):
        test = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if test.isOpened() and test.read()[0]:
            found.append((i, names[i] if i < len(names) else f"Camera {i}"))
        test.release()
    return found


def open_camera(index):
    c = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    return c


print("Looking for cameras...")
cameras = find_cameras()
if not cameras:
    raise SystemExit("No working webcam found.")

if CAMERA_INDEX is not None:
    cam_pos = next((n for n, (i, _) in enumerate(cameras) if i == CAMERA_INDEX), None)
    if cam_pos is None:
        print(f"Camera {CAMERA_INDEX} not found, using {cameras[0][1]} instead.")
        cam_pos = 0
elif len(cameras) == 1:
    cam_pos = 0
else:
    print("\nAvailable cameras:")
    for n, (i, name) in enumerate(cameras):
        print(f"  [{n}] {name}")
    choice = input(f"Select camera [0-{len(cameras) - 1}] (Enter = 0): ").strip()
    cam_pos = int(choice) if choice.isdigit() and int(choice) < len(cameras) else 0

cap = open_camera(cameras[cam_pos][0])
print(f"Using: {cameras[cam_pos][1]}  (press C in the window to switch, Q to quit)")


def dist(a, b):
    return np.hypot(a.x - b.x, a.y - b.y)


def is_fist(lm):
    # Every fingertip is closer to the wrist than its middle joint -> fingers are curled
    return all(dist(lm[tip], lm[0]) < dist(lm[pip], lm[0])
               for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)))


# State
pinching = False
pinch_start = 0.0
dragging = False
right_pinching = False
last_right = 0.0
scrolling = False
scroll_prev_y = 0.0
scroll_accum = 0.0
paused = False
fist_start = None
fist_latched = False     # after toggling, the fist must open before it can toggle again
cur_x, cur_y = pyautogui.position()
last_seen = time.time()


def release_all():
    global pinching, dragging, right_pinching, scrolling
    if dragging:
        pyautogui.mouseUp()
    pinching = dragging = right_pinching = scrolling = False


try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read webcam!")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        cv2.rectangle(frame, (MARGIN, MARGIN), (w - MARGIN, h - MARGIN), (255, 0, 255), 2)
        status = "No hand"

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark
            mp_draw.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            now = time.time()
            last_seen = now

            # Hand size reference (robust to tilt / wrist off-frame)
            hand_size = max(dist(lm[0], lm[9]), dist(lm[5], lm[17]))
            pinch_dist = dist(lm[4], lm[8]) / hand_size     # thumb + index  -> left click / grab
            right_dist = dist(lm[4], lm[12]) / hand_size    # thumb + middle -> right click
            scroll_dist = dist(lm[4], lm[16]) / hand_size   # thumb + ring   -> scroll
            closest = min(pinch_dist, right_dist, scroll_dist)

            # Pointer = midpoint between thumb and index tips (stable while pinching)
            px = (lm[4].x + lm[8].x) / 2 * w
            py = (lm[4].y + lm[8].y) / 2 * h

            busy = pinching or dragging or right_pinching or scrolling

            # --- Pause toggle: hold a fist ---
            fist = is_fist(lm) and not busy
            if fist:
                if fist_start is None:
                    fist_start = now
                elif not fist_latched and now - fist_start >= FIST_HOLD:
                    paused = not paused
                    fist_latched = True
                    release_all()
            else:
                fist_start = None
                fist_latched = False

            if fist:
                status = "FIST... hold to " + ("RESUME" if paused else "PAUSE")
            elif paused:
                status = "PAUSED"
            else:
                # In every gesture below, the finger closest to the thumb wins, so e.g. a
                # thumb+middle pinch isn't mistaken for thumb+index.

                # --- Left click / grab: thumb + index ---
                if not busy and pinch_dist < PINCH_ON and pinch_dist <= closest:
                    pinching = True
                    pinch_start = now
                elif pinching and pinch_dist > PINCH_OFF:
                    pinching = False
                    if dragging:
                        pyautogui.mouseUp()          # end of grab
                        dragging = False
                    elif now - pinch_start < HOLD_TIME:
                        pyautogui.click()            # short pinch = left click

                if pinching and not dragging and now - pinch_start >= HOLD_TIME:
                    pyautogui.mouseDown()
                    dragging = True

                # --- Right click: thumb + middle ---
                if (not busy and right_dist < RIGHT_ON and right_dist <= closest
                        and now - last_right > RIGHT_COOLDOWN):
                    pyautogui.rightClick()
                    right_pinching = True
                    last_right = now
                elif right_pinching and right_dist > RIGHT_OFF:
                    right_pinching = False

                # --- Scroll: thumb + ring, then move the hand up / down ---
                palm_y = lm[9].y     # palm center is steadier than the fingertips
                if not busy and scroll_dist < SCROLL_ON and scroll_dist <= closest:
                    scrolling = True
                    scroll_prev_y = palm_y
                    scroll_accum = 0.0
                elif scrolling and scroll_dist > SCROLL_OFF:
                    scrolling = False
                elif scrolling:
                    dy = scroll_prev_y - palm_y          # hand up -> positive
                    scroll_prev_y = palm_y
                    if abs(dy) > SCROLL_DEADZONE:
                        scroll_accum += dy * SCROLL_GAIN * (-1 if SCROLL_INVERT else 1)
                    amount = int(scroll_accum)
                    if amount != 0:
                        pyautogui.scroll(amount)
                        scroll_accum -= amount

                # --- Cursor movement ---
                # Frozen during a short pinch / right pinch / scroll so clicks land accurately;
                # follows the hand when idle or once a grab has started.
                if (not (pinching or right_pinching or scrolling)) or dragging:
                    tx = np.interp(px, (MARGIN, w - MARGIN), (0, SCREEN_W))
                    ty = np.interp(py, (MARGIN, h - MARGIN), (0, SCREEN_H))
                    cur_x += (tx - cur_x) * SMOOTHING
                    cur_y += (ty - cur_y) * SMOOTHING
                    mx = int(np.clip(cur_x, 1, SCREEN_W - 2))
                    my = int(np.clip(cur_y, 1, SCREEN_H - 2))
                    pyautogui.moveTo(mx, my)

                status = ("GRAB" if dragging else "PINCH" if pinching
                          else "RIGHT CLICK" if right_pinching
                          else "SCROLL" if scrolling else "MOVE")

            color = (0, 0, 255) if (pinching or right_pinching or scrolling) else (0, 255, 0)
            if paused:
                color = (0, 165, 255)
            cv2.circle(frame, (int(px), int(py)), 10, color, -1)
            cv2.putText(frame, f"L:{pinch_dist:.2f}  R:{right_dist:.2f}  S:{scroll_dist:.2f}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            fist_start = None
            fist_latched = False
            # Tracking often flickers briefly when fingers overlap, so only give up
            # after LOST_GRACE seconds. Never leave the mouse button stuck down.
            if time.time() - last_seen > LOST_GRACE:
                release_all()

        cv2.putText(frame, status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cam_label = cameras[cam_pos][1] + ("  (C: switch)" if len(cameras) > 1 else "")
        cv2.putText(frame, cam_label, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Air Mouse - Hand Tracking", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and len(cameras) > 1:
            # Switch to the next camera (drops any grab first so nothing gets stuck)
            release_all()
            cap.release()
            cam_pos = (cam_pos + 1) % len(cameras)
            cap = open_camera(cameras[cam_pos][0])
            print(f"Switched to: {cameras[cam_pos][1]}")
finally:
    release_all()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()