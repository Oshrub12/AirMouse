import time
import ctypes
import threading
import cv2
import mediapipe as mp
import numpy as np
import pyautogui

print("AirMouse v5 (real mouse input for drawing + middle-finger quit) starting...")

# ---------------- Settings ----------------
CAM_W, CAM_H = 640, 480
CAMERA_INDEX = None     # None = pick from a menu at startup; set a number (0, 1, ...) to skip the menu
MAX_CAMERAS_TO_SCAN = 6 # how many camera slots to probe
MARGIN = 100            # px border of the camera frame that is "dead" (lets you reach screen edges)
SMOOTH_TIME = 0.06      # seconds; cursor glides toward your hand with this time constant
                        # (lower = snappier, higher = smoother curves but more lag)
MOVE_METHOD = "sendinput"  # "sendinput" = genuine injected mouse input (needed by drawing apps like Paint)
                        # "setcursorpos" = old method (teleports the cursor; some apps ignore it while drawing)
MOVER_HZ = 120          # cursor updates per second, independent of camera FPS (more = smoother lines)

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

# Quit: hold up ONLY your middle finger (other fingers curled)
QUIT_HOLD = 1.0         # seconds to hold it before the program closes (set very high to effectively disable)

LOST_GRACE = 0.25       # seconds of lost tracking tolerated before a grab is dropped
# ------------------------------------------

pyautogui.PAUSE = 0          # no built-in delay after each call
pyautogui.FAILSAFE = True    # slam the real mouse into a screen corner to abort
SCREEN_W, SCREEN_H = pyautogui.size()

import os
import urllib.request
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Newer MediaPipe versions removed the old `mp.solutions` API, so this uses the
# Tasks API (HandLandmarker). It needs a small model file, downloaded once next to this script.
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("Downloading hand tracking model (one time only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as e:
        raise SystemExit(f"Could not download the model: {e}\n"
                         f"Download it manually from:\n{MODEL_URL}\n"
                         f"and save it as:\n{MODEL_PATH}")

with open(MODEL_PATH, "rb") as f:
    model_bytes = f.read()   # loading from bytes avoids path problems (spaces, OneDrive, etc.)

landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
)
last_ts = 0

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def draw_hand(frame, lm, w, h):
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)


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


def is_middle_finger(lm):
    # Middle finger clearly extended, while index, ring and pinky are curled.
    # Distances are measured from the wrist, so it works whichever way the hand is rotated.
    def reach(i):
        return dist(lm[i], lm[0])

    middle_up = reach(9) < reach(10) < reach(12) and reach(12) > 1.6 * reach(9)
    others_curled = all(reach(tip) < reach(pip) for tip, pip in ((8, 6), (16, 14), (20, 18)))
    return middle_up and others_curled


# State
quit_start = None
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


# --- Cursor mover thread -------------------------------------------------------------
# The camera only produces ~30 hand positions per second. If the cursor jumps once per
# camera frame, Paint (and other drawing apps) join those jumps with straight lines.
# This thread moves the cursor in many small steps between camera frames instead.
target_x, target_y = cur_x, cur_y
move_enabled = False
running = True


MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000


def move_cursor(x, y):
    if MOVE_METHOD == "sendinput":
        # Absolute move expressed in 0..65535 across the screen. Windows treats this like a
        # physical mouse moving, so a held button keeps drawing a continuous stroke.
        nx = int(round((x + 0.5) * 65536 / SCREEN_W))
        ny = int(round((y + 0.5) * 65536 / SCREEN_H))
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                                         min(nx, 65535), min(ny, 65535), 0, 0)
    else:
        pyautogui.moveTo(x, y)


def cursor_mover():
    global cur_x, cur_y, running
    last = time.perf_counter()
    last_pos = (-1, -1)
    while running:
        time.sleep(1.0 / MOVER_HZ)
        now_t = time.perf_counter()
        dt = now_t - last
        last = now_t
        if not move_enabled:
            continue
        a = 1.0 - np.exp(-dt / SMOOTH_TIME)
        cur_x += (target_x - cur_x) * a
        cur_y += (target_y - cur_y) * a
        pos = (int(np.clip(cur_x, 1, SCREEN_W - 2)), int(np.clip(cur_y, 1, SCREEN_H - 2)))
        if pos != last_pos:
            try:
                if MOVE_METHOD == "sendinput":
                    # sendinput skips pyautogui's built-in corner failsafe, so check it here
                    cx, cy = pyautogui.position()
                    if cx in (0, SCREEN_W - 1) and cy in (0, SCREEN_H - 1):
                        raise pyautogui.FailSafeException()
                move_cursor(*pos)
            except pyautogui.FailSafeException:
                print("Failsafe triggered (mouse in a screen corner) - closing.")
                running = False
                return
            last_pos = pos


threading.Thread(target=cursor_mover, daemon=True).start()
# ---------------------------------------------------------------------------------------

try:
    while running:
        ok, frame = cap.read()
        if not ok:
            print("Could not read webcam!")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int(time.time() * 1000), last_ts + 1)   # timestamps must keep increasing
        last_ts = ts
        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

        cv2.rectangle(frame, (MARGIN, MARGIN), (w - MARGIN, h - MARGIN), (255, 0, 255), 2)
        status = "No hand"
        move_now = False

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            draw_hand(frame, lm, w, h)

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

            # --- Quit: hold up the middle finger ---
            if is_middle_finger(lm):
                if quit_start is None:
                    quit_start = now
                if now - quit_start >= QUIT_HOLD:
                    print("Middle finger detected - closing. Bye!")
                    break
            else:
                quit_start = None
            quitting = quit_start is not None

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

            if quitting:
                # Other gestures are ignored while this pose is held (the thumb often
                # lands on the ring finger, which would otherwise start a scroll).
                status = f"QUITTING in {max(0.0, QUIT_HOLD - (now - quit_start)):.1f}s - lower your hand to cancel"
            elif fist:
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
                    target_x = float(np.interp(px, (MARGIN, w - MARGIN), (0, SCREEN_W)))
                    target_y = float(np.interp(py, (MARGIN, h - MARGIN), (0, SCREEN_H)))
                    move_now = True     # the mover thread does the actual cursor movement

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
            quit_start = None
            # Tracking often flickers briefly when fingers overlap, so only give up
            # after LOST_GRACE seconds. Never leave the mouse button stuck down.
            if time.time() - last_seen > LOST_GRACE:
                release_all()

        move_enabled = move_now   # tells the mover thread whether the cursor may follow the hand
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
    running = False
    release_all()
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()