# 🖐️ Air Mouse V5

**Control your computer using nothing but your hand and a webcam.**

Air Mouse is a Python-based virtual mouse that uses real-time hand tracking and computer vision to control your cursor, click, drag, scroll, and more — without physically touching a mouse.

## ✨ Features

- 🖱️ **Cursor Movement** — Move your hand to control the mouse cursor.
- 👆 **Left Click** — Pinch your thumb and index finger.
- ✊ **Drag & Drop** — Hold the thumb-index pinch to grab and drag.
- 👉 **Right Click** — Pinch your thumb and middle finger.
- 🤏 **Scrolling** — Pinch your thumb and ring finger, then move your hand up or down.
- ✊ **Pause / Resume** — Hold a closed fist to toggle the mouse on or off.
- ✋ **Gesture Quit** — Hold up only your middle finger to close the application.
- 📷 **Camera Selection** — Automatically detect available webcams and switch between them.
- 🎨 **Drawing Support** — Uses a separate high-frequency cursor movement thread for smoother cursor movement in drawing applications.
- ⚙️ **Customizable Settings** — Adjust sensitivity, smoothing, scroll speed, and gesture timing.

## 🛠️ Technologies

- Python
- OpenCV
- MediaPipe Tasks API
- NumPy
- PyAutoGUI
- Windows API (ctypes)

## 📦 Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER
```

### 2. Install dependencies

```bash
pip install opencv-python mediapipe numpy pyautogui
```

Optional dependency for displaying actual camera names on Windows:

```bash
pip install pygrabber
```

### 3. Run Air Mouse

```bash
python AirMouse.py
```

On the first launch, the program automatically downloads the MediaPipe hand-tracking model (`hand_landmarker.task`).

An internet connection is required for this initial download.

## 🎮 Controls

| Gesture / Input | Action |
|---|---|
| Move hand | Move cursor |
| Thumb + Index pinch | Left click |
| Hold Thumb + Index | Drag / Grab |
| Thumb + Middle pinch | Right click |
| Thumb + Ring pinch | Scroll |
| Hold closed fist | Pause / Resume |
| Hold middle finger up | Quit |
| `C` | Switch camera |
| `Q` | Quit application |

## ⚙️ Configuration

Air Mouse includes customizable settings directly in `AirMouse.py`.

Some available settings:

| Setting | Purpose |
|---|---|
| `CAM_W`, `CAM_H` | Camera resolution |
| `SMOOTH_TIME` | Cursor smoothing |
| `MOVER_HZ` | Cursor update frequency |
| `PINCH_ON` | Left-click gesture sensitivity |
| `HOLD_TIME` | Drag activation time |
| `SCROLL_GAIN` | Scrolling speed |
| `FIST_HOLD` | Pause gesture activation time |
| `QUIT_HOLD` | Gesture quit activation time |
| `CAMERA_INDEX` | Select a specific camera |

## 🖥️ Compatibility

**Currently designed for Windows.**

The program uses Windows-specific camera and mouse input APIs.

## 🚧 Project Status

Air Mouse is an ongoing personal project. New features, improvements, and optimizations may be introduced in future versions.

## 👨‍💻 Author

Created by Oshri Ben Harush.
