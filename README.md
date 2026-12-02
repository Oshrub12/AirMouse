# Air Mouse 🖐️

A Python-based virtual mouse that uses your webcam and hand tracking to control your computer without a physical mouse.

## ✨ Features

- **Cursor Movement:** Control your mouse cursor by moving your hand.
- **Left Click:** Pinch your thumb and index finger.
- **Drag & Drop:** Hold the thumb-index pinch.
- **Right Click:** Pinch your thumb and middle finger.
- **Scrolling:** Pinch your thumb and ring finger, then move your hand vertically.
- **Pause / Resume:** Hold a closed fist.
- **Camera Selection:** Choose between available webcams.
- **Smoothing:** Configurable cursor movement for a smoother experience.

## 🛠️ Technologies

- Python
- OpenCV
- MediaPipe
- NumPy
- PyAutoGUI

## 📦 Installation

Install the required dependencies:

```bash
pip install opencv-python mediapipe numpy pyautogui
```

Optional dependency for camera names on Windows:

```bash
pip install pygrabber
```

## 🚀 Usage

Run the program:

```bash
python AirMouse.py
```

Select your webcam if prompted.

- Press `C` to switch cameras.
- Press `Q` to quit.

## ⚙️ Configuration

The program includes configurable settings for:

- Cursor smoothing
- Pinch sensitivity
- Drag activation time
- Scroll speed
- Camera resolution

## 📌 Project Status

Currently under development. More features and improvements may be added in the future.
