# 📱 Phone Detector

Real-time cell phone detection using **YOLOv8** with audio alerts.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8n-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)

---

## ✨ Features

- **Real-time detection** — YOLOv8 nano runs at 30+ FPS on CPU
- **Audio alerts** — plays a random sound from `sounds/` on detection
- **5-second cooldown** — prevents repeated alerts while the phone stays in frame
- **On-screen UI** — bounding boxes, confidence scores, FPS counter, cooldown bar
- **Non-blocking audio** — video feed stays smooth thanks to `pygame.mixer`

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your sounds

Drop `.mp3`, `.wav`, `.ogg`, or `.mpeg` files into the `sounds/` folder.

### 3. Run

```bash
python detector.py
```

Press **`q`** or close the window to quit.

---

## ⚙️ Configuration

Edit the constants at the top of `detector.py`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `yolov8n.pt` | YOLOv8 model variant |
| `COOLDOWN_SECONDS` | `5` | Seconds between audio alerts |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum detection confidence |
| `CAMERA_INDEX` | `0` | Webcam device index |

---

## 📂 Project Structure

```
Phone-Detector/
├── detector.py          # Main application
├── requirements.txt     # Python dependencies
├── README.md
└── sounds/              # Alert audio files
    ├── ab-dekh-tu.mpeg
    ├── back-mat-kar.mpeg
    ├── kis-baat-ka.mpeg
    └── kyu-nahi-ho-rahi-padhai.mp3
```
