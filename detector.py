"""
Phone Detector — Real-time cell-phone detection with audio alerts.

Uses YOLOv8 (ultralytics) for object detection, OpenCV for the webcam
feed & UI, and pygame.mixer for non-blocking audio playback.
"""

import os
import random
import time

import cv2
from ultralytics import YOLO
import pygame


# ──────────────────────────── Configuration ────────────────────────────
MODEL_PATH = "yolov8n.pt"              # YOLOv8 nano — fast & lightweight
SOUND_DIR = "sounds"                   # Folder containing alert audio files
COOLDOWN_SECONDS = 5                   # Min gap between consecutive alerts
CONFIDENCE_THRESHOLD = 0.45            # Ignore detections below this score
CAMERA_INDEX = 0                       # Default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# COCO class name that YOLOv8 uses for cell phones
TARGET_CLASS = "cell phone"

# Supported audio extensions for pygame.mixer
AUDIO_EXTENSIONS = (".mp3", ".mpeg", ".wav", ".ogg")

# UI colours (BGR)
BOX_COLOR = (0, 255, 0)               # Green bounding box
TEXT_COLOR = (255, 255, 255)           # White text
BG_COLOR = (0, 0, 0)                  # Black text background
FPS_COLOR = (0, 255, 255)             # Cyan FPS counter


# ──────────────────────────── Sound helpers ─────────────────────────────
def load_sound_files(directory: str) -> list[str]:
    """Return a list of absolute paths to supported audio files in *directory*."""
    if not os.path.isdir(directory):
        print(f"[WARNING] Sound directory '{directory}' not found. Audio alerts disabled.")
        return []

    files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith(AUDIO_EXTENSIONS)
    ]

    if not files:
        print(f"[WARNING] No supported audio files in '{directory}'. Audio alerts disabled.")
    else:
        print(f"[INFO] Loaded {len(files)} sound file(s) from '{directory}/'.")

    return files


def play_random_sound(sound_files: list[str]) -> None:
    """Pick a random sound and play it via pygame.mixer (non-blocking)."""
    if not sound_files:
        return

    chosen = random.choice(sound_files)
    try:
        pygame.mixer.music.load(chosen)
        pygame.mixer.music.play()
        print(f"[AUDIO] Playing: {os.path.basename(chosen)}")
    except pygame.error as exc:
        print(f"[ERROR] Could not play '{chosen}': {exc}")


# ──────────────────────────── Drawing helpers ───────────────────────────
def draw_detection(frame, x1: int, y1: int, x2: int, y2: int, conf: float) -> None:
    """Draw a labelled bounding box on *frame*."""
    label = f"Phone: {conf:.0%}"

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

    # Label background
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), BOX_COLOR, -1)

    # Label text
    cv2.putText(frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, BG_COLOR, 2)


def draw_fps(frame, fps: float) -> None:
    """Render FPS counter in the top-left corner."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, FPS_COLOR, 2)


def draw_cooldown_bar(frame, remaining: float) -> None:
    """Show a thin cooldown progress bar at the top of the frame."""
    if remaining <= 0:
        return
    h, w = frame.shape[:2]
    bar_width = int((remaining / COOLDOWN_SECONDS) * w)
    cv2.rectangle(frame, (0, 0), (bar_width, 6), (0, 140, 255), -1)


# ──────────────────────────── Main loop ─────────────────────────────────
def main() -> None:
    # --- Model ---
    print("[INFO] Loading YOLOv8 model …")
    model = YOLO(MODEL_PATH)

    # --- Sounds ---
    pygame.mixer.init()
    sound_files = load_sound_files(SOUND_DIR)

    # --- Webcam ---
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Exiting.")
        return

    print("[INFO] Webcam opened. Press 'q' to quit.")

    last_alert_time: float = 0.0       # Timestamp of the last audio alert
    prev_time: float = time.time()     # For FPS calculation

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame. Exiting.")
                break

            # — FPS —
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # — Inference —
            results = model(frame, verbose=False)[0]

            phone_detected = False

            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls_id]

                if class_name != TARGET_CLASS or conf < CONFIDENCE_THRESHOLD:
                    continue

                phone_detected = True

                # Bounding-box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                draw_detection(frame, x1, y1, x2, y2, conf)

            # — Audio alert with cooldown —
            elapsed = now - last_alert_time
            if phone_detected and elapsed >= COOLDOWN_SECONDS:
                play_random_sound(sound_files)
                last_alert_time = now

            # — HUD —
            draw_fps(frame, fps)
            draw_cooldown_bar(frame, COOLDOWN_SECONDS - elapsed)

            # — Display —
            cv2.imshow("Phone Detector", frame)

            # Quit on 'q' key or window close (X button)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if cv2.getWindowProperty("Phone Detector", cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        print("[INFO] Cleaned up. Goodbye!")


if __name__ == "__main__":
    main()
