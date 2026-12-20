import os
import sys
import time
import urllib.request
import cv2
import numpy as np

#CARA RUN (KE VENV):  .\.venv\Scripts\activate
#CARA MULAI PROGRAM:  python handtrack.py

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Model file 'hand_landmarker.task' not found.")
    print("Starting automatic model download...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete! Model is ready to use.\n")
    except Exception as e:
        print(f"Failed to download model automatically: {e}")
        sys.exit()

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,  
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
detector = vision.HandLandmarker.create_from_options(options)


def open_webcam():
    for index in [0, 1]:
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]:
            cap = (
                cv2.VideoCapture(index, backend)
                if backend is not None
                else cv2.VideoCapture(index)
            )
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    print(
                        f"✅ Camera successfully opened (Index: {index}, Backend: {backend})!"
                    )
                    return cap
                cap.release()
    return None


cap = open_webcam()
if cap is None:
    print("ERROR: Unable to access camera. Make sure webcam is not in use.")
    sys.exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
canvas = None

colors = [
    (255, 120, 0),  # Neon Blue
    (0, 255, 120),  # Emerald Green
    (50, 50, 255),  # Crimson Red
    (0, 230, 255),  # Bright Yellow
    (255, 0, 200),  # Neon Purple
]
draw_color = colors[0] 
brush_thickness = 8
eraser_thickness = 60


smooth_pts = [[0, 0], [0, 0]]
prev_pts = [[0, 0], [0, 0]]
alpha = 0.45


def get_finger_status(landmarks):
    fingers = []


    if landmarks[4].x < landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        if landmarks[tip].y < landmarks[pip].y:
            fingers.append(1)  # Finger Open
        else:
            fingers.append(0)  # Finger Closed

    return fingers


def analyze_hand_details(landmarks, fingers, hand_category_name):
    hand_type = "Right Hand" if hand_category_name == "Left" else "Left Hand"

    dx = landmarks[4].x - landmarks[8].x
    dy = landmarks[4].y - landmarks[8].y
    pinch_dist = np.sqrt(dx * dx + dy * dy)
    is_pinching = pinch_dist < 0.05

    total_open = sum(fingers)

    if is_pinching:
        symbol = "Pinch / OK Sign"
    elif fingers == [1, 0, 0, 0, 0]:
        symbol = "Thumbs Up"
    elif fingers == [0, 1, 1, 0, 0]:
        symbol = "Peace / Victory"
    elif fingers == [0, 1, 0, 0, 1] or fingers == [1, 1, 0, 0, 1]:
        symbol = "Rock / Metal"
    elif fingers == [0, 1, 0, 0, 0]:
        symbol = "Pointing"
    elif total_open == 5:
        symbol = "Open Palm"
    elif total_open == 0:
        symbol = "Fist / Closed Hand"
    else:
        symbol = f"Custom ({total_open} Up)"

    if total_open == 0:
        condition = "Fully Closed"
    elif total_open >= 4:
        condition = "Fully Open"
    else:
        condition = f"Partially Open ({total_open}/5)"

    if is_pinching:
        condition += " (Pinching)"

    return hand_type, symbol, condition


def draw_rounded_rectangle(
    img, pt1, pt2, color, thickness=-1, radius=12, line_type=cv2.LINE_AA
):
    """Draws a smooth rounded rectangle for modern UI buttons & HUD cards"""
    x1, y1 = pt1
    x2, y2 = pt2

    if thickness == -1:
        cv2.rectangle(
            img, (x1 + radius, y1), (x2 - radius, y2), color, -1, line_type
        )
        cv2.rectangle(
            img, (x1, y1 + radius), (x2, y2 - radius), color, -1, line_type
        )
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1, line_type)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1, line_type)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1, line_type)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1, line_type)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, line_type)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, line_type)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, line_type)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, line_type)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, line_type)

p_time = 0

print("\n" + "=" * 60)
print("DUAL-HAND TRACKING & AIR CANVAS")
print("=" * 60)
print("Supports up to 2 Hands Detected Simultaneously!")
print("2 Fingers (Index + Middle) : Navigation Mode (Select Menu)")
print("1 Finger (Index only)     : Drawing Mode (Air Canvas)")
print("5 Fingers (Open Palm)    : Clear Whole Canvas")
print("Press 'q' on the video window to quit.\n")

while cap.isOpened():
    success, frame = cap.read()
    if not success or frame is None:
        continue

    frame = cv2.flip(frame, 1)  
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    c_time = time.time()
    fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
    p_time = c_time

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    frame_timestamp_ms = int(time.time() * 1000)
    result = detector.detect_for_video(mp_image, frame_timestamp_ms)

    color_centers = [(60 + i * 65, 38) for i in range(len(colors))]

    num_detected_hands = 0
    active_modes = []

    if result.hand_landmarks:
        num_detected_hands = len(result.hand_landmarks)

        for idx, landmarks in enumerate(result.hand_landmarks):
            fingers = get_finger_status(landmarks)

            hand_cat = "Unknown"
            if result.handedness and idx < len(result.handedness):
                hand_cat = result.handedness[idx][0].category_name

            hand_type, symbol, condition = analyze_hand_details(
                landmarks, fingers, hand_cat
            )

            raw_x = int(landmarks[8].x * w)
            raw_y = int(landmarks[8].y * h)

            if smooth_pts[idx][0] == 0 and smooth_pts[idx][1] == 0:
                smooth_pts[idx] = [raw_x, raw_y]
            else:
                smooth_pts[idx][0] = int(
                    alpha * raw_x + (1 - alpha) * smooth_pts[idx][0]
                )
                smooth_pts[idx][1] = int(
                    alpha * raw_y + (1 - alpha) * smooth_pts[idx][1]
                )

            sm_x, sm_y = smooth_pts[idx]

            if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0:
                active_modes.append(f"{hand_type}: Navigation")
                prev_pts[idx] = [0, 0]

                cv2.circle(
                    frame, (sm_x, sm_y), 12, (255, 255, 255), 2, cv2.LINE_AA
                )
                cv2.circle(frame, (sm_x, sm_y), 4, draw_color, -1, cv2.LINE_AA)

                if sm_y <= 75:
                    for i, (cx_col, cy_col) in enumerate(color_centers):
                        if (sm_x - cx_col) ** 2 + (
                            sm_y - cy_col
                        ) ** 2 <= 24**2:
                            draw_color = colors[i]

                    if 420 <= sm_x <= 530:
                        draw_color = (0, 0, 0) 

                    if 550 <= sm_x <= 660:
                        canvas = np.zeros(
                            (h, w, 3), dtype=np.uint8
                        )  

            elif fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0:
                active_modes.append(f"{hand_type}: Drawing")

                cv2.circle(
                    frame, (sm_x, sm_y), 6, draw_color, -1, cv2.LINE_AA
                )
                cv2.circle(
                    frame, (sm_x, sm_y), 10, (255, 255, 255), 1, cv2.LINE_AA
                )

                if prev_pts[idx][0] == 0 and prev_pts[idx][1] == 0:
                    prev_pts[idx] = [sm_x, sm_y]

                thickness = (
                    eraser_thickness
                    if draw_color == (0, 0, 0)
                    else brush_thickness
                )
                cv2.line(
                    canvas,
                    (prev_pts[idx][0], prev_pts[idx][1]),
                    (sm_x, sm_y),
                    draw_color,
                    thickness,
                    lineType=cv2.LINE_AA,
                )
                prev_pts[idx] = [sm_x, sm_y]

            elif sum(fingers) == 5:
                active_modes.append(f"{hand_type}: Clear Gesture")
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                prev_pts[idx] = [0, 0]

            else:
                prev_pts[idx] = [0, 0]

            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 200), -1, cv2.LINE_AA)

            wrist_x = int(landmarks[0].x * w)
            wrist_y = int(landmarks[0].y * h)

            box_x = max(15, min(w - 260, wrist_x - 40))
            box_y = max(90, min(h - 110, wrist_y + 25))

            card_overlay = frame.copy()
            draw_rounded_rectangle(
                card_overlay,
                (box_x, box_y),
                (box_x + 240, box_y + 80),
                (15, 15, 20),
                thickness=-1,
                radius=12,
            )
            cv2.addWeighted(card_overlay, 0.75, frame, 0.25, 0, frame)

            border_color = (255, 200, 0) if idx == 0 else (0, 255, 255)
            draw_rounded_rectangle(
                frame,
                (box_x, box_y),
                (box_x + 240, box_y + 80),
                border_color,
                thickness=1,
                radius=12,
            )

            cv2.putText(
                frame,
                f"{hand_type.upper()} [H{idx+1}]",
                (box_x + 15, box_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                border_color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"GESTURE : {symbol}",
                (box_x + 15, box_y + 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"STATE   : {condition}",
                (box_x + 15, box_y + 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )

        if num_detected_hands < 2:
            smooth_pts[1] = [0, 0]
            prev_pts[1] = [0, 0]

    else:

        smooth_pts = [[0, 0], [0, 0]]
        prev_pts = [[0, 0], [0, 0]]

    canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, img_inv = cv2.threshold(canvas_gray, 20, 255, cv2.THRESH_BINARY_INV)
    img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, img_inv)
    frame = cv2.bitwise_or(frame, canvas)

    hud_overlay = frame.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, 75), (15, 15, 22), cv2.FILLED)
    cv2.addWeighted(hud_overlay, 0.8, frame, 0.2, 0, frame)
    cv2.line(frame, (0, 75), (w, 75), (40, 40, 50), 1, cv2.LINE_AA)

    for i, (cx_col, cy_col) in enumerate(color_centers):
        col = colors[i]
        is_active = draw_color == col

        if is_active:
            cv2.circle(
                frame, (cx_col, cy_col), 24, (255, 255, 255), 2, cv2.LINE_AA
            )
            cv2.circle(frame, (cx_col, cy_col), 20, col, -1, cv2.LINE_AA)
        else:
            cv2.circle(
                frame, (cx_col, cy_col), 18, (50, 50, 60), -1, cv2.LINE_AA
            )
            cv2.circle(frame, (cx_col, cy_col), 16, col, -1, cv2.LINE_AA)

    is_eraser_active = draw_color == (0, 0, 0)
    eraser_bg = (60, 60, 75) if not is_eraser_active else (255, 255, 255)
    eraser_fg = (220, 220, 220) if not is_eraser_active else (20, 20, 20)

    draw_rounded_rectangle(
        frame,
        (420, 18),
        (530, 58),
        eraser_bg,
        thickness=-1,
        radius=14,
    )
    if is_eraser_active:
        draw_rounded_rectangle(
            frame,
            (420, 18),
            (530, 58),
            (0, 255, 255),
            thickness=2,
            radius=14,
        )

    cv2.putText(
        frame,
        "ERASER",
        (442, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        eraser_fg,
        1,
        cv2.LINE_AA,
    )


    draw_rounded_rectangle(
        frame,
        (550, 18),
        (660, 58),
        (40, 40, 180),
        thickness=-1,
        radius=14,
    )
    cv2.putText(
        frame,
        "CLEAR",
        (578, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # --- BOTTOM STATUS BAR ---
    bottom_overlay = frame.copy()
    draw_rounded_rectangle(
        bottom_overlay,
        (15, h - 50),
        (w - 15, h - 12),
        (15, 15, 22),
        thickness=-1,
        radius=10,
    )
    cv2.addWeighted(bottom_overlay, 0.8, frame, 0.2, 0, frame)

    mode_str = (
        " | ".join(active_modes)
        if active_modes
        else "SEARCHING FOR HANDS..."
    )
    cv2.putText(
        frame,
        f"HANDS: {num_detected_hands}/2 | {mode_str.upper()}",
        (30, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (w - 110, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )

    cv2.imshow("Air Canvas - Dual Hand", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()