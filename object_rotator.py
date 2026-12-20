import cv2
import mediapipe as mp
import numpy as np
import math
import time

#CARA RUN (KE VENV):  .\.venv\Scripts\activate
#CARA MULAI PROGRAM:  python object_rotator.py
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

NUM_POINTS = 24            
smoothing = 0.25           
curr_center = np.array([320.0, 240.0])
curr_scale = 120.0
curr_angle = 0.0


time_phase = 0.0
auto_morph_speed = 0.04    
hue_value = 0.0            
palette_mode = 0           
pinch_cooldown = 0

def get_distance(pt1, pt2):
    return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

def get_palette_color(mode, hue_shift):
    if mode == 0:  
        h = int(hue_shift) % 180
        s, v = 230, 255
    elif mode == 1:  # Cyber Neon (Cyan - Purple)
        h = int(140 + 35 * math.sin(hue_shift * 0.05)) % 180
        s, v = 240, 255
    elif mode == 2:  # Solar Fire (Red - Yellow)
        h = int(15 + 15 * math.sin(hue_shift * 0.05)) % 180
        s, v = 255, 255
    else:  # Acid Lime - Emerald
        h = int(45 + 25 * math.sin(hue_shift * 0.05)) % 180
        s, v = 240, 255


    hsv_pixel = np.uint8([[[h, s, v]]])
    bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr_pixel[0]), int(bgr_pixel[1]), int(bgr_pixel[2]))

def generate_dynamic_blob(center, base_radius, angle_deg, t_phase, num_pts=24):
    pts = []
    angle_rad = math.radians(angle_deg)
    
    for i in range(num_pts):
        theta = angle_rad + (2 * math.pi * i / num_pts)
        
        harmonics = (
            0.25 * math.sin(2 * theta + t_phase * 1.2) +
            0.15 * math.cos(3 * theta - t_phase * 0.8) +
            0.10 * math.sin(5 * theta + t_phase * 1.5)
        )
        
        r = max(20.0, base_radius * (1.0 + harmonics))
        x = int(center[0] + r * math.cos(theta))
        y = int(center[1] + r * math.sin(theta))
        pts.append([x, y])
        
    return np.array(pts, np.int32).reshape((-1, 1, 2))

print("=== HAND OBJECT TRANSFORMER ===")
print("1. 2 Tangan untuk memutar, memindahkan, dan memperbesar/kecil objek.")
print("2. Cubit (Pinch) Tangan Kanan: Mengganti Palet Tema Warna.")
print("3. Cubit (Pinch) Tangan Kiri : Mengatur kecepatan auto-morphing.")
print("4. Tekan 'q' atau ESC untuk keluar.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    hand_data = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            index_pt = (int(hand_landmarks.landmark[8].x * w), int(hand_landmarks.landmark[8].y * h))
            thumb_pt = (int(hand_landmarks.landmark[4].x * w), int(hand_landmarks.landmark[4].y * h))
            
            is_pinch = get_distance(thumb_pt, index_pt) < 38
            
            hand_data.append({
                "index": index_pt,
                "thumb": thumb_pt,
                "pinch": is_pinch
            })

    time_phase += auto_morph_speed
    hue_value = (hue_value + 0.8) % 180

    if len(hand_data) >= 2:
        p1 = hand_data[0]["index"]
        p2 = hand_data[1]["index"]

        target_center = np.array([(p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0])
        target_scale = get_distance(p1, p2) / 1.6
        target_angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

        curr_center += (target_center - curr_center) * smoothing
        curr_scale += (target_scale - curr_scale) * smoothing
        curr_angle += (target_angle - curr_angle) * smoothing

        if hand_data[0]["pinch"] and pinch_cooldown == 0:
            palette_mode = (palette_mode + 1) % 4
            pinch_cooldown = 15

        if hand_data[1]["pinch"]:
            auto_morph_speed = 0.12
            cv2.putText(frame, "Turbo Morphing!", (p2[0] - 60, p2[1] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        else:
            auto_morph_speed = 0.04

        if pinch_cooldown > 0:
            pinch_cooldown -= 1

        main_color = get_palette_color(palette_mode, hue_value)
        accent_color = (255 - main_color[0], 255 - main_color[1], 255 - main_color[2])

        blob_pts = generate_dynamic_blob(curr_center, curr_scale, curr_angle, time_phase, NUM_POINTS)

        overlay = frame.copy()
        cv2.fillPoly(overlay, [blob_pts], main_color)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        c_x, c_y = int(curr_center[0]), int(curr_center[1])
        cv2.circle(frame, (c_x, c_y), 6, accent_color, -1)

        for pt in blob_pts:
            px, py = tuple(pt[0])

            cv2.line(frame, (c_x, c_y), (px, py), main_color, 1)
            cv2.circle(frame, (px, py), 4, (255, 255, 255), -1)

        cv2.polylines(frame, [blob_pts], isClosed=True, color=(255, 255, 255), thickness=2)

        cv2.line(frame, p1, p2, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.circle(frame, p1, 7, (0, 0, 255), -1)
        cv2.circle(frame, p2, 7, (0, 255, 0), -1)

        palette_names = ["Spectrum Cycle", "Cyber Neon", "Solar Fire", "Acid Emerald"]
        cv2.putText(frame, f"Palet: {palette_names[palette_mode]}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, main_color, 2)
        cv2.putText(frame, f"Rotasi: {int(curr_angle)%360} deg | Ukuran: {int(curr_scale)} px", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
    else:
        cv2.putText(frame, "Posisikan KEDUA TANGAN di frame kamera", (w // 2 - 240, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Dynamic Hand Morph & Rotator", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()
hands.close()