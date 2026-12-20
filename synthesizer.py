import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import sounddevice as sd
import time

#CARA RUN (KE VENV):  .\.venv\Scripts\activate
#CARA MULAI PROGRAM:  python synthesizer.py

SAMPLE_RATE = 44100
BLOCK_SIZE = 512

PRESETS = [
    "CONCERT GRAND",
    "UPRIGHT PIANO",
    "HONKY-TONK PIANO",
    "HARPSICHORD",
    "FM E-PIANO",
    "HARMONIC ORGAN",
    "SUPERSAW LEAD",
    "CHIPTUNE PULSE",
    "WARM TRIANGLE",
    "PURE SINE"
]

PITCH_TABLE = {
    "C": 261.63, "C#": 277.18, "D": 293.66, "D#": 311.13,
    "E": 329.63, "F": 349.23,  "F#": 369.99, "G": 392.00,
    "G#": 415.30, "A": 440.00, "A#": 466.16, "B": 493.88, "C+": 523.25
}

WHITE_KEY_NAMES = ["C", "D", "E", "F", "G", "A", "B", "C+"]
BLACK_KEY_INFO = [
    {"name": "C#", "idx": 0},
    {"name": "D#", "idx": 1},
    {"name": "F#", "idx": 3},
    {"name": "G#", "idx": 4},
    {"name": "A#", "idx": 5}
]

# Audio Engine State
active_frequencies = []
octave_multiplier = 1.0
selected_preset_idx = 0
reverb_enabled = True

phase_lfo = 0.0
note_phases = {}
note_ages = {}

REV_BUF_SIZE = int(SAMPLE_RATE * 0.4)
rev_buffer = np.zeros(REV_BUF_SIZE, dtype=np.float32)
rev_head = 0

def audio_callback(outdata, frames, time_info, status):
    global active_frequencies, octave_multiplier, selected_preset_idx
    global reverb_enabled, phase_lfo, rev_buffer, rev_head, note_phases, note_ages

    t_block = np.arange(frames, dtype=np.float32) / SAMPLE_RATE
    raw_val = np.zeros(frames, dtype=np.float32)

    if len(active_frequencies) > 0:
        current_active = set(active_frequencies)
        for f in list(note_phases.keys()):
            if f not in current_active:
                del note_phases[f]
                del note_ages[f]

        for freq in active_frequencies:
            f0 = freq * octave_multiplier
            if freq not in note_phases:
                note_phases[freq] = 0.0
                note_ages[freq] = 0.0

            note_ages[freq] += frames / SAMPLE_RATE
            age = note_ages[freq]

            phases = note_phases[freq] + 2.0 * np.pi * f0 * t_block
            note_phases[freq] = float(phases[-1] % (2.0 * np.pi))

            mode = selected_preset_idx
            note_signal = np.zeros(frames, dtype=np.float32)

            if mode == 0:  # CONCERT GRAND
                hammer = np.exp(-age * 80.0) * np.sin(2.0 * np.pi * 880.0 * t_block) * 0.15
                p_1 = np.sin(phases) * np.exp(-age * 1.2) * 0.50
                p_2 = np.sin(2.001 * phases) * np.exp(-age * 2.2) * 0.25
                note_signal = p_1 + p_2 + hammer
            elif mode == 1:  # UPRIGHT PIANO
                hammer = np.exp(-age * 100.0) * 0.20
                p_1 = np.sin(phases) * np.exp(-age * 2.0) * 0.50
                p_2 = np.sin(2.002 * phases) * np.exp(-age * 3.5) * 0.35
                note_signal = p_1 + p_2 + hammer
            elif mode == 2:  # HONKY-TONK
                s1 = np.sin(phases) * np.exp(-age * 1.8)
                s2 = np.sin(phases * 1.004) * np.exp(-age * 1.8)
                note_signal = 0.5 * (s1 + s2)
            elif mode == 3:  # HARPSICHORD
                note_signal = (np.sin(phases) + 0.5 * np.sin(2 * phases) + 0.3 * np.sin(3 * phases)) * np.exp(-age * 3.0)
            elif mode == 4:  # FM E-PIANO
                mod = np.sin(2.0 * phases) * (2.5 * np.exp(-age * 1.8))
                note_signal = np.sin(phases + mod) * np.exp(-age * 0.9)
            elif mode == 5:  # HARMONIC ORGAN
                note_signal = 0.5 * np.sin(phases) + 0.3 * np.sin(2 * phases) + 0.15 * np.sin(3 * phases) + 0.1 * np.sin(4 * phases)
            elif mode == 6:  # SUPERSAW LEAD
                s1 = 2.0 * ((phases / (2.0 * np.pi)) % 1.0) - 1.0
                s2 = 2.0 * (((phases * 1.008) / (2.0 * np.pi)) % 1.0) - 1.0
                note_signal = 0.5 * (s1 + s2)
            elif mode == 7:  # CHIPTUNE PULSE
                lfo_val = np.sin(phase_lfo)
                duty = 0.3 + 0.2 * lfo_val
                note_signal = np.where(((phases / (2.0 * np.pi)) % 1.0) < duty, 0.6, -0.6)
            elif mode == 8:  # WARM TRIANGLE
                note_signal = 2.0 * np.abs(2.0 * ((phases / (2.0 * np.pi)) % 1.0) - 1.0) - 1.0
            elif mode == 9:  # PURE SINE
                note_signal = np.sin(phases)

            raw_val += note_signal / max(1, len(active_frequencies))

        vol_env = 0.40
    else:
        vol_env = 0.0
        note_phases.clear()
        note_ages.clear()

    phase_lfo += 2.0 * np.pi * 5.0 * (frames / SAMPLE_RATE)
    dry = raw_val * vol_env

    if reverb_enabled:
        d1 = int(SAMPLE_RATE * 0.08)
        d2 = int(SAMPLE_RATE * 0.15)
        idx1 = (rev_head - d1 + np.arange(frames)) % REV_BUF_SIZE
        idx2 = (rev_head - d2 + np.arange(frames)) % REV_BUF_SIZE
        wet = (rev_buffer[idx1] * 0.4 + rev_buffer[idx2] * 0.3)
        write_idx = (rev_head + np.arange(frames)) % REV_BUF_SIZE
        rev_buffer[write_idx] = dry + wet * 0.65
        rev_head = (rev_head + frames) % REV_BUF_SIZE
        final_out = dry * 0.75 + wet * 0.45
    else:
        final_out = dry

    outdata[:, 0] = np.clip(final_out, -1.0, 1.0)

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (13, 17), (17, 18), (18, 19), (19, 20)
]

last_button_touch_time = 0.0

def draw_text_with_bg(img, text, pt, font_scale, text_color, bg_color, thickness=1, pad=3):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = pt
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + baseline + pad), bg_color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)

def is_piano_hand_shape(landmarks):
    finger_tips = [8, 12, 16, 20]
    finger_mcps = [5, 9, 13, 17]
    curled_count = 0
    for tip_id, mcp_id in zip(finger_tips, finger_mcps):
        tip = landmarks[tip_id]
        mcp = landmarks[mcp_id]
        d_tip_mcp = np.hypot(tip.x - mcp.x, tip.y - mcp.y)
        if d_tip_mcp < 0.14:  
            curled_count += 1
    return curled_count >= 2  

def draw_ui(frame, active_keys_list, hand_status):
    h, w, _ = frame.shape
    
    btn_y1, btn_y2 = 10, 42
    rev_label = "REV: ON" if reverb_enabled else "REV: OFF"
    rev_color = (0, 255, 120) if reverb_enabled else (120, 120, 120)

    buttons = {
        "PREV_PRESET": (10, btn_y1, 45, btn_y2, "<", (0, 220, 255)),
        "NEXT_PRESET": (320, btn_y1, 355, btn_y2, ">", (0, 220, 255)),
        "TOGGLE_REV": (w - 245, btn_y1, w - 165, btn_y2, rev_label, rev_color),
        "OCT_DOWN": (w - 155, btn_y1, w - 85, btn_y2, "OCT -", (255, 200, 0)),
        "OCT_UP": (w - 75, btn_y1, w - 10, btn_y2, "OCT +", (255, 200, 0))
    }

    for b_id, (bx1, by1, bx2, by2, label, stroke_color) in buttons.items():
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), stroke_color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(frame, label, (bx1 + (bx2 - bx1 - tw) // 2, by1 + (by2 - by1 + th) // 2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    preset_title = f"{selected_preset_idx + 1}/{len(PRESETS)}: {PRESETS[selected_preset_idx]}"
    cv2.rectangle(frame, (50, btn_y1), (315, btn_y2), (15, 15, 15), -1)
    cv2.rectangle(frame, (50, btn_y1), (315, btn_y2), (100, 100, 100), 1)
    (tw, th), _ = cv2.getTextSize(preset_title, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    cv2.putText(frame, preset_title, (50 + (265 - tw) // 2, btn_y1 + (btn_y2 - btn_y1 + th) // 2), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 220), 1, cv2.LINE_AA)

    kb_y1, kb_y2 = int(h * 0.84), int(h * 0.96)
    kb_height = kb_y2 - kb_y1
    
    kb_x_start = int(w * 0.15)
    kb_x_end = int(w * 0.85)
    total_kb_width = kb_x_end - kb_x_start

    num_white = len(WHITE_KEY_NAMES)
    key_w = total_kb_width // num_white
    
    white_boxes = {}
    black_boxes = {}

    for i, note in enumerate(WHITE_KEY_NAMES):
        x1 = kb_x_start + (i * key_w)
        x2 = kb_x_start + ((i + 1) * key_w) if i < num_white - 1 else kb_x_end
        white_boxes[note] = (x1, kb_y1, x2, kb_y2)

        color = (100, 255, 120) if note in active_keys_list else (230, 230, 230)
        cv2.rectangle(frame, (x1, kb_y1), (x2, kb_y2), color, -1)
        cv2.rectangle(frame, (x1, kb_y1), (x2, kb_y2), (40, 40, 40), 1)

    black_h = int(kb_height * 0.55)
    black_w = int(key_w * 0.52)

    for b in BLACK_KEY_INFO:
        note = b["name"]
        center_x = kb_x_start + ((b["idx"] + 1) * key_w)
        bx1 = center_x - (black_w // 2)
        bx2 = center_x + (black_w // 2)
        by1 = kb_y1
        by2 = kb_y1 + black_h
        black_boxes[note] = (bx1, by1, bx2, by2)

        color = (0, 220, 0) if note in active_keys_list else (25, 25, 25)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (90, 90, 90), 1)

    for i, note in enumerate(WHITE_KEY_NAMES):
        x1 = kb_x_start + (i * key_w)
        oct_lbl = "3" if octave_multiplier == 0.5 else ("4" if octave_multiplier == 1.0 else "5")
        display_lbl = note.replace("+", "") + (str(int(oct_lbl) + 1) if "+" in note else oct_lbl)
        (tw, th), _ = cv2.getTextSize(display_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        draw_text_with_bg(frame, display_lbl, (x1 + (key_w - tw) // 2, kb_y2 - 5), 0.35, (255, 255, 255), (15, 15, 15), 1, 2)

    for b in BLACK_KEY_INFO:
        note = b["name"]
        center_x = kb_x_start + ((b["idx"] + 1) * key_w)
        bx1 = center_x - (black_w // 2)
        by2 = kb_y1 + black_h
        (tw, th), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
        draw_text_with_bg(frame, note, (bx1 + (black_w - tw) // 2, by2 - 4), 0.30, (0, 255, 255), (0, 0, 0), 1, 1)

    status_color = (0, 255, 0) if hand_status else (0, 0, 255)
    status_text = "POSTURE: PIANO HAND [OK]" if hand_status else "POSTURE: RELAX/CURL FINGERS"
    cv2.putText(frame, status_text, (15, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 2, cv2.LINE_AA)

    return white_boxes, black_boxes, buttons

def main():
    global active_frequencies, octave_multiplier, selected_preset_idx, reverb_enabled, last_button_touch_time

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        callback=audio_callback
    )

    fingertip_ids = [4, 8, 12, 16, 20]
    smoothed_coords = {}
    alpha = 0.55

    with stream:
        print("[INFO] Posture-Gated Polyphonic Synthesizer Aktif.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            small_rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
            detection = detector.detect(mp_image)

            pressed_notes = []
            pressed_frequencies = []
            is_piano_posture = False

            white_boxes, black_boxes, buttons = draw_ui(frame, [], False)

            if detection.hand_landmarks:
                for landmarks in detection.hand_landmarks:
                    if is_piano_hand_shape(landmarks):
                        is_piano_posture = True

                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
                    for p1, p2 in HAND_CONNECTIONS:
                        cv2.line(frame, pts[p1], pts[p2], (255, 200, 50), 2)
                    for pt in pts:
                        cv2.circle(frame, pt, 3, (0, 255, 255), -1)

                    for tid in fingertip_ids:
                        raw_x, raw_y = pts[tid]

                        if tid not in smoothed_coords:
                            smoothed_coords[tid] = (float(raw_x), float(raw_y))
                        else:
                            prev_x, prev_y = smoothed_coords[tid]
                            s_x = alpha * raw_x + (1 - alpha) * prev_x
                            s_y = alpha * raw_y + (1 - alpha) * prev_y
                            smoothed_coords[tid] = (s_x, s_y)

                        fx, fy = int(smoothed_coords[tid][0]), int(smoothed_coords[tid][1])
                        cv2.circle(frame, (fx, fy), 5, (0, 180, 255), -1)

                        if tid == 8:
                            curr_t = time.time()
                            if curr_t - last_button_touch_time > 0.30:
                                for b_id, (bx1, by1, bx2, by2, _, _) in buttons.items():
                                    if bx1 <= fx <= bx2 and by1 <= fy <= by2:
                                        if b_id == "PREV_PRESET":
                                            selected_preset_idx = (selected_preset_idx - 1) % len(PRESETS)
                                        elif b_id == "NEXT_PRESET":
                                            selected_preset_idx = (selected_preset_idx + 1) % len(PRESETS)
                                        elif b_id == "TOGGLE_REV":
                                            reverb_enabled = not reverb_enabled
                                        elif b_id == "OCT_DOWN":
                                            octave_multiplier = max(0.5, octave_multiplier * 0.5)
                                        elif b_id == "OCT_UP":
                                            octave_multiplier = min(2.0, octave_multiplier * 2.0)
                                        last_button_touch_time = curr_t

                        if is_piano_posture:
                            hit_note = None
                            for note, (bx1, by1, bx2, by2) in black_boxes.items():
                                if bx1 <= fx <= bx2 and by1 <= fy <= by2:
                                    hit_note = note
                                    break
                            if hit_note is None:
                                for note, (wx1, wy1, wx2, wy2) in white_boxes.items():
                                    if wx1 <= fx <= wx2 and wy1 <= fy <= wy2:
                                        hit_note = note
                                        break

                            if hit_note and hit_note not in pressed_notes:
                                pressed_notes.append(hit_note)
                                pressed_frequencies.append(PITCH_TABLE[hit_note])

            active_frequencies = pressed_frequencies
            draw_ui(frame, pressed_notes, is_piano_posture)

            oct_text = "C3" if octave_multiplier == 0.5 else ("C4" if octave_multiplier == 1.0 else "C5")
            rev_stat = "ON" if reverb_enabled else "OFF"
            cv2.rectangle(frame, (int(w * 0.15), h - 24), (int(w * 0.85), h - 3), (10, 10, 10), -1)
            notes_str = ", ".join(pressed_notes) if pressed_notes else "-"
            status_line = f"NOTES: [{notes_str}] | OCT: {oct_text} | REV: {rev_stat} | {PRESETS[selected_preset_idx]}"
            cv2.putText(frame, status_line, (int(w * 0.15) + 8, h - 9), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("CV Pro Synthesizer", frame)

            if (cv2.waitKey(1) & 0xFF) in [ord('q'), 27]:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()