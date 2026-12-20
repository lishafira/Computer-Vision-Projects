import os
import shutil
import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

#CARA ACTIVATE ENV = .\.venv\Scripts\activate
##CARA JALANIN: .\.venv\Scripts\python.exe sam2\app\checkpoints\imagetracking.py
CHECKPOINT = "sam2/app/checkpoints/sam2_hiera_tiny.pt"
CONFIG = "configs/sam2/sam2_hiera_t.yaml"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[INFO] Perangkat yang digunakan: {DEVICE.upper()}")
print("[INFO] Memuat model SAM 2... (Mohon tunggu sebentar)")

predictor = build_sam2_video_predictor(CONFIG, CHECKPOINT, device=DEVICE)

print("[INFO] Model SAM 2 berhasil dimuat!")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("[ERROR] Webcam tidak dapat diakses!")
    exit()

TEMP_DIR = "./webcam_buffer"
if os.path.exists(TEMP_DIR):
    shutil.rmtree(TEMP_DIR)
os.makedirs(TEMP_DIR, exist_ok=True)

print("\n" + "="*50)
print("PANDUAN KONTROL:")
print(" - Tekan 'S' : Bekukan frame & pilih objek dengan mouse")
print(" - Tekan 'R' : Reset / batalkan pelacakan")
print(" - Tekan 'Q' : Keluar program")
print("="*50 + "\n")

state = None
is_tracking = False
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_path = os.path.join(TEMP_DIR, f"{frame_idx:05d}.jpg")
    cv2.imwrite(frame_path, frame)

    if is_tracking and state is not None:
        with torch.inference_mode():
            try:
                res = next(predictor.propagate_in_video(state, start_frame_idx=frame_idx, max_frame_num_to_track=1))
                _, out_obj_ids, out_mask_logits = res
                
                for i, obj_id in enumerate(out_obj_ids):
                    mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                    if mask.any():
                        overlay = np.zeros_like(frame)
                        overlay[mask > 0] = [0, 255, 0]
                        frame = cv2.addWeighted(frame, 1.0, overlay, 0.45, 0)

                        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(frame, contours, -1, (0, 255, 255), 2)
            except Exception:
                pass

        cv2.putText(frame, "STATUS: TRACKING [Tekan 'R' utk Reset]", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Tekan 'S' untuk Pilih Objek", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("SAM 2 Live Tracking", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') or key == ord('S'):
        bbox = cv2.selectROI("Pilih Objek (Tarik Kotak lalu ENTER/SPASI)", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Pilih Objek (Tarik Kotak lalu ENTER/SPASI)")

        x, y, w, h = bbox
        if w > 0 and h > 0:
            box_prompt = np.array([x, y, x + w, y + h], dtype=np.float32)
            with torch.inference_mode():
                state = predictor.init_state(video_path=TEMP_DIR)
                predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=frame_idx,
                    obj_id=1,
                    box=box_prompt
                )
            is_tracking = True
            print(f"[INFO] Objek berhasil dikunci pada frame #{frame_idx}!")

    elif key == ord('r') or key == ord('R'):
        is_tracking = False
        state = None
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)
        os.makedirs(TEMP_DIR, exist_ok=True)
        frame_idx = 0
        print("[INFO] Tracking di-reset.")

    elif key == ord('q') or key == ord('Q'):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
if os.path.exists(TEMP_DIR):
    shutil.rmtree(TEMP_DIR)