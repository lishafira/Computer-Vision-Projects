# Computer-Vision-Projects

A collection of CV projects using `mediapipe`, `cv2`, and `sounddevice` hehehe

```text
.
├── hand_landmarker.task   # MediaPipe Hand Landmarker model for hand keypoint detection
├── handtrack.py           # Main hand-tracking module and landmark visualizer
├── object_rotator.py      # 3D object rotation controlled by hand movements
├── rubik.py               # Interactive 3D Rubik Cube simulation
└── synthesizer.py         # Real-time hand-driven audio synthesizer with diverse type of sounds
```

## Installation

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd Computer-Vision-Projects
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install opencv-python mediapipe numpy sounddevice
   ```

   > If `rubik.py` or `object_rotator.py` depends on additional rendering libraries such as Pygame or Ursina, install them in the same `.venv` and freeze exact versions in `requirements.txt` !

4. **Verify the model file**

   Keep `hand_landmarker.task` in the repository root or update the path inside the scripts :DDD

## Usage
Make sure a webcam is connected and not in use by another application:

```bash
python handtrack.py
python object_rotator.py
python rubik.py
python synthesizer.py
```

## NOTESSS

- If the camera isn't working, close apps using the webcam or adjust the `VideoCapture` device index.
- Assuming that an audio glitches or latency (`synthesizer.py`)**, tune `samplerate`/`blocksize` or select a different output device in `sounddevice`.
- Use even lighting, lower capture resolution, or cap the maximum detected hands in the landmarker configuration if the FPS is low.

   
