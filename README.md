# AI-Powered Smart Surveillance and Object Detection System

This project is a local Flask and OpenCV application for monitoring images, uploaded videos, and a webcam. It uses an Ultralytics YOLO model for real object detection and tracking, OpenCV for video processing, SQLite for event history, and Tesseract for optional OCR.

## Objectives

- Analyze live webcam frames and uploaded videos.
- Detect and label objects with confidence scores.
- Track basic object identities in video where the YOLO tracker can maintain them.
- Create configurable alerts for selected object classes and a restricted zone.
- Store event and alert history locally.
- Provide a simple dashboard for filters, acknowledgement, and CSV export.

## Technologies

- Python and Flask
- OpenCV
- NumPy
- Ultralytics YOLO
- SQLite
- HTML, CSS, and JavaScript
- Tesseract OCR and pytesseract
- Matplotlib for image-analysis charts

## Project structure

- `app.py`: Flask routes, database, settings, YOLO loading, and vision pipelines.
- `templates/index.html`: dashboard pages and user interface.
- `static/app.css`: interface styles.
- `static/app.js`: browser interactions and API calls.
- `requirements.txt`: Python dependencies.
- `events.db`: automatically created SQLite event and alert database.
- `settings.json`: automatically created saved settings.
- `uploads/`: uploaded media and generated outputs.

## Installation

From PowerShell in the project folder:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.10 or later is recommended.

## Run

```powershell
python app.py
```

Open <http://127.0.0.1:5000>.

YOLOv8n weights are downloaded by Ultralytics on the first detection request. Set `YOLO_MODEL` to use another model file:

```powershell
$env:YOLO_MODEL="yolov8n.pt"
```

The camera defaults to index 0. Choose it in the Settings page or set it before starting:

```powershell
$env:CAMERA_INDEX="0"
```

## Testing webcam access

1. Close applications that may already be using the webcam.
2. Open Live surveillance.
3. Select an analysis mode.
4. Click Start feed.

If Windows asks for camera permission, allow it. If the feed reports that the camera is unavailable, try another index in Settings and stop the feed before testing again.

## Testing video upload

1. Open Motion detection or Object tracking.
2. Choose an MP4, AVI, MOV, MKV, or WebM file under 100 MB.
3. Click Analyze motion or Track objects.
4. Download is available through the displayed processed video.

## Alert rules

- An object alert is created when a YOLO detection belongs to a selected class.
- A restricted-zone alert is created when a person's bounding-box center falls inside the configured pixel rectangle.
- Alerts are not evidence of crimes or intentions. They indicate only that a configured computer-vision condition matched.
- Alert generation is suppressed in live mode for the same rule for at least 10 seconds to reduce repeated alerts.

## History and settings

The Detection history page filters persisted events by type and date and supports deletion and CSV export. The Alerts page lists persisted alerts and allows acknowledgement. Settings are saved in `settings.json` and restored after restart.

## Tesseract OCR

Install the Tesseract application separately. If `tesseract` is not on PATH, set `TESSERACT_CMD`:

```powershell
$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
```

## Limitations

- Webcam access depends on Windows permissions and available hardware.
- Tracking IDs can change after occlusion or a person leaves the frame.
- Restricted zones use one static pixel rectangle and do not include perspective calibration.
- YOLO accuracy varies with camera quality, lighting, distance, and object class.
- OCR requires an external Tesseract installation.
- Uploaded video analysis is capped at 900 frames.
- The Flask development server is intended for local use, not public deployment.

## Files to study first

1. `app.py` for routes and vision/database logic.
2. `templates/index.html` for the page layout.
3. `static/app.js` for frontend API interactions.
4. `static/app.css` for the interface.
5. `README.md` for setup and demonstration flow.
