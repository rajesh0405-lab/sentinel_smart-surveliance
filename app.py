import base64
import csv
import io
import json
import os
import sqlite3
import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, send_file, stream_with_context
from werkzeug.utils import secure_filename

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
DATABASE_PATH = ROOT / "events.db"
SETTINGS_PATH = ROOT / "settings.json"
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_state_lock = threading.Lock()
_camera_lock = threading.Lock()
_camera = None
_yolo = None
_yolo_lock = threading.Lock()
_events = deque(maxlen=50)
_counters = Counter()
_last_motion = False


def init_database():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            object_class TEXT,
            confidence REAL,
            source TEXT,
            alert_message TEXT,
            screenshot_path TEXT,
            acknowledged INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            severity TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            description TEXT NOT NULL,
            screenshot_path TEXT,
            acknowledged INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    connection.close()


def get_settings():
    defaults = {
        "confidence": 0.25,
        "camera_index": int(os.environ.get("CAMERA_INDEX", "0")),
        "selected_classes": ["person", "backpack", "suitcase", "bicycle", "car", "motorcycle"],
        "restricted_zone": {"x": 0, "y": 0, "width": 0, "height": 0},
        "alert_enabled": True,
    }
    if not SETTINGS_PATH.exists():
        return defaults
    try:
        saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        defaults.update(saved)
        return defaults
    except (json.JSONDecodeError, OSError):
        return defaults


def save_settings(settings):
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")


init_database()


class FeatureUnavailable(RuntimeError):
    pass


def _record(event_type, message, **details):
    event = {
        "id": uuid.uuid4().hex[:10],
        "type": event_type,
        "message": message,
        "time": datetime.now().strftime("%H:%M:%S"),
        **details,
    }
    with _state_lock:
        _events.appendleft(event)
        if event_type in {"image", "video"}:
            _counters[event_type + "s_processed"] += 1
        if event_type == "object":
            _counters["objects_detected"] += int(details.get("count", 0))
        elif event_type == "face":
            _counters["faces_detected"] += int(details.get("count", 0))
        elif event_type == "motion" and details.get("active"):
            _counters["motion_events"] += 1
        elif event_type == "text":
            _counters["text_detected"] += int(details.get("count", 0))
    try:
        connection = sqlite3.connect(DATABASE_PATH)
        connection.execute(
            """
            INSERT INTO events
            (timestamp, event_type, object_class, confidence, source, alert_message, screenshot_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                event_type,
                details.get("object_class"),
                details.get("confidence"),
                details.get("source", "local"),
                message,
                details.get("screenshot_path"),
            ),
        )
        connection.commit()
        connection.close()
    except sqlite3.Error:
        pass
    return event


def _create_alert(alert_type, description, severity="warning", screenshot_path=None):
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute(
        """
        INSERT INTO alerts
        (timestamp, severity, alert_type, description, screenshot_path)
        VALUES (?, ?, ?, ?, ?)
        """,
        (datetime.now().isoformat(timespec="seconds"), severity, alert_type, description, screenshot_path),
    )
    connection.commit()
    connection.close()
    _record("alert", description, severity=severity)


def _image_file(field="file"):
    uploaded = request.files.get(field)
    if uploaded is None or not uploaded.filename:
        raise ValueError("Choose an image file to continue.")
    extension = uploaded.filename.rsplit(".", 1)[-1].lower() if "." in uploaded.filename else ""
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Unsupported image format. Use PNG, JPG, JPEG, BMP, or WEBP.")
    filename = secure_filename(uploaded.filename)
    destination = UPLOAD_DIR / (uuid.uuid4().hex + "_" + filename)
    uploaded.save(destination)
    image = cv2.imread(str(destination), cv2.IMREAD_COLOR)
    if image is None:
        destination.unlink(missing_ok=True)
        raise ValueError("The uploaded file could not be decoded as an image.")
    return destination, image


def _video_file(field="file"):
    uploaded = request.files.get(field)
    if uploaded is None or not uploaded.filename:
        raise ValueError("Choose a video file to continue.")
    extension = uploaded.filename.rsplit(".", 1)[-1].lower() if "." in uploaded.filename else ""
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError("Unsupported video format. Use MP4, AVI, MOV, MKV, or WEBM.")
    filename = secure_filename(uploaded.filename)
    destination = UPLOAD_DIR / (uuid.uuid4().hex + "_" + filename)
    uploaded.save(destination)
    return destination


def _save_image(image, prefix="result"):
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.jpg"
    if not cv2.imwrite(str(UPLOAD_DIR / filename), image):
        raise RuntimeError("Could not save the processed image.")
    return f"/uploads/{filename}"


def _data_url(image):
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Could not encode the processed image.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def _get_yolo():
    global _yolo
    with _yolo_lock:
        if _yolo is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise FeatureUnavailable(
                    "YOLO is unavailable. Install dependencies with `pip install -r requirements.txt`."
                ) from exc
            model_path = os.environ.get("YOLO_MODEL", "yolov8n.pt")
            try:
                _yolo = YOLO(model_path)
            except Exception as exc:
                raise FeatureUnavailable(
                    f"Could not load YOLO model '{model_path}'. Check the model path and network access for first-time download."
                ) from exc
    return _yolo


def _detect_objects(image, track=False):
    model = _get_yolo()
    settings = get_settings()
    selected_names = set(settings["selected_classes"])
    class_ids = None
    if selected_names:
        class_ids = [
            class_id
            for class_id, class_name in model.names.items()
            if class_name in selected_names
        ]
    confidence = float(settings["confidence"])
    try:
        if track:
            results = model.track(
                image, persist=True, verbose=False, conf=confidence, classes=class_ids
            )
        else:
            results = model.predict(
                image, verbose=False, conf=confidence, classes=class_ids
            )
    except Exception as exc:
        raise FeatureUnavailable(f"YOLO inference failed: {exc}") from exc
    result = results[0]
    names = result.names
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        coords = [int(value) for value in box.xyxy[0].tolist()]
        track_id = int(box.id[0].item()) if track and box.id is not None else None
        detections.append({
            "label": names.get(cls_id, str(cls_id)),
            "confidence": round(confidence, 3),
            "box": coords,
            "track_id": track_id,
        })
    return result.plot(), detections


def _faces(image):
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise FeatureUnavailable("OpenCV's frontal-face Haar cascade could not be loaded.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    output = image.copy()
    for x, y, width, height in boxes:
        cv2.rectangle(output, (x, y), (x + width, y + height), (255, 190, 65), 2)
    return output, len(boxes)


def _process_image(image, operation, params):
    source = image.copy()
    if operation == "resize":
        width = min(max(int(params.get("width", 640)), 32), 3000)
        height = min(max(int(params.get("height", 480)), 32), 3000)
        result = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
    elif operation == "grayscale":
        result = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    elif operation == "blur":
        result = cv2.GaussianBlur(source, (9, 9), 0)
    elif operation == "sharpen":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        result = cv2.filter2D(source, -1, kernel)
    elif operation == "brightness":
        amount = min(max(float(params.get("value", 25)), -100), 100)
        result = cv2.convertScaleAbs(source, alpha=1, beta=amount)
    elif operation == "contrast":
        amount = min(max(float(params.get("value", 1.25)), 0.1), 3)
        result = cv2.convertScaleAbs(source, alpha=amount, beta=0)
    elif operation == "histogram":
        figure, axis = plt.subplots(figsize=(8, 3), facecolor="#101722")
        for channel, color in enumerate(("b", "g", "r")):
            histogram = cv2.calcHist([source], [channel], None, [256], [0, 256])
            axis.plot(histogram, color=color, linewidth=1.5)
        axis.set_facecolor("#101722")
        axis.tick_params(colors="#a7b3c5")
        for spine in axis.spines.values():
            spine.set_color("#273448")
        axis.set_title("RGB intensity distribution", color="#eaf0f8")
        axis.set_xlim(0, 256)
        figure.tight_layout()
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", facecolor=figure.get_facecolor())
        plt.close(figure)
        histogram_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        return source, {"histogram": histogram_url, "description": "Pixel intensity distribution for the blue, green, and red channels."}
    else:
        raise ValueError("Select a supported image-processing operation.")
    return result, {"description": f"Applied {operation.replace('_', ' ')} to the uploaded image."}


def _segment_image(image, technique):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if technique == "canny":
        result = cv2.Canny(gray, 80, 160)
        description = "Canny detects strong intensity boundaries using a two-threshold edge detector."
    elif technique == "binary":
        _, result = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        description = "Binary threshold separates pixels above and below the selected intensity cutoff."
    elif technique == "adaptive":
        result = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        description = "Adaptive thresholding calculates a local cutoff, useful with uneven lighting."
    elif technique == "otsu":
        _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        description = "Otsu's method chooses a global threshold by minimizing within-class variance."
    elif technique == "contours":
        edges = cv2.Canny(gray, 60, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result = image.copy()
        cv2.drawContours(result, contours, -1, (0, 220, 255), 2)
        description = f"Found {len(contours)} external contours from the image edges."
        return result, {"count": len(contours), "description": description}
    elif technique == "kmeans":
        pixels = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).reshape((-1, 3)).astype(np.float32)
        sample = pixels
        if len(pixels) > 50000:
            sample = pixels[np.linspace(0, len(pixels) - 1, 50000, dtype=np.int32)]
        clusters = min(4, len(np.unique(sample, axis=0)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, labels, centers = cv2.kmeans(
            sample, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        _, _, all_labels = cv2.kmeans(
            pixels, clusters, None, criteria, 1, cv2.KMEANS_PP_CENTERS
        )
        result = np.uint8(all_labels.reshape(-1, 1))
        result = np.uint8(np.array([centers[label[0]] for label in all_labels]).reshape(image.shape)[:, :, ::-1])
        description = f"K-means groups pixels into {clusters} color-based regions."
        return result, {"count": clusters, "description": description}
    else:
        raise ValueError("Select a supported segmentation technique.")
    count = int(len(cv2.findContours(result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]))
    return result, {"count": count, "description": description}


def _extract_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor()
    normalized = cv2.resize(gray, (64, 128), interpolation=cv2.INTER_AREA)
    descriptor = hog.compute(normalized).flatten()
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gx, gy)
    edge = cv2.Canny(gray, 70, 150)
    scale = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    feature_image = cv2.applyColorMap(scale, cv2.COLORMAP_TURBO)
    edge_image = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
    figure, axis = plt.subplots(figsize=(8, 2.8), facecolor="#101722")
    axis.bar(np.arange(min(48, len(descriptor))), descriptor[:48], color="#5de0f5", width=0.85)
    axis.set_facecolor("#101722")
    axis.tick_params(colors="#a7b3c5")
    for spine in axis.spines.values():
        spine.set_color("#273448")
    axis.set_title("HOG descriptor (first 48 values)", color="#eaf0f8")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor=figure.get_facecolor())
    plt.close(figure)
    chart_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return feature_image, edge_image, {
        "hog_dimensions": int(len(descriptor)),
        "edge_pixels": int(cv2.countNonZero(edge)),
        "description": "HOG captures local gradient direction and magnitude; the edge map highlights strong intensity boundaries.",
        "chart": chart_url,
    }


def _extract_text(image):
    try:
        import pytesseract
    except ImportError as exc:
        raise FeatureUnavailable("OCR is unavailable. Install dependencies with `pip install -r requirements.txt`.") from exc
    executable = os.environ.get("TESSERACT_CMD")
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable
    try:
        text = pytesseract.image_to_string(image).strip()
        words = [word for word in text.split() if word]
    except Exception as exc:
        raise FeatureUnavailable(
            "Tesseract OCR could not start. Install the Tesseract application and set TESSERACT_CMD if it is not on PATH."
        ) from exc
    return text, len(words)


def _motion_frame(frame, subtractor):
    mask = subtractor.apply(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    active = False
    for contour in contours:
        if cv2.contourArea(contour) < 900:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + width, y + height), (55, 220, 245), 2)
        active = True
    return frame, active


def _json_error(message, status):
    return jsonify({"error": message}), status


@app.errorhandler(413)
def request_too_large(_error):
    return _json_error("Upload exceeds the 100 MB size limit.", 413)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.get("/api/analytics")
def analytics():
    with _state_lock:
        return jsonify({
            "counters": {
                "objects_detected": _counters["objects_detected"],
                "faces_detected": _counters["faces_detected"],
                "motion_events": _counters["motion_events"],
                "text_detected": _counters["text_detected"],
                "videos_processed": _counters["videos_processed"],
                "images_processed": _counters["images_processed"],
            },
            "events": list(_events)[:12],
            "ready": {"camera": bool(_camera and _camera.isOpened()), "yolo": _yolo is not None},
        })


@app.get("/api/settings")
def get_application_settings():
    return jsonify(get_settings())


@app.post("/api/settings")
def update_application_settings():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _json_error("Settings must be a JSON object.", 400)
    settings = get_settings()
    if "confidence" in data:
        settings["confidence"] = min(max(float(data["confidence"]), 0.05), 0.95)
    if "camera_index" in data:
        settings["camera_index"] = max(int(data["camera_index"]), 0)
    if "selected_classes" in data:
        settings["selected_classes"] = [str(item) for item in data["selected_classes"]]
    if "restricted_zone" in data:
        zone = data["restricted_zone"]
        settings["restricted_zone"] = {
            "x": max(int(zone.get("x", 0)), 0),
            "y": max(int(zone.get("y", 0)), 0),
            "width": max(int(zone.get("width", 0)), 0),
            "height": max(int(zone.get("height", 0)), 0),
        }
    if "alert_enabled" in data:
        settings["alert_enabled"] = bool(data["alert_enabled"])
    save_settings(settings)
    return jsonify(settings)


@app.get("/api/history")
def event_history():
    event_type = request.args.get("type", "")
    date = request.args.get("date", "")
    query = "SELECT id, timestamp, event_type, object_class, confidence, source, alert_message, screenshot_path FROM events"
    filters = []
    parameters = []
    if event_type:
        filters.append("event_type = ?")
        parameters.append(event_type)
    if date:
        filters.append("substr(timestamp, 1, 10) = ?")
        parameters.append(date)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY id DESC LIMIT 500"
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    rows = [dict(row) for row in connection.execute(query, parameters).fetchall()]
    connection.close()
    return jsonify({"events": rows})


@app.get("/api/history/export")
def export_history():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT id, timestamp, event_type, object_class, confidence, source, alert_message, screenshot_path FROM events ORDER BY id DESC"
    ).fetchall()
    connection.close()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "timestamp", "event_type", "object_class", "confidence", "source", "alert_message", "screenshot_path"])
    for row in rows:
        writer.writerow([
            row["id"],
            row["timestamp"],
            row["event_type"],
            row["object_class"],
            row["confidence"],
            row["source"],
            row["alert_message"],
            row["screenshot_path"],
        ])
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="detection_history.csv",
    )


@app.delete("/api/history/<int:event_id>")
def delete_history(event_id):
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("DELETE FROM events WHERE id = ?", (event_id,))
    connection.commit()
    connection.close()
    return jsonify({"deleted": event_id})


@app.get("/api/alerts")
def alerts():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    rows = [dict(row) for row in connection.execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT 500"
    ).fetchall()]
    connection.close()
    return jsonify({"alerts": rows})


@app.post("/api/alerts/<int:alert_id>/acknowledge")
def acknowledge_alert(alert_id):
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
    connection.commit()
    connection.close()
    return jsonify({"acknowledged": alert_id})


@app.post("/api/process/image")
def process_image():
    try:
        _, image = _image_file()
        operation = request.form.get("operation", "grayscale")
        result, metadata = _process_image(image, operation, request.form)
        url = _save_image(result, operation)
        _record("image", f"Image processed: {operation}", operation=operation)
        return jsonify({"original": _data_url(image), "result": url, **metadata})
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except FeatureUnavailable as exc:
        return _json_error(str(exc), 503)


@app.post("/api/segment")
def segment_image():
    try:
        _, image = _image_file()
        technique = request.form.get("technique", "canny")
        result, metadata = _segment_image(image, technique)
        _record("image", f"Segmentation complete: {technique}", operation=technique)
        return jsonify({"original": _data_url(image), "result": _data_url(result), **metadata})
    except ValueError as exc:
        return _json_error(str(exc), 400)


@app.post("/api/features")
def features():
    try:
        _, image = _image_file()
        visualization, edges, metadata = _extract_features(image)
        _record("image", "Image features extracted", operation="features")
        return jsonify({
            "original": _data_url(image),
            "visualization": _data_url(visualization),
            "edges": _data_url(edges),
            **metadata,
        })
    except ValueError as exc:
        return _json_error(str(exc), 400)


@app.post("/api/faces")
def face_detection():
    try:
        _, image = _image_file()
        result, count = _faces(image)
        _record("face", f"Face scan complete: {count} found", count=count)
        return jsonify({"original": _data_url(image), "result": _data_url(result), "count": count})
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except FeatureUnavailable as exc:
        return _json_error(str(exc), 503)


@app.post("/api/objects")
def object_detection():
    try:
        _, image = _image_file()
        result, detections = _detect_objects(image)
        people_count = sum(item["label"] == "person" for item in detections)
        settings = get_settings()
        zone = settings["restricted_zone"]
        if settings["alert_enabled"] and zone["width"] > 0 and zone["height"] > 0:
            for item in detections:
                if item["label"] != "person":
                    continue
                x1, y1, x2, y2 = item["box"]
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                if (
                    zone["x"] <= center_x <= zone["x"] + zone["width"]
                    and zone["y"] <= center_y <= zone["y"] + zone["height"]
                ):
                    _create_alert(
                        "restricted_zone",
                        "A person was detected inside the restricted zone.",
                    )
                    break
        if settings["alert_enabled"]:
            for item in detections:
                if item["label"] in set(settings["selected_classes"]):
                    _create_alert(
                        "object_detected",
                        f"{item['label']} detected with {item['confidence']:.0%} confidence.",
                    )
                    break
        _record("object", f"Object scan complete: {len(detections)} found", count=len(detections))
        return jsonify({
            "original": _data_url(image),
            "result": _data_url(result),
            "detections": detections,
            "people_count": people_count,
        })
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except FeatureUnavailable as exc:
        return _json_error(str(exc), 503)


@app.post("/api/ocr")
def ocr():
    try:
        _, image = _image_file()
        text, count = _extract_text(image)
        _record("text", f"OCR complete: {count} words", count=count)
        return jsonify({"original": _data_url(image), "text": text, "count": count})
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except FeatureUnavailable as exc:
        return _json_error(str(exc), 503)


@app.post("/api/process/video")
def process_video():
    try:
        video_path = _video_file()
        mode = request.form.get("mode", "detect")
        if mode not in {"detect", "motion", "track"}:
            return _json_error("Select object detection, motion detection, or object tracking.", 400)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            return _json_error("The uploaded video could not be opened by OpenCV.", 400)
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_name = f"processed_{uuid.uuid4().hex[:12]}.mp4"
        writer = cv2.VideoWriter(
            str(UPLOAD_DIR / output_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            return _json_error("OpenCV could not initialize an MP4 writer for this video.", 500)
        subtractor = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=32, detectShadows=False)
        processed = 0
        detections_total = 0
        active_frames = 0
        try:
            while processed < 900:
                ok, frame = capture.read()
                if not ok:
                    break
                if mode == "motion":
                    frame, active = _motion_frame(frame, subtractor)
                    active_frames += int(active)
                else:
                    frame, detections = _detect_objects(frame, track=(mode == "track"))
                    detections_total += len(detections)
                writer.write(frame)
                processed += 1
        except FeatureUnavailable:
            raise
        finally:
            capture.release()
            writer.release()
        if processed == 0:
            (UPLOAD_DIR / output_name).unlink(missing_ok=True)
            return _json_error("The uploaded video contains no readable frames.", 400)
        _record("video", f"Video processed: {mode}", operation=mode)
        if mode == "motion":
            _record("motion", f"Motion present in {active_frames} frames", active=active_frames > 0)
        elif mode in {"detect", "track"}:
            _record("object", f"{mode.title()} found {detections_total} objects across sampled frames", count=detections_total)
        return jsonify({
            "result": f"/uploads/{output_name}",
            "frames": processed,
            "detections": detections_total,
            "motion_frames": active_frames,
            "truncated": processed == 900,
        })
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except FeatureUnavailable as exc:
        return _json_error(str(exc), 503)


def _get_camera():
    global _camera
    with _camera_lock:
        if _camera is None or not _camera.isOpened():
            index = int(get_settings()["camera_index"])
            _camera = cv2.VideoCapture(index)
            if not _camera.isOpened():
                _camera.release()
                _camera = None
                raise FeatureUnavailable(f"Camera {index} is unavailable. Check that it is connected and not in use.")
        return _camera


def _camera_stream():
    global _last_motion
    subtractor = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=32, detectShadows=False)
    last_zone_alert = 0
    last_object_alert = 0
    while True:
        try:
            camera = _get_camera()
        except FeatureUnavailable:
            break
        with _camera_lock:
            ok, frame = camera.read()
        if not ok:
            time.sleep(0.1)
            continue
        mode = request.args.get("mode", "detect")
        failed = False
        try:
            if mode == "faces":
                frame, count = _faces(frame)
                if count:
                    _record("face", f"Live camera: {count} face(s)", count=count)
            elif mode == "motion":
                frame, active = _motion_frame(frame, subtractor)
                if active and not _last_motion:
                    _record("motion", "Live camera motion detected", active=True)
                _last_motion = active
            elif mode in {"detect", "track"}:
                frame, detections = _detect_objects(frame, track=(mode == "track"))
                if detections:
                    _record("object", f"Live camera: {len(detections)} object(s)", count=len(detections))
                    settings = get_settings()
                    now = time.time()
                    zone = settings["restricted_zone"]
                    if settings["alert_enabled"] and zone["width"] > 0 and zone["height"] > 0:
                        for item in detections:
                            if item["label"] != "person":
                                continue
                            x1, y1, x2, y2 = item["box"]
                            center_x = (x1 + x2) // 2
                            center_y = (y1 + y2) // 2
                            if (
                                zone["x"] <= center_x <= zone["x"] + zone["width"]
                                and zone["y"] <= center_y <= zone["y"] + zone["height"]
                                and now - last_zone_alert > 10
                            ):
                                _create_alert(
                                    "restricted_zone",
                                    "A person was detected inside the live restricted zone.",
                                )
                                last_zone_alert = now
                                break
                    if settings["alert_enabled"] and now - last_object_alert > 10:
                        for item in detections:
                            if item["label"] in set(settings["selected_classes"]):
                                _create_alert(
                                    "object_detected",
                                    f"Live view detected {item['label']} with {item['confidence']:.0%} confidence.",
                                )
                                last_object_alert = now
                                break
        except FeatureUnavailable as exc:
            _record("system", str(exc))
            cv2.putText(frame, "VISION ERROR - " + str(exc)[:65], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 90, 255), 2)
            failed = True
        ok, encoded = cv2.imencode(".jpg", frame)
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n")
        if failed:
            break


@app.get("/video_feed")
def video_feed():
    mode = request.args.get("mode", "detect")
    if mode not in {"detect", "faces", "motion", "track"}:
        return _json_error("Select a supported live analysis mode.", 400)
    try:
        _get_camera()
    except FeatureUnavailable as exc:
        return _json_error(str(exc), 503)
    return Response(stream_with_context(_camera_stream()), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=True, threaded=True)
