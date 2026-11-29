const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const pageNames = {
  dashboard: "Dashboard", live: "Live surveillance", processing: "Image processing",
  segmentation: "Image segmentation", features: "Feature extraction", faces: "Face detection",
  objects: "Object detection", motion: "Motion detection", tracking: "Object tracking",
  ocr: "OCR text recognition", history: "Detection history", alerts: "Alerts",
  analytics: "Results & analytics", settings: "Settings"
};
const pageIcons = {image:"bi-images", video:"bi-camera-reels", object:"bi-crosshair2", face:"bi-person-bounding-box", motion:"bi-activity", text:"bi-fonts"};
const files = {};
let liveStream = null;
let homeStream = null;

function toast(message, type = "error") {
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  node.textContent = message;
  $("#toastContainer").append(node);
  setTimeout(() => node.remove(), 5000);
}

function showPage(name) {
  if (name !== "dashboard" && homeStream) {
    homeStream.remove();
    homeStream = null;
    $("#homeCamera").innerHTML = '<div class="camera-placeholder"><div class="camera-rings"><i class="bi bi-camera-video"></i></div><b>Camera feed not started</b><span>Connect your camera to begin monitoring</span><button class="button button-outline" data-home-camera>Start surveillance</button></div><div class="camera-overlay"><span><i class="bi bi-record-circle"></i> CAM 01</span><span id="cameraClock">--:--:--</span></div>';
  }
  $$(".page").forEach(page => page.classList.toggle("active", page.id === `page-${name}`));
  $$(".nav-item").forEach(item => item.classList.toggle("active", item.dataset.page === name));
  $("#pageCrumb").textContent = pageNames[name] || "Dashboard";
  $("#sidebar").classList.remove("open");
  if (name === "analytics" || name === "dashboard") refreshAnalytics();
  if (name === "history") refreshHistory();
  if (name === "alerts") refreshAlerts();
  if (name === "settings") loadSettings();
}

$$("[data-page]").forEach(item => item.addEventListener("click", event => {
  event.preventDefault();
  showPage(item.dataset.page);
}));
$$("[data-goto]").forEach(item => item.addEventListener("click", () => showPage(item.dataset.goto)));
$("#menuToggle").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
$("#refreshButton").addEventListener("click", refreshAnalytics);
$("#analyticsRefresh").addEventListener("click", refreshAnalytics);
$("#homeCamera").addEventListener("click", event => {
  if (!event.target.closest("[data-home-camera]") || homeStream) return;
  const placeholder = $(".camera-placeholder", $("#homeCamera"));
  if (placeholder) placeholder.remove();
  homeStream = document.createElement("img");
  homeStream.alt = "Live camera preview";
  homeStream.style.cssText = "width:100%;height:100%;object-fit:contain;position:absolute;inset:0";
  homeStream.src = `/video_feed?mode=detect&t=${Date.now()}`;
  homeStream.onerror = () => {
    homeStream = null;
    $("#homeCamera").innerHTML = '<div class="camera-placeholder"><div class="camera-rings"><i class="bi bi-camera-video"></i></div><b>Camera unavailable</b><span>Check the local device and server logs.</span><button class="button button-outline" data-home-camera>Try again</button></div><div class="camera-overlay"><span><i class="bi bi-record-circle"></i> CAM 01</span><span id="cameraClock">--:--:--</span></div>';
    toast("Camera preview could not start. Verify the camera device and server logs.");
  };
  $("#homeCamera").prepend(homeStream);
});

function setSlot(slot, source, label) {
  const target = $(`#${slot}`);
  target.innerHTML = "";
  const image = document.createElement("img");
  image.src = source;
  image.alt = label;
  target.append(image);
  const badge = document.createElement("span");
  badge.className = "image-label";
  badge.textContent = label;
  target.append(badge);
}

function formatError(error) {
  return error?.message || "The request could not be completed.";
}

async function postForm(url, form) {
  const response = await fetch(url, {method: "POST", body: form});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

function bindImageModule({input, button, endpoint, buildForm, onResult}) {
  const fileInput = $(`#${input}`);
  const runButton = $(`#${button}`);
  fileInput.addEventListener("change", () => {
    files[input] = fileInput.files[0] || null;
    runButton.disabled = !files[input];
  });
  runButton.addEventListener("click", async () => {
    if (!files[input]) return;
    runButton.disabled = true;
    const originalText = runButton.innerHTML;
    runButton.innerHTML = '<i class="bi bi-arrow-repeat"></i> Processing…';
    try {
      const form = new FormData();
      form.append("file", files[input]);
      buildForm?.(form);
      onResult(await postForm(endpoint, form));
      refreshAnalytics();
    } catch (error) {
      toast(formatError(error));
    } finally {
      runButton.disabled = false;
      runButton.innerHTML = originalText;
    }
  });
}

const operation = $("#processingOperation");
const processingRange = $("#processingValue");
operation.addEventListener("change", () => {
  const adjustable = ["brightness", "contrast"].includes(operation.value);
  $("#processingValueWrap").classList.toggle("hidden", !adjustable);
  if (operation.value === "contrast") {
    processingRange.min = "0.1"; processingRange.max = "3"; processingRange.step = "0.1"; processingRange.value = "1.3";
    $("#processingValueLabel").textContent = "Contrast";
  } else {
    processingRange.min = "-100"; processingRange.max = "100"; processingRange.step = "1"; processingRange.value = "25";
    $("#processingValueLabel").textContent = "Brightness";
  }
  $("#processingValueOutput").value = processingRange.value;
});
processingRange.addEventListener("input", () => $("#processingValueOutput").value = processingRange.value);
bindImageModule({
  input:"processingFile", button:"processImageButton", endpoint:"/api/process/image",
  buildForm:form => {
    form.append("operation", operation.value);
    if (["brightness", "contrast"].includes(operation.value)) form.append("value", processingRange.value);
    if (operation.value === "resize") { form.append("width", 640); form.append("height", 480); }
  },
  onResult:data => {
    setSlot("processingOriginal", data.original, "Original");
    setSlot("processingResult", data.histogram || data.result, data.histogram ? "Histogram" : "Processed");
    $("#processingMeta").textContent = data.description;
  }
});
bindImageModule({
  input:"segmentationFile", button:"segmentButton", endpoint:"/api/segment",
  buildForm:form => form.append("technique", $("#segmentationTechnique").value),
  onResult:data => {
    setSlot("segmentationOriginal", data.original, "Original");
    setSlot("segmentationResult", data.result, "Segmentation");
    $("#segmentationMeta").textContent = `${data.description} ${data.count} region(s)/contour(s) identified.`;
  }
});
bindImageModule({
  input:"featuresFile", button:"featuresButton", endpoint:"/api/features",
  onResult:data => {
    setSlot("featuresOriginal", data.original, "Original");
    setSlot("featuresVisualization", data.visualization, "Gradient magnitude");
    setSlot("featuresEdges", data.edges, "Edge map");
    $("#featuresMeta").textContent = `${data.description} Descriptor: ${data.hog_dimensions} HOG values; ${data.edge_pixels.toLocaleString()} edge pixels.`;
    $("#featuresChart").innerHTML = `<img src="${data.chart}" alt="HOG feature descriptor chart">`;
  }
});
bindImageModule({
  input:"facesFile", button:"facesButton", endpoint:"/api/faces",
  onResult:data => {
    setSlot("facesOriginal", data.original, "Original");
    setSlot("facesResult", data.result, "Detected faces");
    $("#facesCount").textContent = `${data.count} face${data.count === 1 ? "" : "s"} detected`;
    $("#facesCount").classList.remove("hidden");
  }
});
bindImageModule({
  input:"objectsFile", button:"objectsButton", endpoint:"/api/objects",
  onResult:data => {
    setSlot("objectsOriginal", data.original, "Original");
    setSlot("objectsResult", data.result, "YOLO detections");
    $("#objectsCount").textContent = `${data.detections.length} object${data.detections.length === 1 ? "" : "s"} detected`;
    $("#objectsCount").classList.remove("hidden");
    $("#detectionsList").innerHTML = data.detections.map(item => `<span class="detection-tag">${escapeHtml(item.label)} · ${(item.confidence * 100).toFixed(0)}%</span>`).join("") || '<span class="result-meta">No objects were detected in this image.</span>';
  }
});
bindImageModule({
  input:"ocrFile", button:"ocrButton", endpoint:"/api/ocr",
  onResult:data => {
    setSlot("ocrOriginal", data.original, "Source image");
    $("#ocrText").textContent = data.text || "No readable text was found.";
    $("#ocrCount").textContent = `${data.count} words`;
    $("#ocrCount").classList.remove("hidden");
  }
});

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}[char]));
}

function bindVideoModule(inputId, buttonId, resultId, metaId, mode) {
  const input = $(`#${inputId}`);
  const button = $(`#${buttonId}`);
  input.addEventListener("change", () => button.disabled = !input.files?.[0]);
  button.addEventListener("click", async () => {
    const file = input.files?.[0];
    if (!file) return;
    button.disabled = true;
    const originalText = button.innerHTML;
    button.innerHTML = '<i class="bi bi-arrow-repeat"></i> Analyzing…';
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("mode", mode);
      const data = await postForm("/api/process/video", form);
      const result = $(`#${resultId}`);
      result.innerHTML = `<video controls src="${data.result}"></video>`;
      $(`#${metaId}`).textContent = mode === "motion"
        ? `Analyzed ${data.frames} frames; motion was present in ${data.motion_frames} frames.`
        : `Analyzed ${data.frames} frames; ${data.detections} object detections${data.truncated ? " (processing capped at 900 frames)" : ""}.`;
      toast("Video analysis complete.", "success");
      refreshAnalytics();
    } catch (error) {
      toast(formatError(error));
    } finally {
      button.disabled = false;
      button.innerHTML = originalText;
    }
  });
}
bindVideoModule("motionFile", "motionButton", "motionResult", "motionMeta", "motion");
bindVideoModule("trackingFile", "trackingButton", "trackingResult", "trackingMeta", "track");

$("#liveStart").addEventListener("click", () => {
  if (liveStream) liveStream.remove();
  const mode = $("#liveMode").value;
  liveStream = document.createElement("img");
  liveStream.alt = "Live camera stream";
  liveStream.src = `/video_feed?mode=${encodeURIComponent(mode)}&t=${Date.now()}`;
  liveStream.onerror = () => {
    $("#liveStatus").innerHTML = '<i class="bi bi-circle-fill"></i> Camera unavailable — check the server terminal';
    $("#liveStop").classList.add("hidden");
    $("#liveStart").classList.remove("hidden");
    liveStream?.remove();
    liveStream = null;
    toast("Camera stream could not start. Verify the camera device and server logs.");
  };
  $("#liveScreen").replaceChildren(liveStream);
  $("#liveStart").classList.add("hidden");
  $("#liveStop").classList.remove("hidden");
  $("#liveStatus").innerHTML = '<i class="bi bi-circle-fill" style="color:#55ddb0"></i> Connecting to camera…';
  liveStream.onload = () => $("#liveStatus").innerHTML = '<i class="bi bi-circle-fill" style="color:#55ddb0"></i> Stream connected';
});
$("#liveStop").addEventListener("click", () => {
  if (liveStream) liveStream.remove();
  liveStream = null;
  $("#liveScreen").innerHTML = '<div class="camera-placeholder"><div class="camera-rings"><i class="bi bi-camera-video"></i></div><b>Feed stopped</b><span>Start the camera feed to resume monitoring.</span></div>';
  $("#liveStop").classList.add("hidden");
  $("#liveStart").classList.remove("hidden");
  $("#liveStatus").innerHTML = '<i class="bi bi-circle-fill"></i> Camera idle';
});

function activityMarkup(event) {
  const icon = pageIcons[event.type] || "bi-activity";
  return `<div class="activity-item"><span class="activity-icon ${event.type}"><i class="bi ${icon}"></i></span><div class="activity-copy"><b>${escapeHtml(event.message)}</b><small>${escapeHtml(event.operation || event.type)}${event.count !== undefined ? ` · ${event.count} detected` : ""}</small></div><span class="activity-time">${escapeHtml(event.time)}</span></div>`;
}
function setStat(name, value) { const element = $(`#stat-${name}`); if (element) element.textContent = Number(value || 0).toLocaleString(); }
async function refreshAnalytics() {
  try {
    const response = await fetch("/api/analytics");
    if (!response.ok) throw new Error(`Analytics request failed (${response.status}).`);
    const data = await response.json();
    const c = data.counters;
    setStat("objects", c.objects_detected); setStat("faces", c.faces_detected);
    setStat("motion", c.motion_events); setStat("text", c.text_detected);
    setStat("videos", c.videos_processed); setStat("images", c.images_processed);
    const numbers = [c.objects_detected, c.faces_detected, c.motion_events, c.text_detected];
    const maximum = Math.max(1, ...numbers);
    $("#chartBars").innerHTML = numbers.map(number => `<div class="bar-column"><div class="bar-fill" style="height:${Math.max(3, number / maximum * 100)}%"></div></div>`).join("");
    $("#chartTotal").textContent = `${numbers.reduce((sum, item) => sum + item, 0).toLocaleString()} total`;
    const latest = data.events.length ? data.events.map(activityMarkup).join("") : '<div class="empty-state"><i class="bi bi-activity"></i><span>No activity yet</span><small>Run a vision module to see events here.</small></div>';
    $("#activityList").innerHTML = latest;
    $("#analyticsList").innerHTML = latest;
    $("#cameraStatus").textContent = data.ready.camera ? "Connected" : "Not connected";
    $("#cameraStatus").classList.toggle("ready", data.ready.camera);
    $("#yoloStatus").textContent = data.ready.yolo ? "Loaded" : "Ready on demand";
  } catch (error) {
    console.error(error);
  }
}
async function refreshHistory() {
  const type = $("#historyType")?.value || "";
  const date = $("#historyDate")?.value || "";
  const parameters = new URLSearchParams();
  if (type) parameters.set("type", type);
  if (date) parameters.set("date", date);
  try {
    const response = await fetch(`/api/history?${parameters}`);
    const data = await response.json();
    $("#historyTable").innerHTML = data.events.length
      ? data.events.map(row => `
        <tr>
          <td>#${row.id}</td>
          <td>${escapeHtml(row.timestamp)}</td>
          <td>${escapeHtml(row.event_type)}</td>
          <td>${escapeHtml(row.source || "local")}</td>
          <td>${escapeHtml(row.alert_message || "-")}</td>
          <td><button class="more-button delete-history" data-history-id="${row.id}" title="Delete record"><i class="bi bi-trash"></i></button></td>
        </tr>`).join("")
      : '<tr><td colspan="6" class="empty-table">No matching records.</td></tr>';
  } catch (error) {
    toast(formatError(error));
  }
}

async function refreshAlerts() {
  try {
    const response = await fetch("/api/alerts");
    const data = await response.json();
    $("#alertsList").innerHTML = data.alerts.length
      ? data.alerts.map(alert => `
        <div class="activity-item">
          <span class="activity-icon motion"><i class="bi bi-bell"></i></span>
          <div class="activity-copy"><b>${escapeHtml(alert.description)}</b><small>${escapeHtml(alert.severity)} · ${escapeHtml(alert.alert_type)} · ${escapeHtml(alert.timestamp)}</small></div>
          ${alert.acknowledged ? '<span class="count-pill">Acknowledged</span>' : `<button class="button button-outline acknowledge-alert" data-alert-id="${alert.id}">Acknowledge</button>`}
        </div>`).join("")
      : '<div class="empty-state"><i class="bi bi-bell-slash"></i><span>No alerts recorded</span><small>Alerts appear only after configured detection rules match.</small></div>';
  } catch (error) {
    toast(formatError(error));
  }
}

$("#historyRefresh")?.addEventListener("click", refreshHistory);
$("#historyTable")?.addEventListener("click", async event => {
  const button = event.target.closest("[data-history-id]");
  if (!button) return;
  await fetch(`/api/history/${button.dataset.historyId}`, {method: "DELETE"});
  refreshHistory();
});
$("#alertsRefresh")?.addEventListener("click", refreshAlerts);
$("#alertsList")?.addEventListener("click", async event => {
  const button = event.target.closest("[data-alert-id]");
  if (!button) return;
  await fetch(`/api/alerts/${button.dataset.alertId}/acknowledge`, {method: "POST"});
  refreshAlerts();
});

const availableClasses = ["person", "backpack", "suitcase", "bicycle", "car", "motorcycle"];
async function loadSettings() {
  try {
    const response = await fetch("/api/settings");
    const data = await response.json();
    $("#settingsConfidence").value = data.confidence;
    $("#settingsConfidenceValue").value = `${Math.round(data.confidence * 100)}%`;
    $("#settingsCamera").value = data.camera_index;
    $("#settingsAlertEnabled").checked = data.alert_enabled;
    $("#zoneX").value = data.restricted_zone.x;
    $("#zoneY").value = data.restricted_zone.y;
    $("#zoneWidth").value = data.restricted_zone.width;
    $("#zoneHeight").value = data.restricted_zone.height;
    $("#settingsClasses").innerHTML = availableClasses.map(name => `
      <label><input type="checkbox" value="${name}" ${data.selected_classes.includes(name) ? "checked" : ""}> ${name}</label>
    `).join("");
  } catch (error) {
    toast(formatError(error));
  }
}
$("#settingsConfidence")?.addEventListener("input", event => {
  $("#settingsConfidenceValue").value = `${Math.round(event.target.value * 100)}%`;
});
$("#settingsSave")?.addEventListener("click", async () => {
  const settings = {
    confidence: Number($("#settingsConfidence").value),
    camera_index: Number($("#settingsCamera").value),
    selected_classes: $$("input:checked", $("#settingsClasses")).map(input => input.value),
    restricted_zone: {
      x: Number($("#zoneX").value),
      y: Number($("#zoneY").value),
      width: Number($("#zoneWidth").value),
      height: Number($("#zoneHeight").value),
    },
    alert_enabled: $("#settingsAlertEnabled").checked,
  };
  try {
    const response = await fetch("/api/settings", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(settings),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not save settings.");
    toast("Settings saved.", "success");
  } catch (error) {
    toast(formatError(error));
  }
});
setInterval(() => $("#cameraClock").textContent = new Date().toLocaleTimeString("en", {hour12:false}), 1000);
setInterval(refreshAnalytics, 5000);
refreshAnalytics();
