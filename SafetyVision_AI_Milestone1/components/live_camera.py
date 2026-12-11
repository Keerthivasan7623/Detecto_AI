"""
Detecto AI - Laptop & Multi-Environment Live Camera Support.
Provides both:
1. Browser-native live webcam streaming via Web API (getUserMedia + st.components.v2),
   compatible with local laptops, Docker containers, and Railway HTTPS deployments.
2. Hardened local OpenCV webcam capture (cv2.VideoCapture) with Windows DirectShow/Auto
   backend fallback, multi-device index auto-detection, warmup reads, and frame buffering fixes.
"""

from __future__ import annotations

import base64
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

LAPTOP_BROWSER_CAM_OPTION = "💻 Laptop Built-in Camera (Browser Live)"
LAPTOP_OPENCV_CAM_OPTION = "💻 Laptop Built-in Camera (Local Direct)"
CUSTOM_RTSP_OPTION = "Custom RTSP / IP Feed"

_BROWSER_CAM_HTML = """
<div class="sv-bcam-shell">
    <div class="sv-bcam-bar">
        <div class="sv-bcam-status">
            <span class="sv-bcam-dot" id="sv-bcam-dot"></span>
            <span id="sv-bcam-label">Initializing Laptop Camera...</span>
        </div>
        <div class="sv-bcam-controls">
            <select id="sv-bcam-select" class="sv-bcam-select" title="Select Camera Device"></select>
            <label class="sv-bcam-mirror">
                <input type="checkbox" id="sv-bcam-mirror" checked />
                <span>Mirror</span>
            </label>
        </div>
    </div>
    <div class="sv-bcam-stage">
        <video id="sv-bcam-video" autoplay playsinline muted></video>
        <div id="sv-bcam-msg" class="sv-bcam-msg" style="display:none;"></div>
    </div>
</div>
"""

_BROWSER_CAM_CSS = """
.sv-bcam-shell {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    overflow: hidden;
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F8FAFC;
}
.sv-bcam-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding: 0.55rem 0.85rem;
    background: #1E293B;
    border-bottom: 1px solid #334155;
    font-size: 0.78rem;
}
.sv-bcam-status {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-weight: 600;
}
.sv-bcam-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #94A3B8;
    display: inline-block;
}
.sv-bcam-dot.live {
    background: #EF4444;
    box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.25);
}
.sv-bcam-dot.error {
    background: #F59E0B;
}
.sv-bcam-controls {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
}
.sv-bcam-select {
    background: #0F172A;
    color: #E2E8F0;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 0.22rem 0.45rem;
    font-size: 0.74rem;
    max-width: 210px;
}
.sv-bcam-mirror {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    cursor: pointer;
    font-size: 0.74rem;
    color: #CBD5E1;
}
.sv-bcam-stage {
    position: relative;
    width: 100%;
    background: #020617;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 220px;
    max-height: 360px;
}
#sv-bcam-video {
    width: 100%;
    max-height: 360px;
    object-fit: contain;
    display: block;
    background: #020617;
}
.sv-bcam-msg {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 1.25rem;
    background: rgba(15, 23, 42, 0.92);
    color: #FDE68A;
    font-size: 0.85rem;
    line-height: 1.45;
}
"""

_BROWSER_CAM_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    const video = parentElement.querySelector('#sv-bcam-video');
    const dot = parentElement.querySelector('#sv-bcam-dot');
    const label = parentElement.querySelector('#sv-bcam-label');
    const msgBox = parentElement.querySelector('#sv-bcam-msg');
    const selectEl = parentElement.querySelector('#sv-bcam-select');
    const mirrorEl = parentElement.querySelector('#sv-bcam-mirror');

    const STATE_KEY = '__detectoBrowserCamState';
    if (!window[STATE_KEY]) {
        window[STATE_KEY] = {
            stream: null,
            deviceId: '',
            timerId: null,
            cleanupTimerId: null,
            canvas: document.createElement('canvas'),
            mirror: true,
            busy: false,
            awaitingReply: false,
            lastPushAt: 0,
            lastSeq: -1,
            lastError: ''
        };
    }
    const state = window[STATE_KEY];

    const currentSeq = Number((data && data.seq) || 0);
    if (currentSeq !== state.lastSeq) {
        state.lastSeq = currentSeq;
        state.awaitingReply = false;
    }

    if (state.cleanupTimerId) {
        clearTimeout(state.cleanupTimerId);
        state.cleanupTimerId = null;
    }

    const applyMirror = () => {
        if (video) {
            video.style.transform = state.mirror ? 'scaleX(-1)' : 'none';
        }
    };

    if (mirrorEl) {
        mirrorEl.checked = Boolean(state.mirror);
        mirrorEl.onchange = () => {
            state.mirror = Boolean(mirrorEl.checked);
            applyMirror();
        };
    }
    applyMirror();

    const showMsg = (text) => {
        if (!msgBox) return;
        msgBox.textContent = text;
        msgBox.style.display = 'flex';
    };

    const hideMsg = () => {
        if (!msgBox) return;
        msgBox.style.display = 'none';
    };

    const stopTracks = () => {
        if (state.timerId) {
            clearInterval(state.timerId);
            state.timerId = null;
        }
        if (state.stream) {
            state.stream.getTracks().forEach((t) => {
                try { t.stop(); } catch (_) {}
            });
            state.stream = null;
        }
        if (video) {
            video.srcObject = null;
        }
    };

    const populateDevices = async () => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !selectEl) return;
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const cams = devices.filter((d) => d.kind === 'videoinput');
            const prevVal = state.deviceId || selectEl.value;
            selectEl.innerHTML = '';
            cams.forEach((cam, idx) => {
                const opt = document.createElement('option');
                opt.value = cam.deviceId || '';
                opt.textContent = cam.label || `Laptop Camera ${idx + 1}`;
                if (cam.deviceId && cam.deviceId === prevVal) {
                    opt.selected = true;
                }
                selectEl.appendChild(opt);
            });
            if (cams.length === 0) {
                const opt = document.createElement('option');
                opt.value = '';
                opt.textContent = 'No camera detected';
                selectEl.appendChild(opt);
            }
        } catch (_) {}
    };

    const attachVideo = async (stream) => {
        if (!video || !stream) return;
        if (video.srcObject !== stream) {
            video.srcObject = stream;
        }
        try {
            await video.play();
        } catch (_) {}
        const track = stream.getVideoTracks()[0];
        const settings = track && track.getSettings ? track.getSettings() : {};
        const dims = settings.width && settings.height ? ` (${settings.width}×${settings.height})` : '';
        if (dot) dot.className = 'sv-bcam-dot live';
        if (label) label.textContent = `LIVE LAPTOP CAMERA${dims}`;
        hideMsg();
    };

    const startCamera = async (requestedDeviceId) => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            if (dot) dot.className = 'sv-bcam-dot error';
            if (label) label.textContent = 'Browser Camera API Blocked';
            showMsg('Browser camera access requires HTTPS or localhost. Allow camera access or use the Single-Snapshot Fallback below.');
            return;
        }

        if (state.stream && state.stream.active && (!requestedDeviceId || requestedDeviceId === state.deviceId)) {
            await attachVideo(state.stream);
            return;
        }

        stopTracks();

        const videoConstraint = requestedDeviceId
            ? { deviceId: { exact: requestedDeviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
            : { width: { ideal: 640 }, height: { ideal: 480 } };

        try {
            if (label) label.textContent = 'Requesting Laptop Camera...';
            let stream;
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
            } catch (constraintErr) {
                if (requestedDeviceId && (constraintErr.name === 'OverconstrainedError' || constraintErr.name === 'NotFoundError')) {
                    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
                } else {
                    throw constraintErr;
                }
            }
            state.stream = stream;
            const track = stream.getVideoTracks()[0];
            const settings = track && track.getSettings ? track.getSettings() : {};
            state.deviceId = settings.deviceId || requestedDeviceId || '';
            await attachVideo(stream);
            await populateDevices();
        } catch (err) {
            if (dot) dot.className = 'sv-bcam-dot error';
            const name = err && err.name ? err.name : 'CameraError';
            if (label) label.textContent = `Camera Unavailable (${name})`;
            if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
                showMsg('Camera permission was denied. Click the camera/lock icon in your browser address bar to allow access, then re-toggle Live Monitoring.');
            } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
                showMsg('No built-in webcam detected by the browser. Check Windows Camera Privacy settings or use another source.');
            } else if (name === 'NotReadableError' || name === 'TrackStartError') {
                showMsg('Laptop webcam is currently in use by another app (e.g., Zoom, Teams, Camera app, or Local Direct mode). Close other apps and retry.');
            } else {
                showMsg(`Could not start laptop camera: ${err && err.message ? err.message : name}`);
            }
        }
    };

    if (selectEl) {
        selectEl.onchange = () => {
            const newId = selectEl.value;
            if (newId && newId !== state.deviceId && data && data.enabled) {
                startCamera(newId);
            }
        };
    }

    const enabled = Boolean(data && data.enabled);
    const analysisFps = Number((data && data.analysis_fps) || 2.0);
    const intervalMs = Math.max(400, Math.round(1000 / Math.max(0.5, Math.min(5.0, analysisFps))));

    if (!enabled) {
        stopTracks();
        if (dot) dot.className = 'sv-bcam-dot';
        if (label) label.textContent = 'Laptop Camera Standby';
        showMsg("Toggle 'Enable Continuous Live Monitoring' above to activate your laptop's built-in camera.");
        return () => {};
    }

    startCamera(state.deviceId);

    if (state.timerId) {
        clearInterval(state.timerId);
        state.timerId = null;
    }

    state.timerId = setInterval(() => {
        if (!enabled || state.busy || !video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
            return;
        }
        const now = Date.now();
        if (state.awaitingReply && (now - state.lastPushAt) < 3000) {
            return;
        }
        state.busy = true;
        try {
            const targetW = Math.min(640, video.videoWidth);
            const scale = targetW / video.videoWidth;
            const targetH = Math.max(1, Math.round(video.videoHeight * scale));
            const canvas = state.canvas;
            canvas.width = targetW;
            canvas.height = targetH;
            const ctx = canvas.getContext('2d');
            if (ctx) {
                ctx.save();
                if (state.mirror) {
                    ctx.translate(targetW, 0);
                    ctx.scale(-1, 1);
                }
                ctx.drawImage(video, 0, 0, targetW, targetH);
                ctx.restore();
                const dataUrl = canvas.toDataURL('image/jpeg', 0.72);
                state.awaitingReply = true;
                state.lastPushAt = now;
                setTriggerValue('frame_b64', dataUrl);
            }
        } catch (_) {
        } finally {
            setTimeout(() => { state.busy = false; }, 120);
        }
    }, intervalMs);

    return () => {
        if (state.timerId) {
            clearInterval(state.timerId);
            state.timerId = null;
        }
        // Grace delay prevents hardware camera flicker during Streamlit fragment reruns
        state.cleanupTimerId = setTimeout(() => {
            stopTracks();
        }, 1500);
    };
}
"""

_BROWSER_CAMERA_COMPONENT = None


def get_browser_camera_component():
    """Returns the singleton st.components.v2 browser webcam component if available."""
    global _BROWSER_CAMERA_COMPONENT
    if _BROWSER_CAMERA_COMPONENT is None and hasattr(st, "components") and hasattr(st.components, "v2"):
        _BROWSER_CAMERA_COMPONENT = st.components.v2.component(
            "sv_laptop_browser_cam",
            html=_BROWSER_CAM_HTML,
            css=_BROWSER_CAM_CSS,
            js=_BROWSER_CAM_JS,
        )
    return _BROWSER_CAMERA_COMPONENT


def decode_base64_frame(frame_b64: Optional[str]) -> Optional[np.ndarray]:
    """Decodes a base64 JPEG/PNG string or data URL into an OpenCV BGR image."""
    if not frame_b64 or not isinstance(frame_b64, str):
        return None
    try:
        payload = frame_b64.split(",", 1)[1] if "," in frame_b64 else frame_b64
        raw_bytes = base64.b64decode(payload, validate=False)
        if not raw_bytes:
            return None
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return None
        return frame
    except Exception:
        return None


def resolve_camera_zone(
    sel_cam_name: str,
    cams: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    override_zone_id: Optional[int] = None,
) -> Tuple[str, str, str]:
    """
    Resolves (camera_id_label, zone_name, zone_code) safely for any selected camera stream,
    preventing undefined zone metadata during live event logging.
    """
    if override_zone_id is not None:
        for z in zones:
            if z.get("id") == override_zone_id:
                cam_id = "CAM-LAPTOP" if "Laptop" in sel_cam_name else sel_cam_name.split()[0]
                return cam_id, z.get("name") or "General Plant Area", z.get("code") or "Z-GEN"

    for c in cams:
        expected_label = f"{c.get('name')} ({str(c.get('feed_type', '')).upper()})"
        if expected_label == sel_cam_name:
            cam_id = str(c.get("name", "CAM-01")).split(":")[0].strip()
            return (
                cam_id,
                c.get("zone_name") or "General Plant Area",
                c.get("zone_code") or "Z-GEN",
            )

    if "Laptop" in sel_cam_name:
        if zones:
            first_zone = zones[0]
            return "CAM-LAPTOP", first_zone.get("name") or "Laptop Camera Zone", first_zone.get("code") or "Z-01"
        return "CAM-LAPTOP", "Laptop Camera Zone", "Z-CAM"

    return sel_cam_name.split()[0] if sel_cam_name else "CAM-GEN", "General Plant Area", "Z-GEN"


def _candidate_backends() -> List[Tuple[Optional[int], str]]:
    """Returns ordered OpenCV VideoCapture backends suitable for the current OS."""
    if sys.platform.startswith("win"):
        backends: List[Tuple[Optional[int], str]] = []
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append((cv2.CAP_DSHOW, "DirectShow"))
        backends.append((getattr(cv2, "CAP_ANY", None), "Default"))
        if hasattr(cv2, "CAP_MSMF"):
            backends.append((cv2.CAP_MSMF, "Media Foundation"))
        return backends

    backends = [(getattr(cv2, "CAP_ANY", None), "Default")]
    if hasattr(cv2, "CAP_V4L2"):
        backends.append((cv2.CAP_V4L2, "V4L2"))
    return backends


def open_local_webcam(
    device_index: Optional[int] = None,
    width: int = 1280,
    height: int = 720,
    warmup_reads: int = 5,
) -> Tuple[Optional[Any], Optional[int], str]:
    """
    Opens a laptop/local webcam cleanly with backend fallback, low-latency buffering,
    and warmup frame verification. Returns (cap, opened_index, status_message).
    """
    indices = [int(device_index)] if device_index is not None else [0, 1, 2]
    backends = _candidate_backends()

    # Try fast backends (DirectShow / Default) across indices before slower fallbacks (MSMF)
    fast_backends = [b for b in backends if b[1] != "Media Foundation"]
    slow_backends = [b for b in backends if b[1] == "Media Foundation"]

    probe_plan: List[Tuple[int, Optional[int], str]] = []
    for backend, bname in fast_backends:
        for idx in indices:
            probe_plan.append((idx, backend, bname))
    for backend, bname in slow_backends:
        for idx in indices[:2]:
            probe_plan.append((idx, backend, bname))

    for attempt_round in range(2):
        for idx, backend, bname in probe_plan:
            cap = None
            try:
                cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
                if not cap or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    continue

                try:
                    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if hasattr(cv2, "CAP_PROP_FRAME_WIDTH"):
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    if hasattr(cv2, "CAP_PROP_FRAME_HEIGHT"):
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                except Exception:
                    pass

                got_valid_frame = False
                for _ in range(max(1, warmup_reads)):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        got_valid_frame = True
                        break
                    time.sleep(0.04)

                if got_valid_frame:
                    return cap, idx, f"Connected to Camera {idx} via {bname}"

                cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        # Brief pause before second round in case a prior Streamlit rerun just released the device
        if attempt_round == 0:
            time.sleep(0.25)

    return (
        None,
        None,
        "Local webcam could not be opened. Check Windows Camera Privacy permissions, close other video apps, "
        "or switch to 'Laptop Built-in Camera (Browser Live)'.",
    )


def open_rtsp_or_url_stream(stream_url: str) -> Tuple[Optional[Any], str]:
    """Opens a custom RTSP or HTTP video stream safely."""
    url = (stream_url or "").strip()
    if not url:
        return None, "Enter a valid RTSP or HTTP camera stream URL."
    try:
        cap = cv2.VideoCapture(url)
        if not cap or not cap.isOpened():
            if cap is not None:
                cap.release()
            return None, f"Could not connect to stream URL: {url}"
        try:
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            cap.release()
            return None, f"Connected to {url}, but no video frames were received."
        return cap, f"Connected to {url}"
    except Exception as exc:
        return None, f"Error connecting to stream URL: {exc}"
