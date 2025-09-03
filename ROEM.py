# ---------------- Ultimate.py — Part 1/2 ----------------
"""
Ultimate.py — Part 1/2
Imports, utilities, and AccurateProctor (gaze/headpose/audio/evidence).
Paste Part 2/2 after this to form the complete file.
"""

import os
import sys
import time
import math
import json
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List, Callable, Dict

# GUI: customtkinter fallback to tkinter
try:
    import customtkinter as ctk
    from tkinter import messagebox
    GUI_LIB = "ctk"
except Exception:
    import tkinter as tk
    from tkinter import ttk, messagebox
    try:
        from tkinter import scrolledtext
    except Exception:
        scrolledtext = None
    GUI_LIB = "tk"

# Imaging
try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False
    Image = None
    ImageTk = None

# CV/ML
try:
    import cv2
    import mediapipe as mp
    import numpy as np
    CV_AVAILABLE = True
except Exception:
    CV_AVAILABLE = False

# Audio
try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except Exception:
    AUDIO_AVAILABLE = False
    sd = None

# Process monitor
try:
    import psutil
    PSUTIL_AVAILABLE = True
except Exception:
    PSUTIL_AVAILABLE = False
    psutil = None

# ---------------- Utilities ----------------
def now_ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def now_str():
    return datetime.now().strftime("%H:%M:%S")

def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)

def exp_avg(prev, new, alpha=0.2):
    return alpha * new + (1 - alpha) * (prev if prev is not None else new)

@dataclass
class Threat:
    timestamp: str
    kind: str
    description: str
    evidence_path: Optional[str] = None

@dataclass
class SessionSummary:
    session_id: str
    candidate: str
    position: str
    start_time: str
    end_time: Optional[str] = None
    threats: List[Dict] = None

# ---------------- Default AI DB and safe procs ----------------
DEFAULT_AI_TOOLS_DB = {
    'cluely', 'chatgpt', 'claude', 'copilot', 'bard', 'perplexity', 'jasper',
    'writesonic', 'copy.ai', 'grammarly', 'quillbot', 'openai', 'anthropic',
    'gpt', 'llama', 'agent', 'assistant'
}

DEFAULT_SAFE_PROCS = {
    'svchost.exe', 'explorer.exe', 'runtimebroker.exe', 'system', 'services.exe',
    'lsass.exe', 'csrss.exe', 'wininit.exe', 'smss.exe', 'dwm.exe', 'spoolsv.exe',
    'taskhostw.exe', 'taskeng.exe', 'conhost.exe', 'sihost.exe', 'msedge.exe',
    'chrome.exe', 'firefox.exe'
}

# ---------------- AccurateProctor (improved) ----------------
class AccurateProctor:
    """
    AccurateProctor: iris-based gaze + head-pose + audio monitoring.
    - Calibration: mean + std for pupil centers and neutral head yaw/pitch
    - Head-turn uses calibrated neutral to avoid drift false positives
    - Gaze detection uses std-based tolerance
    - Audio meter callback emits dB to UI and uses user-settable dB threshold
    - Evidence frames saved on warnings/elimination
    """

    # Tunables
    CALIBRATE_SECONDS = 4.5
    FPS_TARGET = 20.0

    # Hysteresis durations (seconds)
    SUSTAIN_LOOKAWAY_S = 2.0
    SUSTAIN_HEADTURN_S = 2.0
    SUSTAIN_NOFACE_S = 1.2
    SUSTAIN_MULTIFACE_S = 1.2
    SUSTAIN_MOUTH_S = 3.0
    SUSTAIN_NOISE_S = 2.2

    # thresholds (adjusted)
    MAX_WARNINGS = 6
    MAX_NOISE_WARNINGS = 4
    YAW_THRESHOLD_DEG = 45.0    # increased to reduce false positives
    PITCH_THRESHOLD_DEG = 40.0
    BASE_GAZE_TOL = 0.12
    MOUTH_OPEN_TOL = 0.055
    BLINK_EAR_TOL = 0.18

    WARNING_COOLDOWN = 6.0

    SAMPLE_RATE = 16000
    NOISE_RMS_MULT = 2.6

    def __init__(self,
                 on_event: Callable[[str,str,Optional[str]], None],
                 on_frame: Callable[[object], None],
                 on_audio_meter: Callable[[float], None],
                 evidence_dir: str = "evidence",
                 enable_audio: bool = True,
                 ai_tools_db: Optional[set] = None):
        """
        on_event(msg, kind, evidence_path) -> called for warnings/info
        on_frame(photoimage) -> called to push UI frame
        on_audio_meter(db_value) -> called to update audio meter (db)
        """
        self.on_event = on_event
        self.on_frame = on_frame
        self.on_audio_meter = on_audio_meter
        self.evidence_dir = evidence_dir
        safe_mkdir(self.evidence_dir)

        self.enable_audio = enable_audio and AUDIO_AVAILABLE
        self.ai_tools_db = set(ai_tools_db) if ai_tools_db else set(DEFAULT_AI_TOOLS_DB)

        # runtime / resources
        self.running = False
        self.cap = None
        self.face_mesh = None
        self.thread = None
        self.audio_stream = None

        # calibration & smoothing
        self.calib_until = 0.0
        self.calib_samples = []
        self.calibrated = False
        # calib_neutral structure: L_mean, R_mean, L_std, R_std, yaw, pitch
        self.calib_neutral = None
        self.ema_left = None
        self.ema_right = None
        self.ema_yaw = None
        self.ema_pitch = None

        # counters (seconds)
        self.lookaway_sec = 0.0
        self.headturn_sec = 0.0
        self.noface_sec = 0.0
        self.multiface_sec = 0.0
        self.mouth_sec = 0.0
        self.noise_over_sec = 0.0

        # warnings & cooldowns
        self.warnings_video = 0
        self.warnings_noise = 0
        self.last_warn_ts = {k:0.0 for k in ['lookaway','headturn','noface','multiface','mouth','noise']}

        # elimination
        self.eliminated = False
        self.elim_reason = ""

        # frame push throttling
        self._last_frame_push = 0.0
        self.push_fps = 20.0

        # audio baseline & thresholds
        self.noise_baseline = 0.02
        self.noise_threshold = 0.06

        # user-settable threshold for dB (UI can set this)
        self.user_db_threshold_db = -40.0  # default -40 dB

        # mediapipe indices
        self.L_EYE_IDXS = [33,160,158,133,153,144]
        self.R_EYE_IDXS = [362,385,387,263,373,380]
        self.L_IRIS = list(range(468,473))
        self.R_IRIS = list(range(473,478))
        self.POSE_IDXS = [1,152,33,263,61,291]

        # notify about missing libraries
        if not CV_AVAILABLE:
            self.on_event("[Init] OpenCV/MediaPipe/numpy not installed.", "info", None)
        if not PIL_AVAILABLE:
            self.on_event("[Init] Pillow not installed; video preview disabled.", "info", None)
        if self.enable_audio and not AUDIO_AVAILABLE:
            self.on_event("[Init] sounddevice not installed; audio disabled.", "info", None)

    # ---------------- Audio ----------------
    def _audio_calibrate(self):
        if not self.enable_audio:
            return
        try:
            self.on_event("[Audio] Calibrating baseline (1.5s)...", "info", None)
            audio = sd.rec(int(1.5 * self.SAMPLE_RATE), samplerate=self.SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()
            rms = float(np.sqrt(np.mean(np.square(audio))))
            self.noise_baseline = max(0.005, rms)
            self.noise_threshold = self.noise_baseline * self.NOISE_RMS_MULT
            self.on_event(f"[Audio] baseline={self.noise_baseline:.4f}, threshold={self.noise_threshold:.4f}", "info", None)
        except Exception as e:
            self.on_event(f"[Audio] calibration failed: {e}", "error", None)
            self.enable_audio = False

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.enable_audio or self.eliminated or not self.running:
            return
        try:
            rms = float(np.sqrt(np.mean(np.square(indata))))
        except Exception:
            return
        # compute approximate dBFS for UI (not absolute)
        if rms <= 1e-9:
            db = -120.0
        else:
            db = 20.0 * math.log10(rms + 1e-12)
        meter = max(-80.0, min(0.0, db))
        if self.on_audio_meter:
            try:
                self.on_audio_meter(meter)
            except Exception:
                pass
        # Compare against user-set dB threshold
        if db >= self.user_db_threshold_db:
            self.noise_over_sec += frames / float(self.SAMPLE_RATE)
        else:
            self.noise_over_sec = max(0.0, self.noise_over_sec - frames / float(self.SAMPLE_RATE) * 1.5)
        now = time.time()
        if (self.noise_over_sec >= self.SUSTAIN_NOISE_S and
            now - self.last_warn_ts['noise'] >= self.WARNING_COOLDOWN and
            self.warnings_noise < self.MAX_NOISE_WARNINGS):
            self.warnings_noise += 1
            self.last_warn_ts['noise'] = now
            ev = self._save_evidence_frame("noise")
            self.on_event(f"Sustained background noise ({self.warnings_noise}/{self.MAX_NOISE_WARNINGS})", "noise", ev)
            self._check_elim("Excessive background noise")

    # ---------------- Pose utils ----------------
    @staticmethod
    def _solve_head_pose(image_w, image_h, landmarks):
        try:
            pts_2d = []
            for idx in [1,152,33,263,61,291]:
                lm = landmarks[idx]
                pts_2d.append((lm.x * image_w, lm.y * image_h))
            pts_2d = np.array(pts_2d, dtype=np.float64)
            pts_3d = np.array([
                [0.0,0.0,0.0],
                [0.0,-63.6,-12.5],
                [-43.3,32.7,-26.0],
                [43.3,32.7,-26.0],
                [-28.9,-28.9,-24.1],
                [28.9,-28.9,-24.1]
            ], dtype=np.float64)
            focal = image_w
            center = (image_w/2.0, image_h/2.0)
            cam = np.array([[focal,0,center[0]],[0,focal,center[1]],[0,0,1]], dtype=np.float64)
            dist = np.zeros((4,1))
            ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                return None
            rmat, _ = cv2.Rodrigues(rvec)
            sy = math.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
            singular = sy < 1e-6
            if not singular:
                x = math.degrees(math.atan2(rmat[2,1], rmat[2,2]))  # pitch
                y = math.degrees(math.atan2(-rmat[2,0], sy))       # yaw
                z = math.degrees(math.atan2(rmat[1,0], rmat[0,0]))  # roll
            else:
                x = math.degrees(math.atan2(-rmat[1,2], rmat[1,1]))
                y = math.degrees(math.atan2(-rmat[2,0], sy))
                z = 0.0
            return (x,y,z)
        except Exception:
            return None

    @staticmethod
    def _box_from_points(points):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def _norm_in_box(px, py, box):
        x0,y0,x1,y1 = box
        nx = (px - x0) / max(1e-6, x1 - x0)
        ny = (py - y0) / max(1e-6, y1 - y0)
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))

    @staticmethod
    def _ear(pts):
        def d(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])
        v1 = d(pts[1], pts[5])
        v2 = d(pts[2], pts[4])
        h = d(pts[0], pts[3])
        if h < 1e-6: return 0.3
        return (v1 + v2) / (2.0 * h)

    # ---------------- Evidence ----------------
    def _save_evidence_frame(self, tag="warning"):
        if not CV_AVAILABLE or not self.cap:
            return None
        try:
            ok, frame = self.cap.read()
            if not ok:
                return None
            fname = os.path.join(self.evidence_dir, f"evidence_{tag}_{now_ts()}.png")
            cv2.imwrite(fname, frame)
            return fname
        except Exception:
            return None

    def _check_elim(self, reason):
        if self.eliminated:
            return
        if self.warnings_video >= self.MAX_WARNINGS or self.warnings_noise >= self.MAX_NOISE_WARNINGS:
            self.eliminated = True
            self.elim_reason = reason
            ev = self._save_evidence_frame("elimination")
            self.on_event(f"[ELIMINATED] {reason}", "elimination", ev)

    # ---------------- Start/Stop ----------------
    def start(self, cam_index=0):
        if not CV_AVAILABLE:
            self.on_event("[Error] OpenCV/MediaPipe not available.", "error", None)
            return False
        try:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=3, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW if os.name == 'nt' else 0)
            if not self.cap.isOpened():
                self.on_event("[Error] Could not open webcam", "error", None)
                return False
            if self.enable_audio:
                self._audio_calibrate()
                try:
                    self.audio_stream = sd.InputStream(samplerate=self.SAMPLE_RATE, channels=1, callback=self._audio_callback)
                    self.audio_stream.start()
                except Exception as e:
                    self.on_event(f"[Audio] Input stream failed: {e}", "error", None)
                    self.enable_audio = False
            self.calib_until = time.time() + self.CALIBRATE_SECONDS
            self.calib_samples.clear()
            self.calibrated = False
            self.on_event(f"[Calib] Please look at the screen naturally for {self.CALIBRATE_SECONDS:.1f}s", "info", None)
            self.warnings_video = 0
            self.warnings_noise = 0
            self.last_warn_ts = {k:0.0 for k in self.last_warn_ts}
            self.eliminated = False
            self.elim_reason = ""
            self.running = True
            self.thread = threading.Thread(target=self._main_loop, daemon=True)
            self.thread.start()
            return True
        except Exception as e:
            self.on_event(f"[Start] failed: {e}", "error", None)
            return False

    def stop(self):
        self.running = False
        try:
            if self.audio_stream:
                self.audio_stream.stop()
                self.audio_stream.close()
        except Exception:
            pass
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        try:
            if self.face_mesh:
                self.face_mesh.close()
        except Exception:
            pass

    # ---------------- Main Loop ----------------
    def _main_loop(self):
        frame_interval = 1.0 / float(self.FPS_TARGET)
        prev_t = time.time()
        while self.running:
            t0 = time.time()
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.03)
                continue
            h, w = frame.shape[:2]
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = None
            try:
                results = self.face_mesh.process(img_rgb)
            except Exception as e:
                self.on_event(f"[MP] face mesh error: {e}", "error", None)
                results = None

            multiface = results.multi_face_landmarks if (results and results.multi_face_landmarks) else []
            multiface_count = len(multiface)
            primary = None
            if multiface_count >= 1:
                if multiface_count == 1:
                    primary = multiface[0]
                else:
                    areas = []
                    for f in multiface:
                        xs = [lm.x for lm in f.landmark]
                        ys = [lm.y for lm in f.landmark]
                        areas.append((max(xs)-min(xs))*(max(ys)-min(ys)))
                    primary = multiface[int(np.argmax(areas))]

            face_present = primary is not None
            dt = max(0.0, t0 - prev_t)

            if not face_present:
                self.noface_sec += dt
                self.lookaway_sec = max(0.0, self.lookaway_sec - dt)
                self.headturn_sec = max(0.0, self.headturn_sec - dt)
                self.mouth_sec = max(0.0, self.mouth_sec - dt)
                self.multiface_sec = max(0.0, self.multiface_sec - dt)
            else:
                # head pose (yaw/pitch)
                hp = self._solve_head_pose(w, h, primary.landmark)
                if hp is not None:
                    pitch, yaw, roll = hp
                    self.ema_yaw = exp_avg(self.ema_yaw, yaw, 0.12)
                    self.ema_pitch = exp_avg(self.ema_pitch, pitch, 0.12)
                    yaw_val = self.ema_yaw
                    pitch_val = self.ema_pitch
                else:
                    yaw_val = 0.0; pitch_val = 0.0

                # iris centers
                Li_pts = [(primary.landmark[i].x * w, primary.landmark[i].y * h) for i in self.L_IRIS]
                Ri_pts = [(primary.landmark[i].x * w, primary.landmark[i].y * h) for i in self.R_IRIS]
                Li_center = (np.mean([p[0] for p in Li_pts]), np.mean([p[1] for p in Li_pts]))
                Ri_center = (np.mean([p[0] for p in Ri_pts]), np.mean([p[1] for p in Ri_pts]))

                # eye boxes
                Lbox_pts = [(primary.landmark[i].x * w, primary.landmark[i].y * h) for i in self.L_EYE_IDXS]
                Rbox_pts = [(primary.landmark[i].x * w, primary.landmark[i].y * h) for i in self.R_EYE_IDXS]
                Lbox = self._box_from_points(Lbox_pts)
                Rbox = self._box_from_points(Rbox_pts)
                Lnorm = self._norm_in_box(Li_center[0], Li_center[1], Lbox)
                Rnorm = self._norm_in_box(Ri_center[0], Ri_center[1], Rbox)

                # smoothing pupils
                self.ema_left = (exp_avg(self.ema_left[0] if self.ema_left else None, Lnorm[0], 0.25),
                                 exp_avg(self.ema_left[1] if self.ema_left else None, Lnorm[1], 0.25))
                self.ema_right = (exp_avg(self.ema_right[0] if self.ema_right else None, Rnorm[0], 0.25),
                                  exp_avg(self.ema_right[1] if self.ema_right else None, Rnorm[1], 0.25))

                # blink detection
                ear_l = self._ear(Lbox_pts)
                ear_r = self._ear(Rbox_pts)
                blink = (ear_l < self.BLINK_EAR_TOL and ear_r < self.BLINK_EAR_TOL)

                # mouth activity
                top_lip = primary.landmark[13]
                bot_lip = primary.landmark[14]
                mouth_open_px = math.hypot((top_lip.x - bot_lip.x) * w, (top_lip.y - bot_lip.y) * h)
                chin = primary.landmark[152]
                brow = primary.landmark[10]
                face_h_px = max(1e-6, math.hypot((chin.x - brow.x) * w, (chin.y - brow.y) * h))
                mouth_norm = mouth_open_px / face_h_px
                mouth_active = (mouth_norm > self.MOUTH_OPEN_TOL)
                if mouth_active:
                    self.mouth_sec += dt
                else:
                    self.mouth_sec = max(0.0, self.mouth_sec - dt)

                # collect calibration samples (EMA if present)
                if not self.calibrated:
                    Ls = self.ema_left if self.ema_left else Lnorm
                    Rs = self.ema_right if self.ema_right else Rnorm
                    self.calib_samples.append({'Lx': Ls[0], 'Ly': Ls[1], 'Rx': Rs[0], 'Ry': Rs[1], 'yaw': yaw_val, 'pitch': pitch_val})

                # when calibrated: compute deviations vs mean+std
                if self.calibrated and self.calib_neutral is not None:
                    Ldev = math.hypot(self.ema_left[0] - self.calib_neutral['L_mean'][0], self.ema_left[1] - self.calib_neutral['L_mean'][1])
                    Rdev = math.hypot(self.ema_right[0] - self.calib_neutral['R_mean'][0], self.ema_right[1] - self.calib_neutral['R_mean'][1])
                    Lstd = max(0.01, self.calib_neutral['L_std'][0] + self.calib_neutral['L_std'][1])
                    Rstd = max(0.01, self.calib_neutral['R_std'][0] + self.calib_neutral['R_std'][1])
                    tol = max(self.BASE_GAZE_TOL, 1.8 * (Lstd + Rstd) / 2.0)
                    gaze_away = (Ldev > tol and Rdev > tol) or (Ldev > 1.5*tol) or (Rdev > 1.5*tol)
                    if blink:
                        gaze_away = False
                    if gaze_away:
                        self.lookaway_sec += dt
                    else:
                        self.lookaway_sec = max(0.0, self.lookaway_sec - dt)

                    # head-turn relative to calibrated neutral (reduces drift false positives)
                    neutral_yaw = self.calib_neutral.get('yaw', 0.0)
                    neutral_pitch = self.calib_neutral.get('pitch', 0.0)
                    head_turn = (abs(yaw_val - neutral_yaw) > self.YAW_THRESHOLD_DEG) or (abs(pitch_val - neutral_pitch) > self.PITCH_THRESHOLD_DEG)

                    # require gaze_away (or lookaway ongoing) to count head-turn violation to reduce false positives
                    if head_turn and (gaze_away or self.lookaway_sec > 0.5):
                        self.headturn_sec += dt
                    else:
                        self.headturn_sec = max(0.0, self.headturn_sec - dt)
                else:
                    # not calibrated -> decay counters
                    self.lookaway_sec = max(0.0, self.lookaway_sec - dt)
                    self.headturn_sec = max(0.0, self.headturn_sec - dt)

                # multiface tracking
                if multiface_count > 1:
                    self.multiface_sec += dt
                else:
                    self.multiface_sec = max(0.0, self.multiface_sec - dt)

                # debug HUD overlay
                try:
                    cv2.putText(frame, f"Yaw:{yaw_val:.1f} Pitch:{pitch_val:.1f}", (8,24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                except Exception:
                    pass

            # finalize calibration when time reached
            if (not self.calibrated) and (time.time() >= self.calib_until) and len(self.calib_samples) >= 8:
                Lxs = [s['Lx'] for s in self.calib_samples]
                Lys = [s['Ly'] for s in self.calib_samples]
                Rxs = [s['Rx'] for s in self.calib_samples]
                Rys = [s['Ry'] for s in self.calib_samples]
                yaws = [s['yaw'] for s in self.calib_samples]
                pitchs = [s['pitch'] for s in self.calib_samples]
                if Lxs and Rxs and yaws and pitchs:
                    self.calib_neutral = {
                        'L_mean': (float(np.mean(Lxs)), float(np.mean(Lys))),
                        'R_mean': (float(np.mean(Rxs)), float(np.mean(Rys))),
                        'L_std': (float(np.std(Lxs)), float(np.std(Lys))),
                        'R_std': (float(np.std(Rxs)), float(np.std(Rys))),
                        'yaw': float(np.mean(yaws)),
                        'pitch': float(np.mean(pitchs))
                    }
                    self.calibrated = True
                    self.on_event("[Calib] Completed. Detection armed.", "info", None)

            # warnings helper
            now = time.time()
            def maybe_warn(kind, sec_req, cur_sec, message):
                if cur_sec >= sec_req and (now - self.last_warn_ts.get(kind,0.0) >= self.WARNING_COOLDOWN):
                    if self.eliminated:
                        return
                    self.warnings_video += 1
                    self.last_warn_ts[kind] = now
                    ev = self._save_evidence_frame(kind)
                    self.on_event(message + f" (+{self.warnings_video}/{self.MAX_WARNINGS})", kind, ev)
                    self._check_elim(message)

            maybe_warn("lookaway", self.SUSTAIN_LOOKAWAY_S, self.lookaway_sec, "Sustained gaze away from screen")
            maybe_warn("headturn", self.SUSTAIN_HEADTURN_S, self.headturn_sec, "Sustained head turned away")
            maybe_warn("mouth", self.SUSTAIN_MOUTH_S, self.mouth_sec, "Sustained mouth movement (possible speaking)")
            maybe_warn("multiface", self.SUSTAIN_MULTIFACE_S, self.multiface_sec, "Multiple faces detected")
            maybe_warn("noface", self.SUSTAIN_NOFACE_S, self.noface_sec, "Face not visible (camera obstructed or away)")

            # push frame to UI at limited FPS
            if PIL_AVAILABLE:
                try:
                    hud = frame.copy()
                    cv2.putText(hud, f"WARN:{self.warnings_video}/{self.MAX_WARNINGS}", (8,46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255) if self.warnings_video else (200,200,200), 2)
                    rgb_hud = cv2.cvtColor(hud, cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(rgb_hud)
                    if (time.time() - self._last_frame_push) >= (1.0 / float(self.push_fps)):
                        imgtk = ImageTk.PhotoImage(image=pil)
                        try:
                            self.on_frame(imgtk)
                        except Exception:
                            pass
                        self._last_frame_push = time.time()
                except Exception:
                    pass

            prev_t = t0
            elapsed = time.time() - t0
            to_sleep = max(0.0, (1.0/self.FPS_TARGET) - elapsed)
            time.sleep(to_sleep)

        self.running = False

    def get_status(self):
        return {
            "warnings_video": self.warnings_video,
            "warnings_noise": self.warnings_noise,
            "eliminated": self.eliminated,
            "elim_reason": self.elim_reason,
            "calibrated": self.calibrated
        }

# ---------------- Part 1/2 end ----------------
# ---------------- Ultimate.py — Part 2/2 ----------------
"""
Ultimate.py — Part 2/2
ProcessMonitor, GUI (ctk/tk fallback), and main entrypoint.
"""

# ---------------- ProcessMonitor ----------------
class ProcessMonitor:
    def __init__(self, on_event, ai_tools_db=None, safe_procs=None):
        """
        on_event(msg, kind, evidence)
        safe_procs: initial safe process names (lowercase)
        """
        self.on_event = on_event
        self.ai_tools_db = set(ai_tools_db) if ai_tools_db else set(DEFAULT_AI_TOOLS_DB)
        self.safe_procs = set(safe_procs) if safe_procs else set(DEFAULT_SAFE_PROCS)
        self.running = False
        self.thread = None
        self.snapshot = []
        self.suspicious = {}  # pid -> tag

    def update_snapshot(self):
        """Return current snapshot list of (pid, name, cmd, tag)"""
        self.snapshot = []
        self.suspicious.clear()
        if not PSUTIL_AVAILABLE:
            return []
        try:
            for proc in psutil.process_iter(['pid','name','cmdline']):
                info = proc.info
                pname = (info.get('name') or "").lower()
                cmd = " ".join(info.get('cmdline') or []).lower()
                tag = None
                if pname in self.safe_procs:
                    tag = None
                else:
                    for key in self.ai_tools_db:
                        if key in pname or key in cmd:
                            tag = key
                            break
                self.snapshot.append((info.get('pid'), info.get('name'), cmd, tag))
                if tag:
                    self.suspicious[info.get('pid')] = tag
        except Exception:
            pass
        return self.snapshot

    def start(self):
        if not PSUTIL_AVAILABLE:
            self.on_event("[PROC] psutil not available. Process monitor disabled.", "proc", None)
            return
        if self.thread and self.thread.is_alive():
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _loop(self):
        while self.running:
            try:
                self.update_snapshot()
                # Log only newly suspicious pids
                for pid, name, cmd, tag in list(self.snapshot):
                    if tag and pid not in self.suspicious:
                        # this block won't normally run as suspicious filled earlier,
                        # but keep as safe guard
                        self.on_event(f"[PROC] Suspicious process {name} (pid={pid}) matched '{tag}'", "proc", None)
                time.sleep(3.0)
            except Exception:
                time.sleep(3.0)

    def tag_manual(self, pid):
        """Manually mark a pid suspicious (UI action)"""
        try:
            proc = psutil.Process(pid)
            pname = proc.name()
            self.suspicious[pid] = "manual"
            self.on_event(f"[PROC] Process {pid} ({pname}) manually tagged as suspicious", "proc", None)
        except Exception:
            self.on_event(f"[PROC] Could not tag PID {pid}", "error", None)

    def add_to_whitelist(self, proc_name):
        if not proc_name:
            return
        self.safe_procs.add(proc_name.lower())
        self.on_event(f"[PROC] Added '{proc_name}' to session whitelist", "proc", None)

# ---------------- GUI / Dashboard ----------------
class UltimateDashboard:
    def __init__(self):
        # initialize root depending on GUI_LIB
        if GUI_LIB == "ctk":
            try:
                ctk.set_appearance_mode("dark")
                ctk.set_default_color_theme("dark-blue")
            except Exception:
                pass
            self.root = ctk.CTk()
        else:
            self.root = tk.Tk()
        self.root.title("Ultimate Proctor — Unified")
        self.root.geometry("1280x820")

        # session objects
        self.session: Optional[SessionSummary] = None
        self.threats: List[Threat] = []
        self.proctor: Optional[AccurateProctor] = None
        self.procmon: Optional[ProcessMonitor] = None
        self.proc_refresh_running = False

        # build UI
        self._build_ui()

    def _build_ui(self):
        # Top header + controls
        if GUI_LIB == "ctk":
            header = ctk.CTkFrame(self.root, corner_radius=6)
            header.pack(fill="x", padx=8, pady=(8,4))

            ctk.CTkLabel(header, text="Ultimate Proctor — Accurate Gaze & Headpose", font=("Segoe UI", 16, "bold")).pack(side="left", padx=10)

            # name / role
            self.name_var = ctk.StringVar(value="Candidate")
            self.role_var = ctk.StringVar(value="Intern")
            ctk.CTkEntry(header, width=220, textvariable=self.name_var, placeholder_text="Candidate Name").pack(side="left", padx=6)
            ctk.CTkEntry(header, width=220, textvariable=self.role_var, placeholder_text="Position / Role").pack(side="left", padx=6)

            self.start_btn = ctk.CTkButton(header, text="Start", command=self.start_session, width=120)
            self.start_btn.pack(side="left", padx=6)
            self.stop_btn = ctk.CTkButton(header, text="Stop", command=self.stop_session, width=120, state="disabled")
            self.stop_btn.pack(side="left", padx=6)
            self.save_btn = ctk.CTkButton(header, text="Save Report", command=self.save_report, width=120, state="disabled")
            self.save_btn.pack(side="right", padx=6)

            # dB slider and val label
            conf = ctk.CTkFrame(self.root, corner_radius=6)
            conf.pack(fill="x", padx=8, pady=(4,6))
            ctk.CTkLabel(conf, text="Noise dB threshold:").pack(side="left", padx=6)
            self.db_var = ctk.DoubleVar(value=-40.0)
            self.db_slider = ctk.CTkSlider(conf, from_=-60, to=-10, number_of_steps=100, command=self._on_db_change)
            self.db_slider.set(self.db_var.get())
            self.db_slider.pack(side="left", padx=6, fill="x", expand=True)
            self.db_val_label = ctk.CTkLabel(conf, text=f"{self.db_var.get():.0f} dB")
            self.db_val_label.pack(side="left", padx=6)

            # center split: left video, right log+proc
            center = ctk.CTkFrame(self.root, corner_radius=6)
            center.pack(fill="both", expand=True, padx=8, pady=6)

            left = ctk.CTkFrame(center, corner_radius=6)
            left.pack(side="left", fill="both", expand=True, padx=(6,4), pady=6)

            # video preview area
            self.video_label = ctk.CTkLabel(left, text="")
            self.video_label.pack(fill="both", expand=True, padx=8, pady=8)

            # audio meter bar
            meter_frame = ctk.CTkFrame(left, corner_radius=6)
            meter_frame.pack(fill="x", padx=8, pady=(0,8))
            self.db_display = ctk.CTkLabel(meter_frame, text="Audio: -- dB")
            self.db_display.pack(side="left", padx=6)
            self.db_progress = ctk.CTkProgressBar(meter_frame, width=250)
            self.db_progress.set(0.0)
            self.db_progress.pack(side="left", padx=6)

            right = ctk.CTkFrame(center, corner_radius=6, width=420)
            right.pack(side="right", fill="y", padx=(4,6), pady=6)

            ctk.CTkLabel(right, text="Threat Log", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=8, pady=(6,2))
            self.logbox = ctk.CTkTextbox(right, width=420, height=280)
            self.logbox.pack(fill="both", padx=8, pady=(0,8))

            ctk.CTkLabel(right, text="Suspicious Processes", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=8, pady=(6,2))
            self.proc_box = ctk.CTkTextbox(right, width=420, height=220)
            self.proc_box.pack(fill="both", padx=8, pady=(0,8))

            proc_ctrl = ctk.CTkFrame(right, corner_radius=6)
            proc_ctrl.pack(fill="x", padx=8, pady=(0,8))
            self.proc_refresh_btn = ctk.CTkButton(proc_ctrl, text="Refresh", command=self.refresh_processes, width=90)
            self.proc_refresh_btn.pack(side="left", padx=6)
            self.proc_tag_btn = ctk.CTkButton(proc_ctrl, text="Tag Selected PID", command=self.manual_tag_selected, width=140)
            self.proc_tag_btn.pack(side="left", padx=6)
            self.proc_whitelist_btn = ctk.CTkButton(proc_ctrl, text="Whitelist Selected Name", command=self.whitelist_selected, width=160)
            self.proc_whitelist_btn.pack(side="left", padx=6)

        else:
            # tkinter fallback UI
            top = tk.Frame(self.root)
            top.pack(fill="x", padx=6, pady=6)

            tk.Label(top, text="Name:").pack(side="left")
            self.name_var = tk.StringVar(value="Candidate")
            tk.Entry(top, textvariable=self.name_var).pack(side="left", padx=6)
            tk.Label(top, text="Position:").pack(side="left")
            self.role_var = tk.StringVar(value="Intern")
            tk.Entry(top, textvariable=self.role_var).pack(side="left", padx=6)

            self.start_btn = tk.Button(top, text="Start", command=self.start_session, bg="green", fg="white")
            self.start_btn.pack(side="left", padx=6)
            self.stop_btn = tk.Button(top, text="Stop", command=self.stop_session, bg="red", fg="white", state="disabled")
            self.stop_btn.pack(side="left", padx=6)
            self.save_btn = tk.Button(top, text="Save Report", command=self.save_report, state="disabled")
            self.save_btn.pack(side="right", padx=6)

            conf = tk.Frame(self.root)
            conf.pack(fill="x", padx=6, pady=(0,6))
            tk.Label(conf, text="Noise dB threshold:").pack(side="left", padx=6)
            self.db_var = tk.DoubleVar(value=-40.0)
            self.db_slider = tk.Scale(conf, from_=-60, to=-10, orient="horizontal", command=self._on_db_change)
            self.db_slider.set(self.db_var.get())
            self.db_slider.pack(side="left", padx=6)
            self.db_val_label = tk.Label(conf, text=f"{self.db_var.get():.0f} dB")
            self.db_val_label.pack(side="left", padx=6)

            # layout center
            center = tk.Frame(self.root)
            center.pack(fill="both", expand=True, padx=6, pady=6)

            left = tk.Frame(center)
            left.pack(side="left", fill="both", expand=True, padx=(6,4), pady=6)
            self.video_label = tk.Label(left)
            self.video_label.pack(fill="both", expand=True, padx=8, pady=8)

            meter_frame = tk.Frame(left)
            meter_frame.pack(fill="x", padx=8, pady=(0,8))
            self.db_display = tk.Label(meter_frame, text="Audio: -- dB")
            self.db_display.pack(side="left", padx=6)
            self.db_progress = tk.Label(meter_frame, text="[----------]")
            self.db_progress.pack(side="left", padx=6)

            right = tk.Frame(center, width=420)
            right.pack(side="right", fill="y", padx=(4,6), pady=6)
            tk.Label(right, text="Threat Log", font=("Helvetica", 14, "bold")).pack(anchor="w", padx=8, pady=(6,2))
            self.logbox = tk.Text(right, width=60, height=18)
            self.logbox.pack(fill="both", padx=8, pady=(0,8))
            tk.Label(right, text="Suspicious Processes", font=("Helvetica", 14, "bold")).pack(anchor="w", padx=8, pady=(6,2))
            self.proc_box = tk.Text(right, width=60, height=12)
            self.proc_box.pack(fill="both", padx=8, pady=(0,8))

            proc_ctrl = tk.Frame(right)
            proc_ctrl.pack(fill="x", padx=8, pady=(0,8))
            self.proc_refresh_btn = tk.Button(proc_ctrl, text="Refresh", command=self.refresh_processes)
            self.proc_refresh_btn.pack(side="left", padx=6)
            self.proc_tag_btn = tk.Button(proc_ctrl, text="Tag Selected PID", command=self.manual_tag_selected)
            self.proc_tag_btn.pack(side="left", padx=6)
            self.proc_whitelist_btn = tk.Button(proc_ctrl, text="Whitelist Selected Name", command=self.whitelist_selected)
            self.proc_whitelist_btn.pack(side="left", padx=6)

        # final small state
        self.refresh_processes()

    # ---------------- UI helpers / callbacks ----------------
    def _on_event(self, msg: str, kind: str, evidence: Optional[str]):
        """Called by proctor / procmon for messages — marshals to UI thread"""
        def _append():
            ts = now_str()
            line = f"[{ts}] [{kind.upper()}] {msg}"
            if evidence:
                line += f"  [evidence: {os.path.basename(evidence)}]"
            try:
                self.logbox.insert("end", line + "\n")
                self.logbox.see("end")
            except Exception:
                pass
            # store threat objects for report
            self.threats.append(Threat(timestamp=ts, kind=kind, description=msg, evidence_path=evidence))
        try:
            # schedule on main thread
            if GUI_LIB == "ctk":
                self.root.after(1, _append)
            else:
                self.root.after(1, _append)
        except Exception:
            _append()

    def _on_frame(self, photoimage):
        """Update video preview (photoimage is a PIL ImageTk.PhotoImage)"""
        def _upd():
            try:
                if GUI_LIB == "ctk":
                    self.video_label.configure(image=photoimage)
                    self.video_label.image = photoimage
                else:
                    self.video_label.configure(image=photoimage)
                    self.video_label.image = photoimage
            except Exception:
                pass
        try:
            self.root.after(1, _upd)
        except Exception:
            _upd()

    def _on_audio_meter(self, db_value):
        """Update live audio meter (db_value approx -80..0)"""
        def _upd():
            try:
                self.db_display.configure(text=f"Audio: {db_value:.1f} dB")
                # map -80..0 to 0..1
                val = (db_value + 80.0) / 80.0
                val = max(0.0, min(1.0, val))
                if GUI_LIB == "ctk":
                    self.db_progress.set(val)
                else:
                    bars = int(val * 10)
                    self.db_progress.configure(text="[" + "#"*bars + "-"*(10-bars) + "]")
            except Exception:
                pass
        try:
            self.root.after(1, _upd)
        except Exception:
            _upd()

    def _on_db_change(self, val):
        """Slider/scale callback — set proctor threshold and update label"""
        try:
            v = float(val)
        except Exception:
            # if ctk slider passes no arg, read from variable
            try:
                v = float(self.db_var.get())
            except Exception:
                v = -40.0
        if self.proctor:
            self.proctor.user_db_threshold_db = v
        try:
            if GUI_LIB == "ctk":
                self.db_val_label.configure(text=f"{v:.0f} dB")
            else:
                self.db_val_label.configure(text=f"{v:.0f} dB")
        except Exception:
            pass

    # ---------------- Process UI ----------------
    def refresh_processes(self):
        """Refresh process list from proc monitor snapshot"""
        try:
            # clear box
            self.proc_box.delete("1.0", "end")
        except Exception:
            try:
                self.proc_box.delete("1.0", "end")
            except Exception:
                pass
        if not PSUTIL_AVAILABLE:
            try:
                self.proc_box.insert("end", "psutil not installed — process monitor unavailable.\n")
            except Exception:
                pass
            return
        if not self.procmon:
            self.procmon = ProcessMonitor(self._on_event)
        snap = self.procmon.update_snapshot()
        # sort by pid
        snap_sorted = sorted(snap, key=lambda x: (x[3] is None, x[0]))  # suspicious first
        for pid, name, cmd, tag in snap_sorted:
            tagstr = f"[{tag}]" if tag else ""
            line = f"{pid:6}  {str(name)[:30]:30}  {tagstr}\n"
            try:
                self.proc_box.insert("end", line)
            except Exception:
                pass

    def manual_tag_selected(self):
        """Expect user to select a line in proc_box; parse PID and tag it manual"""
        try:
            sel = self.proc_box.get("sel.first", "sel.last")
        except Exception:
            sel = None
        if not sel:
            self._on_event("[PROC] Select a line in the process list to tag.", "proc", None)
            return
        try:
            pid = int(sel.strip().split()[0])
        except Exception:
            self._on_event("[PROC] Could not parse PID from selection.", "proc", None)
            return
        if not PSUTIL_AVAILABLE:
            self._on_event("[PROC] psutil not available.", "proc", None)
            return
        self.procmon.tag_manual(pid)
        # refresh list after tagging
        self.refresh_processes()

    def whitelist_selected(self):
        """Whitelist the selected process name for this session (prevents false positives)"""
        try:
            sel = self.proc_box.get("sel.first", "sel.last")
        except Exception:
            sel = None
        if not sel:
            self._on_event("[PROC] Select a line in the process list to whitelist its name.", "proc", None)
            return
        try:
            parts = sel.strip().split()
            # parts[1] is process name column in our output
            proc_name = parts[1]
        except Exception:
            proc_name = None
        if not proc_name:
            self._on_event("[PROC] Could not parse name to whitelist.", "proc", None)
            return
        if not self.procmon:
            self.procmon = ProcessMonitor(self._on_event)
        self.procmon.add_to_whitelist(proc_name)
        self.refresh_processes()

    # ---------------- Session control ----------------
    def start_session(self):
        if self.proctor and getattr(self.proctor, "running", False):
            return
        name = self.name_var.get() if GUI_LIB == "ctk" else self.name_var.get()
        role = self.role_var.get() if GUI_LIB == "ctk" else self.role_var.get()
        if not name or not role:
            messagebox.showerror("Missing info", "Enter candidate name and role.")
            return
        sid = now_ts()
        self.session = SessionSummary(session_id=sid, candidate=name, position=role, start_time=str(datetime.now()), end_time=None, threats=[])
        self.threats = []
        self._on_event(f"[INFO] Session started for {name} ({role})", "info", None)

        # create proctor with callbacks
        self.proctor = AccurateProctor(on_event=self._on_event, on_frame=self._on_frame, on_audio_meter=self._on_audio_meter, evidence_dir="evidence", enable_audio=True)
        # set dB threshold from UI
        try:
            cur_db = float(self.db_var.get())
            self.proctor.user_db_threshold_db = cur_db
        except Exception:
            self.proctor.user_db_threshold_db = -40.0
        started = self.proctor.start()
        if not started:
            messagebox.showerror("Start error", "Could not start proctor (camera or dependencies). Check logs.")
            return

        # start process monitor
        self.procmon = ProcessMonitor(self._on_event)
        self.procmon.start()
        # start a small thread to refresh process UI periodically
        self.proc_refresh_running = True
        threading.Thread(target=self._proc_ui_loop, daemon=True).start()

        # UI button states
        try:
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.save_btn.configure(state="disabled")
        except Exception:
            pass

    def _proc_ui_loop(self):
        while self.proc_refresh_running:
            try:
                # refresh UI snapshot
                self.refresh_processes()
            except Exception:
                pass
            time.sleep(2.5)

    def stop_session(self):
        # stop proctor and procmon
        try:
            if self.proctor:
                self.proctor.stop()
        except Exception:
            pass
        try:
            if self.procmon:
                self.procmon.stop()
        except Exception:
            pass
        self.proc_refresh_running = False

        # finalize session report
        if self.session:
            self.session.end_time = str(datetime.now())
            self.session.threats = [t.__dict__ for t in self.threats]
            safe_mkdir("reports")
            fname = os.path.join("reports", f"report_{self.session.session_id}.json")
            try:
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump({
                        "session_id": self.session.session_id,
                        "candidate": self.session.candidate,
                        "position": self.session.position,
                        "start_time": self.session.start_time,
                        "end_time": self.session.end_time,
                        "threats": [t.__dict__ for t in self.threats]
                    }, f, indent=2)
                self._on_event(f"[INFO] Report saved to {fname}", "info", None)
            except Exception as e:
                self._on_event(f"[ERROR] Could not save report: {e}", "error", None)

        # UI button states
        try:
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.save_btn.configure(state="normal")
        except Exception:
            pass

    def save_report(self):
        if not self.session:
            messagebox.showerror("No session", "No session to save.")
            return
        # already saved on stop; inform user location
        fname = os.path.join("reports", f"report_{self.session.session_id}.json")
        if os.path.exists(fname):
            messagebox.showinfo("Report saved", f"Report file: {fname}")
        else:
            messagebox.showerror("Report", "Report not found. Stop session first to save.")

    # ---------------- Run / Close ----------------
    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        try:
            self.proc_refresh_running = False
            if self.proctor:
                self.proctor.stop()
            if self.procmon:
                self.procmon.stop()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

# ---------------- Main ----------------
if __name__ == "__main__":
    app = UltimateDashboard()
    app.run()

# ---------------- Part 2/2 end ----------------
