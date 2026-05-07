#!/usr/bin/env python3
"""
Skin Disease Analyzer — EfficientFormerV2 real-time inference with FSM-based UX.

Usage:
    python src/inference_cam.py [options]

Key options:
    --conf-thresh FLOAT   Min smoothed confidence to trigger detection (default 0.40)
    --ood-thresh  FLOAT   Max-prob below this → OOD reject  (default 0.15)
    --ood-entropy FLOAT   Normalised entropy above this → OOD reject (default 0.80)
    --temperature FLOAT   Logit temperature; >1 makes model more conservative (default 1.0)
    --hold-frames INT     Consecutive frames required to confirm (default 3)
    --cam         STR     'droidcam', 'webcam', or a URL / device index
    --port        INT     MJPEG stream port (default 5000)

Runtime keys:
    Q / ESC   — Quit
    SPACE     — Freeze / unfreeze frame
    S         — Manual save
    + / =     — Raise confidence threshold  (+5 %)
    -         — Lower confidence threshold  (-5 %)
    T         — Raise temperature  (+0.1)
    t         — Lower temperature  (-0.1)
"""
import sys, os, time, datetime, threading, queue, socket, argparse
from enum import Enum, auto

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from timm import create_model
from flask import Flask, Response

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import model.efficientformer_v2  # registers custom_eformerv2_s2 and other variants

# ── defaults (all overridable via CLI) ────────────────────────────────────────
DEFAULT_CHECKPOINT    = os.path.join(ROOT, "model", "checkpoint_epoch0099_acc74.1129 (2).pth")
DEFAULT_CONF_THRESH   = 0.40   # min smoothed top-1 to enter DETECTING
DEFAULT_CONFIRM_THRESH= 0.60   # min smoothed top-1 for auto-save
DEFAULT_OOD_THRESH    = 0.15   # max-prob below this → OOD rejection
DEFAULT_OOD_ENTROPY   = 0.80   # normalised entropy above this → OOD rejection
DEFAULT_TEMPERATURE   = 1.0    # logit temperature  (>1 = softer / more conservative)
DEFAULT_HOLD_FRAMES   = 3      # frames above thresh to reach DETECTED
DEFAULT_DECAY_FRAMES  = 4      # frames below thresh (with hysteresis) to drop DETECTED
DEFAULT_DROIDCAM_URL  = "http://192.168.1.205:4747/video"
DEFAULT_STREAM_PORT   = 5000
DEFAULT_OUTPUT_DIR    = os.path.join(ROOT, "inference_outputs")

NUM_CLASSES   = 23
INPUT_SIZE    = 224
TOPK          = 5
ROI_FRAC      = 0.42
EMA_ALPHA     = 0.50   # fast rise
EMA_DECAY     = 0.80   # fast fall
MOTION_MSE    = 50     # pixel-MSE on 32×32 thumbnail  → motion detected
MOTION_WINDOW = 25.0   # seconds after last motion: scene still considered active
AUTO_SAVE_COOLDOWN = 3.0
STREAM_EVERY  = 3      # encode every N frames to MJPEG

_LOG_NUM_CLASSES = np.log(NUM_CLASSES)   # max Shannon entropy (nats)

CLASSES = [
    "Acne and Rosacea",
    "Actinic Keratosis Basal Cell Carcinoma",
    "Atopic Dermatitis",
    "Bullous Disease",
    "Cellulitis Impetigo and other Bacterial Infections",
    "Eczema",
    "Exanthems and Drug Eruptions",
    "Hair Loss Alopecia and other Hair Diseases",
    "Herpes HPV and other STDs",
    "Light Diseases and Disorders of Pigmentation",
    "Lupus and other Connective Tissue diseases",
    "Melanoma Skin Cancer Nevi and Moles",
    "Nail Fungus and other Nail Disease",
    "Poison Ivy and other Contact Dermatitis",
    "Psoriasis Lichen Planus and related diseases",
    "Scabies Lyme Disease and other Infestations",
    "Seborrheic Keratoses and other Benign Tumors",
    "Systemic Disease",
    "Tinea Ringworm Candidiasis and other Fungal",
    "Urticaria Hives",
    "Vascular Tumors",
    "Vasculitis",
    "Warts Molluscum and other Viral Infections",
]

# ── colour palette (BGR) ──────────────────────────────────────────────────────
C_PANEL  = (30, 30, 30)
C_ACCENT = (220, 160, 40)
C_GREEN  = (0, 220, 80)
C_TEAL   = (200, 220, 100)
C_AMBER  = (40, 160, 240)
C_RED    = (60, 60, 220)
C_GREY   = (160, 160, 160)
C_DIM    = (100, 100, 100)
C_BARBG  = (50, 50, 50)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FS, FM, FL = 0.42, 0.52, 0.68


# ══════════════════════════════════════════════════════════════════════════════
#  FINITE STATE MACHINE
# ══════════════════════════════════════════════════════════════════════════════

class State(Enum):
    IDLE      = auto()   # no skin visible — prompt user
    SCANNING  = auto()   # scene active, below threshold
    DETECTING = auto()   # confidence building (streak halfway)
    DETECTED  = auto()   # confirmed classification
    FROZEN    = auto()   # user froze the frame


# per-state UI text shown above the ROI box
_STATE_HINT = {
    State.IDLE:      "Show your skin condition to the camera",
    State.SCANNING:  "Scanning...  Align skin area in frame",
    State.DETECTING: "Detecting...  Hold steady",
    State.DETECTED:  "",          # filled dynamically with label + confidence
    State.FROZEN:    "FROZEN",
}

_STATE_COLOR = {
    State.IDLE:      C_GREY,
    State.SCANNING:  C_GREY,
    State.DETECTING: C_AMBER,
    State.DETECTED:  C_GREEN,
    State.FROZEN:    C_AMBER,
}


class InferenceFSM:
    """
    Deterministic FSM for the skin analyzer.

    Transitions
    -----------
    IDLE      → SCANNING   : scene becomes active AND image is not OOD
    SCANNING  → DETECTING  : streak_up >= hold_frames // 2  (halfway visual feedback)
    DETECTING → DETECTED   : streak_up >= hold_frames       (fully confirmed)
    DETECTING → SCANNING   : confidence drops + streak_up decays below halfway
    DETECTED  → SCANNING   : sustained low confidence (hysteresis, decay_frames)
    ANY       → IDLE       : scene inactive OR persistent OOD
    ANY       ↔ FROZEN     : SPACE key
    """

    def __init__(self, conf_thresh: float, hold_frames: int, decay_frames: int):
        self.conf_thresh  = conf_thresh   # mutable at runtime
        self.hold_frames  = hold_frames
        self.decay_frames = decay_frames

        self.state        = State.IDLE
        self._pre_freeze  = State.IDLE
        self._streak_up   = 0   # consecutive frames above thresh
        self._streak_down = 0   # consecutive frames below thresh while DETECTED

    def toggle_freeze(self):
        if self.state == State.FROZEN:
            self.state = self._pre_freeze
        else:
            self._pre_freeze = self.state
            self.state = State.FROZEN

    def update(self, top_prob: float, is_ood: bool, scene_active: bool) -> State:
        """Advance the FSM one step. Returns the current state."""
        if self.state == State.FROZEN:
            return self.state

        # hard reset: nothing to classify here
        if not scene_active or is_ood:
            self._reset()
            self.state = State.IDLE
            return self.state

        halfway = max(1, self.hold_frames // 2)
        above   = top_prob >= self.conf_thresh

        if self.state == State.IDLE:
            self.state = State.SCANNING

        if self.state == State.SCANNING:
            if above:
                self._streak_up += 1
                if self._streak_up >= halfway:
                    self.state = State.DETECTING
            else:
                self._streak_up = 0

        elif self.state == State.DETECTING:
            if above:
                self._streak_up += 1
                if self._streak_up >= self.hold_frames:
                    self.state = State.DETECTED
                    self._streak_down = 0
            else:
                # decay streak faster than it builds — snappy response
                self._streak_up = max(0, self._streak_up - 2)
                if self._streak_up < halfway:
                    self.state = State.SCANNING

        elif self.state == State.DETECTED:
            # hysteresis: require sustained drop before leaving DETECTED
            hysteresis = self.conf_thresh * 0.80
            if top_prob < hysteresis:
                self._streak_down += 1
                if self._streak_down >= self.decay_frames:
                    self.state = State.SCANNING
                    self._reset()
            else:
                self._streak_down = 0

        return self.state

    def _reset(self):
        self._streak_up   = 0
        self._streak_down = 0

    @property
    def streak_progress(self) -> float:
        """Normalised [0, 1] build-up progress for the progress bar."""
        if self.state == State.DETECTED:
            return 1.0
        if self.state in (State.SCANNING, State.DETECTING):
            return min(self._streak_up / max(self.hold_frames, 1), 1.0)
        return 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  DEVICE
# ══════════════════════════════════════════════════════════════════════════════
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = (DEVICE.type == "cuda")


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════════════════════

def load_model(checkpoint_path: str):
    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(n_cpu)
    torch.set_num_interop_threads(max(1, n_cpu // 2))
    torch.backends.mkldnn.enabled = True

    print(f"[INFO] Device={DEVICE}  FP16={USE_FP16}  CPU threads={n_cpu}")
    print(f"[INFO] Loading {checkpoint_path}")
    ckpt   = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args   = ckpt.get("args", None)
    nb     = getattr(args, "nb_classes", NUM_CLASSES) if args else NUM_CLASSES
    m_name = getattr(args, "model", "efficientformerv2_l") if args else "efficientformerv2_l"

    net = create_model(m_name, num_classes=nb, distillation=False)
    miss, unex = net.load_state_dict(ckpt["model"], strict=False)
    if miss:  print(f"[WARN] Missing keys : {miss[:3]}")
    if unex:  print(f"[WARN] Extra keys   : {unex[:3]}")

    net.to(DEVICE)
    if USE_FP16:
        net = net.half()
    net.eval()
    return net, nb


# ══════════════════════════════════════════════════════════════════════════════
#  OOD DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def _entropy_norm(probs: np.ndarray) -> float:
    """Normalised Shannon entropy in [0, 1]."""
    safe = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(safe * np.log(safe)) / _LOG_NUM_CLASSES)


def detect_ood(probs: np.ndarray, ood_max_prob: float, ood_entropy: float) -> bool:
    """
    Return True when the image is likely out-of-distribution (not a skin condition).

    Two independent gates (any single gate → rejected):
      1. Max-prob gate : model's best score too low → genuinely uncertain.
      2. Entropy gate  : distribution too flat → uniform = no learned signal.
    """
    if float(probs.max()) < ood_max_prob:
        return True

    if _entropy_norm(probs) > ood_entropy:
        return True

    return False


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
_tfm = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(INPUT_SIZE),
    transforms.CenterCrop(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def crop_roi(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    s    = int(min(h, w) * ROI_FRAC)
    cx, cy = w // 2, h // 2
    x1 = max(cx - s // 2, 0)
    y1 = max(cy - s // 2, 0)
    return frame_bgr[y1:y1 + s, x1:x1 + s]


@torch.no_grad()
def run_inference(
    net: nn.Module,
    roi_bgr: np.ndarray,
    temperature: float = 1.0,
) -> tuple[list[tuple[str, float]], np.ndarray]:
    """
    Returns (top_k results, full probability vector).
    Temperature > 1 softens the distribution (more conservative / calibrated).
    """
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    tensor  = _tfm(roi_rgb).unsqueeze(0).to(DEVICE)
    if USE_FP16:
        tensor = tensor.half()

    logits = net(tensor).float()
    if temperature != 1.0:
        logits = logits / temperature

    probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
    idx   = probs.argsort()[::-1][:TOPK]
    top_k = [(CLASSES[i] if i < len(CLASSES) else f"Class {i}", float(probs[i])) for i in idx]
    return top_k, probs


# ══════════════════════════════════════════════════════════════════════════════
#  THREADS
# ══════════════════════════════════════════════════════════════════════════════

class CameraReader(threading.Thread):
    def __init__(self, cap: cv2.VideoCapture):
        super().__init__(daemon=True)
        self.cap    = cap
        self._lock  = threading.Lock()
        self._frame = None
        self._stop  = threading.Event()

    def run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._stop.set()


class InferenceWorker(threading.Thread):
    """
    Runs model inference on a background thread.
    Accepts frames via push_frame (drops stale frames) and exposes the
    latest result via get_result (returns None if no new result).
    """

    def __init__(self, net: nn.Module):
        super().__init__(daemon=True)
        self.net         = net
        self.temperature = 1.0   # writable at runtime
        self._in_q       = queue.Queue(maxsize=1)
        self._out_q      = queue.Queue(maxsize=4)
        self._stop       = threading.Event()

    def push_frame(self, roi_bgr: np.ndarray):
        try:
            self._in_q.put_nowait(roi_bgr)
        except queue.Full:
            try: self._in_q.get_nowait()
            except queue.Empty: pass
            try: self._in_q.put_nowait(roi_bgr)
            except queue.Full: pass

    def get_result(self):
        result = None
        while True:
            try:
                result = self._out_q.get_nowait()
            except queue.Empty:
                break
        return result

    def run(self):
        while not self._stop.is_set():
            try:
                roi = self._in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            result = run_inference(self.net, roi, self.temperature)
            try:
                self._out_q.put_nowait(result)
            except queue.Full:
                try: self._out_q.get_nowait()
                except queue.Empty: pass
                try: self._out_q.put_nowait(result)
                except queue.Full: pass

    def stop(self):
        self._stop.set()


class AsyncSaveWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._q    = queue.Queue()
        self._stop = threading.Event()

    def save(self, path: str, img: np.ndarray):
        self._q.put((path, img.copy()))

    def run(self):
        while not self._stop.is_set():
            try:
                path, img = self._q.get(timeout=0.2)
                cv2.imwrite(path, img)
            except queue.Empty:
                continue

    def stop(self):
        self._stop.set()


class MJPEGStreamServer(threading.Thread):
    def __init__(self, port: int = 5000):
        super().__init__(daemon=True)
        self._lock  = threading.Lock()
        self._frame = None
        self._port  = port
        self._app   = Flask(__name__)
        self._app.add_url_rule("/",       "index",  self._index)
        self._app.add_url_rule("/stream", "stream", self._stream)
        import logging
        logging.getLogger("werkzeug").setLevel(logging.ERROR)

    def push_frame(self, canvas_bgr: np.ndarray):
        ok, buf = cv2.imencode(".jpg", canvas_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._lock:
                self._frame = buf.tobytes()

    def _gen(self):
        while True:
            with self._lock:
                frame = self._frame
            if frame is None:
                time.sleep(0.03)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.033)

    def _stream(self):
        return Response(self._gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    def _index(self):
        return (
            "<html><head>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Skin Analyzer</title>"
            "<style>body{margin:0;background:#000}img{width:100%;height:auto}</style>"
            "</head><body><img src='/stream'></body></html>"
        )

    def run(self):
        self._app.run(host="0.0.0.0", port=self._port, threaded=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _text(img, txt, pos, scale, col, thick=1):
    cv2.putText(img, txt, pos, FONT, scale, col, thick, cv2.LINE_AA)


def _hline(img, x1, x2, y, col=(60, 60, 60)):
    cv2.line(img, (x1, y), (x2, y), col, 1)


def draw_roi_box(
    canvas: np.ndarray,
    cam_w: int, cam_h: int,
    state: State,
    top_conf: float = 0.0,
    streak_pct: float = 0.0,
):
    s  = int(min(cam_h, cam_w) * ROI_FRAC)
    cx, cy = cam_w // 2, cam_h // 2
    x1 = cx - s // 2
    y1 = cy - s // 2
    col   = _STATE_COLOR[state]
    thick = 3 if state == State.DETECTED else 2

    # corner brackets
    blen = s // 7
    for (sx, sy, dx, dy) in [
        (x1,     y1,      1,  1),
        (x1 + s, y1,     -1,  1),
        (x1,     y1 + s,  1, -1),
        (x1 + s, y1 + s, -1, -1),
    ]:
        cv2.line(canvas, (sx, sy), (sx + dx * blen, sy), col, thick)
        cv2.line(canvas, (sx, sy), (sx, sy + dy * blen), col, thick)

    # detection-progress bar below the box
    if state in (State.SCANNING, State.DETECTING):
        bar_y = y1 + s + 10
        cv2.rectangle(canvas, (x1, bar_y), (x1 + s, bar_y + 5), C_BARBG, -1)
        fill = int(streak_pct * s)
        if fill > 0:
            cv2.rectangle(canvas, (x1, bar_y), (x1 + fill, bar_y + 5), col, -1)

    # hint text above box
    if state == State.DETECTED:
        hint = f"DETECTED  {top_conf * 100:.0f}%"
    else:
        hint = _STATE_HINT[state]
    (tw, _), _ = cv2.getTextSize(hint, FONT, FS, 1)
    _text(canvas, hint, (cx - tw // 2, y1 - 8), FS, col, 2)


def draw_bottom_bar(cam_region: np.ndarray, state: State, label: str, prob: float):
    h, w = cam_region.shape[:2]
    overlay = cam_region.copy()
    cv2.rectangle(overlay, (0, h - 44), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, cam_region, 0.45, 0, cam_region)

    if state == State.IDLE:
        txt = "Show your skin condition to the camera"
        col = C_GREY
    elif state in (State.SCANNING, State.DETECTING):
        txt = "Scanning for skin condition..."
        col = C_GREY
    elif state == State.DETECTED:
        short = (label[:38] + "...") if len(label) > 39 else label
        txt   = f"{short}   {prob * 100:.1f}%"
        col   = C_TEAL
    else:  # FROZEN
        short = (label[:32] + "...") if len(label) > 33 else label
        txt   = f"[FROZEN]  {short}   {prob * 100:.1f}%"
        col   = C_AMBER

    _text(cam_region, txt, (8, h - 14), FM, col, 2)


def draw_panel(
    canvas: np.ndarray,
    results: list,
    ema_probs: list,
    fps: float,
    inf_ms: float,
    state: State,
    conf_thresh: float,
    temperature: float,
    ood_flag: bool,
    px: int, pw: int, ph: int,
):
    canvas[:, px:] = C_PANEL
    y = 20
    _text(canvas, "SKIN  ANALYZER", (px + 10, y + 12), FL, C_ACCENT, 2)
    y += 36
    _hline(canvas, px + 8, px + pw - 8, y, C_ACCENT)
    y += 14

    dev_lbl = "GPU (FP16)" if USE_FP16 else ("GPU" if DEVICE.type == "cuda" else "CPU")
    _text(canvas, f"FPS {fps:5.1f}    {dev_lbl}",         (px + 10, y), FS, C_GREY);  y += 18
    _text(canvas, f"Infer  {inf_ms:6.1f} ms",              (px + 10, y), FS, C_GREY);  y += 18
    _text(canvas, f"Thresh {conf_thresh*100:.0f}%   "
                  f"Temp {temperature:.1f}",                (px + 10, y), FS, C_GREY);  y += 18

    ood_col = C_RED if ood_flag else C_GREY
    _text(canvas, f"OOD : {'YES (rejected)' if ood_flag else 'No '}",
          (px + 10, y), FS, ood_col);  y += 18

    state_col = _STATE_COLOR[state]
    _text(canvas, f"State: {state.name}", (px + 10, y), FS, state_col, 2);  y += 22
    _hline(canvas, px + 8, px + pw - 8, y);  y += 14

    _text(canvas, f"TOP-{TOPK} PREDICTIONS", (px + 10, y), FS, C_ACCENT);  y += 18

    bar_w = pw - 55
    for rank, (label, _) in enumerate(results):
        smooth_p  = ema_probs[rank]
        confirmed = (rank == 0 and state == State.DETECTED)

        c_lbl  = C_TEAL if confirmed else (C_GREY if smooth_p > 0.05 else C_DIM)
        c_bar  = C_ACCENT if rank == 0 else (70, 150, 90)
        prefix = "  * " if confirmed else f"  #{rank + 1} "
        short  = (label[:27] + "...") if len(label) > 28 else label
        pct    = f"{smooth_p * 100:4.1f}%"

        _text(canvas, prefix + short, (px + 6, y), FS, c_lbl, 2 if confirmed else 1);  y += 15
        filled = int(smooth_p * bar_w)
        cv2.rectangle(canvas, (px + 10, y), (px + 10 + bar_w, y + 7), C_BARBG, -1)
        if filled > 0:
            cv2.rectangle(canvas, (px + 10, y), (px + 10 + filled, y + 7), c_bar, -1)
        _text(canvas, pct, (px + 14 + bar_w, y + 7), FS, c_lbl);  y += 16

    y = ph - 74
    _hline(canvas, px + 8, px + pw - 8, y);  y += 10
    for hint in ["[Q/ESC] Quit", "[S] Save  [SPACE] Freeze",
                 "[+/-] Adj threshold", "[T/t] Adj temperature"]:
        _text(canvas, hint, (px + 10, y), FS, C_DIM);  y += 16


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Skin Analyzer — DINOv2 real-time inference")
    p.add_argument("--checkpoint",     default=DEFAULT_CHECKPOINT)
    p.add_argument("--conf-thresh",    type=float, default=DEFAULT_CONF_THRESH,
                   metavar="F", help="Min smoothed confidence for detection")
    p.add_argument("--confirm-thresh", type=float, default=DEFAULT_CONFIRM_THRESH,
                   metavar="F", help="Min confidence for auto-save")
    p.add_argument("--ood-thresh",     type=float, default=DEFAULT_OOD_THRESH,
                   metavar="F", help="Max-prob below this → OOD reject")
    p.add_argument("--ood-entropy",    type=float, default=DEFAULT_OOD_ENTROPY,
                   metavar="F", help="Normalised entropy above this → OOD reject")
    p.add_argument("--temperature",    type=float, default=DEFAULT_TEMPERATURE,
                   metavar="F", help="Logit temperature (> 1 = more conservative)")
    p.add_argument("--hold-frames",    type=int,   default=DEFAULT_HOLD_FRAMES,
                   metavar="N", help="Consecutive frames to confirm detection")
    p.add_argument("--decay-frames",   type=int,   default=DEFAULT_DECAY_FRAMES,
                   metavar="N", help="Consecutive frames to drop DETECTED state")
    p.add_argument("--cam",            default="droidcam",
                   help="'droidcam', 'webcam', URL, or integer device index")
    p.add_argument("--droidcam-url",   default=DEFAULT_DROIDCAM_URL)
    p.add_argument("--port",           type=int,   default=DEFAULT_STREAM_PORT)
    p.add_argument("--output-dir",     default=DEFAULT_OUTPUT_DIR)
    return p.parse_args()


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    if args.cam == "webcam":
        src, cap = "webcam(0)", cv2.VideoCapture(0)
    elif args.cam == "droidcam":
        src, cap = f"DroidCam {args.droidcam_url}", cv2.VideoCapture(args.droidcam_url)
        if not cap.isOpened():
            print("[WARN] DroidCam unreachable, falling back to webcam 0")
            src, cap = "webcam(0) [fallback]", cv2.VideoCapture(0)
    elif args.cam.isdigit():
        src, cap = f"device {args.cam}", cv2.VideoCapture(int(args.cam))
    else:
        src, cap = args.cam, cv2.VideoCapture(args.cam)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera: {src}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"[INFO] Camera : {src}")
    return cap


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        pc_ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        pc_ip = "127.0.0.1"

    net, _     = load_model(args.checkpoint)
    worker     = InferenceWorker(net)
    worker.temperature = args.temperature
    saver      = AsyncSaveWorker()
    streamer   = MJPEGStreamServer(port=args.port)

    worker.start()
    saver.start()
    streamer.start()
    print(f"[INFO] Mobile stream  ->  http://{pc_ip}:{args.port}")

    cap        = open_camera(args)
    cam_reader = CameraReader(cap)
    cam_reader.start()

    # ── mutable runtime config ─────────────────────────────────────────────────
    conf_thresh = args.conf_thresh
    temperature = args.temperature

    fsm = InferenceFSM(
        conf_thresh  = conf_thresh,
        hold_frames  = args.hold_frames,
        decay_frames = args.decay_frames,
    )

    PANEL_W = 330
    WIN     = "Skin Disease Analyzer | EfficientFormerV2"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    results    = [(CLASSES[i], 0.0) for i in range(TOPK)]
    full_probs = np.ones(NUM_CLASSES, dtype=np.float32) / NUM_CLASSES
    ema_probs  = [0.0] * TOPK
    fps        = 0.0
    inf_ms     = 0.0
    raw        = None
    frame_cnt  = 0
    stream_tick = 0
    t_fps       = time.time()
    t_inf_send  = time.time()
    t_last_save = 0.0
    flash_until = 0.0
    flash_label = ""
    ood_flag    = True    # start conservative: reject until model responds
    mse         = 0.0

    prev_roi_thumb = None
    last_motion_t  = time.time()

    print(
        f"[INFO] Ready.  "
        f"conf={conf_thresh*100:.0f}%  "
        f"ood-maxp={args.ood_thresh*100:.0f}%  "
        f"ood-ent={args.ood_entropy:.2f}  "
        f"temp={temperature:.1f}  "
        f"hold={args.hold_frames}f"
    )

    while True:
        # ── frame grab ────────────────────────────────────────────────────────
        if fsm.state != State.FROZEN:
            frame = cam_reader.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue
            raw = frame

        display      = raw.copy()
        cam_h, cam_w = display.shape[:2]
        roi_bgr      = crop_roi(display)

        # ── motion detection (32×32 grayscale MSE) ────────────────────────────
        roi_thumb = cv2.resize(
            cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), (32, 32)
        ).astype(np.float32)
        if prev_roi_thumb is not None:
            mse = float(np.mean((roi_thumb - prev_roi_thumb) ** 2))
            if mse >= MOTION_MSE:
                last_motion_t = time.time()
        prev_roi_thumb = roi_thumb
        scene_active = (time.time() - last_motion_t) < MOTION_WINDOW

        # ── push ROI & collect latest result ──────────────────────────────────
        worker.push_frame(roi_bgr)
        new = worker.get_result()

        if new is not None:
            inf_ms        = (time.time() - t_inf_send) * 1000
            t_inf_send    = time.time()
            results, full_probs = new
            ood_flag = detect_ood(full_probs, args.ood_thresh, args.ood_entropy)

            for i, (_, p) in enumerate(results):
                alpha = EMA_ALPHA if p >= ema_probs[i] else EMA_DECAY
                ema_probs[i] = alpha * p + (1 - alpha) * ema_probs[i]

        # ── FSM step ──────────────────────────────────────────────────────────
        fsm.conf_thresh = conf_thresh
        cur_state = fsm.update(ema_probs[0], ood_flag, scene_active)

        # bleed EMA when idle (no skin present)
        if cur_state == State.IDLE:
            ema_probs = [v * 0.7 for v in ema_probs]

        # ── FPS ───────────────────────────────────────────────────────────────
        frame_cnt += 1
        now = time.time()
        dt  = now - t_fps
        if dt >= 0.5:
            fps       = frame_cnt / dt
            t_fps     = now
            frame_cnt = 0

        # ── auto-save (only in DETECTED state above confirm threshold) ────────
        pending_save = None
        if cur_state == State.DETECTED and new is not None:
            if ema_probs[0] >= args.confirm_thresh and now - t_last_save >= AUTO_SAVE_COOLDOWN:
                t_last_save  = now
                stamp        = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                clean        = results[0][0].replace(" ", "_").replace("/", "-")[:20]
                pending_save = os.path.join(args.output_dir, f"{clean}_{stamp}.png")

        # ── render ────────────────────────────────────────────────────────────
        canvas = np.empty((cam_h, cam_w + PANEL_W, 3), dtype=np.uint8)
        canvas[:, :cam_w] = display

        draw_roi_box(
            canvas[:, :cam_w], cam_w, cam_h,
            state=cur_state, top_conf=ema_probs[0], streak_pct=fsm.streak_progress,
        )
        draw_bottom_bar(canvas[:, :cam_w], cur_state, results[0][0], ema_probs[0])
        draw_panel(
            canvas, results, ema_probs, fps, inf_ms,
            cur_state, conf_thresh, temperature, ood_flag,
            cam_w, PANEL_W, cam_h,
        )

        # save-flash banner
        if now < flash_until:
            short  = (flash_label[:40] + "...") if len(flash_label) > 41 else flash_label
            banner = f"  SAVED: {short}  ({ema_probs[0]*100:.0f}%)  "
            (bw, bh), _ = cv2.getTextSize(banner, FONT, FM, 2)
            bx = (cam_w + PANEL_W - bw) // 2
            by = 40
            cv2.rectangle(canvas, (bx - 8, by - bh - 6), (bx + bw + 8, by + 8), (0, 180, 60), -1)
            _text(canvas, banner, (bx, by), FM, (255, 255, 255), 2)

        stream_tick += 1
        if stream_tick >= STREAM_EVERY:
            streamer.push_frame(canvas)
            stream_tick = 0
        cv2.imshow(WIN, canvas)

        if pending_save:
            saver.save(pending_save, canvas)
            flash_label = results[0][0]
            flash_until = now + 2.0
            print(f"[AUTO-SAVE] {pending_save}")

        # ── keyboard ──────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break

        elif key == ord(' '):
            fsm.toggle_freeze()
            print(f"[FSM] {'Frozen' if fsm.state == State.FROZEN else 'Resumed'}")

        elif key in (ord('s'), ord('S')):
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            clean = results[0][0].replace(" ", "_").replace("/", "-")[:20]
            p = os.path.join(args.output_dir, f"manual_{clean}_{stamp}.png")
            saver.save(p, canvas)
            flash_label = results[0][0]
            flash_until = now + 2.0
            t_last_save = now
            print(f"[MANUAL-SAVE] {p}")

        elif key in (ord('+'), ord('=')):
            conf_thresh = min(round(conf_thresh + 0.05, 2), 0.95)
            print(f"[THRESH] conf_thresh = {conf_thresh*100:.0f}%")

        elif key in (ord('-'), ord('_')):
            conf_thresh = max(round(conf_thresh - 0.05, 2), 0.05)
            print(f"[THRESH] conf_thresh = {conf_thresh*100:.0f}%")

        elif key == ord('T'):
            temperature = round(min(temperature + 0.1, 5.0), 1)
            worker.temperature = temperature
            print(f"[TEMP] temperature = {temperature:.1f}")

        elif key == ord('t'):
            temperature = round(max(temperature - 0.1, 0.1), 1)
            worker.temperature = temperature
            print(f"[TEMP] temperature = {temperature:.1f}")

    # ── cleanup ───────────────────────────────────────────────────────────────
    cam_reader.stop()
    worker.stop()
    saver.stop()
    cap.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
