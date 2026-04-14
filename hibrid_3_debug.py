# -*- coding: utf-8 -*-
"""
SMARTCLASSROOM DEBUG CAPTURE - FIXED VERSION

FIXES (based on your debug dumps):
1) Cross-mic gating now uses PRE-NORMALIZATION RMS (and/or HP-only RMS),
   so it can actually gate weak leakage channel.
2) Speaker embedding windowing more tolerant for short segments:
   - win_min_sec lowered to 0.50 (from 0.70)
   - optional fallback for segments >= 0.35 sec: use single window (no hop) to still embed.

Outputs:
- Main summary remains JSONL
- Per chunk: cap_XXXXXX.json contains detailed intermediate values
- Audio capture saved to WAV then converted to MP3 via ffmpeg (fallback keep WAV)

"""

import os
import re
import sys
import math
import json
import time
import queue
import hashlib
import threading
import traceback
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# audio
try:
    import sounddevice as sd
except Exception:
    sd = None

# torch
try:
    import torch
except Exception:
    torch = None

# SpeechBrain ECAPA
try:
    from speechbrain.inference.speaker import EncoderClassifier
except Exception:
    EncoderClassifier = None

# Faster-Whisper
try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None

# HF emotion
try:
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
except Exception:
    AutoFeatureExtractor = None
    AutoModelForAudioClassification = None

# WAV writer
try:
    import soundfile as sf
except Exception:
    sf = None


# =========================
# CONFIG
# =========================
@dataclass
class Config:
    # Audio
    device_index: Optional[int] = None
    channels: int = 2
    record_sr: int = 16000
    dtype: str = "float32"

    # Chunking
    chunk_sec: float = 5
    chunk_overlap_sec: float = 1
    max_queue_chunks: int = 64

    # Preprocess
    apply_highpass: bool = True
    highpass_hz: float = 80.0

    # Light normalize target (untuk VAD)
    rms_target_light: float = 0.04

    # VAD
    vad_frame_ms: int = 30
    vad_noise_probe_sec: float = 0.6
    vad_energy_mult: float = 2.5
    vad_energy_floor: float = 1e-6
    vad_pad_ms: int = 250
    vad_merge_gap_ms: int = 300
    vad_min_speech_ms: int = 350

    # Cross-mic gating (FIXED)
    gating_energy_ratio: float = 0.28
    gating_min_rms: float = 0.006
    gating_use_pre_norm_rms: bool = True     # FIX: gate based on pre-norm RMS
    gating_use_hp_only: bool = True          # gate RMS after HP but before normalize

    # Embedding windows (FIXED)
    win_min_sec: float = 0.50                # FIX: lowered from 0.70
    win_max_sec: float = 3.0
    win_hop_sec: float = 0.4
    embed_short_fallback_sec: float = 0.40   # FIX: allow single window if >= this

    # Speaker thresholds
    sim_threshold: float = 0.56
    sim_high: float = 0.72
    unknown_threshold: float = 0.50

    # DB
    db_path: str = "speaker_db.json"
    model_dir: str = "pretrained_models"

    # ASR
    enable_asr: bool = True
    whisper_model: str = "small"
    whisper_language: Optional[str] = "id"
    asr_min_seg_sec: float = 0.55
    asr_beam_size: int = 7
    asr_vad_filter: bool = True
    asr_condition_on_prev: bool = False
    asr_stitch_window_sec: float = 6.0
    asr_min_text_len: int = 4

    # Emotion
    enable_emotion: bool = True
    emotion_model_hf: str = "superb/wav2vec2-base-superb-er"
    emotion_audio_weight: float = 0.78
    emotion_text_max_boost: float = 0.35
    emotion_text_min_conf: float = 0.35

    # Dedup
    dedup_time_window_sec: float = 6.0
    dedup_min_text_len: int = 6
    dedup_similar_prefix_len: int = 16

    # Logging
    log_dir: str = "logs"
    session_tag: str = ""
    jsonl_flush_every: int = 1
    jsonl_flush_sec: float = 1.0

    # Debug dump
    debug_dump_enabled: bool = True
    debug_dump_dir: str = "debug_dumps"
    debug_dump_include_arrays: bool = False
    debug_dump_topk_speakers: int = 5

    # Audio capture save
    save_audio_capture: bool = True
    audio_wav_fallback: bool = True
    ffmpeg_path: str = "ffmpeg"

    # Print
    print_realtime_summary: bool = True
    print_debug: bool = False


cfg = Config()


# =========================
# UTILS
# =========================
def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))

def energy_rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(x * x) + 1e-12))

def ensure_2ch(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    return x

def safe_makedirs(p: str):
    if p and not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def json_dump_atomic(path: str, obj: Dict[str, Any]):
    safe_makedirs(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# =========================
# PREPROCESS
# =========================
def _highpass_alpha(sr: int, hz: float) -> float:
    if hz <= 0:
        return 0.0
    rc = 1.0 / (2.0 * math.pi * hz)
    dt = 1.0 / float(sr)
    return float(rc / (rc + dt))

def highpass_1pole(x: np.ndarray, sr: int, hz: float) -> np.ndarray:
    if hz <= 0:
        return x.astype(np.float32)
    alpha = _highpass_alpha(sr, hz)
    x = x.astype(np.float32)
    y = np.zeros_like(x, dtype=np.float32)
    prev_y = 0.0
    prev_x = float(x[0]) if len(x) else 0.0
    for i in range(len(x)):
        xi = float(x[i])
        prev_y = alpha * (prev_y + xi - prev_x)
        y[i] = prev_y
        prev_x = xi
    return y

def normalize_rms(x: np.ndarray, target: float) -> Tuple[np.ndarray, float, float]:
    r = energy_rms(x)
    if r < 1e-9:
        return x.astype(np.float32), float(r), 1.0
    g = float(target / r)
    return (x.astype(np.float32) * g).astype(np.float32), float(r), float(g)

def preprocess_light_for_vad(x: np.ndarray, sr: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Returns (y_norm, meta)
    meta includes:
      - rms_in
      - rms_after_hp
      - rms_before_norm (same as rms_after_hp)
      - norm_gain
      - rms_out
      - highpass_alpha
    """
    meta: Dict[str, Any] = {}
    xin = x.astype(np.float32)
    meta["rms_in"] = energy_rms(xin)

    y = xin
    if cfg.apply_highpass:
        meta["highpass_hz"] = cfg.highpass_hz
        meta["highpass_alpha"] = _highpass_alpha(sr, cfg.highpass_hz)
        y = highpass_1pole(y, sr, cfg.highpass_hz)

    meta["rms_after_hp"] = energy_rms(y)

    y_norm, rms_before_norm, gain = normalize_rms(y, cfg.rms_target_light)
    meta["norm_target"] = cfg.rms_target_light
    meta["rms_before_norm"] = float(rms_before_norm)
    meta["norm_gain"] = float(gain)
    meta["rms_out"] = energy_rms(y_norm)
    return y_norm, meta

def preprocess_for_ecapa(x: np.ndarray, sr: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    y = x.astype(np.float32)
    meta["rms_in"] = energy_rms(y)
    if cfg.apply_highpass:
        meta["highpass_hz"] = cfg.highpass_hz
        meta["highpass_alpha"] = _highpass_alpha(sr, cfg.highpass_hz)
        y = highpass_1pole(y, sr, cfg.highpass_hz)
    meta["rms_after_hp"] = energy_rms(y)
    y, rms_before_norm, gain = normalize_rms(y, 0.06)
    meta["norm_target"] = 0.06
    meta["rms_before_norm"] = float(rms_before_norm)
    meta["norm_gain"] = float(gain)
    meta["rms_out"] = energy_rms(y)
    return y, meta

def preprocess_for_asr_emo(x: np.ndarray, sr: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    y = x.astype(np.float32)
    meta["rms_in"] = energy_rms(y)
    if cfg.apply_highpass:
        meta["highpass_hz"] = cfg.highpass_hz
        meta["highpass_alpha"] = _highpass_alpha(sr, cfg.highpass_hz)
        y = highpass_1pole(y, sr, cfg.highpass_hz)
    meta["rms_after_hp"] = energy_rms(y)
    y, rms_before_norm, gain = normalize_rms(y, 0.05)
    meta["norm_target"] = 0.05
    meta["rms_before_norm"] = float(rms_before_norm)
    meta["norm_gain"] = float(gain)
    meta["rms_out"] = energy_rms(y)
    return y, meta


# =========================
# VAD (energy adaptive)
# =========================
def _frame_energy(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    n = len(x)
    if n < frame:
        return np.array([], dtype=np.float32)
    m = 1 + (n - frame) // hop
    out = np.zeros((m,), dtype=np.float32)
    for i in range(m):
        a = i * hop
        b = a + frame
        w = x[a:b]
        out[i] = float(np.mean(w * w))
    return out

def vad_adaptive_energy(x: np.ndarray, sr: int) -> Dict[str, Any]:
    frame = int(cfg.vad_frame_ms * sr / 1000.0)
    hop = frame
    if frame < 16:
        frame = 16

    e = _frame_energy(x, frame, hop)
    if e.size == 0:
        return {"segments": [], "thr": 0.0, "ratio": 0.0,
                "debug": {"frame": frame, "hop": hop, "e_len": 0}}

    probe = int(cfg.vad_noise_probe_sec * sr)
    probe_frames = max(1, probe // hop)
    e_probe = e[: min(len(e), probe_frames)]
    noise_e = float(np.median(e_probe)) if len(e_probe) else 0.0
    thr = max(cfg.vad_energy_floor, noise_e * cfg.vad_energy_mult)

    speech_mask = (e >= thr).astype(np.int32)

    pad = int(cfg.vad_pad_ms / 1000.0 * sr)
    merge_gap = int(cfg.vad_merge_gap_ms / 1000.0 * sr)
    min_len = int(cfg.vad_min_speech_ms / 1000.0 * sr)

    segs = []
    in_s = False
    s0 = 0
    for i, v in enumerate(speech_mask):
        if v and not in_s:
            in_s = True
            s0 = i * hop
        if in_s and (v == 0):
            in_s = False
            s1 = i * hop
            segs.append((s0, s1))
    if in_s:
        segs.append((s0, len(x)))

    segs2 = []
    for a, b in segs:
        a2 = max(0, a - pad)
        b2 = min(len(x), b + pad)
        if b2 - a2 >= min_len:
            segs2.append((a2, b2))

    merged: List[List[int]] = []
    for a, b in segs2:
        if not merged:
            merged.append([a, b])
        else:
            pa, pb = merged[-1]
            if a - pb <= merge_gap:
                merged[-1][1] = max(pb, b)
            else:
                merged.append([a, b])

    merged_t = [(int(a), int(b)) for a, b in merged]
    ratio = float(np.mean(speech_mask)) if speech_mask.size else 0.0

    dbg = {
        "frame": int(frame),
        "hop": int(hop),
        "probe_frames": int(probe_frames),
        "noise_e_median": float(noise_e),
        "thr": float(thr),
        "mask_ratio": float(ratio),
        "segments_raw": [(int(a), int(b)) for (a, b) in segs],
        "segments_padded_filtered": [(int(a), int(b)) for (a, b) in segs2],
        "segments_merged": merged_t,
        "e_stats": {
            "len": int(len(e)),
            "min": float(np.min(e)),
            "p50": float(np.median(e)),
            "p90": float(np.percentile(e, 90)),
            "max": float(np.max(e)),
        }
    }
    if cfg.debug_dump_include_arrays:
        dbg["energies"] = [float(v) for v in e.tolist()]
        dbg["mask"] = [int(v) for v in speech_mask.tolist()]

    return {"segments": merged_t, "thr": float(thr), "ratio": ratio, "debug": dbg}


# =========================
# CROSS-MIC GATING (FIXED)
# =========================
def cross_mic_gate_fixed(
    stereo_norm_for_vad: np.ndarray,
    sr: int,
    pre_norm_rms0: float,
    pre_norm_rms1: float,
    hp_only_rms0: Optional[float] = None,
    hp_only_rms1: Optional[float] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    FIX: gating decision uses PRE-NORM RMS (and optionally HP-only RMS),
         but the returned audio is still the normalized stereo used for VAD.
    """
    x = ensure_2ch(stereo_norm_for_vad)
    meta: Dict[str, Any] = {
        "gating_min_rms": float(cfg.gating_min_rms),
        "gating_energy_ratio": float(cfg.gating_energy_ratio),
        "use_pre_norm_rms": bool(cfg.gating_use_pre_norm_rms),
        "use_hp_only": bool(cfg.gating_use_hp_only),
        "pre_norm_rms0": float(pre_norm_rms0),
        "pre_norm_rms1": float(pre_norm_rms1),
        "hp_only_rms0": float(hp_only_rms0) if hp_only_rms0 is not None else None,
        "hp_only_rms1": float(hp_only_rms1) if hp_only_rms1 is not None else None,
        "decision_rms0": None,
        "decision_rms1": None,
        "strong": None,
        "weak": None,
        "rs": None,
        "rw": None,
        "condition_rw_lt_ratio_rs": None,
        "gated": None,
    }

    # Choose RMS source for decision
    r0 = pre_norm_rms0
    r1 = pre_norm_rms1
    if cfg.gating_use_hp_only and (hp_only_rms0 is not None) and (hp_only_rms1 is not None):
        r0 = hp_only_rms0
        r1 = hp_only_rms1

    meta["decision_rms0"] = float(r0)
    meta["decision_rms1"] = float(r1)

    if max(r0, r1) < cfg.gating_min_rms:
        meta["gated"] = "none_low_rms"
        return x, meta

    if r0 >= r1:
        strong, weak = 0, 1
        rs, rw = r0, r1
    else:
        strong, weak = 1, 0
        rs, rw = r1, r0

    meta["strong"] = int(strong)
    meta["weak"] = int(weak)
    meta["rs"] = float(rs)
    meta["rw"] = float(rw)
    meta["condition_rw_lt_ratio_rs"] = bool(rw < cfg.gating_energy_ratio * rs)

    if rw < cfg.gating_energy_ratio * rs:
        y = x.copy()
        y[:, weak] = 0.0
        meta["gated"] = f"ch{weak}_off"
        return y, meta

    meta["gated"] = "none"
    return x, meta


# =========================
# SPEAKER DB
# =========================
class SpeakerDatabase:
    def __init__(self, path: str):
        self.path = path
        self.speakers: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            print(f"[DB] New DB (not found): {self.path}")
            self.speakers = {}
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.speakers = data.get("speakers", data if isinstance(data, dict) else {})
        except Exception as e:
            print("[DB] load failed, starting empty:", repr(e))
            self.speakers = {}

    def save(self):
        safe_makedirs(os.path.dirname(self.path) or ".")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"speakers": self.speakers}, f, ensure_ascii=False, indent=2)

    def get_all(self) -> List[str]:
        return sorted(list(self.speakers.keys()))

    def add_embeddings(self, name: str, embs: List[np.ndarray], meta: Optional[Dict[str, Any]] = None):
        if name not in self.speakers:
            self.speakers[name] = {"embeddings": [], "meta": {}}
        for e in embs:
            self.speakers[name]["embeddings"].append(e.astype(np.float32).tolist())
        if meta:
            self.speakers[name]["meta"].update(meta)
        self.speakers[name]["meta"]["embedding_count"] = len(self.speakers[name]["embeddings"])
        self.save()

    def centroid(self, name: str) -> Optional[np.ndarray]:
        sp = self.speakers.get(name)
        if not sp:
            return None
        embs = sp.get("embeddings", [])
        if not embs:
            return None
        a = np.array(embs, dtype=np.float32)
        c = np.mean(a, axis=0)
        c = c / (np.linalg.norm(c) + 1e-12)
        return c

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))


# =========================
# MODELS LOAD
# =========================
def get_best_device() -> str:
    if torch is None:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

def load_ecapa() -> EncoderClassifier:
    if EncoderClassifier is None or torch is None:
        raise RuntimeError("SpeechBrain/Torch not available. pip install speechbrain torch")
    safe_makedirs(cfg.model_dir)
    device = get_best_device()
    print(f"[MODEL] Loading ECAPA-TDNN (device={device})...")
    m = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.join(cfg.model_dir, "ecapa_voxceleb"),
        run_opts={"device": device},
    )
    m.eval()
    return m


# =========================
# ASR
# =========================
class WhisperASR:
    def __init__(self):
        self.available = False
        self.model = None
        if not cfg.enable_asr:
            return
        if WhisperModel is None:
            print("[ASR] faster-whisper not installed.")
            return

        device = get_best_device()
        compute_type = "float16" if device == "cuda" else "int8"
        self.device = device
        self.compute_type = compute_type

        try:
            self.model = WhisperModel(cfg.whisper_model, device=device, compute_type=compute_type)
            self.available = True
            print(f"[ASR] Faster-Whisper loaded: {cfg.whisper_model} ({device}, {compute_type})")
        except Exception as e:
            print("[ASR] load failed:", repr(e))
            self.available = False

    def transcribe(self, x: np.ndarray, sr: int) -> Tuple[str, float, Dict[str, Any]]:
        if not self.available or self.model is None:
            return "", 0.0, {"available": False}

        dbg: Dict[str, Any] = {"available": True, "segments": []}
        try:
            wav = x.astype(np.float32).flatten()
            segments, info = self.model.transcribe(
                wav,
                language=cfg.whisper_language,
                vad_filter=cfg.asr_vad_filter,
                beam_size=cfg.asr_beam_size,
                condition_on_previous_text=cfg.asr_condition_on_prev,
            )
            texts = []
            confs = []
            for s in segments:
                t = (s.text or "").strip()
                lp = getattr(s, "avg_logprob", None)
                dbg["segments"].append({
                    "text": t,
                    "avg_logprob": float(lp) if lp is not None else None,
                    "start": float(getattr(s, "start", 0.0)) if getattr(s, "start", None) is not None else None,
                    "end": float(getattr(s, "end", 0.0)) if getattr(s, "end", None) is not None else None,
                })
                if t:
                    texts.append(t)
                if lp is not None:
                    confs.append(clamp((lp + 5.0) / 5.0, 0.0, 1.0))

            text = " ".join(texts).strip()
            conf = float(np.mean(confs)) if confs else 0.6
            dbg["joined_text"] = text
            dbg["conf_list"] = [float(c) for c in confs]
            dbg["conf_mean"] = float(conf)
            return text, float(conf), dbg
        except Exception as e:
            dbg["error"] = repr(e)
            return "", 0.0, dbg


# =========================
# EMOTION
# =========================
class EmotionAudioHF:
    def __init__(self):
        self.available = False
        self.feat = None
        self.model = None
        if not cfg.enable_emotion:
            return
        if AutoFeatureExtractor is None or AutoModelForAudioClassification is None or torch is None:
            print("[EMO] transformers/torch not available.")
            return

        self.device = get_best_device()
        try:
            self.feat = AutoFeatureExtractor.from_pretrained(cfg.emotion_model_hf)
            self.model = AutoModelForAudioClassification.from_pretrained(cfg.emotion_model_hf).to(self.device)
            self.model.eval()
            self.available = True
            print(f"[EMO] HF emotion loaded: {cfg.emotion_model_hf} ({self.device})")
        except Exception as e:
            print("[EMO] HF emotion load failed:", repr(e))
            self.available = False

    def proba(self, x: np.ndarray, sr: int) -> Tuple[Dict[str, float], Dict[str, Any]]:
        if not self.available or self.model is None or self.feat is None:
            return {"neutral": 1.0, "happy": 0.0, "sad": 0.0, "angry": 0.0}, {"available": False}

        dbg: Dict[str, Any] = {"available": True}
        try:
            wav = x.astype(np.float32)
            target_sr = int(getattr(self.feat, "sampling_rate", 16000))
            dbg["feature_extractor_sr"] = int(target_sr)
            if sr != target_sr:
                from scipy.signal import resample_poly
                g = math.gcd(sr, target_sr)
                wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
                dbg["resampled"] = True
                dbg["resample_gcd"] = int(g)
            else:
                dbg["resampled"] = False

            inp = self.feat(wav, sampling_rate=target_sr, return_tensors="pt", padding=True)
            if self.device == "cuda":
                inp = {k: v.cuda() for k, v in inp.items()}

            with torch.no_grad():
                logits = self.model(**inp).logits
            p = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()

            id2lab = getattr(self.model.config, "id2label", {})
            out = {"neutral": 0.0, "happy": 0.0, "sad": 0.0, "angry": 0.0}
            raw_labels = []
            for i, pi in enumerate(p.tolist()):
                lab = str(id2lab.get(i, str(i))).lower()
                raw_labels.append({"i": int(i), "lab": lab, "p": float(pi)})
                if lab in ("neu", "neutral"):
                    out["neutral"] += float(pi)
                elif lab in ("hap", "happy"):
                    out["happy"] += float(pi)
                elif lab in ("sad",):
                    out["sad"] += float(pi)
                elif lab in ("ang", "angry"):
                    out["angry"] += float(pi)
                else:
                    out["neutral"] += float(pi) * 0.25

            dbg["raw_label_probs"] = raw_labels if cfg.debug_dump_include_arrays else raw_labels[:12]
            s = sum(out.values()) + 1e-12
            for k in out:
                out[k] /= s
            dbg["mapped_probs"] = {k: float(v) for k, v in out.items()}
            return out, dbg
        except Exception as e:
            return {"neutral": 1.0, "happy": 0.0, "sad": 0.0, "angry": 0.0}, {"available": True, "error": repr(e)}

class EmotionTextLexicon:
    def __init__(self):
        self.lex = {
            "happy": ["senang", "gembira", "bahagia", "lucu", "hebat", "mantap", "asik", "keren", "seru", "wow", "haha", "tertawa"],
            "sad": ["sedih", "kecewa", "capek", "lelah", "menangis", "galau", "hampa", "sunyi"],
            "angry": ["marah", "kesal", "dongkol", "benci", "muak", "emosi"],
        }
        self.neg = set(["tidak", "nggak", "gak", "ga", "bukan", "jangan", "tak"])

    def score(self, text: str) -> Tuple[Dict[str, float], float, Dict[str, Any]]:
        dbg: Dict[str, Any] = {"text": text}
        t = (text or "").lower().strip()
        if not t:
            return ({"neutral": 0.70, "happy": 0.10, "sad": 0.10, "angry": 0.10}, 0.0, {"empty": True})

        words = re.findall(r"[a-zA-ZÀ-ÿ']+", t)
        hits = {"happy": 0, "sad": 0, "angry": 0}
        hit_words: Dict[str, List[str]] = {"happy": [], "sad": [], "angry": []}

        def is_negated(idx: int) -> bool:
            w0 = words[idx - 1] if idx - 1 >= 0 else ""
            w1 = words[idx - 2] if idx - 2 >= 0 else ""
            return (w0 in self.neg) or (w1 in self.neg)

        for i, w in enumerate(words):
            for lab, kws in self.lex.items():
                if w in kws and not is_negated(i):
                    hits[lab] += 1
                    hit_words[lab].append(w)

        dbg["hits"] = {k: int(v) for k, v in hits.items()}
        dbg["hit_words"] = hit_words

        total = hits["happy"] + hits["sad"] + hits["angry"]
        if total == 0:
            return ({"neutral": 0.70, "happy": 0.10, "sad": 0.10, "angry": 0.10}, 0.0, dbg)

        base = np.array([hits["happy"], hits["sad"], hits["angry"]], dtype=np.float32) + 0.5
        base = base / float(np.sum(base))
        probs = {
            "neutral": 0.15,
            "happy": float(base[0] * 0.85),
            "sad": float(base[1] * 0.85),
            "angry": float(base[2] * 0.85),
        }
        strength = clamp(total / 3.0, 0.0, 1.0)
        s = sum(probs.values()) + 1e-12
        for k in probs:
            probs[k] /= s
        dbg["strength"] = float(strength)
        dbg["probs"] = {k: float(v) for k, v in probs.items()}
        return probs, strength, dbg

class EmotionHybrid:
    def __init__(self):
        self.audio = EmotionAudioHF()
        self.text = EmotionTextLexicon()
        self.template_blacklist = [
            "terima kasih telah menonton",
            "jangan lupa like dan subscribe",
        ]

    def _text_is_garbage(self, text: str) -> Tuple[bool, Dict[str, Any]]:
        t = (text or "").lower().strip()
        if not t or len(t) < cfg.asr_min_text_len:
            return True, {"reason": "too_short_or_empty", "len": len(t)}
        for b in self.template_blacklist:
            if b in t:
                return True, {"reason": "template_blacklist", "hit": b}
        return False, {"reason": "ok", "len": len(t)}

    def predict(self, x: np.ndarray, sr: int, text: str, text_conf: float) -> Dict[str, Any]:
        pa, pa_dbg = self.audio.proba(x, sr)

        is_garb, garb_dbg = self._text_is_garbage(text)
        if is_garb:
            pt = {"neutral": 1.0, "happy": 0.0, "sad": 0.0, "angry": 0.0}
            kw_strength = 0.0
            conf = 0.0
            pt_dbg = {"garbage": True, **garb_dbg}
        else:
            pt, kw_strength, pt_dbg = self.text.score(text)
            conf = clamp(text_conf, 0.0, 1.0)
            pt_dbg["garbage"] = False
            pt_dbg.update(garb_dbg)

        a0 = clamp(cfg.emotion_audio_weight, 0.0, 1.0)
        base_text = 1.0 - a0

        conf_gate = 0.0
        if conf >= cfg.emotion_text_min_conf:
            conf_gate = clamp((conf - cfg.emotion_text_min_conf) / (1.0 - cfg.emotion_text_min_conf + 1e-12), 0.0, 1.0)

        boost = cfg.emotion_text_max_boost * kw_strength * conf_gate
        text_w = clamp(base_text + boost, 0.0, 0.60)
        audio_w = 1.0 - text_w

        mix = {k: (audio_w * pa.get(k, 0.0) + text_w * pt.get(k, 0.0)) for k in pa.keys()}
        lab = max(mix.keys(), key=lambda k: mix[k])

        return {
            "label": lab,
            "score": float(mix[lab]),
            "proba": {k: float(v) for k, v in mix.items()},
            "audio_weight": float(audio_w),
            "text_weight": float(text_w),
            "keyword_strength": float(kw_strength),
            "asr_conf": float(conf),
            "conf_gate": float(conf_gate),
            "boost": float(boost),
            "debug": {"audio": pa_dbg, "text": pt_dbg},
        }


# =========================
# DEDUP + STITCH
# =========================
class Deduplicator:
    def __init__(self):
        self.recent: List[Tuple[float, str, str]] = []

    def _hash(self, s: str) -> str:
        return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:12]

    def filter_segments(self, segs: List[Dict[str, Any]], now: float) -> List[Dict[str, Any]]:
        self.recent = [(t, h, p) for (t, h, p) in self.recent if (now - t) <= cfg.dedup_time_window_sec]
        out = []
        for s in segs:
            txt = (s.get("text") or "").strip()
            if len(txt) < cfg.dedup_min_text_len:
                out.append(s)
                continue
            prefix = txt[: cfg.dedup_similar_prefix_len].lower()
            h = self._hash(txt.lower())
            if any(h == h0 or prefix == p0 for (_, h0, p0) in self.recent):
                continue
            out.append(s)
            self.recent.append((now, h, prefix))
        return out

class ASRStitcher:
    def __init__(self):
        self.hist: Dict[int, List[Tuple[float, str]]] = {0: [], 1: []}

    @staticmethod
    def _norm(t: str) -> str:
        return re.sub(r"\s+", " ", (t or "").strip())

    def stitch(self, ch: int, text: str, now: float) -> Tuple[str, Dict[str, Any]]:
        dbg = {"before": text, "after": text, "action": "none"}
        text = self._norm(text)
        if not text:
            dbg["after"] = ""
            return "", dbg

        self.hist[ch] = [(t, s) for (t, s) in self.hist[ch] if (now - t) <= cfg.asr_stitch_window_sec]
        if self.hist[ch]:
            last = self.hist[ch][-1][1]
            dbg["last"] = last
            if len(last) >= 8 and text.lower().startswith(last.lower()[: min(len(last), 24)]):
                if last.lower() in text.lower() and len(last) <= len(text):
                    idx = text.lower().find(last.lower())
                    cut = idx + len(last)
                    tail = text[cut:].strip()
                    if tail:
                        dbg["action"] = "trim_prefix_by_last"
                        dbg["trim_cut_index"] = int(cut)
                        text = tail

        self.hist[ch].append((now, text))
        dbg["after"] = text
        return text, dbg


# =========================
# ENGINE (FIXED)
# =========================
class SmartEngine:
    def __init__(self, ecapa: EncoderClassifier, db: SpeakerDatabase):
        self.ecapa = ecapa
        self.db = db
        self.asr = WhisperASR() if cfg.enable_asr else None
        self.emo = EmotionHybrid() if cfg.enable_emotion else None
        self.asr_stitch = ASRStitcher()

    def _embed_windows(self, x: np.ndarray, sr: int) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        FIX: tolerate short segments
          - win_min_sec lowered
          - if L < win_min but >= embed_short_fallback_sec, do single window [0:L]
        """
        L = int(len(x))
        win_min = int(cfg.win_min_sec * sr)
        win_max = int(cfg.win_max_sec * sr)
        hop = max(1, int(cfg.win_hop_sec * sr))
        fallback_min = int(cfg.embed_short_fallback_sec * sr)

        dbg: Dict[str, Any] = {
            "L": int(L),
            "win_min": int(win_min),
            "win_max": int(win_max),
            "hop": int(hop),
            "fallback_min": int(fallback_min),
            "windows": [],
            "emb_count": 0,
        }

        # short fallback
        wins: List[Tuple[int, int]] = []
        if L < win_min:
            if L >= fallback_min:
                wins = [(0, L)]
                dbg["short_fallback"] = True
            else:
                dbg["reason"] = "too_short_for_win_min_and_fallback"
                return [], dbg
        else:
            dbg["short_fallback"] = False
            a = 0
            while a < L:
                b = min(L, a + win_max)
                if b - a >= win_min:
                    wins.append((a, b))
                if b == L:
                    break
                a += hop

        if not wins:
            dbg["reason"] = "no_windows_generated"
            return [], dbg

        embs: List[np.ndarray] = []
        device = get_best_device()
        for a, b in wins:
            seg = x[a:b]
            seg_pp, pp_meta = preprocess_for_ecapa(seg, sr)

            with torch.no_grad():
                wav = torch.from_numpy(seg_pp).float().unsqueeze(0)
                if device == "cuda":
                    wav = wav.cuda()
                emb = self.ecapa.encode_batch(wav).squeeze().detach().cpu().numpy().astype(np.float32)

            emb_norm_before = float(np.linalg.norm(emb))
            emb = emb / (np.linalg.norm(emb) + 1e-12)
            dbg["windows"].append({
                "a": int(a), "b": int(b),
                "sec_a": float(a / sr), "sec_b": float(b / sr),
                "preprocess": pp_meta,
                "emb_norm_before": float(emb_norm_before),
                "emb_norm_after": float(np.linalg.norm(emb)),
            })
            embs.append(emb)

        dbg["emb_count"] = int(len(embs))
        return embs, dbg

    def _identify(self, emb: np.ndarray) -> Dict[str, Any]:
        names = self.db.get_all()
        if not names:
            return {"speaker": "UNKNOWN", "sim": -1.0, "label": "very_low", "candidates": [],
                    "note": "DB empty or not loaded. Please enroll speakers."}

        sims = []
        for n in names:
            c = self.db.centroid(n)
            if c is None:
                continue
            sims.append((n, cosine_sim(emb, c)))
        sims.sort(key=lambda t: t[1], reverse=True)

        topk = sims[: max(1, int(cfg.debug_dump_topk_speakers))]
        best_name, best_sim = topk[0] if topk else ("UNKNOWN", -1.0)

        if best_sim >= cfg.sim_high:
            lab = "high"
        elif best_sim >= cfg.sim_threshold:
            lab = "ok"
        elif best_sim >= cfg.unknown_threshold:
            lab = "low"
            best_name = "UNKNOWN"
        else:
            lab = "very_low"
            best_name = "UNKNOWN"

        return {
            "speaker": best_name,
            "sim": float(best_sim),
            "label": lab,
            "candidates": [{"name": n, "sim": float(s)} for (n, s) in topk],
            "thresholds": {
                "sim_high": float(cfg.sim_high),
                "sim_threshold": float(cfg.sim_threshold),
                "unknown_threshold": float(cfg.unknown_threshold),
            }
        }

    def process_stereo_chunk(self, stereo: np.ndarray, sr: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Returns:
          (jsonl_result, debug_dump)
        """
        x = ensure_2ch(stereo)

        # RAW RMS (for debug + gating pre-norm)
        raw_rms0 = energy_rms(x[:, 0])
        raw_rms1 = energy_rms(x[:, 1])

        # Light preprocess per channel (HP + normalize)
        ch0_norm, pp0 = preprocess_light_for_vad(x[:, 0], sr)
        ch1_norm, pp1 = preprocess_light_for_vad(x[:, 1], sr)

        # Optional HP-only RMS for gating decision (before normalize)
        hp_only_rms0 = pp0.get("rms_after_hp", None)
        hp_only_rms1 = pp1.get("rms_after_hp", None)

        # stereo normalized used for VAD
        light = np.stack([ch0_norm, ch1_norm], axis=1)

        # FIX: gating decision uses pre-norm RMS / hp-only RMS, but gates normalized stereo
        gated, gate_meta = cross_mic_gate_fixed(
            stereo_norm_for_vad=light,
            sr=sr,
            pre_norm_rms0=raw_rms0,
            pre_norm_rms1=raw_rms1,
            hp_only_rms0=hp_only_rms0,
            hp_only_rms1=hp_only_rms1
        )

        # VAD on gated normalized signals
        vad0 = vad_adaptive_energy(gated[:, 0], sr)
        vad1 = vad_adaptive_energy(gated[:, 1], sr)

        ratio0, ratio1 = vad0["ratio"], vad1["ratio"]
        silent = bool(ratio0 < 0.02 and ratio1 < 0.02)

        dbg: Dict[str, Any] = {
            "sr": int(sr),
            "chunk_samples": int(len(x)),
            "chunk_sec": float(len(x) / sr),
            "raw": {"rms_ch0": float(raw_rms0), "rms_ch1": float(raw_rms1)},
            "preprocess_light": {"ch0": pp0, "ch1": pp1},
            "gating": gate_meta,
            "gated_rms": {"rms0": energy_rms(gated[:, 0]), "rms1": energy_rms(gated[:, 1])},
            "vad": {"ch0": vad0["debug"], "ch1": vad1["debug"]},
            "silent_decision": {
                "ratio0": float(ratio0),
                "ratio1": float(ratio1),
                "rule": "silent if ratio0<0.02 and ratio1<0.02",
                "silent": bool(silent),
            }
        }

        if silent:
            res = {
                "status": "silent",
                "vad": {
                    "ratio0": ratio0, "ratio1": ratio1,
                    "thr0": vad0["thr"], "thr1": vad1["thr"],
                    "gate": gate_meta
                },
                "speaker_stats": {},
                "segments": [],
            }
            dbg["segments_debug"] = []
            return res, dbg

        out_segments: List[Dict[str, Any]] = []
        seg_debug_list: List[Dict[str, Any]] = []
        speaker_stats: Dict[str, Any] = {}

        def handle_channel(ch: int, segs: List[Tuple[int, int]]):
            mono_raw = x[:, ch].astype(np.float32)  # IMPORTANT: raw for embed/ASR/emo
            for (a, b) in segs:
                dur = (b - a) / float(sr)
                seg_dbg: Dict[str, Any] = {
                    "channel": int(ch),
                    "a": int(a), "b": int(b),
                    "start": float(a / sr),
                    "end": float(b / sr),
                    "dur": float(dur),
                    "rms_raw": float(energy_rms(mono_raw[a:b])),
                }

                if dur < (cfg.vad_min_speech_ms / 1000.0):
                    seg_dbg["dropped"] = True
                    seg_dbg["drop_reason"] = "dur_lt_vad_min_speech"
                    seg_debug_list.append(seg_dbg)
                    continue

                seg_raw = mono_raw[a:b]

                # Embedding
                embs, emb_dbg = self._embed_windows(seg_raw, sr)
                seg_dbg["embedding"] = emb_dbg
                if not embs:
                    seg_dbg["dropped"] = True
                    seg_dbg["drop_reason"] = "no_embeddings"
                    seg_debug_list.append(seg_dbg)
                    continue

                emb = np.mean(np.stack(embs, axis=0), axis=0)
                emb_norm_before = float(np.linalg.norm(emb))
                emb = emb / (np.linalg.norm(emb) + 1e-12)
                seg_dbg["embedding"]["seg_mean_norm_before"] = float(emb_norm_before)
                seg_dbg["embedding"]["seg_mean_norm_after"] = float(np.linalg.norm(emb))

                idres = self._identify(emb)
                seg_dbg["speaker_id"] = idres

                # ASR
                text, asr_conf, asr_dbg = "", 0.0, {"skipped": True}
                stitch_dbg = {"skipped": True}
                asr_pp = None
                if self.asr is not None and cfg.enable_asr and dur >= cfg.asr_min_seg_sec:
                    seg_asr, asr_pp = preprocess_for_asr_emo(seg_raw, sr)
                    text, asr_conf, asr_dbg = self.asr.transcribe(seg_asr, sr)
                    text, stitch_dbg = self.asr_stitch.stitch(ch, text, time.time())
                else:
                    asr_dbg = {
                        "skipped": True,
                        "reason": "asr_disabled_or_too_short",
                        "dur": float(dur),
                        "min_dur": float(cfg.asr_min_seg_sec),
                        "enable_asr": bool(cfg.enable_asr),
                        "asr_available": bool(self.asr.available) if self.asr is not None else False
                    }

                # Emotion
                emo_label, emo_score, emo_meta = "", 0.0, {}
                emo_pp = None
                if self.emo is not None and cfg.enable_emotion:
                    seg_emo, emo_pp = preprocess_for_asr_emo(seg_raw, sr)
                    emo = self.emo.predict(seg_emo, sr, text=text, text_conf=asr_conf)
                    emo_label = emo["label"]
                    emo_score = float(emo["score"])
                    emo_meta = emo
                else:
                    emo_meta = {"skipped": True}

                seg_dbg["asr"] = {
                    "preprocess": asr_pp,
                    "raw_debug": asr_dbg,
                    "stitch_debug": stitch_dbg,
                    "text_final": text,
                    "asr_conf": float(asr_conf),
                }
                seg_dbg["emotion"] = {"preprocess": emo_pp, "result": emo_meta}

                seg_out = {
                    "channel": ch,
                    "start": float(a / sr),
                    "end": float(b / sr),
                    "dur": float(dur),
                    "speaker": idres["speaker"],
                    "sim": idres["sim"],
                    "sim_label": idres["label"],
                    "rms": float(energy_rms(seg_raw)),
                    "text": text,
                    "asr_conf": float(asr_conf),
                    "emotion": emo_label,
                    "emotion_score": float(emo_score),
                    "emotion_meta": {
                        "proba": emo_meta.get("proba", {}),
                        "audio_weight": emo_meta.get("audio_weight", None),
                        "text_weight": emo_meta.get("text_weight", None),
                        "keyword_strength": emo_meta.get("keyword_strength", None),
                        "asr_conf": emo_meta.get("asr_conf", None),
                    } if isinstance(emo_meta, dict) else {},
                }
                out_segments.append(seg_out)
                seg_debug_list.append(seg_dbg)

        handle_channel(0, vad0["segments"])
        handle_channel(1, vad1["segments"])

        out_segments.sort(key=lambda d: (d["start"], d["channel"]))

        for s in out_segments:
            sp = s["speaker"]
            speaker_stats.setdefault(sp, {"count": 0, "dur": 0.0, "channels": set()})
            speaker_stats[sp]["count"] += 1
            speaker_stats[sp]["dur"] += s["dur"]
            speaker_stats[sp]["channels"].add(s["channel"])
        for sp in list(speaker_stats.keys()):
            speaker_stats[sp]["channels"] = sorted(list(speaker_stats[sp]["channels"]))

        dbg["segments_debug"] = seg_debug_list

        res = {
            "status": "success",
            "vad": {
                "ratio0": ratio0, "ratio1": ratio1,
                "thr0": vad0["thr"], "thr1": vad1["thr"],
                "gate": gate_meta
            },
            "speaker_stats": speaker_stats,
            "segments": out_segments,
        }
        return res, dbg

    def enroll_from_mono(self, raw: np.ndarray, sr: int) -> List[np.ndarray]:
        # enroll uses VAD on normalized light preprocess (ok)
        light, _ = preprocess_light_for_vad(raw, sr)
        vad = vad_adaptive_energy(light, sr)
        all_embs: List[np.ndarray] = []
        for a, b in vad["segments"]:
            seg_raw = raw[a:b]
            embs, _ = self._embed_windows(seg_raw, sr)
            all_embs.extend(embs)
        return all_embs


# =========================
# JSONL LOGGER
# =========================
class BufferedJsonl:
    def __init__(self, path: str, flush_every: int, flush_sec: float):
        self.path = path
        self.flush_every = max(1, int(flush_every))
        self.flush_sec = float(flush_sec)
        self._buf: List[str] = []
        self._lock = threading.Lock()
        self._last_flush = time.time()
        safe_makedirs(os.path.dirname(path) or ".")

    def write(self, obj: Dict[str, Any]):
        line = json.dumps(obj, ensure_ascii=False)
        now = time.time()
        with self._lock:
            self._buf.append(line)
            if (len(self._buf) >= self.flush_every) or ((now - self._last_flush) >= self.flush_sec):
                self._flush_locked(now)

    def flush(self):
        with self._lock:
            self._flush_locked(time.time())

    def _flush_locked(self, now: float):
        if not self._buf:
            self._last_flush = now
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("\n".join(self._buf) + "\n")
        self._buf.clear()
        self._last_flush = now


# =========================
# AUDIO CAPTURE (WAV -> MP3)
# =========================
class AudioCaptureWriter:
    def __init__(self, sr: int, out_dir: str, base_name: str):
        self.sr = int(sr)
        self.out_dir = out_dir
        safe_makedirs(self.out_dir)

        self.wav_path = os.path.join(self.out_dir, base_name + ".wav")
        self.mp3_path = os.path.join(self.out_dir, base_name + ".mp3")
        self._lock = threading.Lock()
        self._opened = False
        self._sf = None

        if not cfg.save_audio_capture:
            return
        if sf is None:
            raise RuntimeError("soundfile not installed. pip install soundfile")

        self._sf = sf.SoundFile(self.wav_path, mode="w", samplerate=self.sr, channels=2, subtype="PCM_16")
        self._opened = True

    def write_chunk(self, stereo_chunk: np.ndarray):
        if not cfg.save_audio_capture or not self._opened:
            return
        x = ensure_2ch(stereo_chunk)
        x = np.clip(x, -1.0, 1.0)
        with self._lock:
            self._sf.write(x)

    def close_and_convert(self) -> Dict[str, Any]:
        info = {"wav_path": self.wav_path, "mp3_path": self.mp3_path, "mp3_ok": False, "error": None}
        if not cfg.save_audio_capture:
            return info

        try:
            if self._opened and self._sf is not None:
                with self._lock:
                    self._sf.flush()
                    self._sf.close()
                self._opened = False
        except Exception as e:
            info["error"] = f"wav_close_error: {repr(e)}"
            return info

        try:
            cmd = [
                cfg.ffmpeg_path, "-y",
                "-i", self.wav_path,
                "-codec:a", "libmp3lame", "-q:a", "3",
                self.mp3_path
            ]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if p.returncode != 0:
                info["error"] = f"ffmpeg_failed: {p.stderr[-600:]}"
                return info

            info["mp3_ok"] = True
            if not cfg.audio_wav_fallback:
                try:
                    os.remove(self.wav_path)
                    info["wav_removed"] = True
                except Exception:
                    info["wav_removed"] = False
            return info
        except Exception as e:
            info["error"] = f"ffmpeg_exception: {repr(e)}"
            return info


# =========================
# REALTIME
# =========================
class RealtimeStream:
    def __init__(self, engine: SmartEngine):
        if sd is None:
            raise RuntimeError("sounddevice not installed. pip install sounddevice")
        self.engine = engine
        self.sr = cfg.record_sr
        self.chunk_samples = int(cfg.chunk_sec * self.sr)
        self.overlap_samples = int(cfg.chunk_overlap_sec * self.sr)
        self.step_samples = max(1, self.chunk_samples - self.overlap_samples)

        self.q: "queue.Queue[Tuple[int, np.ndarray, float]]" = queue.Queue(maxsize=cfg.max_queue_chunks)
        self.stop_event = threading.Event()
        self._buf = np.zeros((0, 2), dtype=np.float32)
        self._stream = None
        self._cid = 0

        safe_makedirs(cfg.log_dir)
        ts = now_ts()
        tag = f"_{cfg.session_tag}" if cfg.session_tag else ""
        self.session_id = f"realtime_fixed{tag}_{ts}"

        self.log_path = os.path.join(cfg.log_dir, f"{self.session_id}.jsonl")
        self.logger = BufferedJsonl(self.log_path, cfg.jsonl_flush_every, cfg.jsonl_flush_sec)
        self.dedup = Deduplicator()

        self.debug_dir = os.path.join(cfg.log_dir, cfg.debug_dump_dir, self.session_id)
        safe_makedirs(self.debug_dir)

        self.audio_writer = None
        if cfg.save_audio_capture:
            self.audio_writer = AudioCaptureWriter(
                sr=self.sr,
                out_dir=os.path.join(cfg.log_dir, "audio_capture", self.session_id),
                base_name=self.session_id
            )

        self.worker = threading.Thread(target=self._worker, daemon=True)

    def _callback(self, indata, frames, time_info, status):
        if self.stop_event.is_set():
            return
        x = ensure_2ch(indata)
        self._buf = np.concatenate([self._buf, x], axis=0)

        while len(self._buf) >= self.chunk_samples:
            chunk = self._buf[: self.chunk_samples].copy()
            self._buf = self._buf[self.step_samples :]

            self._cid += 1
            wall = time.time()
            try:
                self.q.put_nowait((self._cid, chunk, wall))
            except queue.Full:
                try:
                    _ = self.q.get_nowait()
                    self.q.put_nowait((self._cid, chunk, wall))
                except Exception:
                    pass

    def _write_debug_json(self, capture_id: int, wall: float, proc_sec: float, debug: Dict[str, Any]):
        if not cfg.debug_dump_enabled:
            return
        path = os.path.join(self.debug_dir, f"cap_{capture_id:06d}.json")
        payload = {
            "session_id": self.session_id,
            "capture_id": int(capture_id),
            "wall_time": float(wall),
            "proc_sec": float(proc_sec),
            "debug": debug,
        }
        try:
            json_dump_atomic(path, payload)
        except Exception as e:
            if cfg.print_debug:
                print("[DEBUG_JSON] write failed:", repr(e))

    def _worker(self):
        while not self.stop_event.is_set():
            try:
                cid, chunk, wall = self.q.get(timeout=0.2)
            except queue.Empty:
                continue

            if self.audio_writer is not None:
                try:
                    self.audio_writer.write_chunk(chunk)
                except Exception as e:
                    if cfg.print_debug:
                        print("[AUDIO] write_chunk failed:", repr(e))

            t0 = time.time()
            res, dbg = self.engine.process_stereo_chunk(chunk, self.sr)
            dt = time.time() - t0

            segs = res.get("segments", [])
            segs = self.dedup.filter_segments(segs, now=time.time())
            res["segments"] = segs

            event = {
                "capture_id": cid,
                "wall_time": wall,
                "proc_sec": float(dt),
                "status": res.get("status"),
                "vad": res.get("vad"),
                "speaker_stats": res.get("speaker_stats", {}),
                "segments": segs,
            }
            self.logger.write(event)
            self._write_debug_json(capture_id=cid, wall=wall, proc_sec=dt, debug=dbg)

            if cfg.print_realtime_summary:
                gate = (event.get("vad") or {}).get("gate", {})
                gated = gate.get("gated", None)
                print(f"[RT] cap#{cid} status={event['status']} segs={len(segs)} gated={gated} proc={dt:.2f}s q={self.q.qsize()}")

    def start(self):
        print("\n" + "=" * 70)
        print("🎯 REALTIME (FIXED) + JSONL + per-chunk JSON + AUDIO mp3")
        print("=" * 70)
        print(f"[AUDIO] device_index={cfg.device_index}")
        print(f"[CHUNK] chunk={cfg.chunk_sec}s overlap={cfg.chunk_overlap_sec}s step={(cfg.chunk_sec-cfg.chunk_overlap_sec):.2f}s")
        print(f"[LOG]   {self.log_path}")
        print(f"[DEBUG] {self.debug_dir}")
        if cfg.save_audio_capture:
            print(f"[AUDIO] logs/audio_capture/{self.session_id}/ (wav->mp3 on stop)")
        print("Ctrl+C untuk stop.\n")

        self._stream = sd.InputStream(
            samplerate=self.sr,
            channels=2,
            dtype=cfg.dtype,
            device=cfg.device_index,
            callback=self._callback,
            blocksize=0,
        )
        self._stream.start()
        self.worker.start()

        try:
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            print("\n[STOP] stopping realtime...")
            self.stop_event.set()
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self.logger.flush()

            audio_info = None
            if self.audio_writer is not None:
                print("[AUDIO] closing & converting to mp3...")
                audio_info = self.audio_writer.close_and_convert()
                if audio_info.get("mp3_ok"):
                    print("[AUDIO] mp3 OK:", audio_info["mp3_path"])
                else:
                    print("[AUDIO] mp3 FAILED:", audio_info.get("error"))
                    print("[AUDIO] wav:", audio_info.get("wav_path"))

            print("[STOP] JSONL:", self.log_path)
            print("[STOP] DEBUG JSON:", self.debug_dir)
            if audio_info:
                print("[STOP] AUDIO:", audio_info.get("mp3_path") if audio_info.get("mp3_ok") else audio_info.get("wav_path"))


# =========================
# ENROLL
# =========================
def record_mono(sec: float, sr: int, device_index: Optional[int]) -> np.ndarray:
    if sd is None:
        raise RuntimeError("sounddevice not installed")
    n = int(sec * sr)
    audio = sd.rec(n, samplerate=sr, channels=1, dtype=cfg.dtype, device=device_index)
    sd.wait()
    audio = audio[:, 0] if audio.ndim > 1 else audio
    return audio.astype(np.float32).flatten()

class Enrollment:
    def __init__(self, engine: SmartEngine):
        self.engine = engine
        self.db = engine.db

    def enroll(self):
        print("\n" + "=" * 70)
        print("🎤 ENROLL SPEAKER")
        print("=" * 70)

        name = input("Nama speaker: ").strip()
        if not name:
            print("[ENROLL] nama kosong.")
            return
        role = input("Role (Teacher/Student/Other): ").strip() or "Unknown"
        sec = float(input("Durasi rekam (detik, mis 12): ").strip() or "12")

        print(f"[ENROLL] Rekam {sec}s... bicara natural.")
        raw = record_mono(sec, cfg.record_sr, cfg.device_index)

        embs = self.engine.enroll_from_mono(raw, cfg.record_sr)
        if len(embs) < 3:
            print(f"[ENROLL] embedding {len(embs)} (kurang). Rekam ulang lebih lama/jelas.")
            return

        uniq = []
        seen = set()
        for e in embs:
            h = hash(tuple(np.round(e[:16], 3).tolist()))
            if h not in seen:
                uniq.append(e)
                seen.add(h)

        meta = {
            "role": role,
            "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "embedding_count": len(uniq),
        }
        self.db.add_embeddings(name, uniq, meta)
        print(f"[ENROLL] OK: {name} embeddings={len(uniq)}")


# =========================
# DEVICE MENU
# =========================
def list_input_devices():
    if sd is None:
        print("[AUDIO] sounddevice not installed.")
        return
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        if d.get("max_input_channels", 0) > 0:
            print(f"[{i}] {d['name']} | in={d.get('max_input_channels')} sr={d.get('default_samplerate')}")

def choose_device():
    if sd is None:
        return
    list_input_devices()
    s = input("Input device index (kosong=default): ").strip()
    cfg.device_index = None if s == "" else int(s)

def auto_pick_device_if_none():
    if sd is None:
        return
    if cfg.device_index is not None:
        return
    try:
        devs = sd.query_devices()
        for i, d in enumerate(devs):
            if d.get("max_input_channels", 0) > 0:
                if "Focusrite" in d["name"] or "Analogue" in d["name"]:
                    cfg.device_index = i
                    return
    except Exception:
        pass


# =========================
# MAIN
# =========================
def main():
    if sd is None:
        print("[ERROR] sounddevice tidak tersedia. pip install sounddevice")
        return
    if cfg.save_audio_capture and sf is None:
        print("[ERROR] soundfile tidak tersedia. pip install soundfile")
        return
    if torch is not None and torch.cuda.is_available():
        print(f"[GPU] CUDA: {torch.cuda.get_device_name(0)}")
    else:
        print("[GPU] CUDA not available -> CPU mode")

    auto_pick_device_if_none()
    print(f"[AUDIO] device_index={cfg.device_index}")

    try:
        ecapa = load_ecapa()
    except Exception as e:
        print("[ERROR] ECAPA load failed:", e)
        traceback.print_exc()
        return

    db = SpeakerDatabase(cfg.db_path)
    engine = SmartEngine(ecapa, db)
    enroll = Enrollment(engine)

    while True:
        print("\n" + "-" * 60)
        print("MENU")
        print("1) Enroll speaker")
        print("2) Realtime monitoring (FIXED) + JSONL + per-chunk JSON + mp3")
        print("3) View speaker DB")
        print("4) Change input device")
        print("5) Toggle ASR/Emotion (restart recommended)")
        print("6) Toggle Debug Dump include arrays (energies/mask) [besar file]")
        print("7) Exit")
        ch = input("Pilih: ").strip()

        if ch == "1":
            enroll.enroll()
        elif ch == "2":
            rt = RealtimeStream(engine)
            rt.start()
        elif ch == "3":
            names = db.get_all()
            print(f"[DB] Speakers ({len(names)}):")
            for n in names:
                meta = db.speakers.get(n, {}).get("meta", {})
                cnt = meta.get("embedding_count", len(db.speakers.get(n, {}).get("embeddings", [])))
                print(f"  - {n} | embeddings={cnt} | meta={meta}")
        elif ch == "4":
            choose_device()
        elif ch == "5":
            cfg.enable_asr = not cfg.enable_asr
            cfg.enable_emotion = not cfg.enable_emotion
            print(f"[CFG] enable_asr={cfg.enable_asr}, enable_emotion={cfg.enable_emotion}")
            print("[NOTE] Restart program untuk apply penuh (model load terjadi saat init).")
        elif ch == "6":
            cfg.debug_dump_include_arrays = not cfg.debug_dump_include_arrays
            print(f"[CFG] debug_dump_include_arrays={cfg.debug_dump_include_arrays}")
        elif ch == "7":
            print("Bye.")
            break
        else:
            print("Input tidak dikenal.")

if __name__ == "__main__":
    main()
