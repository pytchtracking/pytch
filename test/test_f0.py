#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test F0 Estimation"""
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
from rtswipe import RTSwipe

from pytch.audio import yin_libf0_wrapper

# create test tones
f_min = 100.0
f_max = 1000.0
fs = 8000
win_len = 512
n_frames = 1000
n_channels = 4
frequencies = np.linspace(f_min, f_max, n_frames)
n = np.arange(win_len)
tones = np.sin(2 * np.pi * frequencies[:, None] * n[None, :] / fs)
tones = np.repeat(tones[:, :, None], n_channels, axis=2)


def _write_json(report):
    """Atomically write JSON to disk."""
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        dir=RESULTS_FILE.parent,
        suffix=".tmp",
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, RESULTS_FILE)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def record_result(name: str, time_per_frame: float, rpa: float, rca: float):
    """Append one result and immediately persist it to disk."""
    if RESULTS_FILE.exists():
        report = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        report = {
            "metadata": {
                "commit": os.getenv("GITHUB_SHA", "local"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            "results": [],
        }

    report["results"].append(
        {
            "algorithm": name,
            "timeperframe": round(time_per_frame, 4),
            "rpa": round(rpa, 4),
            "rca": round(rca, 4),
        }
    )

    _write_json(report)


RESULTS_FILE = Path("benchmark_results.json")
report = {
    "metadata": {
        "commit": os.getenv("GITHUB_SHA", "local"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    },
    "results": [],
}
_write_json(report)


def evaluation(f_est, f_ref):
    diff_cents = np.abs(1200 * np.log2(f_est / f_ref))
    rpa = np.sum(diff_cents <= 50) / (n_frames * n_channels)
    rca = np.sum(diff_cents % 1200 <= 50) / (n_frames * n_channels)
    return rpa, rca


def test_libf0_yin():
    f_est = np.zeros((n_frames, n_channels))

    # warmup
    _, _ = yin_libf0_wrapper(
        tones[0, :, :],
        fs=fs,
        fft_len=win_len,
        lvl=np.ones((1, n_channels)),
        f0_lvl_threshold=0.0,
    )

    start_t = time.time()
    for i in range(n_frames):
        f_est[i, :], _ = yin_libf0_wrapper(
            tones[i, :, :],
            fs=fs,
            fft_len=win_len,
            lvl=np.ones((1, n_channels)),
            f0_lvl_threshold=0.0,
        )
    end_time = time.time()

    rpa, rca = evaluation(f_est, np.repeat(frequencies[:, None], 4, axis=1))
    dur_ms = 1000 * (end_time - start_t) / (n_frames * n_channels)
    record_result("libf0 YIN", dur_ms, rpa, rca)


def test_librosa_yin():
    f_est = np.zeros((n_frames, n_channels))

    # warmup
    _ = librosa.yin(
        tones[0, :, :].T,
        sr=fs,
        frame_length=win_len,
        hop_length=win_len,
        trough_threshold=0.0,
        fmin=f_min,
        fmax=f_max,
    )

    start_t = time.time()
    for i in range(n_frames):
        f_est_tmp = librosa.yin(
            tones[i, :, :].T,
            sr=fs,
            frame_length=win_len,
            hop_length=win_len,
            trough_threshold=0.0,
            fmin=f_min,
            fmax=f_max,
        )
        f_est[i, :] = np.mean(f_est_tmp, axis=1)
    end_time = time.time()

    rpa, rca = evaluation(f_est, np.repeat(frequencies[:, None], 4, axis=1))
    dur_ms = 1000 * (end_time - start_t) / (n_frames * n_channels)
    record_result("librosa YIN", dur_ms, rpa, rca)


def test_rtswipe_swipe():
    swipe = RTSwipe(
        fs=fs,
        hop_len=win_len,
        f_min=55.0,
        f_max=1760.0,
        num_channels=n_channels,
        delay=0.0,
    )
    f_est = np.zeros((n_frames, n_channels))

    # warmup, fill internal buffer with meaningful values
    [swipe(tones[0, :, :]) for i in range(4)]

    start_t = time.time()
    for i in range(n_frames):
        f_est[i, :], _ = swipe(tones[i, :, :])
    end_time = time.time()

    rpa, rca = evaluation(f_est, np.repeat(frequencies[:, None], 4, axis=1))
    dur_ms = 1000 * (end_time - start_t) / (n_frames * n_channels)
    record_result("swipert SWIPE", dur_ms, rpa, rca)
