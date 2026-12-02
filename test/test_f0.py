#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test F0 Estimation"""
import os
import sys
import time
from importlib.metadata import version

import librosa
import numpy as np
from rtswipe import RTSwipe

from pytch.audio import yin_libf0_wrapper

# create test tones
f_min = 80.0
f_max = 640.0
fs = 8000
win_len = 512
n_frames = 1000
n_channels = 4
frequencies = np.linspace(f_min, f_max, n_frames)
n = np.arange(win_len)
tones = np.sin(2 * np.pi * frequencies[:, None] * n[None, :] / fs)
tones = np.repeat(tones[:, :, None], n_channels, axis=2)

# create markdown summary of evaluation
summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
lines = [
    "# 🧪 Benchmark Results",
    "",
    f"**Commit:** `{os.getenv('GITHUB_SHA', 'local')}`",
    f"**Python Version:** {sys.version}",
    "",
    "| Algorithm | Version | Avg. runtime per frame (ms) | Raw Pitch Accuracy | Raw Chroma Accuracy |",
    "|---|---:|---:|---:|---:|",
]
markdown = "\n".join(lines) + "\n"
if summary_file:
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(markdown)


def record_result(name, ver, dur_ms, rpa, rca):
    if summary_file:
        row = f"| {name} | {ver} |{dur_ms:.2f} | {rpa:.2f} | {rca:.2f} | \n"
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(row)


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
    record_result("libf0 YIN", version("libf0"), dur_ms, rpa, rca)


def test_librosa_yin():
    f_est = np.zeros((n_frames, n_channels))

    # warmup
    _ = librosa.yin(
        tones[0, :, :].T,
        sr=fs,
        frame_length=win_len,
        hop_length=win_len,
        trough_threshold=0.15,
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
            trough_threshold=0.15,
            fmin=f_min,
            fmax=f_max,
        )
        f_est[i, :] = np.mean(f_est_tmp, axis=1)
    end_time = time.time()

    rpa, rca = evaluation(f_est, np.repeat(frequencies[:, None], 4, axis=1))
    dur_ms = 1000 * (end_time - start_t) / (n_frames * n_channels)
    record_result("librosa YIN", version("librosa"), dur_ms, rpa, rca)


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
    record_result("rtswipe SWIPE", version("rtswipe"), dur_ms, rpa, rca)
