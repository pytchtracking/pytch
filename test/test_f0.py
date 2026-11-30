#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test F0 Estimation"""
import time

import numpy as np
from rtswipe import RTSwipe

from pytch.audio import yin_wrapper

# create test tones
f_min = 100.0
f_max = 1000.0
fs = 8000
win_len = 512
N = 1000
frequencies = np.linspace(f_min, f_max, N)
n = np.arange(win_len)
tones = np.sin(2 * np.pi * frequencies[:, None] * n[None, :] / fs)


def evaluation(f_est, f_ref):
    diff_cents = np.abs(1200 * np.log2(f_est / f_ref))
    rpa = np.sum(diff_cents <= 50) / N
    rca = np.sum(diff_cents % 1200 <= 50) / N
    return rpa, rca


def test_yin():
    f_est = np.zeros_like(frequencies)

    start_t = time.time()
    for i, tone in enumerate(tones):
        f_est[i], _ = yin_wrapper(tone, fs=fs, fft_len=win_len)
    end_time = time.time()

    rpa, rca = evaluation(f_est, frequencies)
    print(f"YIN: {end_time - start_t}s for {N} frames. RPA: {rpa}, RCA: {rca}")


def test_swipe():
    swipe = RTSwipe(
        fs=fs,
        hop_len=win_len,
        f_min=55.0,
        f_max=1760.0,
        num_channels=1,
        delay=0.0,
    )
    f_est = np.zeros_like(frequencies)

    start_t = time.time()
    for i, tone in enumerate(tones):
        f_est_tmp, _ = swipe(tone.reshape(-1, 1))
        f_est[i] = f_est_tmp[0]
    end_time = time.time()

    rpa, rca = evaluation(f_est, frequencies)
    print(f"SWIPE: {end_time - start_t}s for {N} frames. RPA: {rpa}, RCA: {rca}")


def test_multichannel_swipe():
    swipe = RTSwipe(
        fs=fs,
        hop_len=win_len,
        f_min=55.0,
        f_max=1760.0,
        num_channels=4,
        delay=0.0,
    )

    f_sine = 880.0
    sine = np.repeat(
        np.sin(2 * np.pi * f_sine * np.arange(win_len) / fs).reshape(-1, 1), 4, axis=1
    )
    for i in range(5):
        # include warmup
        f_est, _ = swipe(sine)
    assert np.allclose(f_est, f_sine, atol=5, rtol=5)
