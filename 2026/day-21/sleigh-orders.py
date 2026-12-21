"""Classify the storm recordings from IOAI Advent of AI.

IOAI's modified clips use Google Speech Commands v0.02 by Pete Warden and
contributors, licensed under CC BY 4.0.
https://www.tensorflow.org/datasets/catalog/speech_commands
https://creativecommons.org/licenses/by/4.0/

Model weights are available at https://huggingface.co/MIT/ast-finetuned-speech-commands-v2.
"""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import istft, resample_poly, stft
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


WORDS = ["up", "down", "left", "right", "go", "stop", "yes", "no", "on", "off"]


def read_audio(day, src, sub):
    with (day / src).open(encoding="utf-8", newline="") as f:
        rs = list(csv.DictReader(f))
    xs = []
    with ZipFile(day / "recordings.zip") as z:
        for r in rs:
            hz, x = wavfile.read(BytesIO(z.read(f"{sub}/{r['id']}.wav")))
            if hz != 8000 or x.ndim != 1:
                raise ValueError(f"Expected a mono 8 kHz recording for {r['id']}")
            xs.append(x.astype(np.float32) / 32768)
    return rs, xs


def prepare(x, k):
    x = x - x.mean()
    if k:
        _, _, z = stft(x, fs=8000, nperseg=200, noverlap=120)
        amp = np.abs(z)
        bg = np.percentile(amp, 20, axis=1, keepdims=True)
        g = np.clip(1 - k * bg / np.maximum(amp, 1e-7), 0.15, 1)
        _, y = istft(z * g, fs=8000, nperseg=200, noverlap=120)
        x = y[: len(x)]
    return resample_poly(x, 2, 1).astype(np.float32)


@torch.inference_mode()
def predict(net, tf, xs, k):
    mp = {s: i for i, s in net.config.id2label.items()}
    ix = [mp[w] for w in WORDS]
    out = []
    for i in range(0, len(xs), 12):
        a = [prepare(x, k) for x in xs[i : i + 12]]
        b = tf(a, sampling_rate=16000, return_tensors="pt")
        p = net(**b).logits[:, ix].softmax(dim=1)
        out.append(p.numpy())
    return np.concatenate(out)


def solve(day, model, val=False):
    tf = AutoFeatureExtractor.from_pretrained(model, local_files_only=True)
    net = AutoModelForAudioClassification.from_pretrained(
        model, local_files_only=True, use_safetensors=True
    ).eval()
    src, sub = ("examples.csv", "examples") if val else ("orders.csv", "clips")
    rs, xs = read_audio(day, src, sub)
    ps = []
    for k in (0, 1, 2):
        p = predict(net, tf, xs, k)
        ps.append(p)
        if val:
            a = [WORDS[j] for j in p.argmax(axis=1)]
            print(k, sum(r["label"] == w for r, w in zip(rs, a)), "/", len(rs), flush=True)
    p = np.mean(ps, axis=0)
    ans = [WORDS[j] for j in p.argmax(axis=1)]
    if val:
        print("Combined:", sum(r["label"] == w for r, w in zip(rs, ans)), "/", len(rs))
        return
    (day / "answer-1.txt").write_text("\n".join(ans) + "\n", encoding="utf-8")
    print(f"Saved {len(ans)} labels to answer-1.txt.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", type=Path, help="Local MIT/ast-finetuned-speech-commands-v2 folder")
    cli.add_argument("--validate", action="store_true")
    opt = cli.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    solve(Path(__file__).resolve().parent, opt.model, opt.validate)
