"""
pi_benchmark.py - grade a knee X-ray and measure speed on a Raspberry Pi (or any computer) with ONNX Runtime.

Setup on the Pi (Raspberry Pi OS 64-bit):
    python3 -m venv knee && source knee/bin/activate
    pip install onnxruntime numpy pillow
Folder layout (made by Pi_package.ipynb):
    edge_package/
        ensemble_recipe.json, pi_benchmark.py
        convnext_tiny_f0.onnx       (32-bit)      ... f0-f4, both networks
        convnext_tiny_f0_int8.onnx  (static INT8) ... f0-f4, both networks
        convnext_tiny_f0_dyn.onnx   (dynamic INT8)    fold 0 only, both networks
Usage:
    python3 pi_benchmark.py --table                    # every Table XVII setup, smallest first
    python3 pi_benchmark.py --table --skip-big         # same, without the 10-network 32-bit setup (2 GB Pi)
    python3 pi_benchmark.py --pattern "*_f0_int8.onnx" # one setup only
    python3 pi_benchmark.py --image knee.png --pattern "*_f0.onnx"   # grade an X-ray
Research prototype only, not a medical device.
"""
import argparse, gc, json, os, platform, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
NAMES = ["KL0 (none)", "KL1 (doubtful)", "KL2 (mild)", "KL3 (moderate)", "KL4 (severe)"]

# (row label in Table XVII, file pattern), smallest first so a memory crash loses the least
TABLE = [
    ("1 network  | INT8 static ", "convnext_tiny_f0_int8.onnx"),
    ("1 network  | INT8 dynamic", "convnext_tiny_f0_dyn.onnx"),
    ("1 network  | ONNX 32-bit ", "convnext_tiny_f0.onnx"),
    ("2 networks | INT8 static ", "*_f0_int8.onnx"),
    ("2 networks | INT8 dynamic", "*_f0_dyn.onnx"),
    ("2 networks | ONNX 32-bit ", "*_f0.onnx"),
    ("10 networks| INT8 static ", "*_f[0-9]_int8.onnx"),
    ("10 networks| ONNX 32-bit ", "*_f[0-9].onnx"),
]


def prepare(path):
    """Same preprocessing as the app: greyscale, 224x224 bicubic, 3 channels, ImageNet normalisation."""
    img = Image.open(path).convert("L")
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.Resampling.BICUBIC)
    g = np.asarray(img, np.float32) / 255.0
    return ((np.stack([g, g, g]) - MEAN) / STD)[None].astype(np.float32)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ram_mb():
    """Memory this program is using right now (Linux only)."""
    try:
        return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        return float("nan")


def cpu_temp():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception:
        return float("nan")


def run(d, pattern, label, members, cuts, threads, bench, images):
    files = sorted(d.glob(pattern))
    if not files:
        print(f"{label}: skipped, no files match {pattern}")
        return None
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    base = ram_mb(); t0 = time.perf_counter()
    sess = {f.name: ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"]) for f in files}
    load_s = time.perf_counter() - t0
    size = sum(f.stat().st_size for f in files) / 1e6

    def grade(x):
        xx = np.concatenate([x, x[:, :, :, ::-1]])            # flip test-time augmentation, as in the app
        per_arch = []
        for arch in members:
            ps = [softmax(s.run(None, {"x": xx})[0]).mean(0, keepdims=True)
                  for name, s in sess.items() if name.startswith(arch)]
            if ps:
                per_arch.append(np.mean(ps, 0))
        P = np.mean(per_arch, 0)[0]
        return int(np.digitize(P @ np.arange(5), cuts)), P

    for path in images:
        t = time.perf_counter(); g, P = grade(prepare(path)); ms = (time.perf_counter() - t) * 1000
        print(f"{path}: {NAMES[g]}  ({ms:.0f} ms)  " + "  ".join(f"KL{i} {p:.0%}" for i, p in enumerate(P)))

    res = None
    if bench:
        x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
        for _ in range(3):
            grade(x)                                           # warm-up
        ts = []
        for _ in range(bench):
            t = time.perf_counter(); grade(x); ts.append((time.perf_counter() - t) * 1000)
        res = dict(label=label, files=len(files), size=size, load=load_s, med=np.median(ts),
                   lo=min(ts), hi=max(ts), ram=ram_mb() - base, temp=cpu_temp())
        print(f"{label} | {len(files):2d} files | {size:6.1f} MB | load {load_s:4.1f} s | "
              f"median {res['med']:6.0f} ms (min {res['lo']:.0f}, max {res['hi']:.0f}) | "
              f"RAM +{res['ram']:.0f} MB | CPU {res['temp']:.0f} C", flush=True)
    del sess; gc.collect()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(Path(__file__).parent))
    ap.add_argument("--image", nargs="*", default=[])
    ap.add_argument("--pattern", default="*_f0_int8.onnx", help="which .onnx files to load")
    ap.add_argument("--table", action="store_true", help="run every Table XVII setup")
    ap.add_argument("--skip-big", action="store_true", help="skip the 10-network 32-bit setup (needs ~2 GB RAM)")
    ap.add_argument("--bench", type=int, default=30, help="timed repetitions (0 = no speed test)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    d = Path(a.models)
    recipe = json.loads((d / "ensemble_recipe.json").read_text())
    cuts, members = np.asarray(recipe["cuts"]), recipe["members"]
    try:
        model = open("/proc/device-tree/model").read().strip("\x00\n")
    except Exception:
        model = platform.machine()
    print(f"{model} | onnxruntime {ort.__version__} | {a.threads} threads | {a.bench} timed runs per setup\n")

    setups = TABLE if a.table else [("custom", a.pattern)]
    if a.skip_big:
        setups = [s for s in setups if s[1] != "*_f[0-9].onnx"]
    results = [r for lab, pat in setups
               if (r := run(d, pat, lab, members, cuts, a.threads, a.bench, a.image)) is not None]

    if len(results) > 1:
        print("\nSUMMARY (copy this and send it back)")
        print(model)
        for r in results:
            print(f"{r['label']} | {r['size']:.1f} MB | {r['med']:.0f} ms per X-ray | RAM +{r['ram']:.0f} MB")


if __name__ == "__main__":
    main()
