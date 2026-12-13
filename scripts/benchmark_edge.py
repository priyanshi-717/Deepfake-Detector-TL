import src.envsetup  # noqa: F401  (must be first)
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from src.config import MODEL_DIR
from src.envsetup import CACHE
from src.pipeline.profiling import peak_memory_mb

BENCH = CACHE / "bench"
NPZ = BENCH / "crops_effnet.npz"
BACKENDS = ["torch_fp32", "onnx_fp32", "onnx_int8"]
FAKE_IDX = 0        # Model A: output index 0 behaves as 'fake' (see EfficientNetB0FFPP)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def to_nchw(c):
    return np.ascontiguousarray(c.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)


def child(backend: str, threads: int):
    import psutil
    crops = np.load(NPZ)["crops"]                       # uint8; converted to float per batch only
    mem0 = psutil.Process().memory_info().rss / 2**20

    if backend == "torch_fp32":
        import torch
        torch.set_num_threads(threads)
        from src.models.effnet import EfficientNetB0FFPP
        model = EfficientNetB0FFPP(device="cpu").model.eval()
        tmp = BENCH / "torch_state.pt"
        torch.save(model.state_dict(), tmp)
        size = tmp.stat().st_size / 2**20

        def run(a):
            with torch.inference_mode():
                return model(torch.from_numpy(a)).numpy()
    else:
        import onnxruntime as ort
        path = MODEL_DIR / ("effnet_b0_fp32.onnx" if backend == "onnx_fp32" else "effnet_b0_int8.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        size = path.stat().st_size / 2**20

        def run(a):
            return sess.run(None, {"input": a})[0]

    # scores for every crop (untimed), used for accuracy and agreement metrics
    logits = np.concatenate([run(to_nchw(crops[i:i + 16])) for i in range(0, len(crops), 16)])
    np.save(BENCH / f"scores_{backend}.npy", softmax(logits)[:, FAKE_IDX])

    idx = np.random.default_rng(0).choice(len(crops), 64, replace=False)
    xs = [to_nchw(crops[i:i + 1]) for i in idx]
    for a in xs[:20]:
        run(a)                                          # warm-up
    t = []
    for k in range(200):
        t0 = time.perf_counter()
        run(xs[k % 64])
        t.append((time.perf_counter() - t0) * 1e3)
    xb = to_nchw(crops[idx[:16]])
    for _ in range(3):
        run(xb)
    tb = []
    for _ in range(20):
        t0 = time.perf_counter()
        run(xb)
        tb.append((time.perf_counter() - t0) * 1e3)

    print(json.dumps(dict(backend=backend, threads=threads, size_mb=round(size, 2),
                          peak_delta_mb=round(peak_memory_mb() - mem0, 0),
                          b1_median_ms=round(float(np.median(t)), 2), b1_p95_ms=round(float(np.percentile(t, 95)), 2),
                          b16_ms_per_frame=round(float(np.median(tb)) / 16, 2))))


def parent(threads: int):
    from scipy.stats import spearmanr
    from sklearn.metrics import f1_score

    from src.eval.metrics import auc_ci

    missing = [p.name for p in (MODEL_DIR / "effnet_b0_fp32.onnx", MODEL_DIR / "effnet_b0_int8.onnx") if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run  python -m scripts.export_onnx  first")

    stats = {}
    for b in BACKENDS:
        print(f"running {b} ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "scripts.benchmark_edge", "--child", b, "--threads", str(threads)],
                           capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if r.returncode != 0 or not lines:
            print(r.stderr[-1500:])
            raise SystemExit(f"{b} failed")
        stats[b] = json.loads(lines[-1])

    d = np.load(NPZ)
    clip_id, labels, is_calib = d["clip_id"], d["labels"], d["is_calib"]
    ev = np.flatnonzero(~is_calib)
    crop_mask = ~is_calib[clip_id]
    ys = labels[ev]

    def clip_scores(s):
        return np.array([np.median(s[clip_id == c]) for c in ev])

    ref = np.load(BENCH / "scores_torch_fp32.npy")
    print(f"\nthreads={threads}, cpu_count={os.cpu_count()}; accuracy on {len(ev)} clips (calibration clips excluded), "
          f"{int(crop_mask.sum())} crops\n")
    hdr = (f"{'backend':<12}{'size MB':>8}{'peak+ MB':>9}{'b1 med':>8}{'b1 p95':>8}{'b16/frm':>8}"
           f"{'AUC [95% CI]':>20}{'F1@.5':>7}{'|dp|':>7}{'flips':>7}{'rho':>6}")
    print(hdr + "\n" + "-" * len(hdr))
    for b in BACKENDS:
        s, st = np.load(BENCH / f"scores_{b}.npy"), stats[b]
        cs = clip_scores(s)
        auc, lo, hi = auc_ci(ys, cs)
        f1 = f1_score(ys, cs >= 0.5, zero_division=0)
        dp = float(np.abs(s - ref)[crop_mask].mean())
        flips = float(((s >= 0.5) != (ref >= 0.5))[crop_mask].mean())
        rho = float(spearmanr(cs, clip_scores(ref)).statistic)
        print(f"{b:<12}{st['size_mb']:>8.2f}{st['peak_delta_mb']:>9.0f}{st['b1_median_ms']:>8.2f}{st['b1_p95_ms']:>8.2f}"
              f"{st['b16_ms_per_frame']:>8.2f}{f'{auc:.2f} [{lo:.2f}, {hi:.2f}]':>20}{f1:>7.2f}{dp:>7.3f}{flips:>7.1%}{rho:>6.2f}")
    print("\nms = model forward only (crops pre-converted); peak+ = peak working set minus baseline after loading crops.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", choices=BACKENDS)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    child(a.child, a.threads) if a.child else parent(a.threads)


if __name__ == "__main__":
    main()
