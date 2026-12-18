"""Reproducible dataset downloader for all Week 2 benchmark tracks.

Downloads and verifies balanced subsets into ``data/`` (gitignored) with
deterministic sampling (``seed=42``) and zero clip/filename overlap across
tracks:

- ``photo-t1``: ``data/face_photos/`` (600 images: 300 real FFHQ + 300 fake StyleGAN)
- ``photo-t2``: ``data/photo_tracks/track2_genai/`` (200 MediaPipe-verified modern Gen-AI vs. real)
- ``photo-t3``: ``data/photo_tracks/track3_faceswap/`` (200 face-swap stills vs. real, disjoint from videos)
- ``video-t1``: ``data/videos/`` Celeb-DF-v2 splits (100 celeb_real + 100 celeb_fake + 100 real_modern_pair)
- ``video-t2``: ``data/videos/genai_fake/`` (100 MediaPipe-verified 2025 Gen-AI clips + ``genai_manifest.csv``)
- ``video-t3``: ``data/videos_track3/`` (200 clips: Wav2Lip, Face2Face, NeuralTextures vs. real)
- ``wild-photos`` (optional): ``data/photos/`` (mixed wild AI vs. real dataset from Kaggle)

Usage:
    python -m src.download_datasets --tracks all
    python -m src.download_datasets --tracks photo-t1 photo-t2
    python -m src.download_datasets --tracks all --include-wild
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import os
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Iterable

import cv2
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.face_extractor import MediaPipeFaceExtractor  # noqa: E402

DATA_ROOT = REPO_ROOT / "data"
ALL_BENCHMARK_TRACKS = (
    "photo-t1",
    "photo-t2",
    "photo-t3",
    "video-t1",
    "video-t2",
    "video-t3",
)

_FACE_PROMPT_INCLUDE = re.compile(
    r"\b(man|woman|girl|boy|person|people|portrait|face|headshot|selfie|actor|actress|"
    r"chef|doctor|student|elderly|child|lady|gentleman|smile|smiling|photographer|"
    r"model|couple|bride|groom|human)\b",
    re.I,
)
_NON_PHOTO_PROMPT_EXCLUDE = re.compile(
    r"\b(painting|cartoon|anime|illustration|drawing|sketch|3d|render|rendered|pixar|"
    r"disney|watercolor|oil on|sculpture|statue|marble|bronze|clay|robot|alien|"
    r"monster|skeleton|clock face|bag of cash|2d animated|animation)\b",
    re.I,
)

_PHOTO_T2_PARQUETS = (
    (
        "openai_4o_14.parquet",
        "https://huggingface.co/datasets/Rapidata/OpenAI-4o_t2i_human_preference/"
        "resolve/main/data/train-00014-of-00022.parquet",
    ),
    (
        "flux_sd3_mj_15.parquet",
        "https://huggingface.co/datasets/Rapidata/Flux_SD3_MJ_Dalle_Human_Coherence_Dataset/"
        "resolve/main/data/train_0015-00000-of-00001.parquet",
    ),
    (
        "700k_0.parquet",
        "https://huggingface.co/api/datasets/Rapidata/"
        "700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3/parquet/default/train_0001/0.parquet",
    ),
)

_VIDEO_T2_REPOS = (
    "Rapidata/text-2-video-human-preferences-veo3",
    "Rapidata/text-2-video-human-preferences-veo2",
)
_VIDEO_T2_GEN_ORDER = [
    "veo3",
    "sora",
    "veo2",
    "wan2.1",
    "hunyuan",
    "ray2",
    "alpha",
    "pika2.2",
    "pika",
]


def _require_deps():
    """Import download-only third-party packages lazily with helpful error messages."""
    try:
        import kagglehub
        import pyarrow.parquet as pq
        import requests
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Missing dataset download dependencies. Install with:\n"
            "  pip install kagglehub huggingface_hub pandas pyarrow requests"
        ) from exc
    return kagglehub, pq, requests, HfApi, hf_hub_download


def _create_extractor() -> MediaPipeFaceExtractor:
    """Return the standardized Week 1 MediaPipe face extractor."""
    return MediaPipeFaceExtractor(
        min_detection_confidence=0.4,
        padding_ratio=0.25,
        output_size=(224, 224),
    )


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    """Write rows cleanly to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _kaggle_download_csv(kagglehub, dataset: str, candidates: tuple[str, ...]) -> Path:
    """Try candidate relative paths inside a Kaggle dataset and return the first valid file."""
    for rel in candidates:
        try:
            p = Path(kagglehub.dataset_download(dataset, path=rel))
            if p.is_file():
                return p
        except Exception:
            continue
    raise RuntimeError(f"Could not download any of {candidates} from {dataset}")


def _to_xhlulu_kaggle_path(raw_path: str) -> str:
    """Normalize xhlulu/140k-real-and-fake-faces relative paths."""
    p = str(raw_path).replace("\\", "/").lstrip("/")
    if not p.startswith("real_vs_fake/"):
        p = f"real_vs_fake/real-vs-fake/{p}"
    return p


def _stream_download(requests_mod, url: str, dst: Path, timeout: int = 120) -> Path:
    """Stream-download a remote file unless already present and non-empty."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    with requests_mod.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        with dst.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dst


def download_photo_t1(seed: int = 42, force: bool = False) -> None:
    """Download Photo Track 1 (600 FFHQ real + StyleGAN fake faces) into data/face_photos/."""
    out_root = DATA_ROOT / "face_photos"
    real_dir, fake_dir = out_root / "real", out_root / "fake"
    if not force and len(list(real_dir.glob("*"))) >= 300 and len(list(fake_dir.glob("*"))) >= 300:
        print("[photo-t1] Already complete (300 real, 300 fake) — skipping.")
        return

    kagglehub, *_ = _require_deps()
    csv_path = _kaggle_download_csv(
        kagglehub,
        "xhlulu/140k-real-and-fake-faces",
        ("test.csv", "real_vs_fake/real-vs-fake/test.csv"),
    )
    df = pd.read_csv(csv_path)
    real_rows = df[df["label_str"].str.lower() == "real"]["path"].map(_to_xhlulu_kaggle_path).tolist()
    fake_rows = df[df["label_str"].str.lower() == "fake"]["path"].map(_to_xhlulu_kaggle_path).tolist()

    rng = random.Random(seed)
    tasks = [("real", rp) for rp in rng.sample(real_rows, 300)] + [
        ("fake", rp) for rp in rng.sample(fake_rows, 300)
    ]

    def _fetch(cls_name: str, remote_path: str) -> tuple[bool, str]:
        dst_dir = out_root / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / Path(remote_path).name
        if not force and dst.is_file() and dst.stat().st_size > 0:
            return True, ""
        try:
            src = Path(kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces", path=remote_path))
            shutil.copy2(src, dst)
            return True, ""
        except Exception as exc:
            return False, f"{remote_path}: {exc}"

    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch, cls_name, rp) for cls_name, rp in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            ok, err = fut.result()
            if not ok:
                errors.append(err)
            if idx % 150 == 0 or idx == len(tasks):
                print(f"[photo-t1] Progress: {idx}/{len(tasks)} (errors={len(errors)})", flush=True)

    if errors:
        raise RuntimeError(f"[photo-t1] {len(errors)} errors; first={errors[0]}")
    print("[photo-t1] Done: 300 real + 300 fake in data/face_photos/")


def download_photo_t2(seed: int = 42, force: bool = False) -> None:
    """Build Photo Track 2 (100 non-overlapping valid real + 100 MediaPipe-verified modern Gen-AI)."""
    out_root = DATA_ROOT / "photo_tracks" / "track2_genai"
    real_dir, fake_dir = out_root / "real", out_root / "fake_genai"
    manifest_csv = out_root / "manifest.csv"
    if (
        not force
        and manifest_csv.is_file()
        and len(list(real_dir.glob("*"))) >= 100
        and len(list(fake_dir.glob("*"))) >= 100
    ):
        print("[photo-t2] Already complete (100 real, 100 fake_genai) — skipping.")
        return

    kagglehub, pq, requests, *_ = _require_deps()
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "_tmp_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    # 1. Extract MediaPipe-verified photorealistic Gen-AI portraits from Rapidata shards
    verified_by_model: dict[str, list[dict]] = defaultdict(list)
    with _create_extractor() as extractor:
        for fname, url in _PHOTO_T2_PARQUETS:
            shard_path = _stream_download(requests, url, tmp_dir / fname)
            df = pq.read_table(
                shard_path, columns=["prompt", "image1", "image2", "model1", "model2"]
            ).to_pandas()
            for r_idx, row in df.iterrows():
                prompt = str(row["prompt"] or "").strip()
                if not _FACE_PROMPT_INCLUDE.search(prompt) or _NON_PHOTO_PROMPT_EXCLUDE.search(prompt):
                    continue
                for slot in ("1", "2"):
                    model_name = str(row[f"model{slot}"]).strip()
                    img_dict = row[f"image{slot}"]
                    if not isinstance(img_dict, dict) or not img_dict.get("bytes"):
                        continue
                    try:
                        with Image.open(io.BytesIO(img_dict["bytes"])) as im:
                            rgb_im = im.convert("RGB")
                            tmp_jpg = tmp_dir / f"{fname[:-8]}_r{r_idx}_s{slot}.jpg"
                            rgb_im.save(tmp_jpg, quality=95)
                    except Exception:
                        continue
                    faces = extractor.extract_from_image(tmp_jpg)
                    if not faces:
                        tmp_jpg.unlink(missing_ok=True)
                        continue
                    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    bbox_min = int(min(best.bbox[2] - best.bbox[0], best.bbox[3] - best.bbox[1]))
                    if best.confidence >= 0.70 and bbox_min >= 72:
                        verified_by_model[model_name].append(
                            {
                                "tmp_path": tmp_jpg,
                                "model": model_name,
                                "source": fname,
                                "conf": round(float(best.confidence), 4),
                                "bbox_min": bbox_min,
                            }
                        )
                    else:
                        tmp_jpg.unlink(missing_ok=True)

    preferred_quotas = [
        ("4o-26-3-25", 25),
        ("flux-1.1-pro", 7),
        ("flux-1-pro", 6),
        ("flux", 20),
        ("mj", 15),
        ("stable-diffusion-3", 1),
        ("aurora-20-1-25", 10),
        ("dalle-3", 16),
    ]
    selected_fake: list[dict] = []
    used_tmp: set[Path] = set()
    for m_name, quota in preferred_quotas:
        pool = list(verified_by_model.get(m_name, []))
        rng.shuffle(pool)
        for item in pool[:quota]:
            if len(selected_fake) >= 100:
                break
            selected_fake.append(item)
            used_tmp.add(item["tmp_path"])

    if len(selected_fake) < 100:
        leftover = [
            item
            for _, pool in sorted(verified_by_model.items())
            for item in pool
            if item["tmp_path"] not in used_tmp
        ]
        rng.shuffle(leftover)
        selected_fake.extend(leftover[: 100 - len(selected_fake)])

    for old in fake_dir.glob("*.jpg"):
        old.unlink()
    fake_manifest = []
    for i, item in enumerate(selected_fake[:100]):
        safe_m = re.sub(r"[^a-zA-Z0-9_.-]+", "-", item["model"])
        dst_name = f"genai_{i:03d}_{safe_m}.jpg"
        shutil.copy2(item["tmp_path"], fake_dir / dst_name)
        fake_manifest.append(
            {
                "file": f"fake_genai/{dst_name}",
                "split": "fake_genai",
                "y_true": 1,
                "method": item["model"],
                "source_dataset": f"Rapidata/{item['source']}",
                "mediapipe_conf": item["conf"],
                "bbox_min_px": item["bbox_min"],
            }
        )

    # 2. Fetch 100 non-overlapping real FFHQ portraits from xhlulu valid.csv
    used_real = {p.name for p in (DATA_ROOT / "face_photos" / "real").glob("*")}
    valid_csv = _kaggle_download_csv(
        kagglehub,
        "xhlulu/140k-real-and-fake-faces",
        ("valid.csv", "real_vs_fake/real-vs-fake/valid.csv"),
    )
    vdf = pd.read_csv(valid_csv)
    real_cands = [
        _to_xhlulu_kaggle_path(p)
        for p in vdf[vdf["label_str"].str.lower() == "real"]["path"].tolist()
        if Path(p).name not in used_real
    ]
    rng_real = random.Random(seed)
    rng_real.shuffle(real_cands)

    for old in real_dir.glob("*.jpg"):
        old.unlink()
    real_manifest = []
    with _create_extractor() as extractor:
        for rel in real_cands[:125]:
            if len(real_manifest) >= 100:
                break
            local_p = Path(kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces", path=rel))
            faces = extractor.extract_from_image(local_p)
            if not faces:
                continue
            best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            if best.confidence < 0.60:
                continue
            dst_name = Path(rel).name
            shutil.copy2(local_p, real_dir / dst_name)
            real_manifest.append(
                {
                    "file": f"real/{dst_name}",
                    "split": "real",
                    "y_true": 0,
                    "method": "ffhq_real_valid",
                    "source_dataset": "xhlulu/140k-real-and-fake-faces/valid",
                    "mediapipe_conf": round(float(best.confidence), 4),
                    "bbox_min_px": int(min(best.bbox[2] - best.bbox[0], best.bbox[3] - best.bbox[1])),
                }
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    _write_csv(
        manifest_csv,
        ["file", "split", "y_true", "method", "source_dataset", "mediapipe_conf", "bbox_min_px"],
        real_manifest + fake_manifest,
    )
    print(f"[photo-t2] Done: real={len(real_manifest)}, fake_genai={len(fake_manifest)}")


def _extract_middle_face_jpg(video_path: Path, dst_jpg: Path, extractor: MediaPipeFaceExtractor) -> tuple[bool, float]:
    """Read middle-third frames of a clip, verify a clear human face, and write a JPEG."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return False, 0.0

    best_bgr = None
    best_conf = 0.0
    for frac in (0.50, 0.40, 0.60, 0.30, 0.70):
        fidx = max(0, min(total - 1, int(total * frac)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        faces = extractor.extract_from_rgb(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if faces and faces[0].confidence > best_conf:
            best_conf = float(faces[0].confidence)
            best_bgr = frame_bgr
            if best_conf >= 0.75:
                break
    cap.release()
    if best_bgr is None or best_conf < 0.55:
        return False, best_conf
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_jpg), best_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return True, best_conf


def download_photo_t3(seed: int = 42, force: bool = False) -> None:
    """Build Photo Track 3 (200 face-swap & real stills disjoint from Video Track 1/3)."""
    out_root = DATA_ROOT / "photo_tracks" / "track3_faceswap"
    real_dir, fake_dir = out_root / "real", out_root / "fake_swap"
    manifest_csv = out_root / "manifest.csv"
    if (
        not force
        and manifest_csv.is_file()
        and len(list(real_dir.glob("*"))) >= 100
        and len(list(fake_dir.glob("*"))) >= 100
    ):
        print("[photo-t3] Already complete (100 real, 100 fake_swap) — skipping.")
        return

    kagglehub, *_ = _require_deps()
    rng = random.Random(seed)

    used_cdf_names = {
        p.name
        for p in list((DATA_ROOT / "videos" / "celeb_real").glob("*.mp4"))
        + list((DATA_ROOT / "videos" / "celeb_fake").glob("*.mp4"))
    }
    used_ff_names = {
        p.name.replace("ff_orig_", "").replace("ff_f2f_", "").replace("ff_nt_", "")
        for p in (DATA_ROOT / "videos_track3").rglob("*.mp4")
    }

    cdf_txt = Path(kagglehub.dataset_download("reubensuju/celeb-df-v2", path="List_of_testing_videos.txt"))
    cdf_lines = [ln.strip().split() for ln in cdf_txt.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    cdf_real = [rel for lbl, rel in cdf_lines if lbl == "1" and rel.replace("/", "_") not in used_cdf_names]
    cdf_fake = [rel for lbl, rel in cdf_lines if lbl == "0" and rel.replace("/", "_") not in used_cdf_names]

    ff_meta_path = Path(
        kagglehub.dataset_download("xdxd003/ff-c23", path="FaceForensics++_C23/csv/FF++_Metadata.csv")
    )
    ff_meta = pd.read_csv(ff_meta_path)
    ff_meta["fname"] = ff_meta["File Path"].apply(lambda x: Path(x).name)
    ff_meta["cat"] = ff_meta["File Path"].apply(lambda x: x.split("/")[0])

    ff_orig = ff_meta[(ff_meta["cat"] == "original") & (~ff_meta["fname"].isin(used_ff_names))]["File Path"].tolist()
    ff_swap = ff_meta[(ff_meta["cat"] == "FaceSwap") & (~ff_meta["fname"].isin(used_ff_names))]["File Path"].tolist()
    ff_df = ff_meta[(ff_meta["cat"] == "Deepfakes") & (~ff_meta["fname"].isin(used_ff_names))]["File Path"].tolist()

    for pool in (cdf_real, cdf_fake, ff_orig, ff_swap, ff_df):
        rng.shuffle(pool)

    buckets = [
        ("reubensuju/celeb-df-v2", cdf_real, 50, real_dir, "real", 0, "real_celeb", "CelebDFv2", ""),
        ("xdxd003/ff-c23", ff_orig, 50, real_dir, "real", 0, "real_ffpp", "FFppC23", "FaceForensics++_C23/"),
        ("reubensuju/celeb-df-v2", cdf_fake, 50, fake_dir, "fake_swap", 1, "celeb_synthesis", "CelebDFv2", ""),
        ("xdxd003/ff-c23", ff_swap, 25, fake_dir, "fake_swap", 1, "faceswap", "FFppC23", "FaceForensics++_C23/"),
        ("xdxd003/ff-c23", ff_df, 25, fake_dir, "fake_swap", 1, "deepfakes", "FFppC23", "FaceForensics++_C23/"),
    ]

    for d in (real_dir, fake_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.jpg"):
            old.unlink()

    manifest_rows = []
    seen_ff_stems = set(used_ff_names)
    with _create_extractor() as extractor:
        for ds, pool, quota, dst_dir, split, y_lbl, method, src_ds, prefix in buckets:
            kept = 0
            for rel in pool:
                if kept >= quota:
                    break
                if src_ds == "FFppC23" and Path(rel).name in seen_ff_stems:
                    continue
                remote_path = f"{prefix}{rel}"
                local_vid = Path(kagglehub.dataset_download(ds, path=remote_path))
                out_name = f"{src_ds}_{method}_{Path(rel).stem}.jpg".replace("++", "pp").replace("-", "_")
                ok, conf = _extract_middle_face_jpg(local_vid, dst_dir / out_name, extractor)
                if ok:
                    if src_ds == "FFppC23":
                        seen_ff_stems.add(Path(rel).name)
                    manifest_rows.append(
                        {
                            "file": f"{split}/{out_name}",
                            "split": split,
                            "y_true": y_lbl,
                            "method": method,
                            "source_dataset": src_ds,
                            "source_video": remote_path,
                            "mediapipe_conf": round(conf, 4),
                        }
                    )
                    kept += 1
            print(f"[photo-t3] {method}: {kept}/{quota}", flush=True)

    _write_csv(
        manifest_csv,
        ["file", "split", "y_true", "method", "source_dataset", "source_video", "mediapipe_conf"],
        manifest_rows,
    )
    print(f"[photo-t3] Done: {len(manifest_rows)} face-swap & real stills.")


def download_video_t1(seed: int = 42, force: bool = False) -> None:
    """Download Celeb-DF-v2 splits into data/videos/{celeb_real,celeb_fake,real_modern_pair}."""
    out_root = DATA_ROOT / "videos"
    if not force and all(len(list((out_root / b).glob("*.mp4"))) >= 100 for b in ("celeb_real", "celeb_fake", "real_modern_pair")):
        print("[video-t1] Already complete (100 celeb_real, 100 celeb_fake, 100 real_modern_pair) — skipping.")
        return

    kagglehub, *_ = _require_deps()
    dataset = "reubensuju/celeb-df-v2"
    txt_path = Path(kagglehub.dataset_download(dataset, path="List_of_testing_videos.txt"))
    lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]

    test_real = [ln.split(None, 1)[1] for ln in lines if ln.startswith("1 ")]
    test_fake = [ln.split(None, 1)[1] for ln in lines if ln.startswith("0 ")]
    rng = random.Random(seed)
    rng.shuffle(test_real)
    rng.shuffle(test_fake)

    tasks = (
        [("celeb_real", rp) for rp in test_real[:100]]
        + [("celeb_fake", rp) for rp in test_fake[:100]]
        + [("real_modern_pair", rp) for rp in test_real[100:]]
    )

    def _fetch(bucket: str, remote_path: str) -> tuple[bool, str]:
        dst_dir = out_root / bucket
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / remote_path.replace("/", "_")
        if not force and dst.is_file() and dst.stat().st_size > 0:
            return True, ""
        try:
            src = Path(kagglehub.dataset_download(dataset, path=remote_path))
            shutil.copy2(src, dst)
            return True, ""
        except Exception as exc:
            return False, f"{remote_path}: {exc}"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_fetch, b, rp) for b, rp in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            ok, err = fut.result()
            if not ok:
                print(f"[video-t1] WARN: {err}")
            if idx % 75 == 0 or idx == len(tasks):
                print(f"[video-t1] Progress: {idx}/{len(tasks)}", flush=True)

    # Top up real_modern_pair from non-overlapping YouTube-real clips to reach 100
    used_yt = {Path(p).name for p in test_real if p.startswith("YouTube-real/")}
    extra_yt = [f"YouTube-real/{i:05d}.mp4" for i in range(300) if f"{i:05d}.mp4" not in used_yt]
    rng.shuffle(extra_yt)
    need_extra = 100 - len(list((out_root / "real_modern_pair").glob("*.mp4")))
    got_extra = 0
    for rp in extra_yt:
        if got_extra >= need_extra:
            break
        ok, _ = _fetch("real_modern_pair", rp)
        if ok:
            got_extra += 1
    print(f"[video-t1] Done: added {got_extra} extra YouTube-real clips.")


def download_video_t2(seed: int = 42, force: bool = False) -> None:
    """Download 100 MediaPipe-verified 2025 Gen-AI videos into data/videos/genai_fake/."""
    out_root = DATA_ROOT / "videos"
    out_dir = out_root / "genai_fake"
    manifest_csv = out_root / "genai_manifest.csv"
    if not force and manifest_csv.is_file() and len(list(out_dir.glob("*.mp4"))) >= 100:
        print("[video-t2] Already complete (100 genai_fake videos) — skipping.")
        return

    _, _, requests, HfApi, hf_hub_download = _require_deps()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "_tmp_genai"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    by_file: dict[str, dict] = {}
    for repo in _VIDEO_T2_REPOS:
        tree = list(api.list_repo_tree(repo_id=repo, repo_type="dataset", recursive=True))
        for item in tree:
            p = getattr(item, "path", "")
            mb = (getattr(item, "size", 0) or 0) / (1024 * 1024)
            if p.lower().endswith(".parquet") and mb < 25.0:
                pq_file = hf_hub_download(repo_id=repo, repo_type="dataset", filename=p)
                df = pd.read_parquet(pq_file)
                for _, row in df.iterrows():
                    prompt = str(row.get("prompt", "") or "").strip()
                    if not _FACE_PROMPT_INCLUDE.search(prompt) or _NON_PHOTO_PROMPT_EXCLUDE.search(prompt):
                        continue
                    for slot in ("1", "2"):
                        fn = str(row.get(f"file_name{slot}", "") or "").strip()
                        model = str(row.get(f"model{slot}", "") or "").strip()
                        if fn.endswith(".mp4") and (fn not in by_file or "veo3" in repo):
                            by_file[fn] = {"repo": repo, "file_name": fn, "model": model, "prompt": prompt}

    by_gen: dict[str, list[dict]] = defaultdict(list)
    for row in by_file.values():
        by_gen[row["model"]].append(row)
    rng = random.Random(seed)
    for lst in by_gen.values():
        rng.shuffle(lst)

    gen_order = list(_VIDEO_T2_GEN_ORDER) + [g for g in sorted(by_gen) if g not in _VIDEO_T2_GEN_ORDER]
    queue: list[dict] = []
    idx = 0
    while True:
        added = False
        for g in gen_order:
            if idx < len(by_gen[g]):
                queue.append(by_gen[g][idx])
                added = True
        if not added:
            break
        idx += 1

    kept_rows = []
    gen_counts: Counter[str] = Counter()
    session = requests.Session()
    with _create_extractor() as extractor:
        for item in queue:
            if len(kept_rows) >= 100:
                break
            fn = item["file_name"]
            dst_name = f"{item['model']}__{fn}"
            dst_path = out_dir / dst_name
            if not force and dst_path.is_file() and dst_path.stat().st_size > 0:
                gen_counts[item["model"]] += 1
                kept_rows.append({"file": dst_name, "generator": item["model"], "repo": item["repo"], "prompt": item["prompt"]})
                continue

            url = f"https://huggingface.co/datasets/{item['repo']}/resolve/main/videos/{fn}"
            tmp_path = tmp_dir / fn
            try:
                resp = session.get(url, timeout=45)
                if resp.status_code != 200 or len(resp.content) < 10_000:
                    continue
                tmp_path.write_bytes(resp.content)
                res = extractor.extract_from_video(tmp_path, num_frames=8, max_faces_per_frame=3)
                frames_with_faces = len({f.frame_index for f in res["faces"] if f.frame_index is not None})
                if frames_with_faces >= 2:
                    shutil.move(str(tmp_path), str(dst_path))
                    gen_counts[item["model"]] += 1
                    kept_rows.append({"file": dst_name, "generator": item["model"], "repo": item["repo"], "prompt": item["prompt"]})
                    if len(kept_rows) % 20 == 0 or len(kept_rows) == 100:
                        print(f"[video-t2] Verified {len(kept_rows)}/100 | by_gen={dict(gen_counts)}", flush=True)
                else:
                    tmp_path.unlink(missing_ok=True)
            except Exception:
                tmp_path.unlink(missing_ok=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    _write_csv(manifest_csv, ["file", "generator", "repo", "prompt"], kept_rows)
    print(f"[video-t2] Done: {len(kept_rows)} verified Gen-AI clips -> {dict(gen_counts)}")


def download_video_t3(seed: int = 42, force: bool = False) -> None:
    """Download Track 3 lip-sync & reenactment videos into data/videos_track3/."""
    out_root = DATA_ROOT / "videos_track3"
    real_dir, fake_dir = out_root / "real", out_root / "fake_lipsync"
    manifest_csv = out_root / "track3_manifest.csv"
    if (
        not force
        and manifest_csv.is_file()
        and len(list(real_dir.glob("*.mp4"))) >= 100
        and len(list(fake_dir.glob("*.mp4"))) >= 100
    ):
        print("[video-t3] Already complete (100 real, 100 fake_lipsync) — skipping.")
        return

    kagglehub, *_ = _require_deps()
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    fav_meta = Path(
        kagglehub.dataset_download(
            "shreyaty08/fakeavceleb", path="FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv"
        )
    )
    df_fav = pd.read_csv(fav_meta)
    df_fav["rel_dir"] = df_fav["Unnamed: 9"].astype(str).str.replace(r"^FakeAVCeleb/", "", regex=True)
    df_fav["kaggle_path"] = "FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/" + df_fav["rel_dir"] + "/" + df_fav["path"].astype(str)

    fav_real = df_fav[(df_fav["type"] == "RealVideo-RealAudio") & (df_fav["method"] == "real")].drop_duplicates("source").sample(n=50, random_state=seed)
    fav_wav = df_fav[(df_fav["method"] == "wav2lip") & (df_fav["type"].isin(["FakeVideo-RealAudio", "FakeVideo-FakeAudio"]))].drop_duplicates("source").sample(n=50, random_state=seed)

    ff_orig = pd.read_csv(kagglehub.dataset_download("xdxd003/ff-c23", path="FaceForensics++_C23/csv/original.csv")).sample(n=50, random_state=seed)
    ff_f2f = pd.read_csv(kagglehub.dataset_download("xdxd003/ff-c23", path="FaceForensics++_C23/csv/Face2Face.csv")).sample(n=25, random_state=seed)
    ff_nt = pd.read_csv(kagglehub.dataset_download("xdxd003/ff-c23", path="FaceForensics++_C23/csv/NeuralTextures.csv")).sample(n=25, random_state=seed)

    plan = []
    for _, r in fav_real.iterrows():
        plan.append(("shreyaty08/fakeavceleb", r["kaggle_path"], real_dir / f"fav_real_{r['source']}_{Path(r['path']).name}", "real", 0, "real", "FakeAVCeleb"))
    for _, r in ff_orig.iterrows():
        fp = f"FaceForensics++_C23/{r['File Path']}"
        plan.append(("xdxd003/ff-c23", fp, real_dir / f"ff_orig_{Path(fp).name}", "real", 0, "original", "FF++_C23"))
    for _, r in fav_wav.iterrows():
        plan.append(("shreyaty08/fakeavceleb", r["kaggle_path"], fake_dir / f"fav_wav2lip_{r['source']}_{Path(r['path']).name}", "fake_lipsync", 1, "wav2lip", "FakeAVCeleb"))
    for _, r in ff_f2f.iterrows():
        fp = f"FaceForensics++_C23/{r['File Path']}"
        plan.append(("xdxd003/ff-c23", fp, fake_dir / f"ff_f2f_{Path(fp).name}", "fake_lipsync", 1, "face2face", "FF++_C23"))
    for _, r in ff_nt.iterrows():
        fp = f"FaceForensics++_C23/{r['File Path']}"
        plan.append(("xdxd003/ff-c23", fp, fake_dir / f"ff_nt_{Path(fp).name}", "fake_lipsync", 1, "neuraltextures", "FF++_C23"))

    manifest_rows = []
    for idx, (ds, remote_path, dst_path, split, y_lbl, method, src_ds) in enumerate(plan, start=1):
        if force or not dst_path.is_file() or dst_path.stat().st_size == 0:
            cached = Path(kagglehub.dataset_download(ds, path=remote_path))
            shutil.copy2(cached, dst_path)
        manifest_rows.append(
            {
                "file": f"{split}/{dst_path.name}",
                "split": split,
                "y_true": y_lbl,
                "method": method,
                "source_dataset": src_ds,
                "size_mb": round(dst_path.stat().st_size / (1024 * 1024), 3),
            }
        )
        if idx % 50 == 0 or idx == len(plan):
            print(f"[video-t3] Progress: {idx}/{len(plan)}", flush=True)

    _write_csv(manifest_csv, ["file", "split", "y_true", "method", "source_dataset", "size_mb"], manifest_rows)
    print(f"[video-t3] Done: {len(manifest_rows)} Track 3 videos.")


def download_wild_photos(force: bool = False) -> None:
    """Optionally download saurabhbagchi/deepfake-image-detection into data/photos/."""
    out_root = DATA_ROOT / "photos"
    if not force and out_root.is_dir() and sum(1 for _ in out_root.rglob("*.jpg")) >= 900:
        print("[wild-photos] Already present in data/photos/ — skipping.")
        return

    kagglehub, *_ = _require_deps()
    cached_dir = Path(kagglehub.dataset_download("saurabhbagchi/deepfake-image-detection"))
    shutil.copytree(cached_dir, out_root, dirs_exist_ok=True)
    print(f"[wild-photos] Downloaded into {out_root}")


TRACK_RUNNERS = {
    "photo-t1": download_photo_t1,
    "photo-t2": download_photo_t2,
    "photo-t3": download_photo_t3,
    "video-t1": download_video_t1,
    "video-t2": download_video_t2,
    "video-t3": download_video_t3,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download & verify balanced Week 2 deepfake benchmark datasets into data/."
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_BENCHMARK_TRACKS, "wild-photos"],
        help="Which benchmark tracks to download (default: all 6 core tracks).",
    )
    parser.add_argument(
        "--include-wild",
        action="store_true",
        help="Also download optional wild mixed dataset (saurabhbagchi/deepfake-image-detection) into data/photos/.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument("--force", action="store_true", help="Re-download/rebuild even if target files exist.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    selected: list[str] = []
    if "all" in args.tracks:
        selected.extend(ALL_BENCHMARK_TRACKS)
    for t in args.tracks:
        if t != "all" and t not in selected:
            selected.append(t)
    if args.include_wild and "wild-photos" not in selected:
        selected.append("wild-photos")

    print(f"Downloading tracks={selected} (seed={args.seed}, force={args.force}) -> {DATA_ROOT}")
    for track in selected:
        if track == "wild-photos":
            download_wild_photos(force=args.force)
        else:
            TRACK_RUNNERS[track](seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
