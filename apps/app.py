"""Deepfake Forensic Studio — 5-Screen Guided Wizard UI (Week 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.detector import (  # noqa: E402
    DEFAULT_N_FRAMES,
    DEFAULT_VIDEO_MAX_FACES_PER_FRAME,
    DeepfakeDetectorRouter,
    DetectionResult,
    RouteSpec,
)
from src.explainability import (  # noqa: E402
    FaceExplanation,
    explain_photo,
    explain_video,
)
from src.face_extractor import MAX_VIDEO_DURATION_SEC, MAX_VIDEO_UPLOAD_MB  # noqa: E402
from src.ui_shared import (  # noqa: E402
    COLUMN_GUIDES,
    DEVICE_MODES,
    ROUTE_SHORT_INFO,
    SHARED_WIZARD_CSS,
    VERDICT_STYLES,
    WIZARD_STEPS,
    build_multiface_rows,
    build_sample_catalog as _shared_build_sample_catalog,
    build_video_timeline_rows,
    create_jury_figure,
    create_timeline_figure,
    create_zones_figure,
    encode_scan_thumbnail_b64 as _encode_scan_thumbnail_b64,
    load_asset_b64 as _load_asset_b64,
    render_card_preview_html,
    render_hero_html,
    render_scan_card_html,
    render_stepper_html,
    render_verdict_banner_html,
)


@dataclass
class WarmupHandle:
    """Thread-safe tracker for background model pre-warming."""

    router: DeepfakeDetectorRouter
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: bool = False
    error: str | None = None
    loaded_count: int = 0
    total_count: int = 4
    current_step: str = "Starting..."
    elapsed_sec: float = 0.0


_ACTIVE_WARMUP_HANDLES: list[WarmupHandle] = []


def _run_background_warmup(handle: WarmupHandle) -> None:
    t0 = time.perf_counter()

    def _on_progress(done_n: int, total_n: int, label: str) -> None:
        with handle.lock:
            handle.loaded_count = done_n
            handle.total_count = total_n
            handle.current_step = label

    try:
        handle.router.warmup(stop_event=handle.stop_event, progress_callback=_on_progress)
        with handle.lock:
            handle.done = not handle.stop_event.is_set()
            handle.elapsed_sec = round(time.perf_counter() - t0, 2)
    except Exception as exc:  # pragma: no cover - defensive UI guard
        with handle.lock:
            handle.error = str(exc)
            handle.done = True


@st.cache_resource(max_entries=1, show_spinner="Starting detector runtime...")
def get_cached_warmup_handle(
    device: str = "auto",
    num_threads: int = 2,
) -> WarmupHandle:
    """Create one cached ``DeepfakeDetectorRouter`` and pre-warm its models in the background."""
    for old in list(_ACTIVE_WARMUP_HANDLES):
        old.stop_event.set()
    _ACTIVE_WARMUP_HANDLES.clear()

    r = DeepfakeDetectorRouter(device=device, num_threads=num_threads, keep_models_cached=True)
    handle = WarmupHandle(router=r)
    _ACTIVE_WARMUP_HANDLES.append(handle)

    skip_prewarm = (
        "pytest" in sys.modules
        or os.environ.get("DEEPFAKE_DISABLE_PREWARM", "").strip() == "1"
    )
    if skip_prewarm:
        handle.current_step = "On-demand (test mode)"
        handle.done = True
    else:
        thread = threading.Thread(
            target=_run_background_warmup,
            args=(handle,),
            name=f"deepfake-warmup-{device}",
            daemon=True,
        )
        thread.start()
    return handle


def get_cached_router(device: str = "auto", num_threads: int = 2) -> DeepfakeDetectorRouter:
    """Return the cached ``DeepfakeDetectorRouter``."""
    return get_cached_warmup_handle(device=device, num_threads=num_threads).router


def build_sample_catalog(repo_root: Path = _REPO_ROOT) -> dict[str, list[tuple[str, Path, str]]]:
    """Discover optional local sample demos for one-click testing when available."""
    return _shared_build_sample_catalog(repo_root)


def _inject_custom_css() -> None:
    st.markdown(f"<style>{SHARED_WIZARD_CSS}</style>", unsafe_allow_html=True)


def _render_stepper(current_step: int) -> None:
    """Render clean 5-step progress pills at the top of the active screen."""
    st.markdown(render_stepper_html(current_step), unsafe_allow_html=True)


def _render_verdict_banner(
    result: DetectionResult,
    exp: FaceExplanation | None,
    explain_sec: float | None = None,
) -> None:
    """Display the dark-themed Verdict Hero card, risk bar, and plain-English bullets."""
    st.markdown(render_verdict_banner_html(result, exp, explain_sec=explain_sec), unsafe_allow_html=True)

    if exp is not None:
        with st.container(border=True):
            st.markdown("#### Quick Summary: Why Did It Decide This?")
            for line in exp.summary.splitlines():
                st.markdown(f"- {line}")


def _stretch_kwarg(widget_fn: Any) -> dict[str, Any]:
    """Return ``width='stretch'`` on Streamlit >= 1.50 or ``use_container_width=True`` on older releases."""
    try:
        params = inspect.signature(widget_fn).parameters
    except (TypeError, ValueError):
        return {}
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def _open_rgb_with_exif(source: Path | Any) -> Image.Image:
    """Open an image Path or Streamlit UploadedFile safely with EXIF orientation applied."""
    raw = io.BytesIO(source.getvalue()) if hasattr(source, "getvalue") else source
    with Image.open(raw) as img:
        transposed = ImageOps.exif_transpose(img)
        return transposed.convert("RGB")


def _render_result_tabs(
    result: DetectionResult,
    exp: FaceExplanation,
    staged_video_path: Path | None = None,
    staged_video_bytes: bytes | None = None,
) -> None:
    """Render tabbed forensic workspace with concise captions + expandable guides."""
    tab_visual, tab_jury = st.tabs(["🔍 Visual Face Inspection", "📊 AI Jury & Details"])

    with tab_visual:
        c1, c2, c3 = st.columns(3)
        panels = [
            (c1, "1. Where Faces Were Found", exp.annotated_rgb, "annotated"),
            (c2, "2. Where the AI Looked", exp.cam_overlay_rgb, "overlay"),
            (c3, "3. Texture & Edit Seams", exp.residual_rgb, "residual"),
        ]
        for col, heading, img_rgb, guide_key in panels:
            tldr, full_guide = COLUMN_GUIDES[guide_key]
            with col:
                st.markdown(f"#### {heading}")
                st.image(img_rgb, **_stretch_kwarg(st.image))
                st.caption(tldr)
                with st.expander("How to read this", expanded=False):
                    st.markdown(full_guide)

        if result.modality == "video" and exp.sampled_frame_previews:
            st.markdown("#### Sampled Extracted Frames & Detected Faces")
            cols = st.columns(len(exp.sampled_frame_previews))
            for col, preview in zip(cols, exp.sampled_frame_previews):
                t_val = preview.get("timestamp_sec")
                t_label = f"{float(t_val):.2f}s" if t_val is not None else "-"
                with col:
                    st.image(preview["annotated_rgb"], **_stretch_kwarg(st.image))
                    if preview.get("face_crop_rgb") is not None:
                        st.image(preview["face_crop_rgb"], **_stretch_kwarg(st.image))
                    st.caption(
                        f"Frame #{preview['frame_index']} ({t_label}) · "
                        f"{preview['p_fake']:.1%} ({preview['verdict'].split()[0]})"
                    )

        if result.modality == "video":
            video_src = (
                str(staged_video_path)
                if staged_video_path is not None and staged_video_path.is_file()
                else staged_video_bytes
            )
            if video_src is not None:
                with st.expander("Watch Analyzed Video Clip", expanded=False):
                    st.video(video_src)

    with tab_jury:
        c4, c5 = st.columns(2)
        with c4:
            st.markdown("#### 4. AI Jury Vote (Do Detectors Agree?)")
            fig_jury = create_jury_figure(exp, result.threshold)
            st.pyplot(fig_jury, **_stretch_kwarg(st.pyplot))
            plt.close(fig_jury)
            st.caption(COLUMN_GUIDES["jury"][0])
            with st.expander("How to read this", expanded=False):
                st.markdown(COLUMN_GUIDES["jury"][1])

        with c5:
            st.markdown("#### 5. Facial Region Focus & Face Clarity")
            fig_zones = create_zones_figure(exp)
            st.pyplot(fig_zones, **_stretch_kwarg(st.pyplot))
            plt.close(fig_zones)
            st.caption(COLUMN_GUIDES["zones"][0])
            with st.expander("How to read this", expanded=False):
                st.markdown(COLUMN_GUIDES["zones"][1])

        if result.modality == "video" and result.frame_timeline:
            st.markdown("#### 6. Video Suspicion Over Time (16 Sampled Frames)")
            fig_tl = create_timeline_figure(result, exp)
            st.pyplot(fig_tl, **_stretch_kwarg(st.pyplot))
            plt.close(fig_tl)
            st.caption(COLUMN_GUIDES["timeline"][0])
            with st.expander("How to read this", expanded=False):
                st.markdown(COLUMN_GUIDES["timeline"][1])

            st.markdown("#### Frame-by-Frame Predictions")
            st.dataframe(build_video_timeline_rows(result), **_stretch_kwarg(st.dataframe), hide_index=True)

        if len(result.face_predictions) > 1 and result.modality == "photo":
            rows = build_multiface_rows(result)
            st.markdown("#### All Detected Faces")
            st.dataframe(rows, **_stretch_kwarg(st.dataframe), hide_index=True)


def _render_sidebar(
    router: DeepfakeDetectorRouter | None,
    current_step: int = 1,
) -> tuple[WarmupHandle | None, str, int]:
    """Render minimal utility sidebar with warmup readiness and verdict legend."""
    req_device, req_threads = "auto", 2
    with st.sidebar:
        st.markdown("### 🛡️ Runtime Status")
        warmup_handle = None
        if router is None:
            warmup_handle = get_cached_warmup_handle(device=req_device, num_threads=req_threads)
            with warmup_handle.lock:
                w_done, w_err = warmup_handle.done, warmup_handle.error
                w_n, w_tot = warmup_handle.loaded_count, warmup_handle.total_count
                w_step, w_sec = warmup_handle.current_step, warmup_handle.elapsed_sec

            if w_err:
                st.warning(f"Warmup notice: {w_err}")
            elif w_done:
                if w_sec > 0.0:
                    st.success(f"Models pre-loaded & warm ({w_sec:.1f}s)")
                else:
                    st.success("Runtime ready")
            else:
                st.info(f"Pre-warming ({w_n}/{w_tot}: {w_step})...")
                if current_step == 4:
                    st.caption("Models load automatically while scanning.")
                else:
                    st.button("Refresh Warmup Status", key="refresh_warmup_btn", **_stretch_kwarg(st.button))

        with st.expander("ℹ️ How Our 4 Verdict Levels Work", expanded=False):
            st.markdown(
                """
                - **Real:** Safely below cutoff threshold.
                - **Likely Real (Inspection Requested):** Looks real, near boundary — quick look recommended.
                - **Likely Fake (Inspection Requested):** Borderline suspicious — inspect Jury Vote & Overlay.
                - **Fake:** High-confidence synthetic or manipulated media.
                """
            )
    return warmup_handle, req_device, req_threads


_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_PHOTO_CARD_ASSET = _ASSETS_DIR / "photo_card.jpg"
_VIDEO_CARD_ASSET = _ASSETS_DIR / "video_card.gif"


def _render_card_preview(asset_path: Path, mime_type: str, alt: str) -> None:
    html = render_card_preview_html(asset_path, mime_type, alt)
    if html:
        st.markdown(html, unsafe_allow_html=True)


def _render_screen_1_choose_modality() -> None:
    st.markdown("### What would you like to inspect today?")
    st.caption("Choose an inspection mode below to upload your file and select the best detector ensemble.")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            _render_card_preview(_PHOTO_CARD_ASSET, "image/jpeg", "Single face AI portrait preview")
            if st.button(
                "🖼️  Inspect a Photo\n\nPortraits, group shots, GANs & AI-generated images",
                key="choose_photo_btn",
                type="primary",
                width="stretch",
            ):
                st.session_state["selected_modality"] = "photo"
                st.session_state["wizard_step"] = 2
                st.session_state.pop("staged_media", None)
                st.session_state.pop("last_analysis", None)
                st.rerun()

    with c2:
        with st.container(border=True):
            _render_card_preview(_VIDEO_CARD_ASSET, "image/gif", "Single face video tracking preview")
            if st.button(
                "🎬  Inspect a Short Video (.mp4)\n\nFace-swaps, AI clips & lip-sync detection",
                key="choose_video_btn",
                type="primary",
                width="stretch",
            ):
                st.session_state["selected_modality"] = "video"
                st.session_state["wizard_step"] = 2
                st.session_state.pop("staged_media", None)
                st.session_state.pop("last_analysis", None)
                st.rerun()


def _render_screen_2_upload(modality: str, samples: dict[str, list[tuple[str, Path, str]]]) -> None:
    if st.button("← Back to Media Type", key="back_to_step1_btn"):
        st.session_state["wizard_step"] = 1
        st.rerun()

    st.markdown(
        f"### Upload your {'photo' if modality == 'photo' else 'short .mp4 video'} or pick a demo sample"
    )

    up_col, prev_col = st.columns([1.2, 1.0])
    with up_col:
        if modality == "photo":
            uploaded = st.file_uploader("Upload a face photo", type=["jpg", "jpeg", "png", "webp"], key="photo_uploader")
            demo_options = ["None (Use uploaded file)"] + [item[0] for item in samples["photo"]]
            chosen_demo = st.selectbox("Or test a built-in photo sample", demo_options, index=0, key="photo_demo_select")
        else:
            uploaded = st.file_uploader("Upload a short .mp4 video", type=["mp4"], key="video_uploader")
            demo_options = ["None (Use uploaded file)"] + [item[0] for item in samples["video"]]
            chosen_demo = st.selectbox("Or test a built-in video sample", demo_options, index=0, key="video_demo_select")
            st.caption(
                f"Limits: `.mp4` only, <= {MAX_VIDEO_UPLOAD_MB:.0f} MB, <= {MAX_VIDEO_DURATION_SEC:.0f}s "
                f"({DEFAULT_N_FRAMES} evenly spaced frames, up to {DEFAULT_VIDEO_MAX_FACES_PER_FRAME} faces/frame)."
            )

    source_label: str | None = None
    sample_path: Path | None = None
    if chosen_demo != "None (Use uploaded file)":
        for lbl, p, _rk in samples[modality]:
            if lbl == chosen_demo:
                sample_path = p
                source_label = lbl
                break
    elif uploaded is not None:
        source_label = uploaded.name

    with prev_col:
        if source_label is not None:
            if modality == "photo":
                try:
                    preview_im = _open_rgb_with_exif(sample_path if sample_path is not None else uploaded)
                    st.image(preview_im, caption=f"Ready: {source_label}", **_stretch_kwarg(st.image))
                except (ValueError, OSError) as exc:
                    st.error(f"Could not read image `{source_label}`: {exc}")
            else:
                st.video(str(sample_path) if sample_path is not None else uploaded)
        else:
            st.info("Your photo or `.mp4` preview will appear here once selected.")

    st.markdown("")
    if st.button("Next: Choose Suspect Type →", key="next_to_step3_btn", type="primary", **_stretch_kwarg(st.button)):
        if source_label is None:
            st.warning("Please upload a file or choose a built-in sample first.")
            return

        if modality == "photo":
            try:
                pil_img = _open_rgb_with_exif(sample_path if sample_path is not None else uploaded)
            except (ValueError, OSError) as exc:
                st.error(f"Could not open image `{source_label}`: {exc}")
                return
            st.session_state["staged_media"] = {
                "modality": "photo",
                "source_label": source_label,
                "pil_img": pil_img,
                "thumb_b64": _encode_scan_thumbnail_b64(pil_img),
            }
        else:
            if sample_path is not None:
                vid_bytes = None
                vid_suffix = sample_path.suffix or ".mp4"
                thumb_b64 = _encode_scan_thumbnail_b64(sample_path)
            else:
                vid_bytes = bytes(uploaded.getbuffer())
                vid_suffix = Path(uploaded.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=vid_suffix) as tmp:
                    tmp.write(vid_bytes)
                    tmp_p = Path(tmp.name)
                try:
                    thumb_b64 = _encode_scan_thumbnail_b64(tmp_p)
                finally:
                    tmp_p.unlink(missing_ok=True)
            st.session_state["staged_media"] = {
                "modality": "video",
                "source_label": source_label,
                "sample_path": sample_path,
                "video_bytes": vid_bytes,
                "video_suffix": vid_suffix,
                "thumb_b64": thumb_b64,
            }

        st.session_state["wizard_step"] = 3
        st.rerun()


def _render_screen_3_suspects(modality: str) -> None:
    staged = st.session_state.get("staged_media")
    if staged is None:
        st.session_state["wizard_step"] = 2
        st.rerun()
        return

    nav1, nav2 = st.columns([1.0, 2.5])
    with nav1:
        if st.button("← Change Upload", key="back_to_step2_btn", width="stretch"):
            st.session_state["wizard_step"] = 2
            st.rerun()
    with nav2:
        st.info(f"Loaded **{modality.upper()}**: `{staged['source_label']}`")

    st.markdown("### What kind of manipulation do you suspect?")
    routes: list[RouteSpec] = DeepfakeDetectorRouter.list_routes(modality)  # type: ignore[arg-type]
    route_state_key = f"selected_route_{modality}"
    if route_state_key not in st.session_state or st.session_state[route_state_key] not in [r.route_key for r in routes]:
        st.session_state[route_state_key] = "auto"

    r_cols = st.columns(len(routes))
    for col, route in zip(r_cols, routes):
        short_title, short_desc, tag = ROUTE_SHORT_INFO.get(
            (modality, route.route_key), (route.display_name, route.description, route.ensemble_name)
        )
        is_selected = st.session_state[route_state_key] == route.route_key
        with col:
            if st.button(
                f"{short_title}\n\n{short_desc} ({tag})",
                key=f"route_btn_{modality}_{route.route_key}",
                type="primary" if is_selected else "secondary",
                width="stretch",
            ):
                st.session_state[route_state_key] = route.route_key
                st.rerun()

    active_route = DeepfakeDetectorRouter.get_route(modality, st.session_state[route_state_key])  # type: ignore[arg-type]
    st.caption(f"Selected: **{active_route.display_name}** ({active_route.ensemble_name}) — {active_route.description}")

    st.markdown("")
    if st.button("🔍  Analyze Media", key="analyze_btn", type="primary", width="stretch"):
        st.session_state["active_scan_id"] = uuid.uuid4().hex
        st.session_state["wizard_step"] = 4
        st.rerun()


def _render_screen_4_scan(
    modality: str,
    active_router: DeepfakeDetectorRouter,
) -> None:
    staged = st.session_state.get("staged_media")
    if staged is None:
        st.session_state["wizard_step"] = 2
        st.rerun()
        return

    active_scan_id = st.session_state.get("active_scan_id")
    existing = st.session_state.get("last_analysis")
    if (
        active_scan_id is not None
        and isinstance(existing, dict)
        and existing.get("scan_id") == active_scan_id
    ):
        st.session_state["wizard_step"] = 5
        st.rerun()
        return

    route_key = st.session_state.get(f"selected_route_{modality}", "auto")
    active_route = DeepfakeDetectorRouter.get_route(modality, route_key)  # type: ignore[arg-type]
    st.markdown(f"### Scanning `{staged['source_label']}` with **{active_route.display_name}**...")

    scan_html = render_scan_card_html(staged.get("thumb_b64"))
    if scan_html:
        st.markdown(scan_html, unsafe_allow_html=True)

    prog_bar = st.progress(0, text="0% — Initializing forensic scan...")

    def _update_scan(pct_float: float, status_msg: str) -> None:
        pct_int = max(0, min(100, int(round(pct_float * 100.0))))
        prog_bar.progress(pct_int, text=f"{pct_int}% — {status_msg}")

    try:
        if modality == "photo":
            pil_img = staged["pil_img"]
            result = active_router.predict_photo(
                pil_img,
                route_key=route_key,
                progress_callback=_update_scan,
            )
            _update_scan(0.72, "Building facial focus heatmaps & texture residual...")
            t_exp0 = time.perf_counter()
            exp = (
                explain_photo(active_router, pil_img, result, explain_top_k=2)
                if result.face_predictions
                else None
            )
            explain_sec = round(time.perf_counter() - t_exp0, 4) if exp is not None else 0.0
            _update_scan(1.0, "Forensic analysis complete!")
            st.session_state["last_analysis"] = {
                "scan_id": active_scan_id,
                "modality": "photo",
                "route_key": route_key,
                "result": result,
                "exp": exp,
                "explain_sec": explain_sec,
            }
        else:
            sample_path = staged.get("sample_path")
            tmp_vid_path: Path | None = None
            if sample_path is not None:
                target_vid = sample_path
            else:
                suffix = staged.get("video_suffix", ".mp4")
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(staged["video_bytes"])
                    tmp_vid_path = Path(tmp.name)
                target_vid = tmp_vid_path

            try:
                result = active_router.predict_video(
                    target_vid,
                    route_key=route_key,
                    progress_callback=_update_scan,
                )
                _update_scan(0.72, "Extracting peak frame visuals & 16-frame timeline...")
                t_exp0 = time.perf_counter()
                exp = (
                    explain_video(active_router, target_vid, result, explain_top_k=2)
                    if result.face_predictions
                    else None
                )
                explain_sec = round(time.perf_counter() - t_exp0, 4) if exp is not None else 0.0
                _update_scan(1.0, "Forensic analysis complete!")
                st.session_state["last_analysis"] = {
                    "scan_id": active_scan_id,
                    "modality": "video",
                    "route_key": route_key,
                    "result": result,
                    "exp": exp,
                    "explain_sec": explain_sec,
                }
            finally:
                if tmp_vid_path is not None:
                    tmp_vid_path.unlink(missing_ok=True)
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"Could not analyze input: {exc}")
        if st.button("← Back to Upload", key="scan_err_back_btn"):
            st.session_state["wizard_step"] = 2
            st.rerun()
        return

    st.session_state["wizard_step"] = 5
    st.rerun()


def _render_screen_5_verdict(
    active_router: DeepfakeDetectorRouter,
) -> None:
    saved = st.session_state.get("last_analysis")
    staged = st.session_state.get("staged_media")
    if saved is None or staged is None:
        st.session_state["wizard_step"] = 1
        st.rerun()
        return

    nav1, nav2, _ = st.columns([1.2, 1.3, 1.5])
    with nav1:
        if st.button("← Change Suspect Route", key="back_to_step3_btn", width="stretch"):
            st.session_state["wizard_step"] = 3
            st.rerun()
    with nav2:
        if st.button("🔄 Analyze Another File", key="restart_wizard_btn", width="stretch"):
            st.session_state["wizard_step"] = 1
            st.session_state["selected_modality"] = None
            st.session_state.pop("staged_media", None)
            st.session_state.pop("last_analysis", None)
            st.rerun()

    result = saved["result"]
    exp = saved["exp"]
    modality = saved["modality"]

    if modality == "photo" and len(result.face_predictions) > 1 and staged.get("pil_img") is not None:
        face_choices = [
            f"Face F{rank}: {fp.verdict} ({fp.p_fake:.1%})"
            for rank, fp in enumerate(result.face_predictions, start=1)
        ]
        default_rank = max(range(len(result.face_predictions)), key=lambda i: result.face_predictions[i].p_fake)
        chosen_rank = st.selectbox(
            "Multiple faces detected — choose which face to inspect in detail:",
            options=list(range(len(face_choices))),
            format_func=lambda idx: face_choices[idx],
            index=default_rank,
        )
        target_idx = result.face_predictions[chosen_rank].face_index
        if exp is None or exp.target_face is None or exp.target_face.face_index != target_idx:
            t_exp0 = time.perf_counter()
            exp = explain_photo(
                active_router,
                staged["pil_img"],
                result,
                target_face_index=target_idx,
                explain_top_k=2,
            )
            saved["exp"] = exp
            saved["explain_sec"] = round(time.perf_counter() - t_exp0, 4)

    _render_verdict_banner(result, exp, explain_sec=saved.get("explain_sec"))

    if exp is None:
        st.warning("No human face was detected in this file, so facial heatmaps and Jury Vote charts could not run.")
        return

    _render_result_tabs(
        result,
        exp,
        staged_video_path=staged.get("sample_path"),
        staged_video_bytes=staged.get("video_bytes"),
    )


def run_app(router: DeepfakeDetectorRouter | None = None) -> None:
    """Render and execute the 5-screen guided Streamlit application."""
    st.set_page_config(
        page_title="AI Deepfake Detector",
        page_icon="🛡️",
        layout="wide",
    )
    _inject_custom_css()

    samples = build_sample_catalog(_REPO_ROOT)
    step = int(st.session_state.get("wizard_step", 1))
    step = max(1, min(5, step))
    warmup_handle, req_device, req_threads = _render_sidebar(router, current_step=step)

    st.markdown(render_hero_html(), unsafe_allow_html=True)
    _render_stepper(step)

    if step == 1:
        _render_screen_1_choose_modality()
        return

    modality = st.session_state.get("selected_modality")
    if modality not in ("photo", "video"):
        st.session_state["wizard_step"] = 1
        st.rerun()
        return

    if step == 2:
        _render_screen_2_upload(modality, samples)
        return

    if step == 3:
        _render_screen_3_suspects(modality)
        return

    active_router = (
        router
        or (warmup_handle.router if warmup_handle is not None else get_cached_router(device=req_device, num_threads=req_threads))
    )

    if step == 4:
        _render_screen_4_scan(modality, active_router)
        return

    _render_screen_5_verdict(active_router)


if __name__ == "__main__":
    run_app()
