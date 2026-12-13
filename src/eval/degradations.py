import cv2
import numpy as np


def jpeg(q: int):
    def f(bgr, idx):
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return f


def blur(sigma: float):
    return lambda bgr, idx: cv2.GaussianBlur(bgr, (0, 0), sigma)       # sigma in work-frame pixels


def low_light(gain: float, noise: float = 0.0):
    """Darken by a linear gain and add seeded sensor-like noise (std in 0-255 units); deterministic per frame."""
    def f(bgr, idx):
        x = bgr.astype(np.float32) / 255.0 * gain
        if noise:
            x += np.random.default_rng(idx).normal(0.0, noise / 255.0, x.shape)
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    return f


# frame-level conditions: name -> fn(bgr, frame_idx); None = untouched
CONDITIONS = {
    "clean": None,
    "jpeg_q70": jpeg(70), "jpeg_q40": jpeg(40), "jpeg_q20": jpeg(20),
    "blur_s1.5": blur(1.5), "blur_s3": blur(3.0),
    "lowlight_mild": low_light(0.6, 4.0), "lowlight_severe": low_light(0.25, 8.0),
}

# video-level H.264 re-encodes: name -> (crf, max_height or None)
H264 = {"h264_crf28": (28, None), "h264_crf35": (35, None), "whatsapp_like": (30, 480)}