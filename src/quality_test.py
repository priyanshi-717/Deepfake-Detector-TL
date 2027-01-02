import cv2
from detector import load_model, predict

face = cv2.imread("data/faces/face1_face0.jpg")
processor, model = load_model()

# 1. Heavy JPEG compression (like strong video compression)
ok, encoded = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 15])
compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

# 2. Low detail: shrink to 64x64, then enlarge back to 224x224
small = cv2.resize(face, (64, 64), interpolation=cv2.INTER_AREA)
low_detail = cv2.resize(small, (224, 224), interpolation=cv2.INTER_LINEAR)

# 3. Blur (like motion or soft focus)
blurred = cv2.GaussianBlur(face, (7, 7), 0)

versions = {
    "original": face,
    "compressed": compressed,
    "low_detail": low_detail,
    "blurred": blurred,
}

for name, img in versions.items():
    scores = predict(img, processor, model)
    best = max(scores, key=scores.get)
    print(
        f"{name:<12} → {best:<6} (Real {scores['Real']:.1%}, Fake {scores['Fake']:.1%})")
    cv2.imwrite(f"data/samples/test_{name}.jpg", img)
