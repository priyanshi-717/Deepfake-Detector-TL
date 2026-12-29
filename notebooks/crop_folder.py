import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from faces import FaceCropper

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
cropper = FaceCropper()

n = 0
for p in sorted(list(src.glob("*.jpg")) + list(src.glob("*.jpeg")) + list(src.glob("*.png"))):
    img = cv2.imread(str(p))
    for i, face in enumerate(cropper.crop(img)):
        cv2.imwrite(str(dst / f"{p.stem}_face{i}.jpg"), face)
        n += 1
print(f"Saved {n} crops to {dst}")
