import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
import torch
import timm
from facenet_pytorch import MTCNN
from torchvision import transforms
from timm.data import resolve_model_data_config
from transformers import AutoImageProcessor, AutoModelForImageClassification

OWN_ARCH = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
OWN_WEIGHTS = "models/vit_base_patch16_224.augreg2_in21k_ft_in1k_run2_best.pt"
CF_NAME = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_models():
    mtcnn = MTCNN(keep_all=True, device=device)
    own = timm.create_model(OWN_ARCH, pretrained=False, num_classes=2)
    own.load_state_dict(torch.load(OWN_WEIGHTS, map_location=device))
    own = own.to(device).eval()
    cfg = resolve_model_data_config(own)
    own_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(cfg["mean"], cfg["std"])])
    cf_proc = AutoImageProcessor.from_pretrained(CF_NAME)
    cf = AutoModelForImageClassification.from_pretrained(CF_NAME).to(device).eval()
    return mtcnn, own, own_tf, cf_proc, cf


def find_faces(img, mtcnn, margin=0.3, size=224, min_prob=0.9):
    boxes, probs = mtcnn.detect(img)
    if boxes is None:
        return []
    faces = []
    for (x1, y1, x2, y2), p in zip(np.array(boxes, dtype=float), np.array(probs, dtype=float)):
        if p < min_prob:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * (1 + margin)
        box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
        faces.append((img.crop(box).resize((size, size)), box))
    return faces


@torch.no_grad()
def predict_image(img, models, threshold=0.5):
    mtcnn, own, own_tf, cf_proc, cf = models
    faces = find_faces(img, mtcnn)
    if not faces:
        return []
    crops = [face for face, _ in faces]
    x = torch.stack([own_tf(face) for face in crops]).to(device)
    p_own = own(x).softmax(dim=1)[:, 0].tolist()
    inputs = cf_proc(images=crops, return_tensors="pt").to(device)
    p_cf = cf(**inputs).logits.sigmoid()[:, 0].tolist()
    results = []
    for (face, box), po, pc in zip(faces, p_own, p_cf):
        p_fake = max(po, pc)
        results.append({"face": face, "box": box,
                        "verdict": "Fake" if p_fake >= threshold else "Real",
                        "fake": round(p_fake, 3), "real": round(1 - p_fake, 3),
                        "own_fake": round(po, 3), "cf_fake": round(pc, 3)})
    return results
