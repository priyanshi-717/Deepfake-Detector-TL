# Model testing notes

## Test images used
- face1.jpg: professional photo of a real person (Real)
- fake1.jpg: AI-generated face from thispersondoesnotexist.com (Fake)
- selfie1.jpg: ordinary real phone selfie (Real)
- video1.mp4: real phone video, 10 frames sampled (Real)

## Model 1: dima806/deepfake_vs_real_image_detection
- Correct: celebrity photo (Real 99.6%), AI face (Fake 99.8%)
- Wrong: all 10 real video frames (Fake ~99%), real selfie (Fake)
- Score: 2/13 correct
- Ruled out: JPEG compression, blur and low resolution. The real photo
  stayed Real under all three (tested with src/quality_test.py)
- Conclusion: very narrow idea of "real", probably learned from polished
  training photos (domain shift). Very overconfident (99% even when wrong).
  Not reliable for ordinary faces.

## Model 2: prithivMLmods/Deep-Fake-Detector-v2-Model
- Correct: celebrity photo (Realism 70%), 6/10 real video frames
- Wrong: AI face (Realism 68.9%), real selfie (Deepfake 67.7%), 4/10 video frames
- Score: 7/13 correct
- Less overconfident than model 1 (scores 57–90%, not 99%)
- Averaging the 10 video frames gives ~42% Deepfake → video verdict Real (correct)
- Chosen for the app for now.

## Caveats
- Only 13 test images, and only 1 fake. Too few to be sure.
  Proper evaluation with a larger test set is planned for Week 3.

  ## APP TESTS 
  - group photo (3 real people): 3 faces found → Uncertain, Real, Real
  - landscape: "No face found" (correct)

  ## In-the-wild test set (data/test_wild) — never used for training
- 26 real: selfies, real video frames, friends/family photos
- 26 fake: ~10 from thispersondoesnotexist (StyleGAN), ~16 from a prompt-based
  image generator (varied ethnicities and ages)

  ## Baseline evaluation on in-the-wild test set (60 faces: 33 real, 27 fake)
Reference: always-real = 55%, always-fake = 45%, random ≈ 50%

| Model | Accuracy | Real passed | Fakes caught | Uncertain (40–60%) |
|---|---|---|---|---|
| dima806 | 53.3% | 21.2% (7/33) | 92.6% (25/27) | 2/60 |
| prithivMLmods v2 | 26.7% | 39.4% (13/33) | 11.1% (3/27) | 5/60 |

- dima806: calls almost everything fake; falsely accuses 79% of real faces at ~99% confidence.
- prithivMLmods: worse than chance. Calls real phone photos fake and modern AI faces real.
  Likely learned a clue (clean/sharp = real) that is reversed for modern generators.
- Neither model is usable on real-world images → motivates fine-tuning.
- Note: test fakes are mostly from a modern prompt-based generator, so training data
  must include modern AI faces, not only StyleGAN.
- Confusion matrices: results/confusion_dima806.png, results/confusion_prithivMLmods.png

## My fine-tuned model: vit-deepfake-v1
- Base: google/vit-base-patch16-224-in21k, fine-tuned 4 epochs on Colab T4 (~4 min)
- Training data: 4,000 faces (cropped with my own crop_faces)
  - Real: 1,500 FFHQ + 500 IMDB-WIKI
  - Fake: 500 StyleGAN + 600 SD1.5 text2img + 450 SD inpainting + 450 InsightFace swaps
- Augmentation: random crop, flip, colour jitter, JPEG compression (p=0.5), blur (p=0.3)
- Validation (600 faces, same sources as training): 85.2% accuracy (best at epoch 3;
  validation loss rose slightly at epoch 4 = early overfitting)
- In-the-wild test (60 faces): 73.3% accuracy (~±11%), real passed 87.9%, fakes caught 55.6%
- vs dima806 53.3%, prithivMLmods 26.7%, always-real baseline 55%
- Weakness: - Missed fakes by source (full list): thispersondoesnotexist 5/~10 (StyleGAN2+),
  prompt generator 7/~16. No clear difference between sources.
  → misses about half of fakes from generators not in training (incl. newer StyleGAN
    versions, which removed StyleGAN-1's artifacts). Training covered StyleGAN-1 and SD1.5.
- Verified: two identical evaluation runs gave identical results (model loads deterministically).

- Published: https://huggingface.co/drishyabhandula/deepfake-detector-vit-v1

## Deployment (Streamlit Community Cloud)
- Live app: <your app link>
- Fixes needed on the Linux server:
  - face detector model (.tflite) not in repo → auto-download in face_crop.py
  - OpenCV: libGL.so.1 missing → packages.txt: libgl1, libglib2.0-0
  - MediaPipe: shared library failed to load → packages.txt: libegl1, libgles2
  - extract_frames.py ran its test code on import → moved under if __name__ == "__main__"
  - Streamlit didn't pick up packages.txt until the app was rebooted
