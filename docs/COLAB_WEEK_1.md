# Week 1 Google Colab notebook

The notebook at `notebooks/week_1_setup.ipynb` is prepared for manual execution
in Colab. Independent review reported that all 14 code cells executed
sequentially without recorded errors in one Colab CPU runtime.

## Reviewed Colab execution

The reported runtime was Linux x86_64 with Python 3.13.18, PyTorch
2.14.1+cpu, torchvision 0.29.1+cpu, Transformers 5.24.1, and NumPy 2.4.6.
Imported cv2 reported 4.14.0, while OpenCV distribution metadata reported
5.1.0.95. CUDA was unavailable and the examples ran on CPU.

Project imports succeeded. The RGB image and tensors had HWC (64, 64, 3),
CHW (3, 64, 64), and NCHW (1, 3, 64, 64) shapes. The synthetic CNN and ViT
both produced finite (1, 2) logits. The video sampler returned [0, 5, 10, 15].
YuNet setup succeeded and the verified NASA astronaut fixture loaded. YuNet
detected one face with box (178, 62, 269, 177), score 0.932, and crop shape
(151, 119, 3).

These are notebook demonstrations on the reported runtime. The full pytest
regression suite was run separately on Windows. Classifier selection and
accuracy evaluation remain future milestones.

## Manual execution

1. From the project root, run the PowerShell block in notebook section 3 with
   the project Python. It creates the public source ZIP from tracked public
   files and the explicitly approved Batch B and C additions, deduplicates the
   list, and keeps repository-relative paths. Inspect the printed entries
   before uploading. Use this local ZIP to include the unpublished changes.
2. Open Google Colab, upload `notebooks/week_1_setup.ipynb`, select the standard
   Python runtime, and use **Runtime > Run all**.
3. Confirm the initial runtime and package version report before the conditional
   Transformers install. The notebook leaves Colab's PyTorch, torchvision,
   NumPy, and OpenCV packages in place. Examples explicitly use CPU, including
   when the installed PyTorch build includes CUDA support.
4. If the Transformers install reports that a runtime restart is required,
   restart and select **Runtime > Run all** again. Confirm the printed versions.
5. Upload the prepared source ZIP when requested. The astronaut fixture is downloaded from its pinned scikit-image v0.25.2 URL,
   size-limited, and checked against the documented SHA-256. If that check or
   download fails, the notebook opens Colab upload and validates the selected
   JPEG/PNG through the project image processor. The verified fixture must yield
   a face and crop. User images are validated but are not required to contain a face. Review output from the synthetic video sampler and
   YuNet face detection cells.
6. Save the executed notebook with outputs and record the runtime date, Python,
   package versions, any restart, skipped or failed cells, and whether each
   example completed. This evidence is needed before claiming Colab execution
   or compatibility.

The notebook creates random CNN and ViT models for shape and API checks. They
are not deepfake classifiers and do not load pretrained weights. The only model
downloaded is the existing checksum-verified YuNet face detector. Codec support,
network access, and installed Colab packages can vary by runtime image.
