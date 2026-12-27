
import onnxruntime as ort
import numpy as np
from PIL import Image

# 1. Load the corrected ONNX model
model_path = "models/community_forensics.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

# Get the model's input name
input_name = session.get_inputs()[0].name


def predict_image(image_path):

    # 2. Load image and convert to RGB
    image = Image.open(image_path).convert("RGB")

    # 3. Resize shortest edge to 440, preserving aspect ratio
    width, height = image.size
    scale = 440 / min(width, height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    image = image.resize((new_width, new_height))

    # 4. Center crop to 384 x 384
    left = (new_width - 384) // 2
    top = (new_height - 384) // 2

    image = image.crop((
        left,
        top,
        left + 384,
        top + 384
    ))

    # 5. Convert image to NumPy array
    image_array = np.array(image, dtype=np.float32) / 255.0

    # 6. CLIP normalization
    mean = np.array([0.4815, 0.4578, 0.4082])
    std = np.array([0.2686, 0.2613, 0.2758])

    image_array = ((image_array - mean) / std).astype(np.float32)

    # 7. Convert HWC to CHW and add batch dimension
    image_array = image_array.transpose(2, 0, 1)
    image_array = np.expand_dims(image_array, axis=0)

    # 8. Run ONNX inference
    output = session.run(
        None,
        {input_name: image_array}
    )[0]

    logit = float(output[0][0])

    # 9. Convert logit to fake probability
    fake_probability = 1 / (1 + np.exp(-logit))
    real_probability = 1 - fake_probability

    prediction = "Fake" if fake_probability >= 0.5 else "Real"

    return prediction, real_probability, fake_probability
