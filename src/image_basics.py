import os
import cv2
import torch


def run_image_basics(image_path: str, output_dir: str = "output/image_basics", show_windows: bool = False):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load image with OpenCV (loaded as BGR NumPy array of shape H x W x C)
    bgr_img = cv2.imread(image_path)
    if bgr_img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    height, width, channels = bgr_img.shape
    print(f"Loaded: {image_path}")
    print(f"Dimensions -> Height: {height}px, Width: {width}px, Channels: {channels}")
    print(f"Data type: {bgr_img.dtype}, Pixel value range: [{bgr_img.min()}, {bgr_img.max()}]")

    # 2. Convert BGR to RGB (standard color order for PyTorch, PIL, and MediaPipe)
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    # 3. Resize image (e.g., 224x224, the standard input size for ViT / many CNNs)
    resized_bgr = cv2.resize(bgr_img, (224, 224))
    cv2.imwrite(os.path.join(output_dir, "resized_224x224.jpg"), resized_bgr)

    # 4. Crop the center 50% region of the image using NumPy slicing [y1:y2, x1:x2]
    y1, y2 = height // 4, (3 * height) // 4
    x1, x2 = width // 4, (3 * width) // 4
    cropped_bgr = bgr_img[y1:y2, x1:x2]
    cv2.imwrite(os.path.join(output_dir, "center_crop.jpg"), cropped_bgr)
    print(f"Center crop shape: {cropped_bgr.shape}")

    # 5. Convert RGB NumPy image (H, W, C) -> PyTorch Tensor (C, H, W) scaled to [0, 1]
    tensor_chw = torch.from_numpy(rgb_img).permute(2, 0, 1).float() / 255.0
    print(f"PyTorch Tensor shape (C, H, W): {tuple(tensor_chw.shape)}, dtype: {tensor_chw.dtype}")
    print(f"Tensor value range: [{tensor_chw.min().item():.4f}, {tensor_chw.max().item():.4f}]")

    if show_windows:
        cv2.imshow("Original (BGR)", bgr_img)
        cv2.imshow("Resized (224x224)", resized_bgr)
        cv2.imshow("Center Crop", cropped_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sample_image = os.path.join("samples", "test.jpg")
    if os.path.exists(sample_image):
        run_image_basics(sample_image, show_windows=True)
    else:
        print("Place a 'test.jpg' inside samples/ and re-run.")