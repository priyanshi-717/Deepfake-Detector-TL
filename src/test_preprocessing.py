from preprocessing import preprocess_image

image_path = "data/test_images/Hayden.jpeg"

image = preprocess_image(image_path)

print("Preprocessing completed successfully!")
print("Final image shape:", image.shape)
print("Final data type:", image.dtype)
print("Pixel range:", image.min(), "to", image.max())