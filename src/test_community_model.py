
from community_forensics_model import predict_image

image_path = "data/sample/image/face_gen6.jpg"

prediction, real_score, fake_score = predict_image(image_path)

print("Prediction:", prediction)
print(f"Real probability: {real_score * 100:.2f}%")
print(f"Fake probability: {fake_score * 100:.2f}%")
