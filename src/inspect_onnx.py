import onnxruntime as ort

# Load the ONNX model
model_path = "models/community_forensics.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

# Inspect input information
print("MODEL INPUTS")

for input_tensor in session.get_inputs():
    print("Name:", input_tensor.name)
    print("Shape:", input_tensor.shape)
    print("Type:", input_tensor.type)

# Inspect output information
print("\nMODEL OUTPUTS")

for output_tensor in session.get_outputs():
    print("Name:", output_tensor.name)
    print("Shape:", output_tensor.shape)
    print("Type:", output_tensor.type)