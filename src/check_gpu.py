"""Check that PyTorch can use the GPU, compare it with the CPU, and watch the heat.

Run from the project root:
    python src/check_gpu.py
"""
import subprocess
import time

import torch
from torchvision.models import resnet18

MAX_TEMPERATURE = 85      # stop the test at this temperature (degrees C)
TEST_SECONDS = 15         # how long each device works


def gpu_temperature():
    """Ask the NVIDIA driver for the current GPU temperature."""
    answer = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, check=True)
    return int(answer.stdout.split()[0])


def measure_speed(device, batch_size=15):
    """Run ResNet-18 on fake face images. Returns (images per second, hottest reading)."""
    model = resnet18(weights=None).eval().to(device)              # move the model
    images = torch.randn(batch_size, 3, 224, 224, device=device)  # data on the same device
    hottest = gpu_temperature()

    with torch.inference_mode():             # only predicting, not training
        model(images)                        # the first run is always slow, so do not time it
        if device == "cuda":
            torch.cuda.synchronize()
        done, start = 0, time.perf_counter()
        last_check = start
        while time.perf_counter() - start < TEST_SECONDS:
            model(images)
            if device == "cuda":
                torch.cuda.synchronize()     # wait until the GPU has really finished
            done += batch_size
            if time.perf_counter() - last_check >= 1:             # check the heat every second
                last_check = time.perf_counter()
                hottest = max(hottest, gpu_temperature())
                if hottest >= MAX_TEMPERATURE:
                    print(f"Stopped early: the GPU reached {hottest} C")
                    break
        seconds = time.perf_counter() - start
    return done / seconds, hottest


def main():
    print("PyTorch :", torch.__version__)
    if not torch.cuda.is_available():
        print("No GPU available. Everything still works on the CPU, only slower.")
        return
    memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f"GPU     : {torch.cuda.get_device_name(0)} ({memory:.1f} GB)")
    print(f"Before  : {gpu_temperature()} C")

    cpu_speed, _ = measure_speed("cpu")
    gpu_speed, hottest = measure_speed("cuda")
    print(f"CPU     : {cpu_speed:.0f} images per second")
    print(f"GPU     : {gpu_speed:.0f} images per second ({gpu_speed / cpu_speed:.1f} times the CPU)")
    print(f"Hottest : {hottest} C")


if __name__ == "__main__":
    main()
