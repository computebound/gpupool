"""Smoke test: report the GPU and write one file to the outputs folder.

    gpupool submit hello_gpu.py --workdir examples --hours 0.1
    gpupool submit hello_gpu.py --workdir examples --hours 0.1 --backend modal --pip torch

Kaggle and Colab images already have torch; Modal's base image does not.
"""

import json
import os

import torch

out_dir = os.environ.get("GPUPOOL_OUTPUT_DIR", "outputs")
os.makedirs(out_dir, exist_ok=True)

info = {"cuda": torch.cuda.is_available()}
if info["cuda"]:
    info["gpu"] = torch.cuda.get_device_name(0)
    x = torch.randn(4096, 4096, device="cuda")
    info["matmul_sum"] = float((x @ x).sum())

print(info)
with open(os.path.join(out_dir, "hello.json"), "w") as f:
    json.dump(info, f, indent=2)
