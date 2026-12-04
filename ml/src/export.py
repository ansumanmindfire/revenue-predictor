"""Export the trained PyTorch regression model to ONNX and validate parity."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from constants import MODEL_PATH, ONNX_PATH
from model import RegressionANN


def export_to_onnx(
    checkpoint_path: Path = MODEL_PATH,
    onnx_path: Path = ONNX_PATH,
) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run train.py first."
        )

    checkpoint = torch.load(checkpoint_path)
    input_dim = checkpoint["input_dim"]

    model = RegressionANN(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sample_np = np.random.randn(4, input_dim).astype(np.float32)
    with torch.no_grad():
        pytorch_out = model(torch.from_numpy(sample_np)).numpy()

    session = ort.InferenceSession(str(onnx_path))
    onnx_out = session.run(["output"], {"input": sample_np})[0]

    max_diff = np.max(np.abs(pytorch_out - onnx_out))
    is_close = np.allclose(pytorch_out, onnx_out)

    print(f"Exported ONNX model saved to: {onnx_path}")
    print(f"Max absolute difference (PyTorch vs ONNX Runtime): {max_diff:.8f}")
    print(f"Parity check passed: {is_close}")

    if not is_close:
        raise RuntimeError(
            f"ONNX output mismatch exceeds tolerance (max_diff={max_diff})."
        )


if __name__ == "__main__":
    export_to_onnx()
