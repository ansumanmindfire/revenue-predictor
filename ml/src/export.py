"""Export the preprocessor and PyTorch regression model into a single self-contained ONNX file."""

import io
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType

from constants import (
    CATEGORICAL_FEATURES,
    MODEL_PATH,
    NUMERICAL_FEATURES,
    ONNX_PATH,
    PREPROCESSOR_PATH,
    SELECTED_FEATURES,
)
from model import RegressionANN

ONNX_OPSET = 18


def _build_initial_types() -> list[tuple[str, FloatTensorType | StringTensorType]]:
    """Define typed ONNX graph inputs matching the raw feature columns."""
    num_types = [(col, FloatTensorType([None, 1])) for col in NUMERICAL_FEATURES]
    cat_types = [(col, StringTensorType([None, 1])) for col in CATEGORICAL_FEATURES]
    return num_types + cat_types


class _DollarOutputWrapper(torch.nn.Module):
    """Wrap the log-space ANN with expm1 so ONNX outputs USD directly."""

    def __init__(self, base_model: RegressionANN) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.expm1(self.base_model(x))


def _export_pytorch_to_onnx_proto(model: torch.nn.Module, input_dim: int) -> onnx.ModelProto:
    """Export the PyTorch ANN to an in-memory ONNX ModelProto with embedded weights."""
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        dummy_input,
        buffer,
        input_names=["input"],
        output_names=["output"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch_size")}},
        opset_version=ONNX_OPSET,
        external_data=False,
    )
    buffer.seek(0)
    return onnx.load_model_from_string(buffer.read())


def export_to_onnx(
    checkpoint_path: Path = MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    onnx_path: Path = ONNX_PATH,
) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run train.py first."
        )
    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at {preprocessor_path}. Run train.py first."
        )

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    input_dim = checkpoint["input_dim"]

    model = RegressionANN(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    export_model = _DollarOutputWrapper(model)
    export_model.eval()

    preprocessor = joblib.load(preprocessor_path)

    preproc_onnx = convert_sklearn(
        preprocessor,
        initial_types=_build_initial_types(),
        target_opset={"": ONNX_OPSET, "ai.onnx.ml": 2},
    )
    nn_onnx = _export_pytorch_to_onnx_proto(export_model, input_dim)

    ir_version = max(preproc_onnx.ir_version, nn_onnx.ir_version)
    preproc_onnx.ir_version = ir_version
    nn_onnx.ir_version = ir_version

    preproc_output_name = preproc_onnx.graph.output[0].name
    merged_onnx = onnx.compose.merge_models(
        preproc_onnx,
        nn_onnx,
        io_map=[(preproc_output_name, "input")],
    )

    onnx.checker.check_model(merged_onnx)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(merged_onnx, str(onnx_path))

    sample_df = pd.DataFrame(
        [
            {
                "budget": 50_000_000.0,
                "runtime": 120.0,
                "release_year": 2020.0,
                "release_month": 7.0,
                "original_language": "en",
                "primary_genre": "Action",
                "primary_country": "US",
            },
            {
                "budget": np.nan,
                "runtime": 95.0,
                "release_year": np.nan,
                "release_month": 12.0,
                "original_language": "fr",
                "primary_genre": "UnknownGenre",
                "primary_country": "FR",
            },
        ],
        columns=SELECTED_FEATURES,
    )

    processed_np = preprocessor.transform(sample_df).astype(np.float32)
    with torch.no_grad():
        pytorch_out = export_model(torch.from_numpy(processed_np)).numpy()

    ort_inputs = {}
    for col in NUMERICAL_FEATURES:
        ort_inputs[col] = sample_df[[col]].to_numpy(dtype=np.float32)
    for col in CATEGORICAL_FEATURES:
        ort_inputs[col] = sample_df[[col]].to_numpy(dtype=object)

    session = ort.InferenceSession(str(onnx_path))
    onnx_out = session.run(["output"], ort_inputs)[0]

    max_diff = float(np.max(np.abs(pytorch_out - onnx_out)))
    is_close = bool(np.allclose(pytorch_out, onnx_out, atol=1e-4, rtol=1e-4))

    print(f"Exported self-contained ONNX pipeline to: {onnx_path}")
    print(f"Max absolute difference (PyTorch vs ONNX Runtime): {max_diff:.8f}")
    print(f"Parity check passed: {is_close}")

    if not is_close:
        raise RuntimeError(
            f"ONNX output mismatch exceeds tolerance (max_diff={max_diff})."
        )


if __name__ == "__main__":
    export_to_onnx()
