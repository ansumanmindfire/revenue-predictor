"""End-to-end ML pipeline runner: training, evaluation, and ONNX export."""

from export import export_to_onnx
from train import train


def run_pipeline() -> None:
    """Run training + test evaluation, then export the self-contained ONNX model."""
    train()
    export_to_onnx()


if __name__ == "__main__":
    run_pipeline()
