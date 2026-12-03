"""Export the DRISE LayoutLMv3 token classifier to ONNX (fp32 + dynamic int8).

Usage:
    python scripts/export_onnx.py --model "Drise Cord Fine-tuned Checkpoint" --out onnx/

Writes ``model.onnx`` (fp32) and ``model_int8.onnx`` (dynamic int8 quantized
MatMul/Gemm weights), then checks both against the PyTorch logits on a random
input. Accuracy on real data is measured by ``scripts/benchmark_cord_finetuned.py
--backend onnx``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import LayoutLMv3ForTokenClassification

INPUT_NAMES = ["input_ids", "attention_mask", "bbox", "pixel_values"]


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model: LayoutLMv3ForTokenClassification) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, bbox, pixel_values):  # noqa: D401
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bbox=bbox,
            pixel_values=pixel_values,
        ).logits


def _dummy_inputs(seq_len: int = 512) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(3, 1000, (1, seq_len), generator=generator)
    attention_mask = torch.ones(1, seq_len, dtype=torch.long)
    x0 = torch.randint(0, 500, (1, seq_len, 1), generator=generator)
    y0 = torch.randint(0, 500, (1, seq_len, 1), generator=generator)
    bbox = torch.cat([x0, y0, x0 + 100, y0 + 20], dim=-1)
    pixel_values = torch.randn(1, 3, 224, 224, generator=generator)
    return input_ids, attention_mask, bbox, pixel_values


def export(model_dir: str, out_dir: Path, opset: int) -> tuple[Path, Path]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir).eval()
    wrapper = _LogitsOnly(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model.onnx"
    int8_path = out_dir / "model_int8.onnx"

    torch.onnx.export(
        wrapper,
        _dummy_inputs(),
        str(fp32_path),
        input_names=INPUT_NAMES,
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "bbox": {0: "batch", 1: "sequence"},
            "pixel_values": {0: "batch"},
            "logits": {0: "batch", 1: "sequence"},
        },
        opset_version=opset,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    return fp32_path, int8_path


def check(model_dir: str, onnx_paths: list[Path]) -> None:
    import onnxruntime as ort

    model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir).eval()
    inputs = _dummy_inputs()
    with torch.no_grad():
        reference = _LogitsOnly(model)(*inputs).numpy()
    feed = {name: tensor.numpy() for name, tensor in zip(INPUT_NAMES, inputs, strict=True)}
    for path in onnx_paths:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        logits = session.run(["logits"], feed)[0]
        agreement = float((logits.argmax(-1) == reference.argmax(-1)).mean())
        max_diff = float(np.abs(logits - reference).max())
        size_mb = path.stat().st_size / 1e6
        print(f"{path.name:18s} {size_mb:7.1f} MB  argmax agreement={agreement:.4f}  max|Δlogit|={max_diff:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="purvanshh/drise-layoutlmv3-cord-funsd")
    parser.add_argument("--out", default="onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    fp32_path, int8_path = export(args.model, Path(args.out), args.opset)
    check(args.model, [fp32_path, int8_path])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
