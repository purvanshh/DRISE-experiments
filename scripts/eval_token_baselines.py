"""Token-level evaluation of the fine-tuned checkpoint against trivial baselines.

Answers two questions the headline token F1 alone cannot:

1. How much of the score would a model that learned nothing get? CORD
   annotates nearly every token, so "label everything as a VALUE" is a strong
   floor.
2. Does the ONNX (fp32 / int8) export preserve accuracy, and how fast is it?

Usage:
    python scripts/eval_token_baselines.py --split test \
        --model purvanshh/drise-layoutlmv3-cord-funsd --onnx-dir onnx/ \
        --json-out experiments/results/token_baselines.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_cord_finetuned import _build_examples  # noqa: E402
from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor  # noqa: E402

from document_intelligence_engine.multimodal.labels import ID2LABEL  # noqa: E402
from inference_cord_finetuned import _token_f1, maybe_normalize_boxes  # noqa: E402

MAX_LEN = 512


def _binary_f1(gold: list[list[str]], pred: list[list[str]]) -> dict[str, float]:
    """Entity-vs-O detection F1, ignoring which entity label was chosen."""
    tp = fp = fn = tn = 0
    for g_seq, p_seq in zip(gold, pred, strict=True):
        for g, p in zip(g_seq, p_seq, strict=True):
            g_pos, p_pos = g != "O", p != "O"
            tp += g_pos and p_pos
            fp += (not g_pos) and p_pos
            fn += g_pos and not p_pos
            tn += (not g_pos) and not p_pos
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    o_recall = tn / (tn + fp) if tn + fp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "o_token_recall": o_recall}


def _baseline_all_value_bio(words: list[str]) -> list[str]:
    return ["B-VALUE"] + ["I-VALUE"] * (len(words) - 1)


def _baseline_all_b_value(words: list[str]) -> list[str]:
    return ["B-VALUE"] * len(words)


class _Runner:
    def __init__(self, model_id: str, backend: str, onnx_path: Path | None) -> None:
        self.processor = LayoutLMv3Processor.from_pretrained(model_id, apply_ocr=False)
        self.backend = backend
        if backend == "torch":
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_id).eval()
        else:
            import onnxruntime as ort

            self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def predict(self, example: dict) -> tuple[list[str], float]:
        image = example["image"].convert("RGB")
        words = list(example["words"])
        boxes = maybe_normalize_boxes(
            [[int(c) for c in b] for b in example["boxes"]], image.width, image.height
        )
        start = time.perf_counter()
        enc = self.processor(
            image, words, boxes=boxes, max_length=MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        word_ids = enc.word_ids(batch_index=0)
        if self.backend == "torch":
            with torch.no_grad():
                logits = self.model(**enc).logits[0].numpy()
        else:
            feed = {k: enc[k].numpy() for k in ("input_ids", "attention_mask", "bbox", "pixel_values")}
            logits = self.session.run(["logits"], feed)[0][0]
        elapsed_ms = (time.perf_counter() - start) * 1000

        pred_ids = logits.argmax(-1)
        labels = ["O"] * len(words)
        seen: set[int] = set()
        for idx, wid in enumerate(word_ids):
            if wid is None or wid in seen or wid >= len(words):
                continue
            seen.add(wid)
            labels[wid] = ID2LABEL[int(pred_ids[idx])]
        return labels, elapsed_ms


def _score(name: str, gold: list[list[str]], pred: list[list[str]], latencies=None) -> dict:
    row = {"system": name, "token": _token_f1(gold, pred), "detection": _binary_f1(gold, pred)}
    if latencies:
        row["latency_ms"] = {"mean": fmean(latencies), "median": median(latencies)}
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    parser.add_argument("--model", default="purvanshh/drise-layoutlmv3-cord-funsd")
    parser.add_argument("--onnx-dir", default=None, help="Folder with model.onnx / model_int8.onnx")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    examples = _build_examples(args.split)
    gold = [list(map(str, ex["labels"])) for ex in examples]
    n_tokens = sum(len(g) for g in gold)
    n_entity = sum(lbl != "O" for g in gold for lbl in g)
    print(f"{args.split}: {len(examples)} docs, {n_tokens} tokens, {n_entity / n_tokens:.1%} non-O\n")

    rows = [
        _score("baseline: all VALUE (B then I)", gold, [_baseline_all_value_bio(ex["words"]) for ex in examples]),
        _score("baseline: all B-VALUE", gold, [_baseline_all_b_value(ex["words"]) for ex in examples]),
    ]

    systems: list[tuple[str, str, Path | None]] = [("fine-tuned (torch fp32)", "torch", None)]
    if args.onnx_dir:
        onnx_dir = Path(args.onnx_dir)
        for file_name, label in (("model.onnx", "onnx fp32"), ("model_int8.onnx", "onnx int8")):
            if (onnx_dir / file_name).exists():
                systems.append((f"fine-tuned ({label})", "onnx", onnx_dir / file_name))

    for name, backend, path in systems:
        runner = _Runner(args.model, backend, path)
        runner.predict(examples[0])  # warm-up
        preds, latencies = [], []
        for example in examples:
            labels, ms = runner.predict(example)
            preds.append(labels)
            latencies.append(ms)
        rows.append(_score(name, gold, preds, latencies))

    header = f"{'system':34s} {'tok P':>6s} {'tok R':>6s} {'tok F1':>7s} {'det F1':>7s} {'O recall':>8s} {'ms/doc':>7s}"
    print(header)
    print("-" * len(header))
    for row in rows:
        t, d = row["token"], row["detection"]
        ms = f"{row['latency_ms']['mean']:7.1f}" if "latency_ms" in row else "      -"
        print(
            f"{row['system']:34s} {t['precision']:6.4f} {t['recall']:6.4f} {t['f1']:7.4f} "
            f"{d['f1']:7.4f} {d['o_token_recall']:8.4f} {ms}"
        )

    if args.json_out:
        out = {
            "split": args.split,
            "documents": len(examples),
            "tokens": n_tokens,
            "non_o_fraction": n_entity / n_tokens,
            "model": args.model,
            "rows": rows,
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    raise SystemExit(main())
