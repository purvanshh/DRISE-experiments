"""Download the model weights and OCR models at image build time.

Baking them into the image means a cold start (e.g. a Hugging Face Space
waking from sleep) loads from disk instead of downloading ~600 MB.
"""

from __future__ import annotations

import os
import sys

from huggingface_hub import snapshot_download


def main() -> int:
    model_id = os.environ.get("DIE_MODEL__LAYOUTLMV3_MODEL_NAME", "purvanshh/drise-layoutlmv3-cord-funsd")
    revision = os.environ.get("DIE_MODEL__REVISION", "main")
    snapshot_download(model_id, revision=revision)
    snapshot_download("microsoft/layoutlmv3-base", allow_patterns=["*.json", "*.txt"])  # processor fallback

    from paddleocr import PaddleOCR

    PaddleOCR(
        lang="en",
        device="cpu",
        text_detection_model_name=os.environ.get("DIE_OCR__DETECTION_MODEL", "PP-OCRv5_mobile_det"),
        text_recognition_model_name=os.environ.get("DIE_OCR__RECOGNITION_MODEL", "en_PP-OCRv5_mobile_rec"),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=True,
        enable_mkldnn=False,
    )
    print(f"prefetched {model_id}@{revision} and PaddleOCR models", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
