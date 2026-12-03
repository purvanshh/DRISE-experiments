"""PaddleOCR singleton wrapper."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from PIL import Image

from document_intelligence_engine.core.config import get_settings
from document_intelligence_engine.core.logging import get_logger
from ingestion.exceptions import OCRExecutionError

logger = get_logger(__name__)


class OCREngine:
    """Singleton OCR engine wrapper."""

    _instance: OCREngine | None = None
    _lock = threading.Lock()

    def __init__(self, backend: Any | None = None) -> None:
        self._settings = get_settings().ocr
        self._backend = backend or self._initialize_backend()

    @classmethod
    def get_instance(cls) -> OCREngine:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._lock:
            cls._instance = None

    def extract_tokens(self, image: Image.Image) -> list[dict[str, Any]]:
        try:
            image_array = np.array(image.convert("RGB"))[:, :, ::-1]  # PaddleOCR expects BGR
            results = self._backend.predict(image_array, return_word_box=self._settings.word_level)
        except Exception as exc:
            logger.exception("ocr_failure")
            raise OCRExecutionError("OCR engine execution failed.") from exc

        tokens: list[dict[str, Any]] = []
        for page_result in results or []:
            page = page_result.json.get("res", page_result.json) if hasattr(page_result, "json") else page_result
            texts = page.get("rec_texts") or []
            scores = page.get("rec_scores") or []
            polys = page.get("rec_polys") or page.get("dt_polys") or []
            word_pieces = page.get("text_word") or [None] * len(texts)
            word_boxes = page.get("text_word_boxes") or [None] * len(texts)
            for text, confidence, points, pieces, piece_boxes in zip(
                texts, scores, polys, word_pieces, word_boxes, strict=False
            ):
                if not text or float(confidence) < self._settings.min_confidence:
                    continue
                score = round(float(confidence), 6)
                # LayoutLMv3 labels words, so split each detected line into
                # words when word boxes are available.
                words = _merge_word_pieces(pieces, piece_boxes) if pieces and piece_boxes else []
                if not words:
                    words = [(str(text).strip(), _polygon_to_xyxy(points))]
                tokens.extend({"text": word, "bbox": bbox, "confidence": score} for word, bbox in words)

        return tokens

    def extract_batch_tokens(self, images: list[Image.Image]) -> list[list[dict[str, Any]]]:
        return [self.extract_tokens(image) for image in images]

    def _initialize_backend(self) -> Any:
        if self._settings.backend.lower() != "paddleocr":
            raise OCRExecutionError(f"Unsupported OCR backend: {self._settings.backend}")
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRExecutionError("PaddleOCR is not installed.") from exc

        logger.info("ocr_engine_initializing", extra={"backend": "paddleocr"})
        model_root = self._settings.paddleocr_model_dir
        det_dir = f"{model_root}/{self._settings.detection_model}" if model_root else None
        rec_dir = f"{model_root}/{self._settings.recognition_model}" if model_root else None
        return PaddleOCR(
            lang=self._settings.language,
            device="gpu" if self._settings.use_gpu else "cpu",
            # Mobile PP-OCRv5 models: ~5x faster than the server defaults on CPU.
            text_detection_model_name=self._settings.detection_model,
            text_recognition_model_name=self._settings.recognition_model,
            text_detection_model_dir=det_dir,
            text_recognition_model_dir=rec_dir,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=self._settings.use_angle_cls,
            text_det_limit_side_len=self._settings.det_limit_side_len,
            # PaddlePaddle 3.x's oneDNN path fails on x86 with
            # "ConvertPirAttribute2RuntimeAttribute not support"; off by default.
            enable_mkldnn=self._settings.enable_mkldnn,
        )


def get_ocr_engine() -> OCREngine:
    settings = get_settings().ocr
    if settings.singleton_enabled:
        return OCREngine.get_instance()
    return OCREngine()


def _polygon_to_xyxy(points: list[list[float]] | tuple[tuple[float, float], ...]) -> list[int]:
    xs = [int(round(float(point[0]))) for point in points]
    ys = [int(round(float(point[1]))) for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _merge_word_pieces(
    pieces: list[str], boxes: list[list[float]]
) -> list[tuple[str, list[int]]]:
    """Join PaddleOCR word pieces into whitespace-separated words.

    PaddleOCR splits on punctuation as well as spaces (``"18" "," "00"``);
    a word here is everything between spaces, with the union of its boxes.
    """
    words: list[tuple[str, list[int]]] = []
    text, box = "", None

    def flush() -> None:
        nonlocal text, box
        if text and box is not None:
            words.append((text, box))
        text, box = "", None

    for piece, piece_box in zip(pieces, boxes, strict=False):
        piece = str(piece)
        for i, part in enumerate(piece.split(" ")):
            if i > 0:
                flush()
            if not part:
                continue
            x0, y0, x1, y1 = (int(round(float(v))) for v in piece_box[:4])
            text += part
            box = [x0, y0, x1, y1] if box is None else [
                min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)
            ]
    flush()
    return words
