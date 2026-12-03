"""LayoutLMv3 inference wrapper."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, LayoutLMv3ForTokenClassification, LayoutLMv3Processor

from document_intelligence_engine.core.config import get_settings
from document_intelligence_engine.core.errors import ModelInferenceError
from document_intelligence_engine.core.logging import get_logger
from document_intelligence_engine.domain.contracts import ModelPrediction, OCRResult
from document_intelligence_engine.multimodal.labels import ID2LABEL, LABEL2ID

logger = get_logger(__name__)
INVOICE_MODEL_NAME = "jinhybr/OCR-LayoutLMv3-Invoice"
BASE_MODEL_NAME = "microsoft/layoutlmv3-base"
_ONNX_INPUTS = ("input_ids", "attention_mask", "bbox", "pixel_values")


class LayoutLMv3InferenceService:
    """Real LayoutLMv3 inference service.

    Loads a fine-tuned checkpoint (or the base model) and produces
    per-token BIO classification with softmax confidence scores.
    """

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        self._settings = get_settings()
        self._device = torch.device(self._settings.model.device)
        self._checkpoint_path = checkpoint_path
        self._model: LayoutLMv3ForTokenClassification | None = None
        self._processor: LayoutLMv3Processor | None = None
        self._session = None  # onnxruntime.InferenceSession when model.backend == "onnx"
        self._model_id2label: dict[int, str] = {}
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load the model from a local checkpoint folder or a Hugging Face Hub repo id."""
        model_source = str(
            self._checkpoint_path or self._settings.model.layoutlmv3_model_name or INVOICE_MODEL_NAME
        )
        revision = self._settings.model.revision or None
        try:
            logger.info("loading_layoutlmv3", extra={"source": model_source, "revision": revision})
            local = Path(model_source).expanduser()
            source = str(local) if local.exists() else model_source
            hub_kwargs = {} if local.exists() else {"revision": revision}

            if self._settings.model.backend == "onnx":
                self._session = self._load_onnx_session(source, local.exists(), revision)
                config = AutoConfig.from_pretrained(source, **hub_kwargs)
            else:
                self._model = LayoutLMv3ForTokenClassification.from_pretrained(source, **hub_kwargs)
                self._model.to(self._device)
                self._model.eval()
                config = self._model.config
            self._processor = self._load_processor(source, hub_kwargs)

            self._model_id2label = {int(label_id): label for label_id, label in config.id2label.items()}
            self._loaded = True
            logger.info(
                "layoutlmv3_loaded",
                extra={"source": model_source, "device": str(self._device)},
            )
        except Exception as exc:
            raise ModelInferenceError(f"Failed to load LayoutLMv3: {exc}") from exc

    def _load_onnx_session(self, source: str, is_local: bool, revision: str | None):
        """Create an onnxruntime session for ``model.onnx_file`` inside the model source."""
        import onnxruntime as ort

        onnx_file = self._settings.model.onnx_file
        if is_local:
            onnx_path = str(Path(source) / onnx_file)
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(source, onnx_file, revision=revision)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])

    @staticmethod
    def _load_processor(source: str, hub_kwargs: dict[str, str | None]) -> LayoutLMv3Processor:
        """Load the checkpoint's processor, falling back to the base model's.

        Some fine-tuned checkpoints ship weights only; the base LayoutLMv3
        processor is identical apart from the label config, so it is a safe
        fallback.
        """
        try:
            return LayoutLMv3Processor.from_pretrained(source, apply_ocr=False, **hub_kwargs)
        except (OSError, ValueError) as exc:
            logger.warning("processor_fallback_to_base", extra={"source": source, "error": str(exc)})
            return LayoutLMv3Processor.from_pretrained(BASE_MODEL_NAME, apply_ocr=False)

    @torch.no_grad()
    def predict(
        self,
        ocr_result: OCRResult,
        page_image: Image.Image | bytes | None = None,
        use_layout: bool = True,
        boxes_normalized: bool = False,
    ) -> ModelPrediction:
        """Run inference on OCR tokens + optional page image.

        Args:
            ocr_result: Extracted OCR tokens with bounding boxes.
            page_image: The source page image (PIL Image or raw bytes).
                        If None, a blank 224x224 image is used.

        Returns:
            ModelPrediction with real BIO labels and softmax confidences.
        """
        if not self._loaded or self._processor is None:
            raise ModelInferenceError("LayoutLMv3 model is not loaded.")

        try:
            # Build inputs
            words, boxes = self._extract_words_and_boxes(ocr_result)
            image = self._resolve_image(page_image)

            if not words:
                return ModelPrediction(
                    labels=[], confidences=[], entities={}, model_name=self._settings.model.layoutlmv3_model_name,
                )
            normalized_boxes = self._to_layout_space(boxes, page_image, image.size, boxes_normalized)
            if not use_layout:
                normalized_boxes = [[0, 0, 0, 0] for _ in normalized_boxes]

            encoding = self._processor(
                image,
                words,
                boxes=normalized_boxes,
                max_length=self._settings.model.max_sequence_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            # Word alignment must be read from the BatchEncoding before it is
            # turned into a plain dict of tensors.
            word_ids_list = encoding.word_ids(batch_index=0)

            if self._session is not None:
                feed = {name: encoding[name].numpy() for name in _ONNX_INPUTS}
                logits = torch.from_numpy(self._session.run(["logits"], feed)[0])
            else:
                encoding = {k: v.to(self._device) for k, v in encoding.items()}
                logits = self._model(**encoding).logits  # (1, seq_len, num_labels)

            # Softmax confidences
            probs = torch.softmax(logits, dim=-1)  # (1, seq_len, num_labels)
            pred_ids = torch.argmax(logits, dim=-1).squeeze(0)  # (seq_len,)
            max_probs = probs.squeeze(0).gather(1, pred_ids.unsqueeze(1)).squeeze(1)  # (seq_len,)

            labels, confidences, categories = self._aggregate_word_predictions(
                pred_ids.cpu(), max_probs.cpu(), word_ids_list, len(words),
            )

            entities = {
                "document_type": "receipt",
                "token_count": len(words),
                "value_tokens": sum(1 for label in labels if "VALUE" in label),
                "key_tokens": sum(1 for label in labels if "KEY" in label),
            }

            return ModelPrediction(
                labels=labels,
                confidences=confidences,
                entities=entities,
                model_name=self._settings.model.layoutlmv3_model_name,
                categories=categories,
            )

        except ModelInferenceError:
            raise
        except Exception as exc:
            raise ModelInferenceError(f"LayoutLMv3 inference failed: {exc}") from exc

    @staticmethod
    def _extract_words_and_boxes(ocr_result: OCRResult) -> tuple[list[str], list[list[int]]]:
        """Extract word texts and bounding boxes from OCRResult."""
        words = []
        boxes = []
        for token in ocr_result.tokens:
            words.append(token.text)
            boxes.append([token.bbox.x0, token.bbox.y0, token.bbox.x1, token.bbox.y1])
        return words, boxes

    @classmethod
    def _to_layout_space(
        cls,
        boxes: list[list[int]],
        page_image: Image.Image | bytes | None,
        image_size: tuple[int, int],
        boxes_normalized: bool,
    ) -> list[list[int]]:
        """Map token boxes into LayoutLMv3's 0-1000 coordinate space.

        Boxes already in that space must not be scaled again: dividing 0-1000
        coordinates by a 224 px placeholder image clamped nearly every box to
        [1000, 1000, 1000, 1000], silently discarding all layout information.
        """
        if boxes_normalized:
            return [[max(0, min(1000, int(v))) for v in box] for box in boxes]
        if page_image is not None:
            width, height = image_size
        else:
            # Pixel boxes without their page: use the token extent as the page.
            width = max((box[2] for box in boxes), default=0)
            height = max((box[3] for box in boxes), default=0)
        return [cls._normalize_bbox(box, width, height) for box in boxes]

    @staticmethod
    def _normalize_bbox(box: list[int], width: int, height: int) -> list[int]:
        """Normalize bounding box to 0-1000 range."""
        if width <= 0 or height <= 0:
            return [0, 0, 0, 0]
        return [
            max(0, min(1000, int(1000 * box[0] / width))),
            max(0, min(1000, int(1000 * box[1] / height))),
            max(0, min(1000, int(1000 * box[2] / width))),
            max(0, min(1000, int(1000 * box[3] / height))),
        ]

    @staticmethod
    def _resolve_image(page_image: Image.Image | bytes | None) -> Image.Image:
        """Convert image input to PIL Image."""
        if page_image is None:
            return Image.new("RGB", (224, 224), color="white")
        if isinstance(page_image, bytes):
            return Image.open(BytesIO(page_image)).convert("RGB")
        return page_image.convert("RGB")

    def _aggregate_word_predictions(
        self,
        pred_ids: torch.Tensor,
        max_probs: torch.Tensor,
        word_ids: list[int | None],
        num_words: int,
    ) -> tuple[list[str], list[float], list[str]]:
        """Aggregate subword-level predictions back to word level.

        For each word, takes the prediction from its first subword token.
        Returns (labels, confidences, categories) where ``categories`` carries
        the semantic category of the raw model label (e.g. ``prod_item``,
        ``total``) so downstream grouping can keep multi-word spans intact.
        """
        labels = ["O"] * num_words
        confidences = [0.0] * num_words
        categories = [""] * num_words
        seen_words: set[int] = set()

        for token_idx, word_id in enumerate(word_ids):
            if word_id is None or word_id in seen_words:
                continue
            if word_id >= num_words:
                continue
            seen_words.add(word_id)
            raw_label = self._model_id2label.get(pred_ids[token_idx].item(), ID2LABEL.get(0, "O"))
            labels[word_id] = LayoutLMv3InferenceService._remap_label(raw_label)
            confidences[word_id] = round(max_probs[token_idx].item(), 6)
            categories[word_id] = LayoutLMv3InferenceService._semantic_category(raw_label)

        return labels, confidences, categories

    @staticmethod
    def _semantic_category(label: str) -> str:
        """Extract a normalized semantic category from a model label.

        ``Prod_item_value`` -> ``prod_item``, ``Date_key`` -> ``date``.
        """
        if not label:
            return ""
        cleaned = label.strip()
        # The project's own BIO schema (KEY/VALUE) carries no semantic
        # category. Returning one here ("key"/"value") would make the grouper
        # merge every adjacent VALUE token into a single span.
        if cleaned in LABEL2ID:
            return ""
        if cleaned in {"O", "Ignore", "Others", "ignore", "others"}:
            return ""
        cleaned = re.sub(r"^(B|I)-", "", cleaned, flags=re.IGNORECASE)
        for suffix in ("_value", "_key", ".value", ".key"):
            if cleaned.lower().endswith(suffix):
                cleaned = cleaned[: -len(suffix)]
                break
        return cleaned.strip().lower().replace(" ", "_")

    @staticmethod
    def _remap_label(label: str) -> str:
        """Map third-party receipt labels back into the project's BIO schema."""
        if label == "O":
            return "O"
        # Native 5-class schema (the fine-tuned DRISE checkpoint): pass through
        # unchanged. This must run before the generic B-/I- remap below, which
        # would otherwise turn every predicted KEY into a VALUE.
        if label in LABEL2ID:
            return label
        if label.startswith("B-"):
            return "B-VALUE"
        if label.startswith("I-"):
            return "I-VALUE"
        normalized = label.strip().lower()
        if normalized in {"ignore", "others"}:
            return "O"
        if normalized.endswith("_key") or normalized.endswith(".key"):
            return "B-KEY"
        if normalized.endswith("_value") or normalized.endswith(".value"):
            return "B-VALUE"
        return "O"
