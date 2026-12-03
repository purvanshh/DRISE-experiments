"""LayoutLMv3 inference wrapper."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor

from document_intelligence_engine.core.config import get_settings
from document_intelligence_engine.core.errors import ModelInferenceError
from document_intelligence_engine.core.logging import get_logger
from document_intelligence_engine.domain.contracts import ModelPrediction, OCRResult
from document_intelligence_engine.multimodal.labels import ID2LABEL, LABEL2ID

logger = get_logger(__name__)
INVOICE_MODEL_NAME = "jinhybr/OCR-LayoutLMv3-Invoice"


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
        self._model_id2label: dict[int, str] = {}
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load a local checkpoint or the published invoice checkpoint."""
        model_source = str(self._checkpoint_path or self._settings.model.layoutlmv3_model_name or INVOICE_MODEL_NAME)
        try:
            logger.info("loading_layoutlmv3", extra={"source": model_source})

            local_source = Path(model_source).expanduser()
            if local_source.exists():
                # Local fine-tuned checkpoint: use the safe loader so a missing
                # preprocessor_config.json (transformers 5.x-style checkpoint on
                # a transformers 4.x runtime) falls back to the base processor
                # instead of crashing.
                self._load_local_checkpoint(local_source)
            else:
                self._load_published_model(model_source)

            self._model_id2label = {
                int(label_id): label for label_id, label in self._model.config.id2label.items()
            }

            self._loaded = True
            logger.info(
                "layoutlmv3_loaded",
                extra={"source": model_source, "device": str(self._device)},
            )
        except Exception as exc:
            raise ModelInferenceError(f"Failed to load LayoutLMv3: {exc}") from exc

    def _load_local_checkpoint(self, local_source: Path) -> None:
        """Load a local checkpoint via the project's safe loader when available.

        The safe loader (inference_cord_finetuned.load_model) handles
        checkpoints that only ship ``processor_config.json`` by falling back to
        the base LayoutLMv3 processor. If the module is not importable (e.g. the
        repo root is not on sys.path), replicate the same fallback inline.
        """
        try:
            from inference_cord_finetuned import load_model  # type: ignore

            self._model, self._processor, self._device = load_model(
                str(local_source),
                device=str(self._device),
            )
            self._model.eval()
            return
        except ImportError:
            pass

        # Inline fallback (identical behaviour to the safe loader).
        self._model = LayoutLMv3ForTokenClassification.from_pretrained(
            str(local_source),
            local_files_only=False,
        )
        self._model.to(self._device)
        self._model.eval()
        if (local_source / "preprocessor_config.json").exists():
            self._processor = LayoutLMv3Processor.from_pretrained(
                str(local_source),
                apply_ocr=False,
                local_files_only=False,
            )
        else:
            self._processor = LayoutLMv3Processor.from_pretrained(
                "microsoft/layoutlmv3-base",
                apply_ocr=False,
                local_files_only=False,
            )

    def _load_published_model(self, model_source: str) -> None:
        """Load a published (hub) LayoutLMv3 checkpoint."""
        self._model = LayoutLMv3ForTokenClassification.from_pretrained(
            model_source,
            local_files_only=False,
        )
        self._model.to(self._device)
        self._model.eval()

        self._processor = LayoutLMv3Processor.from_pretrained(
            model_source,
            apply_ocr=False,
            local_files_only=False,
        )

    @torch.no_grad()
    def predict(
        self,
        ocr_result: OCRResult,
        page_image: Image.Image | bytes | None = None,
        use_layout: bool = True,
    ) -> ModelPrediction:
        """Run inference on OCR tokens + optional page image.

        Args:
            ocr_result: Extracted OCR tokens with bounding boxes.
            page_image: The source page image (PIL Image or raw bytes).
                        If None, a blank 224x224 image is used.

        Returns:
            ModelPrediction with real BIO labels and softmax confidences.
        """
        if not self._loaded or self._model is None or self._processor is None:
            raise ModelInferenceError("LayoutLMv3 model is not loaded.")

        try:
            # Build inputs
            words, boxes = self._extract_words_and_boxes(ocr_result)
            image = self._resolve_image(page_image)

            if not words:
                return ModelPrediction(
                    labels=[], confidences=[], entities={}, model_name=self._settings.model.layoutlmv3_model_name,
                )
            # Normalize bboxes to 0-1000 range
            img_width, img_height = image.size
            normalized_boxes = [self._normalize_bbox(b, img_width, img_height) for b in boxes]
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

            # Move to device
            encoding = {k: v.to(self._device) for k, v in encoding.items()}

            # Forward pass
            outputs = self._model(**encoding)
            logits = outputs.logits  # (1, seq_len, num_labels)

            # Softmax confidences
            probs = torch.softmax(logits, dim=-1)  # (1, seq_len, num_labels)
            pred_ids = torch.argmax(logits, dim=-1).squeeze(0)  # (seq_len,)
            max_probs = probs.squeeze(0).gather(1, pred_ids.unsqueeze(1)).squeeze(1)  # (seq_len,)

            # Map back to word-level labels
            word_ids = encoding.get("word_ids", None)
            if word_ids is None:
                # Fallback: use the processor's encoding to get word_ids
                word_ids_list = self._processor(
                    image, words, boxes=normalized_boxes,
                    max_length=self._settings.model.max_sequence_length,
                    padding="max_length", truncation=True,
                ).word_ids(batch_index=0)
            else:
                word_ids_list = word_ids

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
