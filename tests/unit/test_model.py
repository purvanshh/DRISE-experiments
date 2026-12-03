from __future__ import annotations

from types import SimpleNamespace

from document_intelligence_engine.services.model_runtime import (
    LayoutAwareModelService,
    heuristic_predict,
)


def test_heuristic_fallback_output_format(settings):
    """Verify heuristic fallback produces expected BIO labels for known aliases."""
    predictions = heuristic_predict(
        [
            {"text": "Invoice", "confidence": 0.99},
            {"text": "Number", "confidence": 0.98},
            {"text": "INV-1023", "confidence": 0.97},
        ],
        field_aliases=settings.postprocessing.field_aliases,
    )

    assert predictions == [
        {"text": "Invoice", "label": "B-KEY", "confidence": 0.99},
        {"text": "Number", "label": "I-KEY", "confidence": 0.98},
        {"text": "INV-1023", "label": "B-VALUE", "confidence": 0.97},
    ]


def test_model_service_using_heuristic_property(settings):
    """Verify the service reports heuristic mode when no checkpoint exists."""
    settings.model.checkpoint_path = None
    settings.model.use_heuristic_fallback = True
    model_service = LayoutAwareModelService(settings)
    model_service.load()

    # Without a real checkpoint the service should fall back to heuristic
    assert model_service.loaded
    assert model_service.using_heuristic


def test_predict_text_only_uses_real_model_without_layout(settings):
    calls: list[bool] = []

    class StubInferenceService:
        def predict(self, ocr_result, page_image=None, use_layout=True, boxes_normalized=False):
            _ = ocr_result, page_image
            calls.append(use_layout)
            return SimpleNamespace(labels=["B-VALUE"], confidences=[0.91])

    model_service = LayoutAwareModelService(settings)
    model_service._loaded = True
    model_service._using_heuristic = False
    model_service._inference_service = StubInferenceService()
    model_service._model_id2label = {0: "O"}

    predictions = model_service.predict_text_only(
        [
            {"text": "INV-1023", "bbox": [0, 0, 10, 10], "confidence": 0.9},
        ]
    )

    assert calls == [False]
    assert predictions == [{"text": "INV-1023", "label": "B-VALUE", "confidence": 0.91}]


def test_native_kv_labels_pass_through_unchanged():
    """Regression: the fine-tuned checkpoint's B-KEY/I-KEY must not become VALUE."""
    from document_intelligence_engine.multimodal.layoutlmv3 import LayoutLMv3InferenceService as svc

    for label in ("O", "B-KEY", "I-KEY", "B-VALUE", "I-VALUE"):
        assert svc._remap_label(label) == label
        assert svc._semantic_category(label) == ""


def test_third_party_receipt_labels_still_remapped():
    from document_intelligence_engine.multimodal.layoutlmv3 import LayoutLMv3InferenceService as svc

    assert svc._remap_label("B-MENU.NM") == "B-VALUE"
    assert svc._remap_label("Total_key") == "B-KEY"
    assert svc._semantic_category("Prod_item_value") == "prod_item"


def test_normalized_boxes_are_not_rescaled():
    """Regression: 0-1000 boxes divided by a 224 px placeholder collapsed to [1000]*4."""
    from document_intelligence_engine.multimodal.layoutlmv3 import LayoutLMv3InferenceService as svc

    boxes = [[120, 340, 480, 360], [600, 900, 990, 940]]

    assert svc._to_layout_space(boxes, None, (224, 224), boxes_normalized=True) == boxes


def test_pixel_boxes_scaled_by_page_image_size():
    from document_intelligence_engine.multimodal.layoutlmv3 import LayoutLMv3InferenceService as svc

    result = svc._to_layout_space([[100, 50, 200, 100]], object(), (1000, 500), boxes_normalized=False)

    assert result == [[100, 100, 200, 200]]
