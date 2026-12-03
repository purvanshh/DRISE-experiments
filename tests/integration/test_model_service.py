"""Model service tests that load the real checkpoint from the Hugging Face Hub.

Moved out of tests/unit because they need network access and a ~500 MB download.
"""

from __future__ import annotations

from document_intelligence_engine.services.model_runtime import LayoutAwareModelService


def test_forward_pass_shape_correctness(settings):
    """Verify the model service returns one label/confidence per input token."""
    model_service = LayoutAwareModelService(settings)
    model_service.load()

    predictions = model_service.predict(
        [
            {"text": "Invoice", "bbox": [0, 0, 10, 10], "confidence": 0.9},
            {"text": "INV-1023", "bbox": [10, 0, 20, 10], "confidence": 0.95},
        ]
    )

    assert len(predictions) == 2
    for pred in predictions:
        assert "text" in pred
        assert "label" in pred
        assert "confidence" in pred
        assert pred["label"] in {"O", "B-KEY", "I-KEY", "B-VALUE", "I-VALUE"}


def test_inference_output_format(settings):
    """Verify model service predict() returns well-formed dicts."""
    model_service = LayoutAwareModelService(settings)
    model_service.load()

    predictions = model_service.predict(
        [
            {"text": "Invoice", "confidence": 0.99},
            {"text": "Number", "confidence": 0.98},
            {"text": "INV-1023", "confidence": 0.97},
        ]
    )

    assert len(predictions) == 3
    for pred in predictions:
        assert set(pred.keys()) >= {"text", "label", "confidence"}
        assert isinstance(pred["confidence"], float)
