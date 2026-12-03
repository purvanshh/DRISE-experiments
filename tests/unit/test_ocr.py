from __future__ import annotations

from PIL import Image

from ocr.ocr_engine import OCREngine, _merge_word_pieces


class _Result:
    """Mimics a PaddleOCR 3.x OCRResult (exposes ``.json["res"]``)."""

    def __init__(self, res: dict) -> None:
        self.json = {"res": res}


class MockBackend:
    def predict(self, image_array, return_word_box=False):  # noqa: ANN001, FBT002
        _ = image_array, return_word_box
        return [
            _Result(
                {
                    "rec_texts": ["Invoice"],
                    "rec_scores": [0.98],
                    "rec_polys": [[[10, 10], [80, 10], [80, 30], [10, 30]]],
                }
            )
        ]


class WordBoxBackend:
    def predict(self, image_array, return_word_box=False):  # noqa: ANN001, FBT002
        _ = image_array
        assert return_word_box
        return [
            _Result(
                {
                    "rec_texts": ["TOTAL 18,00"],
                    "rec_scores": [0.97],
                    "rec_polys": [[[38, 219], [204, 219], [204, 249], [38, 249]]],
                    "text_word": [["TOTAL", " ", "18", ",", "00"]],
                    "text_word_boxes": [
                        [
                            [38, 219, 114, 248],
                            [114, 219, 120, 248],
                            [141, 219, 165, 249],
                            [165, 219, 172, 249],
                            [172, 219, 204, 249],
                        ]
                    ],
                }
            )
        ]


class EmptyBackend:
    def predict(self, image_array, return_word_box=False):  # noqa: ANN001, FBT002
        _ = image_array, return_word_box
        return [_Result({"rec_texts": [], "rec_scores": [], "rec_polys": []})]


def test_mock_ocr_output():
    engine = OCREngine(backend=MockBackend())

    tokens = engine.extract_tokens(Image.new("RGB", (100, 100), color="white"))

    assert tokens == [{"text": "Invoice", "bbox": [10, 10, 80, 30], "confidence": 0.98}]


def test_line_is_split_into_words_when_word_boxes_available():
    engine = OCREngine(backend=WordBoxBackend())

    tokens = engine.extract_tokens(Image.new("RGB", (300, 300), color="white"))

    assert tokens == [
        {"text": "TOTAL", "bbox": [38, 219, 114, 248], "confidence": 0.97},
        {"text": "18,00", "bbox": [141, 219, 204, 249], "confidence": 0.97},
    ]


def test_merge_word_pieces_handles_trailing_space_in_piece():
    words = _merge_word_pieces(
        ["Invoice", " ", "No", ": ", "INV-1023"],
        [[0, 0, 10, 5], [10, 0, 12, 5], [14, 0, 20, 5], [20, 0, 24, 5], [26, 0, 40, 5]],
    )

    assert words == [
        ("Invoice", [0, 0, 10, 5]),
        ("No:", [14, 0, 24, 5]),
        ("INV-1023", [26, 0, 40, 5]),
    ]


def test_empty_ocr_case():
    engine = OCREngine(backend=EmptyBackend())

    tokens = engine.extract_tokens(Image.new("RGB", (100, 100), color="white"))

    assert tokens == []


def test_batch_ocr_uses_single_image_extraction():
    engine = OCREngine(backend=MockBackend())
    images = [Image.new("RGB", (100, 100), color="white"), Image.new("RGB", (120, 100), color="white")]

    batch_tokens = engine.extract_batch_tokens(images)

    assert len(batch_tokens) == 2
    assert all(page_tokens[0]["text"] == "Invoice" for page_tokens in batch_tokens)


def test_alignment_keeps_reading_order_within_a_line():
    from ocr.bbox_alignment import align_tokens_with_boxes

    tokens = [
        {"text": "Flat", "bbox": [40, 232, 90, 252], "confidence": 0.99},
        {"text": "7.80", "bbox": [520, 230, 580, 250], "confidence": 0.99},
        {"text": "White", "bbox": [100, 233, 180, 253], "confidence": 0.99},
        {"text": "TOTAL", "bbox": [40, 480, 130, 505], "confidence": 0.99},
    ]

    ordered = [t["text"] for t in align_tokens_with_boxes(tokens, (620, 980))]

    assert ordered == ["Flat", "White", "7.80", "TOTAL"]
