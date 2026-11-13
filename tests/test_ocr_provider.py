from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.ingestion.errors import OCRUnavailableError
from app.ingestion.ocr.factory import create_ocr_provider
from app.ingestion.ocr.mock import MockOCRProvider
from app.ingestion.ocr.paddle import PaddleOCRProvider
from app.ingestion.ocr.tesseract import TesseractOCRProvider

PIL = pytest.importorskip("PIL")
from PIL import Image


def _png(width: int = 200, height: int = 100) -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (width, height), color=255).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeTesseract:
    Output = SimpleNamespace(DICT="dict")

    def __init__(self, languages=("vie", "eng", "osd"), data=None):
        self.languages = list(languages)
        self.data = data
        self.calls: list[dict] = []
        self.pytesseract = SimpleNamespace(tesseract_cmd="tesseract")

    def get_languages(self, config=""):
        return self.languages

    def get_tesseract_version(self):
        return "5.5.4"

    def image_to_data(self, image, lang=None, config="", output_type=None, timeout=0):
        self.calls.append({"size": image.size, "lang": lang, "config": config, "output_type": output_type})
        return self.data


TESSERACT_DATA = {
    "block_num": [1, 1, 1, 1, 1],
    "par_num": [1, 1, 1, 1, 1],
    "line_num": [1, 1, 2, 2, 2],
    "word_num": [0, 1, 1, 2, 3],
    "left": [0, 10, 10, 10, 80],
    "top": [0, 10, 50, 50, 50],
    "width": [200, 100, 30, 1, 40],
    "height": [100, 20, 20, 1, 20],
    "conf": ["-1", "96", "-1", "-1", "80"],
    "text": ["", "Huyết áp", "", " ", "140/90"],
}


def test_tesseract_groups_words_into_normalized_lines():
    backend = FakeTesseract(data=TESSERACT_DATA)
    provider = TesseractOCRProvider(languages=("vi", "en"), backend=backend)

    result = provider.recognize(_png(), page_number=3)

    assert backend.calls[0]["lang"] == "vie+eng"
    assert "--psm 3" in backend.calls[0]["config"]
    assert [block.text for block in result.blocks] == ["Huyết áp", "140/90"]
    first, second = result.blocks
    assert first.page_number == 3 and first.method == "ocr"
    assert first.bbox == pytest.approx((0.05, 0.1, 0.55, 0.3))
    assert first.confidence == pytest.approx(0.96)
    assert second.bbox == pytest.approx((0.4, 0.5, 0.6, 0.7))
    assert second.confidence == pytest.approx(0.80)
    assert result.confidence == pytest.approx((8 * 0.96 + 6 * 0.80) / 14)


def test_tesseract_splits_lines_at_wide_gaps_like_table_cells():
    data = {
        "block_num": [1, 1, 1, 1],
        "par_num": [1, 1, 1, 1],
        "line_num": [1, 1, 1, 1],
        "left": [10, 45, 300, 335],
        "top": [10, 10, 10, 10],
        "width": [30, 60, 30, 25],
        "height": [20, 20, 20, 20],
        "conf": ["90", "90", "90", "90"],
        "text": ["Xét", "nghiệm", "Giá", "trị"],
    }
    provider = TesseractOCRProvider(languages=("vi",), backend=FakeTesseract(data=data))

    result = provider.recognize(_png(400, 100), page_number=1)

    assert [block.text for block in result.blocks] == ["Xét nghiệm", "Giá trị"]
    assert result.blocks[1].bbox[0] == pytest.approx(0.75)


def test_tesseract_refuses_english_only_fallback_when_vietnamese_missing():
    provider = TesseractOCRProvider(languages=("vi", "en"), backend=FakeTesseract(languages=("eng", "osd")))

    with pytest.raises(OCRUnavailableError, match="vie"):
        provider.recognize(_png(), page_number=1)


def test_tesseract_downscales_oversized_images():
    backend = FakeTesseract(data={key: [] for key in TESSERACT_DATA})
    provider = TesseractOCRProvider(languages=("vi",), backend=backend, max_pixels=5_000)

    result = provider.recognize(_png(200, 100), page_number=1)

    width, height = backend.calls[0]["size"]
    assert width * height <= 5_000
    assert "image_downscaled" in result.warnings
    assert result.blocks == ()


def test_tesseract_rejects_unreadable_image():
    from app.ingestion.errors import ExtractionError

    provider = TesseractOCRProvider(languages=("vi",), backend=FakeTesseract(data=TESSERACT_DATA))
    with pytest.raises(ExtractionError) as error:
        provider.recognize(b"not an image", page_number=1)
    assert error.value.code == "image_unreadable"


def test_tesseract_revision_includes_engine_version_and_languages():
    provider = TesseractOCRProvider(languages=("vi", "en"), backend=FakeTesseract(data=TESSERACT_DATA))
    assert provider.revision == "tesseract-5.5.4:vie+eng"


class FakePaddleV3:
    def __init__(self):
        self.inputs = []

    def predict(self, image):
        self.inputs.append(image)
        return [
            {
                "rec_texts": ["Đột quỵ", ""],
                "rec_scores": [0.9, 0.1],
                "rec_polys": [[[20, 10], [120, 10], [120, 30], [20, 30]], [[0, 0], [1, 0], [1, 1], [0, 1]]],
            }
        ]


class FakePaddleV2:
    def ocr(self, image, cls=True):
        return [[[[[20, 50], [180, 50], [180, 70], [20, 70]], ("FAST: mặt, tay, lời nói", 0.75)]]]


def test_paddle_parses_v3_predict_results():
    pytest.importorskip("numpy")
    engine = FakePaddleV3()
    provider = PaddleOCRProvider(languages=("vi", "en"), engine=engine)

    result = provider.recognize(_png(), page_number=2)

    assert [block.text for block in result.blocks] == ["Đột quỵ"]
    assert result.blocks[0].bbox == pytest.approx((0.1, 0.1, 0.6, 0.3))
    assert result.blocks[0].confidence == pytest.approx(0.9)
    assert result.blocks[0].page_number == 2
    assert engine.inputs[0].shape[:2] == (100, 200)


def test_paddle_parses_v2_ocr_results():
    pytest.importorskip("numpy")
    provider = PaddleOCRProvider(languages=("vi",), engine=FakePaddleV2())

    result = provider.recognize(_png(), page_number=1)

    assert result.blocks[0].text == "FAST: mặt, tay, lời nói"
    assert result.blocks[0].bbox == pytest.approx((0.1, 0.5, 0.9, 0.7))
    assert result.blocks[0].confidence == pytest.approx(0.75)


def test_paddle_language_selection_prefers_vietnamese_model():
    assert PaddleOCRProvider(languages=("vi", "en")).paddle_lang == "vi"
    assert PaddleOCRProvider(languages=("en",)).paddle_lang == "en"


def test_mock_provider_is_marked_as_demo_output():
    result = MockOCRProvider().recognize(b"anything", page_number=1)

    assert "Mock OCR" in result.blocks[0].text
    assert result.confidence is None
    assert result.warnings == ("mock_ocr",)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("mock", MockOCRProvider), ("tesseract", TesseractOCRProvider), ("paddle", PaddleOCRProvider)],
)
def test_factory_selects_provider_without_loading_engines(name, expected):
    provider = create_ocr_provider(Settings(ocr_provider=name, ocr_languages=("vi", "en")))
    assert isinstance(provider, expected)


def test_factory_supports_disabling_and_rejects_unknown_provider():
    assert create_ocr_provider(Settings(ocr_provider="none")) is None
    with pytest.raises(ValueError, match="OCR_PROVIDER"):
        create_ocr_provider(Settings(ocr_provider="cloud-magic"))
