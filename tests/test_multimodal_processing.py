from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.ingestion.audio_processor import SpeechToTextProvider, TranscriptionResult
from app.ingestion.errors import ExtractionError
from app.ingestion.image_processor import ImageProcessor
from app.ingestion.video_processor import VideoProcessor
from app.main import create_app
from app.rag.service import RAGService
from app.schemas.extraction import OCRResult, TextBlock


class FakeOCR:
    name = "fake-ocr"
    revision = "fake-1"

    def __init__(self, text: str = "Chỉ số hemoglobin trong infographic là 13 g/dL.") -> None:
        self.text = text

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        if not self.text:
            return OCRResult(blocks=())
        block = TextBlock(
            block_id="p1-o0", page_number=page_number, kind="paragraph", text=self.text, method="ocr", confidence=0.9
        )
        return OCRResult(blocks=(block,), confidence=0.9)


class FakeCaptioner:
    name = "fake-caption"

    def caption(self, filename: str, content: bytes) -> str:
        return "Infographic học tập về xét nghiệm máu."


class FakeVideoSTT(SpeechToTextProvider):
    name = "fake-video-stt"

    def transcribe(self, filename: str, content: bytes) -> TranscriptionResult:
        return TranscriptionResult(
            text="Video bài giảng giải thích hemoglobin vận chuyển oxy.",
            provider=self.name,
            language="vi",
            duration_seconds=12.5,
        )


def _settings(root: Path) -> Settings:
    return Settings(
        data_dir=root,
        index_path=root / "indexes" / "vectors.json",
        metadata_db_path=root / "indexes" / "metadata.db",
    )


class MultimodalProcessingTests(unittest.TestCase):
    def test_image_processor_uses_injected_ocr_and_caption_providers(self) -> None:
        processor = ImageProcessor(ocr=FakeOCR(), captioner=FakeCaptioner())

        document = processor.load(Path("blood-test.png"), b"fake-png")

        self.assertIn("13 g/dL", document.text)
        self.assertIn("Infographic học tập", document.text)
        self.assertEqual(document.metadata["ocr_provider"], "fake-ocr")
        self.assertEqual(document.metadata["caption_provider"], "fake-caption")
        self.assertEqual(document.metadata["image_path"], "blood-test.png")
        self.assertEqual(document.metadata["extraction"]["pages"][0]["methods"], ["ocr"])

    def test_image_processor_indexes_only_ocr_text_without_captioner(self) -> None:
        processor = ImageProcessor(ocr=FakeOCR(), captioner=None)

        document = processor.load(Path("blood-test.png"), b"fake-png")

        self.assertIn("13 g/dL", document.text)
        self.assertNotIn("Image caption", document.text)
        self.assertNotIn("Mo ta anh", document.text)
        self.assertIsNone(document.metadata["caption_provider"])

    def test_image_ocr_lines_get_reading_order_and_structure(self) -> None:
        class TwoColumnOCR:
            name = "fake-ocr"
            revision = "fake-1"

            def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
                def line(index, text, box):
                    return TextBlock(f"o{index}", page_number, "paragraph", text, box, "ocr", 0.9)

                return OCRResult(
                    blocks=(
                        line(0, "Natri máu bình thường khoảng", (0.55, 0.1, 0.9, 0.13)),
                        line(1, "Hemoglobin vận chuyển oxy", (0.1, 0.1, 0.45, 0.13)),
                        line(2, "135-145 mmol/L ở người lớn", (0.55, 0.14, 0.9, 0.17)),
                        line(3, "trong máu tới các mô", (0.1, 0.14, 0.45, 0.17)),
                        line(4, "và không tự ý bổ sung.", (0.55, 0.18, 0.9, 0.21)),
                        line(5, "của cơ thể người.", (0.1, 0.18, 0.45, 0.21)),
                    )
                )

        document = ImageProcessor(ocr=TwoColumnOCR()).load(Path("poster.png"), b"fake-png")

        self.assertEqual(
            document.text,
            "OCR text:\nHemoglobin vận chuyển oxy trong máu tới các mô của cơ thể người.\n\n"
            "Natri máu bình thường khoảng 135-145 mmol/L ở người lớn và không tự ý bổ sung.",
        )
        self.assertEqual(document.metadata["extraction"]["layout"], "blocks")

    def test_image_without_text_or_caption_is_rejected(self) -> None:
        processor = ImageProcessor(ocr=FakeOCR(text=""), captioner=None)

        with self.assertRaises(ExtractionError) as error:
            processor.load(Path("photo.png"), b"fake-png")

        self.assertEqual(error.exception.code, "no_usable_text")

    def test_image_ingest_uses_configured_ocr_and_is_searchable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(_settings(root), image_caption_provider="none")
            service = RAGService(settings, ocr_provider=FakeOCR())

            ingest = service.ingest_image("blood-test.png", b"fake-png")
            chat = service.chat("Chỉ số hemoglobin trong infographic là bao nhiêu?", rag_mode="hybrid", top_k=3)

        self.assertEqual(ingest.source_type, "image")
        self.assertEqual(ingest.extraction["ocr_pages"], 1)
        self.assertTrue(chat.sources)
        self.assertNotIn("Mo ta anh", chat.retrieved_chunks[0]["chunk"]["text"])

    def test_video_processor_builds_a_transcript_document(self) -> None:
        processor = VideoProcessor(FakeVideoSTT())

        processed = processor.process(Path("lecture.mp4"), b"fake-video")

        self.assertEqual(processed.transcription.provider, "fake-video-stt")
        self.assertEqual(processed.document.source_type, "video")
        self.assertIn("hemoglobin", processed.document.text)
        self.assertEqual(
            processed.document.metadata["video_path"],
            "lecture.mp4",
        )

    def test_video_ingest_becomes_searchable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = RAGService(
                _settings(root),
                stt_provider=FakeVideoSTT(),
            )

            ingest, transcription = service.ingest_video(
                "lecture.mp4",
                b"fake-video",
            )
            chat = service.chat(
                "Hemoglobin vận chuyển gì?",
                rag_mode="hybrid",
                top_k=3,
            )

        self.assertEqual(transcription.provider, "fake-video-stt")
        self.assertEqual(ingest.source_type, "video")
        self.assertTrue(chat.sources)
        self.assertEqual(chat.sources[0]["source_type"], "video")

    def test_invalid_video_extension_is_rejected_without_persisting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = RAGService(
                _settings(root),
                stt_provider=FakeVideoSTT(),
            )

            with self.assertRaisesRegex(ValueError, "Unsupported file extension"):
                service.ingest_video("lecture.exe", b"fake-video")

            self.assertFalse((root / "raw" / "video" / "lecture.exe").exists())

    def test_video_ingest_api_is_registered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(_settings(Path(tmp))))

            response = client.post(
                "/video/ingest",
                files={
                    "file": (
                        "lecture.mp4",
                        b"fake-video",
                        "video/mp4",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["source_type"], "video")
        self.assertIn("transcription", response.json())


if __name__ == "__main__":
    unittest.main()
