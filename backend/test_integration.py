"""Optional smoke test with real local models and both kinds of sample data."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from backend.rag import answer, build_index


@unittest.skipUnless(os.getenv("TEST_OLLAMA") == "1", "requires running Ollama")
class LocalModelsTest(unittest.TestCase):
    def test_chart_and_notes(self):
        examples = Path(__file__).resolve().parents[1] / "frontend" / "example"
        with TemporaryDirectory() as folder:
            pdf = Path(folder) / "train.pdf"
            with pymupdf.open() as doc:
                for station in ("Redhill", "Tonbridge", "Ashford", "Canterbury"):
                    doc.new_page().insert_text((40, 40), f"The train stops at {station}.")
                doc.save(pdf)
            paths = [pdf, examples / "harvest.png", examples / "garden-notes.txt"]
            index = build_index([str(path) for path in paths])

        response, sources = answer(
            index, "Which crop had the largest harvest, and which bed did it grow in?"
        )
        names = {source.name for source in sources}
        self.assertIn("harvest.png", names)
        self.assertIn("garden-notes.txt", names)
        self.assertIn("tomato", response.lower(), response)
        self.assertIn("south", response.lower(), response)
