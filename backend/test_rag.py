"""Offline checks for parsing, retrieval and the context sent to Ollama."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import pymupdf

from backend import models, rag


class RetrievalTests(unittest.TestCase):
    def test_chunks_have_overlap_and_keep_the_end(self):
        text = "0123456789" * 300 + " last fact"
        chunks = list(rag._chunks(text))
        self.assertLessEqual(max(map(len, chunks)), 1200)
        self.assertEqual(chunks[0][-160:], chunks[1][:160])
        self.assertTrue(chunks[-1].endswith("last fact"))

    @patch("backend.models._post")
    def test_search_uses_cosine_similarity(self, post):
        # The larger vector would win with an unnormalized dot product.
        post.side_effect = [{"embeddings": [[4, 4], [1, 0]]}, {"embeddings": [[1, 0]]}]
        with TemporaryDirectory() as folder:
            paths = [Path(folder, "a.txt"), Path(folder, "b.md")]
            for path in paths:
                path.write_text(path.name, encoding="utf-8")
            index = rag.build_index([str(p) for p in paths])
        self.assertEqual(index.search("b", limit=1)[0].name, "b.md")
        self.assertEqual(post.call_args.kwargs["input"], ["search_query: b"])

    @patch("backend.models.embed", return_value=np.eye(2))
    @patch("backend.models.chat", side_effect=["caption for retrieval", "Answer [1]"])
    def test_pdf_text_and_scan(self, chat, embed):
        chart = Path(__file__).resolve().parents[1] / "frontend/example/harvest.png"
        with TemporaryDirectory() as folder:
            pdf = Path(folder, "garden.pdf")
            with pymupdf.open() as doc:
                doc.new_page().insert_text((40, 40), "Harvest report")
                page = doc.new_page()
                page.insert_image(page.rect, filename=str(chart))
                doc.save(pdf)
            index = rag.build_index([str(pdf)])
        self.assertIn("caption for retrieval", embed.call_args.args[0][1])
        text, matches = rag.answer(index, "What was harvested?")
        prompt, images = chat.call_args.args
        self.assertEqual(text, "Answer [1]")
        self.assertEqual(matches[0].name, "garden.pdf · page 2")
        self.assertIn("Harvest report", prompt)
        self.assertNotIn("caption for retrieval", prompt)
        self.assertEqual(images, chat.call_args_list[0].args[1])
        self.assertTrue(images[0])

    def test_invalid_files_are_explained(self):
        with TemporaryDirectory() as folder:
            for name in ("broken.pdf", "empty.md", "bad.jpg", "unknown.csv"):
                with self.subTest(name=name):
                    path = Path(folder, name)
                    path.write_bytes(b"")
                    with self.assertRaisesRegex(ValueError, name):
                        rag.build_index([str(path)])

    @patch("backend.models.httpx.post", side_effect=httpx.ConnectError("offline"))
    def test_offline_message(self, post):
        with self.assertRaisesRegex(models.ModelError, "ollama serve"):
            models.embed(["hello"])
