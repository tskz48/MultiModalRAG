# Multimodal RAG

Ask a question about a mix of documents and images. The Gradio app searches the uploaded files and shows the passages, PDF pages and images used to generate the answer. The default models run locally through [Ollama](https://ollama.com/). No API key is needed.

## Run on this Mac

The Python environment is in `backend/venv`. If Ollama is not already running, start it in a separate terminal and leave it open.

```sh
ollama serve
```

From the `MultiModalRAG` project root, run the app.

```sh
backend/venv/bin/python -m frontend.app
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) or the local URL printed by Gradio. Stop the app with **Ctrl+C**.

## Try it

1. Click **Load example**, then **Ask**. The sample question asks which crop had the largest harvest and which bed it grew in.
2. Expand the entries under **Retrieved sources**. The chart shows 42 kg of tomatoes, and the notes place them in the south bed.
3. Click **Clear all** to start over. Drop in one or more PDF, TXT, MD, PNG, JPG, JPEG or WebP files, up to 20 MB each. Save text and Markdown files as UTF-8.
4. Type a question and press **Enter** or **Ask**. Each question stands alone. The first question indexes the files, so it can take longer, especially with images or scanned PDFs.

## Set up a fresh copy

Use Python 3.12 and install Ollama. Run these commands from the project root to create the environment and install the Python packages.

```sh
python3.12 -m venv backend/venv
source backend/venv/bin/activate
python -m pip install -r backend/requirements.txt
```

With Ollama running, download the two models once, then start Gradio.

```sh
ollama pull qwen3-vl:2b
ollama pull nomic-embed-text
python -m frontend.app
```

If the app cannot connect, check `ollama list` and make sure the server is listening on `127.0.0.1:11434`. To use other installed models, set `OLLAMA_VISION_MODEL` and `OLLAMA_EMBED_MODEL` before starting Gradio. The vision model must support image input.

## How it works

- `backend/rag.py` splits document text into overlapping passages. It also renders PDF pages containing images or drawings. The vision model describes each image for search.
- `backend/models.py` calls Ollama to embed the passages, descriptions and question. The app finds up to three matches by cosine similarity and sends the matching text and image pixels to the vision model.
- `frontend/app.py` keeps the index in memory for the current Gradio session. Changing files clears the index. Gradio can keep temporary upload copies on disk and is configured to check hourly for cached files older than a day.

This app is designed for small collections. Large illustrated PDFs may take several minutes. Only the retrieved sources reach the answer model, so it can miss details elsewhere. Check the source previews for important facts and citations.

## Tests

Run the offline tests from the project root. The live model test is skipped by default.

```sh
backend/venv/bin/python -m unittest discover -v
```

With both models available in Ollama, run the chart-and-notes test against a collection that also contains an unrelated PDF.

```sh
TEST_OLLAMA=1 backend/venv/bin/python -m unittest -v backend.test_integration
```
