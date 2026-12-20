# Multimodal RAG

Ask a question about a mix of documents and images. The Gradio app searches the uploaded files and shows the passages, PDF pages and images used to generate the answer. The default models run locally through [Ollama](https://ollama.com/). No API key is needed.

For a fresh installation, follow the instructions for [Windows](#windows-powershell) or [macOS and Linux](#macos-and-linux). If you have already installed the project, skip to [Run the app](#run-the-app).

## Set up a fresh copy

### Windows (PowerShell)

1. Install [Git for Windows](https://git-scm.com/install/windows) and the [Python install manager](https://www.python.org/downloads/windows/).
2. [Download Ollama for Windows](https://ollama.com/download/windows). Choose the manual download, run `OllamaSetup.exe` and follow the prompts. [Ollama runs in the background on Windows](https://docs.ollama.com/windows).
3. Open a new **PowerShell** window. If you don't already have Python 3.12, use the [Python install manager](https://docs.python.org/3/using/windows.html) to install it with `py install 3.12`.

Verify Python and Ollama. If `ollama list` cannot connect, open **Ollama** from the Start menu and try again. An empty model list is normal on a new installation.

```powershell
py -3.12 --version
ollama list
```

Clone the repository and enter the project folder. If you already have a copy, open PowerShell in the folder containing `README.md` and skip this block.

```powershell
git clone https://github.com/tskz48/MultiModalRAG.git
Set-Location .\MultiModalRAG
```

Create the virtual environment and install the packages. These commands use the [virtual environment's Python executable](https://docs.python.org/3.12/library/venv.html#how-venvs-work) directly, so you can skip activation.

```powershell
py -3.12 -m venv .\backend\venv
.\backend\venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
```

Continue to [Download the models](#download-the-models).

### macOS and Linux

Install Git and Python 3.12. Then follow the Ollama installation guide for [macOS](https://docs.ollama.com/macos) or [Linux](https://docs.ollama.com/linux). If Ollama is not already running, start it in a separate terminal and leave it open.

```sh
ollama serve
```

Clone the repository and enter the project folder. If you already have a copy, open a terminal in the project root and skip this block.

```sh
git clone https://github.com/tskz48/MultiModalRAG.git
cd MultiModalRAG
```

Create the virtual environment and install the packages.

```sh
python3.12 -m venv backend/venv
backend/venv/bin/python -m pip install -r backend/requirements.txt
```

### Download the models

On all platforms, run these commands once with Ollama running. Check that both models appear in the list.

```sh
ollama pull qwen3-vl:2b
ollama pull nomic-embed-text
ollama list
```

## Run the app

Make sure Ollama is running. From the project root, run the command for your system.

**Windows (PowerShell)**

```powershell
.\backend\venv\Scripts\python.exe -m frontend.app
```

**macOS and Linux**

```sh
backend/venv/bin/python -m frontend.app
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) or the local URL printed by Gradio. Stop the app with **Ctrl+C**.

If the app cannot connect, check `ollama list` and make sure the server is listening on `127.0.0.1:11434`. To use other installed models, set `OLLAMA_VISION_MODEL` and `OLLAMA_EMBED_MODEL` before starting Gradio. The vision model must support image input.

## Try it

1. Click **Load example**, then **Ask**. The sample question asks which crop had the largest harvest and which bed it grew in.
2. Expand the entries under **Retrieved sources**. The chart shows 42 kg of tomatoes, and the notes place them in the south bed.
3. Click **Clear all** to start over. Drop in one or more PDF, TXT, MD, PNG, JPG, JPEG or WebP files, up to 20 MB each. Save text and Markdown files as UTF-8.
4. Type a question and press **Enter** or **Ask**. Each question stands alone. The first question indexes the files, so it can take longer, especially with images or scanned PDFs.

## How it works

- `backend/rag.py` splits document text into overlapping passages. It also renders PDF pages containing images or drawings. The vision model describes each image for search.
- `backend/models.py` calls Ollama to embed the passages, descriptions and question. The app finds up to three matches by cosine similarity and sends the matching text and image pixels to the vision model.
- `frontend/app.py` keeps the index in memory for the current Gradio session. Changing files clears the index. Gradio can keep temporary upload copies on disk and is configured to check hourly for cached files older than a day.

This app is designed for small collections. Large illustrated PDFs may take several minutes. Only the retrieved sources reach the answer model, so it can miss details elsewhere. Check the source previews for important facts and citations.

## Tests

Run the offline tests from the project root. The live model test is skipped by default.

**Windows (PowerShell)**

```powershell
.\backend\venv\Scripts\python.exe -m unittest discover -v
```

**macOS and Linux**

```sh
backend/venv/bin/python -m unittest discover -v
```

With both models available in Ollama, run the chart-and-notes test against a collection that also contains an unrelated PDF.

**Windows (PowerShell)**

```powershell
$env:TEST_OLLAMA = "1"
.\backend\venv\Scripts\python.exe -m unittest -v backend.test_integration
Remove-Item Env:\TEST_OLLAMA
```

**macOS and Linux**

```sh
TEST_OLLAMA=1 backend/venv/bin/python -m unittest -v backend.test_integration
```
