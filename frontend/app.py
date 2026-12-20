"""Launch with python -m frontend.app from the project root."""

from html import escape
from pathlib import Path

import gradio as gr

from backend import models, rag

HERE = Path(__file__).resolve().parent
EXAMPLES = [str(HERE / "example" / name) for name in ("harvest.png", "garden-notes.txt")]
EXAMPLE_QUESTION = "Which crop had the largest harvest, and which bed did it grow in?"

HEADER = f"""
<header class="masthead">
    <h1>
        <svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">
            <path d="M18 16 35 25 18 34 1 25Z" fill="#3930ae"/>
            <path d="M18 9 35 18 18 27 1 18Z" fill="#8a80ff"/>
            <path d="M18 2 35 11 18 20 1 11Z" fill="#5346e5"/>
        </svg>
        Multimodal RAG
    </h1>
    <div class="model">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="1.7" stroke-linecap="round" aria-hidden="true">
            <rect x="5" y="5" width="14" height="14" rx="3"/>
            <rect x="9" y="9" width="6" height="6" rx="1"/>
            <path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>
        </svg>
        <span>Ollama</span> <code>{escape(models.VISION_MODEL)}</code>
    </div>
</header>
"""

EMPTY = f"""
<div class="welcome">
    {(HERE / "illustration.svg").read_text(encoding="utf-8")}
    <h2>Ask your files</h2>
    <p>Find answers across documents and images, with references you can check.</p>
</div>
"""


def render_answer(text: str, matches: list[rag.Source]) -> str:
    items = []
    for i, source in enumerate(matches, 1):
        name = escape(source.name)
        preview = (
            f'<img src="data:image/jpeg;base64,{source.image}" alt="{name}">'
            if source.image
            else f"<p>{escape(source.text)}</p>"
        )
        items.append(
            f'<details><summary><span>[{i}]</span> {name}</summary>{preview}</details>'
        )
    return f"""
        <article class="answer">
            <h2>Answer</h2>
            <p>{escape(text)}</p>
            <h3>Retrieved sources</h3>
            {''.join(items)}
        </article>
    """


def ask(files, question, index, progress=gr.Progress()):
    if not files:
        raise gr.Error("Add a file or load the example to get started.")
    if not question.strip():
        raise gr.Error("Enter a question about your files.")

    try:
        if index is None or index.paths != tuple(files):
            index = rag.build_index(files, progress)
        progress(0.7, desc="Finding sources and writing your answer")
        text, sources = rag.answer(index, question)
    except (ValueError, models.ModelError) as exc:
        raise gr.Error(escape(str(exc))) from exc
    return render_answer(text, sources), index


def files_changed(files):
    return None, EMPTY, gr.update(visible=not files), gr.update(visible=bool(files))


with gr.Blocks(
    title="Multimodal RAG", analytics_enabled=False, delete_cache=(3600, 86400)
) as app:
    index = gr.State()
    gr.HTML(HEADER, apply_default_css=False)

    with gr.Row(elem_id="workspace", equal_height=True):
        with gr.Column(scale=1, min_width=290, elem_id="sources"):
            with gr.Row(elem_id="source-heading"):
                gr.HTML("<h2>Sources</h2>", apply_default_css=False, scale=1, min_width=100)
                reset = gr.Button(
                    "Clear all", visible=False, size="sm", min_width=74, scale=0, elem_id="reset"
                )
            files = gr.File(
                label="Upload sources", show_label=False, file_count="multiple",
                file_types=rag.FILE_TYPES, interactive=True, height=210, elem_id="files",
            )
            gr.HTML(
                '<p class="formats">PDF, TXT, MD, PNG, JPG or WebP<br>Up to 20 MB per file</p>',
                apply_default_css=False,
            )
            with gr.Column(elem_id="example") as example:
                gr.HTML(
                    "<h3>Try an example</h3><p>Explore a harvest chart and garden notes.</p>",
                    apply_default_css=False,
                )
                sample = gr.Button("Load example", elem_id="sample")

        with gr.Column(scale=2, min_width=320, elem_id="reader"):
            result = gr.HTML(EMPTY, elem_id="result", apply_default_css=False)
            with gr.Row(elem_id="composer"):
                question = gr.Textbox(
                    label="Question", show_label=False, container=False, lines=1,
                    max_lines=4, max_length=1000, placeholder="Ask a question…",
                    min_width=100, elem_id="question",
                )
                submit = gr.Button("Ask →", variant="primary", scale=0, min_width=92, elem_id="ask")

    gr.HTML(
        '<p class="footnote">Files are indexed locally when you ask your first question.</p>',
        apply_default_css=False,
    )
    sample.click(lambda: (EXAMPLES, EXAMPLE_QUESTION), outputs=[files, question])
    reset.click(lambda: (None, ""), outputs=[files, question])
    files.change(
        files_changed, files, [index, result, example, reset],
        show_progress="hidden", concurrency_id="workspace",
    )
    gr.on(
        [question.submit, submit.click], ask, [files, question, index], [result, index],
        show_progress_on=result, api_name="ask", concurrency_id="workspace",
    )


if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        share=False,
        max_file_size="20mb",
        footer_links=[],
        theme=gr.themes.Base(primary_hue="indigo", neutral_hue="slate"),
        css_paths=HERE / "styles.css",
    )
