import logging
import os
from typing import List, Tuple, Optional
import gradio as gr
from src.rag_pipeline import RAGPipeline, RetrievedChunk

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PRODUCT_OPTIONS = ["All Products", "Credit Card", "Personal Loan", "Savings Account", "Money Transfer"]

_pipeline: Optional[RAGPipeline] = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(
            retriever_type="chroma",
            llm_backend="huggingface",
            llm_model="google/flan-t5-base",
            k=5,
        )
    return _pipeline

def format_sources(sources: List[RetrievedChunk]) -> str:
    if not sources:
        return "_No sources retrieved._"
    lines = ["### Retrieved Source Complaints\n"]
    for i, src in enumerate(sources, 1):
        score_pct = f"{src.score * 100:.1f}%"
        lines.append(
            f"**Source {i}** - `{src.product_category}` | _{src.issue}_ | "
            f"Relevance: **{score_pct}**\n"
            f"- Complaint ID: `{src.complaint_id}`\n"
            f"- Company: {src.company} | State: {src.state} | Date: {src.date_received}\n"
            f"- Excerpt: _{src.text[:300]}{'...' if len(src.text) > 300 else ''}_\n"
        )
    return "\n".join(lines)

def handle_query(question, product_filter, history):
    if not question.strip():
        yield history, "_Please enter a question._"
        return
    product = None if product_filter == "All Products" else product_filter
    pipeline = get_pipeline()
    accumulated = ""
    sources_md = "_Retrieving sources..._"
    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": ""},
    ]
    try:
        for token, sources in pipeline.stream_query(question, product_filter=product):
            accumulated += token
            history[-1]["content"] = accumulated
            sources_md = format_sources(sources)
            yield history, sources_md
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        history[-1]["content"] = f"An error occurred: {str(e)}"
        yield history, "_Error retrieving sources._"

def clear_conversation():
    return [], "_Sources will appear here after your first question._"

def build_ui():
    with gr.Blocks(title="CrediTrust Complaint Intelligence") as demo:
        gr.Markdown("""
        # CrediTrust Complaint Intelligence
        ### RAG-powered customer complaint analysis for internal teams
        Ask plain-English questions about customer complaints across Credit Cards,
        Personal Loans, Savings Accounts, and Money Transfers.
        """)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Complaint Analysis Chat",
                    height=500,
                )
                with gr.Row():
                    question_input = gr.Textbox(
                        placeholder="e.g. Why are customers unhappy with Credit Cards?",
                        label="Your Question",
                        lines=2,
                        scale=4,
                    )
                    product_dropdown = gr.Dropdown(
                        choices=PRODUCT_OPTIONS,
                        value="All Products",
                        label="Filter by Product",
                        scale=1,
                    )
                with gr.Row():
                    submit_btn = gr.Button("Ask", variant="primary", scale=2)
                    clear_btn = gr.Button("Clear", variant="secondary", scale=1)

                gr.Examples(
                    examples=[
                        ["Why are people unhappy with Credit Cards?", "Credit Card"],
                        ["What are the most common issues with money transfers?", "Money Transfer"],
                        ["What fraud-related complaints exist for personal loans?", "Personal Loan"],
                        ["Are there recurring problems with savings account access?", "Savings Account"],
                        ["Which company has the most complaints overall?", "All Products"],
                    ],
                    inputs=[question_input, product_dropdown],
                    label="Example Questions",
                )

            with gr.Column(scale=2):
                sources_display = gr.Markdown(
                    value="_Sources will appear here after your first question._",
                    label="Retrieved Sources",
                )

        submit_btn.click(
            fn=handle_query,
            inputs=[question_input, product_dropdown, chatbot],
            outputs=[chatbot, sources_display],
        ).then(fn=lambda: gr.update(value=""), outputs=question_input)

        question_input.submit(
            fn=handle_query,
            inputs=[question_input, product_dropdown, chatbot],
            outputs=[chatbot, sources_display],
        ).then(fn=lambda: gr.update(value=""), outputs=question_input)

        clear_btn.click(fn=clear_conversation, outputs=[chatbot, sources_display])

        gr.Markdown("""
        ---
        *Powered by sentence-transformers/all-MiniLM-L6-v2 + ChromaDB + google/flan-t5-base*
        """)

    return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"),
    )
