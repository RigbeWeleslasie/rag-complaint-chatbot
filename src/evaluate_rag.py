"""Task 3 qualitative evaluation: runs a fixed set of representative questions
through the RAG pipeline and writes a Markdown evaluation table to
data/processed/rag_evaluation.md for inclusion in the report."""
import logging
from pathlib import Path

from src.rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

OUTPUT_PATH = Path("data/processed/rag_evaluation.md")

EVAL_QUESTIONS = [
    ("Why are people unhappy with credit cards?", None),
    ("What are the most common complaints about money transfers?", "Money Transfer"),
    ("Are customers reporting fraud or unauthorized transactions on their accounts?", None),
    ("What issues do customers have with personal loans?", "Personal Loan"),
    ("Why are customers complaining about savings account access or withdrawals?", "Savings Account"),
    ("Do customers report problems with billing disputes on credit cards?", "Credit Card"),
    ("Are there complaints about poor customer service response times?", None),
    ("What kinds of identity theft complaints show up in the data?", None),
]

def truncate(text, n=180):
    text = text.replace("\n", " ").replace("|", "/").strip()
    return text if len(text) <= n else text[:n] + "..."

def run_evaluation(k=5):
    pipeline = RAGPipeline(retriever_type="chroma", llm_backend="huggingface",
                            llm_model="google/flan-t5-base", k=k)
    rows = []
    for question, product_filter in EVAL_QUESTIONS:
        response = pipeline.query(question, product_filter=product_filter)
        top_sources = response.sources[:2]
        source_strs = [
            f"`{s.product_category}` ({s.issue}): \"{truncate(s.text, 120)}\""
            for s in top_sources
        ]
        rows.append({
            "question": question,
            "answer": response.answer,
            "sources": source_strs,
            "n_sources": len(response.sources),
        })
        logging.info(f"Q: {question}\nA: {response.answer}\n")
    return rows

def write_markdown_table(rows, output_path=OUTPUT_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| Question | Generated Answer | Retrieved Sources | Quality Score (1-5) | Comments/Analysis |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        sources_cell = "<br>".join(r["sources"]) if r["sources"] else "_none retrieved_"
        lines.append(
            f"| {r['question']} | {truncate(r['answer'], 220)} | {sources_cell} "
            f"| _fill in_ | _fill in_ |"
        )
    output_path.write_text("\n".join(lines))
    logging.info(f"Wrote evaluation table to {output_path}")

if __name__ == "__main__":
    rows = run_evaluation()
    write_markdown_table(rows)
