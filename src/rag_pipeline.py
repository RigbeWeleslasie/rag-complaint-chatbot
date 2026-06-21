import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

VECTOR_STORE_DIR = Path("vector_store")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@dataclass
class RetrievedChunk:
    text: str
    complaint_id: str
    product_category: str
    issue: str
    company: str
    state: str
    date_received: str
    score: float
    chunk_index: int = 0

@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)
    model_used: str = ""

SYSTEM_PROMPT = """You are a senior financial analyst assistant for CrediTrust Financial,
specialising in customer experience and complaint analysis across East African markets.
Your role is to help internal teams understand customer pain points by synthesising
complaint narratives retrieved from the complaint database.

Guidelines:
- Answer only from the provided complaint excerpts. Do not fabricate information.
- Be concise and structured: lead with the main finding, then support with evidence.
- When relevant, mention affected product categories or recurring themes.
- If the context does not contain enough information, say so clearly.
- Never reproduce personally identifiable information from complaints.
"""

USER_PROMPT_TEMPLATE = """Here are the most relevant customer complaint excerpts:

--- RETRIEVED COMPLAINTS ---
{context}
--- END OF COMPLAINTS ---

Question: {question}

Please provide a clear, evidence-based answer grounded in the complaint excerpts above.
Answer:"""

def build_prompt(question, chunks):
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[{i}] Product: {chunk.product_category} | Issue: {chunk.issue} | "
            f"Company: {chunk.company} | Date: {chunk.date_received}\n"
            f"Complaint excerpt: {chunk.text}"
        )
    context = "\n\n".join(context_parts)
    return USER_PROMPT_TEMPLATE.format(context=context, question=question)

class ChromaRetriever:
    def __init__(self, store_dir=VECTOR_STORE_DIR, collection_name="complaints"):
        import chromadb
        from sentence_transformers import SentenceTransformer
        client = chromadb.PersistentClient(path=str(store_dir / "chroma"))
        self.collection = client.get_collection(collection_name)
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info(f"ChromaRetriever loaded: {self.collection.count():,} vectors")

    def retrieve(self, question, k=5, product_filter=None):
        import numpy as np
        query_vec = self.model.encode(
            [question], normalize_embeddings=True, convert_to_numpy=True
        ).tolist()
        where = {"product_category": product_filter} if product_filter else None
        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            chunks.append(RetrievedChunk(
                text=doc,
                complaint_id=meta.get("complaint_id", ""),
                product_category=meta.get("product_category", ""),
                issue=meta.get("issue", ""),
                company=meta.get("company", ""),
                state=meta.get("state", ""),
                date_received=meta.get("date_received", ""),
                score=1 - float(dist),
                chunk_index=int(meta.get("chunk_index", 0)),
            ))
        return chunks

class FAISSRetriever:
    def __init__(self, store_dir=VECTOR_STORE_DIR):
        import faiss, pickle
        self.index = faiss.read_index(str(store_dir / "complaints.faiss"))
        with open(store_dir / "metadata.pkl", "rb") as f:
            self.records = pickle.load(f)
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info(f"FAISSRetriever loaded: {self.index.ntotal:,} vectors")

    def retrieve(self, question, k=5, product_filter=None):
        import numpy as np
        query_vec = self.model.encode(
            [question], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        scores, indices = self.index.search(query_vec, k * 3 if product_filter else k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            rec = self.records[idx]
            if product_filter and rec.get("product_category") != product_filter:
                continue
            results.append(RetrievedChunk(
                text=rec.get("text", ""),
                complaint_id=rec.get("complaint_id", ""),
                product_category=rec.get("product_category", ""),
                issue=rec.get("issue", ""),
                company=rec.get("company", ""),
                state=rec.get("state", ""),
                date_received=rec.get("date_received", ""),
                score=float(score),
                chunk_index=rec.get("chunk_index", 0),
            ))
            if len(results) >= k:
                break
        return results

class LLMGenerator:
    def __init__(self, backend="anthropic", model_name="claude-sonnet-4-6"):
        self.backend = backend
        self.model_name = model_name
        if backend == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        elif backend == "huggingface":
            from transformers import pipeline
            self._pipeline = pipeline("text-generation", model=model_name, max_new_tokens=512)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def generate(self, prompt, system=SYSTEM_PROMPT):
        if self.backend == "anthropic":
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        elif self.backend == "huggingface":
            full_prompt = f"{system}\n\n{prompt}"
            output = self._pipeline(full_prompt)
            generated = output[0]["generated_text"]
            if generated.startswith(full_prompt):
                generated = generated[len(full_prompt):].strip()
            return generated

class RAGPipeline:
    def __init__(self, retriever_type="chroma", llm_backend="anthropic",
                 llm_model="claude-sonnet-4-6", store_dir=VECTOR_STORE_DIR, k=5):
        self.k = k
        if retriever_type == "chroma":
            self.retriever = ChromaRetriever(store_dir)
        else:
            self.retriever = FAISSRetriever(store_dir)
        self.generator = LLMGenerator(backend=llm_backend, model_name=llm_model)
        logger.info(f"RAGPipeline ready - retriever={retriever_type}, llm={llm_backend}/{llm_model}")

    def query(self, question, product_filter=None, k=None):
        k = k or self.k
        chunks = self.retriever.retrieve(question, k=k, product_filter=product_filter)
        if not chunks:
            return RAGResponse(
                question=question,
                answer="I could not find relevant complaint data to answer this question.",
                sources=[],
                model_used=self.generator.model_name,
            )
        prompt = build_prompt(question, chunks)
        answer = self.generator.generate(prompt)
        return RAGResponse(question=question, answer=answer, sources=chunks,
                          model_used=self.generator.model_name)

    def stream_query(self, question, product_filter=None, k=None):
        k = k or self.k
        chunks = self.retriever.retrieve(question, k=k, product_filter=product_filter)
        if not chunks:
            yield "I could not find relevant complaint data.", chunks
            return
        prompt = build_prompt(question, chunks)
        if self.generator.backend == "anthropic":
            with self.generator.client.messages.stream(
                model=self.generator.model_name,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield text, chunks
        else:
            answer = self.generator.generate(prompt)
            yield answer, chunks
