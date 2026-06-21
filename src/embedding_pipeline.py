import logging
import pickle
import uuid
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

PROCESSED_DATA_PATH = Path("data/processed/filtered_complaints.csv")
VECTOR_STORE_DIR = Path("vector_store")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SAMPLE_SIZE = 12000

def stratified_sample(df, n=SAMPLE_SIZE, seed=42):
    counts = df["product_category"].value_counts(normalize=True)
    samples = []
    for cat, proportion in counts.items():
        cat_df = df[df["product_category"] == cat]
        n_cat = min(int(proportion * n), len(cat_df))
        samples.append(cat_df.sample(n=n_cat, random_state=seed))
    sampled = pd.concat(samples).sample(frac=1, random_state=seed).reset_index(drop=True)
    logger.info(f"Stratified sample: {len(sampled):,} rows")
    logger.info(sampled["product_category"].value_counts().to_string())
    return sampled

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def build_chunk_records(df):
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
        text = row.get("cleaned_narrative", "")
        if not isinstance(text, str) or len(text) < 30:
            continue
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            records.append({
                "chunk_id": str(uuid.uuid4()),
                "complaint_id": str(row.get("complaint_id", "")),
                "product_category": row.get("product_category", ""),
                "product": row.get("product", ""),
                "issue": row.get("issue", ""),
                "sub_issue": row.get("sub_issue", ""),
                "company": row.get("company", ""),
                "state": row.get("state", ""),
                "date_received": str(row.get("date_received", "")),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text": chunk,
            })
    logger.info(f"Generated {len(records):,} chunks from {len(df):,} complaints")
    return records

def load_embedding_model(model_name=EMBEDDING_MODEL_NAME):
    from sentence_transformers import SentenceTransformer
    logger.info(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)

def embed_chunks(chunks, model, batch_size=64):
    logger.info(f"Embedding {len(chunks):,} chunks...")
    embeddings = model.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)

def build_faiss_index(embeddings):
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info(f"FAISS index built: {index.ntotal:,} vectors")
    return index

def save_faiss_store(index, records, store_dir=VECTOR_STORE_DIR):
    import faiss
    store_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(store_dir / "complaints.faiss"))
    with open(store_dir / "metadata.pkl", "wb") as f:
        pickle.dump(records, f)
    logger.info(f"FAISS store saved to {store_dir}")

def build_chroma_store(records, embeddings, store_dir=VECTOR_STORE_DIR, collection_name="complaints"):
    import chromadb
    client = chromadb.PersistentClient(path=str(store_dir / "chroma"))
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    BATCH = 5000
    for i in tqdm(range(0, len(records), BATCH), desc="Upserting to ChromaDB"):
        batch = records[i:i+BATCH]
        collection.add(
            ids=[r["chunk_id"] for r in batch],
            embeddings=embeddings[i:i+BATCH].tolist(),
            documents=[r["text"] for r in batch],
            metadatas=[{k: v for k, v in r.items() if k not in ("text", "chunk_id")} for r in batch],
        )
    logger.info(f"ChromaDB collection saved to {store_dir}/chroma")
    return collection

def run_embedding_pipeline(data_path=PROCESSED_DATA_PATH, store_dir=VECTOR_STORE_DIR, use_chroma=True, sample=True):
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df):,} cleaned complaints")
    if sample:
        df = stratified_sample(df)
    records = build_chunk_records(df)
    texts = [r["text"] for r in records]
    model = load_embedding_model()
    embeddings = embed_chunks(texts, model)
    if use_chroma:
        build_chroma_store(records, embeddings, store_dir)
    else:
        index = build_faiss_index(embeddings)
        save_faiss_store(index, records, store_dir)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_embedding_pipeline()
