import re
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path("data/raw/complaints.csv")
PROCESSED_DATA_PATH = Path("data/processed/filtered_complaints.csv")
EDA_STATS_PATH = Path("data/processed/eda_stats.json")

RAW_COLUMNS = [
    "Date received", "Product", "Sub-product", "Issue", "Sub-issue",
    "Consumer complaint narrative", "Company", "State", "Complaint ID",
]
READ_CHUNKSIZE = 200_000

PRODUCT_MAPPING = {
    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    "Prepaid card": "Credit Card",
    "Personal loans": "Personal Loan",
    "Consumer Loan": "Personal Loan",
    "Payday loan": "Personal Loan",
    "Payday loan, title loan, or personal loan": "Personal Loan",
    "Student loan": "Personal Loan",
    "Savings Account": "Savings Account",
    "Bank account or service": "Savings Account",
    "Checking or savings account": "Savings Account",
    "Money transfers": "Money Transfer",
    "Money transfer, virtual currency, or money service": "Money Transfer",
    "Virtual currency": "Money Transfer",
}

TARGET_PRODUCTS = {"Credit Card", "Personal Loan", "Savings Account", "Money Transfer"}

BOILERPLATE_PATTERNS = [
    r"i am writing to (file|submit|report) (a )?(complaint|dispute)[\s,\.]*",
    r"i would like to (file|submit|report) (a )?(complaint|dispute)[\s,\.]*",
    r"to whom it may concern[\s,\.:]*",
    r"dear (sir|madam|cfpb|consumer financial protection bureau)[\s,\.:]*",
    r"\bxxxx\b",
    r"\bxx/xx/xxxx\b",
]

def load_raw_data(path=RAW_DATA_PATH):
    logger.info(f"Loading raw data from {path}")
    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Loaded {len(df):,} records")
    return df

def iter_raw_chunks(path=RAW_DATA_PATH, chunksize=READ_CHUNKSIZE):
    return pd.read_csv(
        path, usecols=RAW_COLUMNS, dtype=str, chunksize=chunksize,
    )

def normalize_column_names(df):
    df.columns = (
        df.columns.str.lower()
        .str.strip()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return df

def map_products(df):
    df = df.copy()
    df["product_category"] = df["product"].map(PRODUCT_MAPPING)
    return df

def filter_target_products(df):
    before = len(df)
    df = df[df["product_category"].isin(TARGET_PRODUCTS)].copy()
    logger.info(f"Product filter: {before:,} -> {len(df):,} records")
    return df

def filter_narratives(df, narrative_col="consumer_complaint_narrative"):
    before = len(df)
    df = df.dropna(subset=[narrative_col])
    df = df[df[narrative_col].str.strip().str.len() > 50]
    logger.info(f"Narrative filter: {before:,} -> {len(df):,} records")
    return df

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?;:()\-']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_narratives(df, narrative_col="consumer_complaint_narrative"):
    logger.info("Cleaning narratives...")
    df = df.copy()
    df["cleaned_narrative"] = df[narrative_col].apply(clean_text)
    df = df[df["cleaned_narrative"].str.len() > 30]
    logger.info(f"After cleaning: {len(df):,} records")
    return df

def add_word_count(df, col="cleaned_narrative"):
    df["word_count"] = df[col].str.split().str.len()
    return df

def select_columns(df):
    keep = [
        "complaint_id", "date_received", "product", "product_category",
        "issue", "sub_issue", "consumer_complaint_narrative",
        "cleaned_narrative", "company", "state", "word_count",
    ]
    available = [c for c in keep if c in df.columns]
    return df[available].copy()

def run_preprocessing(raw_path=RAW_DATA_PATH, output_path=PROCESSED_DATA_PATH,
                       stats_path=EDA_STATS_PATH, chunksize=READ_CHUNKSIZE):
    """Streams the raw CFPB CSV in chunks so the ~6GB file never has to fit
    in memory at once, filtering/cleaning each chunk before writing it out
    incrementally. Also accumulates raw-data EDA stats (product counts,
    narrative presence, word-count histogram) in the same pass so the EDA
    notebook doesn't need to re-read the full file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)

    product_counts = Counter()
    narrative_present = 0
    narrative_missing = 0
    word_counts = []
    total_raw = 0
    total_kept = 0
    header_written = False

    for chunk in iter_raw_chunks(raw_path, chunksize=chunksize):
        total_raw += len(chunk)
        chunk = normalize_column_names(chunk)

        product_counts.update(chunk["product"].dropna().tolist())
        has_narrative = chunk["consumer_complaint_narrative"].notna() & \
            (chunk["consumer_complaint_narrative"].str.strip().str.len() > 0)
        narrative_present += int(has_narrative.sum())
        narrative_missing += int((~has_narrative).sum())

        chunk = map_products(chunk)
        chunk = filter_target_products(chunk)
        chunk = filter_narratives(chunk)
        if chunk.empty:
            continue
        chunk = clean_narratives(chunk)
        if chunk.empty:
            continue
        chunk = add_word_count(chunk)
        word_counts.extend(chunk["word_count"].tolist())
        chunk = select_columns(chunk)

        chunk.to_csv(output_path, mode="a", index=False, header=not header_written)
        header_written = True
        total_kept += len(chunk)

    logger.info(f"Raw records scanned: {total_raw:,}")
    logger.info(f"Filtered+cleaned records kept: {total_kept:,}")
    logger.info(f"Saved to {output_path}")

    word_counts_arr = np.array(word_counts) if word_counts else np.array([0])
    stats = {
        "total_raw_records": total_raw,
        "product_distribution": dict(product_counts.most_common()),
        "narrative_present": narrative_present,
        "narrative_missing": narrative_missing,
        "kept_after_filtering": total_kept,
        "word_count_stats": {
            "min": int(word_counts_arr.min()),
            "max": int(word_counts_arr.max()),
            "mean": float(word_counts_arr.mean()),
            "median": float(np.median(word_counts_arr)),
            "p95": float(np.percentile(word_counts_arr, 95)),
        },
        "word_count_sample": word_counts[:50_000],
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved EDA stats to {stats_path}")
    return total_kept

if __name__ == "__main__":
    run_preprocessing()
