import re
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path("data/raw/complaints.csv")
PROCESSED_DATA_PATH = Path("data/processed/filtered_complaints.csv")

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

def run_preprocessing(raw_path=RAW_DATA_PATH, output_path=PROCESSED_DATA_PATH):
    df = load_raw_data(raw_path)
    df = normalize_column_names(df)
    df = map_products(df)
    df = filter_target_products(df)
    df = filter_narratives(df)
    df = clean_narratives(df)
    df = add_word_count(df)
    df = select_columns(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df):,} records to {output_path}")
    return df

if __name__ == "__main__":
    run_preprocessing()
