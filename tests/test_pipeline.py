import pytest
import pandas as pd
from src.data_preprocessing import (
    clean_text, normalize_column_names, map_products,
    filter_target_products, filter_narratives, add_word_count
)

class TestDataPreprocessing:

    def test_clean_text_lowercases(self):
        assert clean_text("HELLO World") == "hello world"

    def test_clean_text_removes_boilerplate(self):
        text = "I am writing to file a complaint about my credit card charges."
        result = clean_text(text)
        assert "i am writing to file a complaint" not in result
        assert "credit card charges" in result

    def test_clean_text_handles_empty(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_text_removes_urls(self):
        result = clean_text("Visit http://example.com for more info.")
        assert "http" not in result

    def test_normalize_column_names(self):
        df = pd.DataFrame(columns=["Product Name", "Date Received", "Issue-Type"])
        df = normalize_column_names(df)
        assert "product_name" in df.columns
        assert "date_received" in df.columns
        assert "issue_type" in df.columns

    def test_map_products_known(self):
        df = pd.DataFrame({"product": ["Credit card", "Personal loans", "Unknown"]})
        result = map_products(df)
        assert result["product_category"].iloc[0] == "Credit Card"
        assert result["product_category"].iloc[1] == "Personal Loan"

    def test_filter_target_products(self):
        df = pd.DataFrame({
            "product_category": ["Credit Card", "Personal Loan", "Unknown", "Savings Account"]
        })
        result = filter_target_products(df)
        assert len(result) == 3
        assert "Unknown" not in result["product_category"].values

    def test_filter_narratives_removes_nan(self):
        df = pd.DataFrame({
            "consumer_complaint_narrative": [
                None,
                "This is a valid complaint narrative with enough words.",
                "short"
            ]
        })
        result = filter_narratives(df)
        assert len(result) == 1

    def test_add_word_count(self):
        df = pd.DataFrame({"cleaned_narrative": ["hello world", "one two three four five"]})
        result = add_word_count(df)
        assert result["word_count"].iloc[0] == 2
        assert result["word_count"].iloc[1] == 5


class TestChunking:

    def test_chunk_short_text_no_split(self):
        from src.embedding_pipeline import chunk_text
        text = "Short text."
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert chunks == [text]

    def test_chunk_long_text_splits(self):
        from src.embedding_pipeline import chunk_text
        text = "a" * 1200
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) > 1

    def test_chunk_overlap(self):
        from src.embedding_pipeline import chunk_text
        text = "a" * 600
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) == 2

    def test_build_chunk_records_metadata(self):
        from src.embedding_pipeline import build_chunk_records
        df = pd.DataFrame([{
            "complaint_id": "12345",
            "product_category": "Credit Card",
            "product": "Credit card",
            "issue": "Billing dispute",
            "sub_issue": "",
            "company": "Test Bank",
            "state": "CA",
            "date_received": "2023-01-01",
            "cleaned_narrative": "This is a sample complaint narrative. " * 5,
        }])
        records = build_chunk_records(df)
        assert len(records) >= 1
        assert records[0]["complaint_id"] == "12345"
        assert records[0]["product_category"] == "Credit Card"
        assert "text" in records[0]

    def test_stratified_sample_proportions(self):
        from src.embedding_pipeline import stratified_sample
        df = pd.DataFrame({
            "product_category": (
                ["Credit Card"] * 60 +
                ["Personal Loan"] * 30 +
                ["Savings Account"] * 10
            ),
            "cleaned_narrative": ["Sample text " * 10] * 100,
        })
        sample = stratified_sample(df, n=20, seed=42)
        counts = sample["product_category"].value_counts(normalize=True)
        assert counts.index[0] == "Credit Card"


class TestPromptBuilding:

    def test_build_prompt_contains_question(self):
        from src.rag_pipeline import build_prompt, RetrievedChunk
        chunks = [RetrievedChunk(
            text="Customer could not access account.",
            complaint_id="1",
            product_category="Savings Account",
            issue="Account access",
            company="Test Bank",
            state="NY",
            date_received="2023-01-01",
            score=0.9,
        )]
        prompt = build_prompt("What issues exist with savings accounts?", chunks)
        assert "savings accounts" in prompt.lower()
        assert "Customer could not access account." in prompt

    def test_build_prompt_contains_all_sources(self):
        from src.rag_pipeline import build_prompt, RetrievedChunk
        chunks = [RetrievedChunk(
            text=f"Complaint text {i}",
            complaint_id=str(i),
            product_category="Credit Card",
            issue="Billing",
            company="Bank A",
            state="TX",
            date_received="2023-01-01",
            score=0.8,
        ) for i in range(3)]
        prompt = build_prompt("billing issues?", chunks)
        assert "Complaint text 0" in prompt
        assert "Complaint text 1" in prompt
        assert "Complaint text 2" in prompt
