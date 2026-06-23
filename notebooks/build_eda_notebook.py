"""One-off generator for 01_eda_preprocessing.ipynb. Run once with
`python notebooks/build_eda_notebook.py` after running src/data_preprocessing.py;
not part of the regular pipeline."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Task 1: EDA and Preprocessing — CFPB Consumer Complaints

This notebook explores the raw CFPB complaint dataset and documents the filtering and
cleaning performed by `src/data_preprocessing.py`. The raw file (~6GB, ~9.6M parsed rows)
is too large to comfortably hold in memory at once, so `run_preprocessing()` streams it in
200k-row chunks, filtering and cleaning each chunk before appending it to
`data/processed/filtered_complaints.csv`. Along the way it also accumulates the raw-data
statistics used in this notebook (`data/processed/eda_stats.json`), so the full 6GB file is
only scanned once."""
))

cells.append(nbf.v4.new_code_cell(
"""import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

with open("../data/processed/eda_stats.json") as f:
    stats = json.load(f)

stats["total_raw_records"], stats["narrative_present"], stats["narrative_missing"]"""
))

cells.append(nbf.v4.new_markdown_cell("## 1. Complaint volume across all CFPB products (raw data)"))

cells.append(nbf.v4.new_code_cell(
"""product_dist = pd.Series(stats["product_distribution"]).sort_values(ascending=False)
top15 = product_dist.head(15)

plt.figure(figsize=(10, 6))
sns.barplot(x=top15.values, y=top15.index, color="steelblue")
plt.xlabel("Number of complaints")
plt.title("Top 15 CFPB products by complaint volume (raw data, all products)")
plt.tight_layout()
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 2. Narratives present vs. missing"))

cells.append(nbf.v4.new_code_cell(
"""present = stats["narrative_present"]
missing = stats["narrative_missing"]

plt.figure(figsize=(5, 5))
plt.pie([present, missing], labels=["Has narrative", "No narrative"],
        autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"])
plt.title("Consumer complaint narrative completeness (raw data)")
plt.show()

print(f"{present:,} of {present + missing:,} complaints "
      f"({present / (present + missing):.1%}) include a free-text narrative.")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Narrative length distribution

The histogram below uses a 50,000-row sample of word counts captured during preprocessing
(from the narratives that survived cleaning for our four target products)."""
))

cells.append(nbf.v4.new_code_cell(
"""word_counts = pd.Series(stats["word_count_sample"])
wc_stats = stats["word_count_stats"]
wc_stats"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.figure(figsize=(10, 5))
sns.histplot(word_counts[word_counts <= 1000], bins=60, color="seagreen")
plt.axvline(wc_stats["median"], color="red", linestyle="--", label=f'median = {wc_stats["median"]:.0f}')
plt.xlabel("Narrative word count")
plt.title("Distribution of cleaned narrative word counts (capped at 1000 words for readability)")
plt.legend()
plt.tight_layout()
plt.show()

very_short = (word_counts < 5).sum()
very_long = (word_counts > wc_stats["p95"]).sum()
print(f"Very short narratives (<5 words): {very_short} of {len(word_counts)} sampled")
print(f'Very long narratives (>p95={wc_stats["p95"]:.0f} words): {very_long} of {len(word_counts)} sampled')
print(f'Max narrative length observed: {wc_stats["max"]} words')"""
))

cells.append(nbf.v4.new_markdown_cell("## 4. Final filtered dataset — the four target products"))

cells.append(nbf.v4.new_code_cell(
"""filtered = pd.read_csv("../data/processed/filtered_complaints.csv",
                       usecols=["product_category", "word_count"])
counts = filtered["product_category"].value_counts()
counts"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.figure(figsize=(7, 5))
sns.barplot(x=counts.values, y=counts.index, color="darkorange")
plt.xlabel("Number of complaints")
plt.title("Filtered & cleaned complaints by product category")
plt.tight_layout()
plt.show()

print(f"Total complaints retained for the RAG pipeline: {len(filtered):,}")
print(f"Retention rate vs. raw scanned records: {len(filtered) / stats['total_raw_records']:.2%}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Summary of findings

**Product volume is heavily skewed toward products outside our scope.** Credit reporting
and debt collection complaints dominate the raw CFPB dataset (roughly 4.8M and 2.2M+0.8M
records respectively out of ~9.6M parsed rows), dwarfing the four products CrediTrust
actually offers. Within our four target categories, Credit Card and Checking/Savings
Account complaints are the most numerous, while Money Transfer and Personal/Consumer Loan
complaints are comparatively rare — this informs the stratified sampling strategy used in
Task 2, where proportional sampling would otherwise under-represent the smaller categories.

**Most complaints lack a free-text narrative.** Only about 31% of all raw complaints
include a consumer complaint narrative; the remainder are closed-form metadata-only
submissions (e.g., routed for "in progress" or "closed with explanation" responses without
a written account). Since the RAG pipeline depends entirely on narrative text for semantic
retrieval, these records are dropped, which is the single largest reduction in dataset size
during filtering.

**Narrative lengths are right-skewed with a long tail.** The median cleaned narrative is
about 139 words, but a meaningful share of narratives run past 500-600 words (p95 ≈ 578
words) and a few exceed 6,000 words — these are the cases the 500-character/50-character
chunking strategy in Task 2 is specifically designed to handle, since embedding an entire
multi-thousand-word narrative as a single vector would dilute its semantic signal. A small
number of narratives are extremely short (under 5 words) after cleaning; these were
mostly boilerplate-only text (e.g., a single CFPB placeholder token) and were filtered out
by the minimum-length check (`cleaned_narrative` length > 30 characters)."""
))

nb["cells"] = cells
with open("01_eda_preprocessing.ipynb", "w") as f:
    nbf.write(nb, f)
print("Wrote 01_eda_preprocessing.ipynb")
