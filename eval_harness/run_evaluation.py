"""
Main Evaluation Script for Day 3-4
Runs 4 strategies × 3 models × 50 questions, scores answers, outputs CSV + chart.
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATASET_PATH, OUTPUT_DIR, CSV_FILENAME, CHART_FILENAME,
    MODELS, STRATEGIES, set_seed
)
from evaluation_metrics import evaluate_all, LLMJudge
from llm_connector import get_response_sync

# Set random seed for reproducibility
set_seed()

# ============================================================
# 1. Load dataset
# ============================================================
print("Loading dataset...")
df_qa = pd.read_csv(DATASET_PATH)
print(f"Loaded {len(df_qa)} question-answer pairs.")

# ============================================================
# 2. Initialize judge (LLM-as-judge, using mock for now)
# ============================================================
judge = LLMJudge(use_mock=True)

# ============================================================
# 3. Run evaluation
# ============================================================
results = []

print("Starting evaluation...")
print(f"Strategies: {STRATEGIES}")
print(f"Models: {[m['name'] for m in MODELS]}")
print(f"Total combinations: {len(STRATEGIES) * len(MODELS) * len(df_qa)}")
print("-" * 50)

for model_info in MODELS:
    model_name = model_info["name"]
    use_mock = model_info.get("mock", True)
    
    for strategy in STRATEGIES:
        print(f"\nRunning: Model={model_name}, Strategy={strategy}")
        
        for idx, row in tqdm(df_qa.iterrows(), total=len(df_qa), desc=f"{model_name}/{strategy}"):
            question = row["question"]
            reference = row["answer"]
            
            # Get AI response using the connector
            try:
                response = get_response_sync(model_name, strategy, question, use_mock=use_mock)
            except Exception as e:
                print(f"Error: {e}")
                response = "ERROR"
            
            # Evaluate scores
            scores = evaluate_all(question, response, reference, judge)
            
            # Store result
            results.append({
                "id": row["id"],
                "question": question,
                "reference": reference,
                "model": model_name,
                "strategy": strategy,
                "response": response,
                "rouge_l": scores["rouge_l"],
                "bleu": scores["bleu"],
                "llm_judge": scores["llm_judge"]
            })

# ============================================================
# 4. Convert to DataFrame and save CSV
# ============================================================
df_results = pd.DataFrame(results)

# Calculate average scores per (model, strategy) for ranking
summary = df_results.groupby(["model", "strategy"]).agg({
    "rouge_l": "mean",
    "bleu": "mean",
    "llm_judge": "mean"
}).reset_index()

# Add a combined score (average of all three metrics)
summary["combined"] = (summary["rouge_l"] + summary["bleu"] + summary["llm_judge"]) / 3

# Sort by combined score descending
summary = summary.sort_values("combined", ascending=False)

# Save full results and summary
os.makedirs(OUTPUT_DIR, exist_ok=True)
df_results.to_csv(os.path.join(OUTPUT_DIR, CSV_FILENAME), index=False)
summary.to_csv(os.path.join(OUTPUT_DIR, "summary_" + CSV_FILENAME), index=False)

print(f"\nResults saved to {OUTPUT_DIR}/{CSV_FILENAME}")
print(f"Summary saved to {OUTPUT_DIR}/summary_{CSV_FILENAME}")

# ============================================================
# 5. Generate bar chart (Matplotlib)
# ============================================================
plt.figure(figsize=(12, 6))

# Create labels
labels = [f"{row['model']}\n{row['strategy']}" for _, row in summary.iterrows()]
combined_scores = summary["combined"].values

bars = plt.bar(labels, combined_scores, color='steelblue')
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.ylabel("Combined Score (ROUGE-L + BLEU + LLM-judge) / 3")
plt.title("Prompt Strategy + Model Performance (Higher is Better)")
plt.ylim(0, 1)
plt.tight_layout()

# Add value labels on top of bars
for bar, score in zip(bars, combined_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{score:.3f}", ha='center', va='bottom', fontsize=7)

chart_path = os.path.join(OUTPUT_DIR, CHART_FILENAME)
plt.savefig(chart_path, dpi=150)
print(f"Chart saved to {chart_path}")

# ============================================================
# 6. Print top 5 performing combinations
# ============================================================
print("\n" + "="*50)
print("TOP 5 PERFORMING (Model + Strategy) by Combined Score:")
print("="*50)
for i, row in summary.head(5).iterrows():
    print(f"{i+1}. {row['model']} + {row['strategy']}: {row['combined']:.4f}")