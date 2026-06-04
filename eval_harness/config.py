"""
Configuration for Day 3-4: Prompt Evaluation Harness
"""

import random
import numpy as np

# ============================================================
# Reproducibility
# ============================================================
RANDOM_SEED = 42

def set_seed():
    """Set all random seeds to make results reproducible"""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

# ============================================================
# File paths
# ============================================================
DATASET_PATH = "data/qa_dataset.csv"
OUTPUT_DIR = "outputs"

# ============================================================
# Models to test (3 LLMs)
# We'll use mock versions first (no API keys needed)
# ============================================================
MODELS = [
    {"name": "gpt-3.5-turbo", "provider": "openai", "mock": True},
    {"name": "llama3-8b-8192", "provider": "groq", "mock": True},
    {"name": "gemini-1.5-flash", "provider": "gemini", "mock": True},
]

# ============================================================
# Prompting strategies
# ============================================================
STRATEGIES = ["zero_shot", "few_shot", "chain_of_thought", "self_consistency"]

# Few-shot example Q&A pairs
FEW_SHOT_EXAMPLES = [
    ("What is the capital of Japan?", "Tokyo"),
    ("Who wrote Hamlet?", "William Shakespeare")
]

# Self-consistency: how many reasoning paths to generate
SELF_CONSISTENCY_SAMPLES = 5

# ============================================================
# Evaluation metrics
# ============================================================
# ROUGE and BLEU settings
ROUGE_CONFIG = {"rouge_l": True}
BLEU_CONFIG = {"max_n": 4, "smooth": True}

# LLM-as-judge model (can be a mock if no GPT-4 key)
LLM_JUDGE_MODEL = "gpt-4o"   # We'll use a mock for now

# ============================================================
# Output files
# ============================================================
CSV_FILENAME = "evaluation_results.csv"
CHART_FILENAME = "evaluation_chart.png"