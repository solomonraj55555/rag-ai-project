"""
Evaluation Metrics for Day 3-4: ROUGE-L, BLEU, and LLM-as-judge
"""

import numpy as np
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Optional: for LLM-as-judge (we'll use a mock version first)
# from src.async_llm_client import AsyncLLMClient
# from src.providers.mock_openai import MockOpenAIProvider

# ============================================================
# 1. ROUGE-L SCORE (F1 measure of longest common subsequence)
# ============================================================
def calculate_rouge_l(candidate: str, reference: str) -> float:
    """
    Calculate ROUGE-L F1 score between candidate and reference.
    Returns a float between 0 and 1 (1 = perfect match).
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    return scores['rougeL'].fmeasure


# ============================================================
# 2. BLEU SCORE (n-gram overlap, typically for short answers)
# ============================================================
def calculate_bleu(candidate: str, reference: str) -> float:
    """
    Calculate BLEU score (0 to 1, higher is better).
    Uses smoothing to avoid zero scores for short candidates.
    """
    candidate_tokens = candidate.lower().split()
    reference_tokens = [reference.lower().split()]
    
    smoothing = SmoothingFunction().method1
    bleu = sentence_bleu(reference_tokens, candidate_tokens, 
                         weights=(0.25, 0.25, 0.25, 0.25),
                         smoothing_function=smoothing)
    return bleu


# ============================================================
# 3. LLM-AS-JUDGE SCORE (uses GPT-4o or mock to grade)
# ============================================================
class LLMJudge:
    """
    A judge that uses an LLM (GPT-4o or mock) to score answers.
    """
    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        # If not mock, you would initialize a real LLM client here
        # For now, we'll use a mock that returns random scores between 7 and 10
        np.random.seed(42)  # reproducible mock scores
    
    def score(self, question: str, candidate: str, reference: str) -> float:
        """
        Ask the judge to score the candidate answer from 0 to 10.
        Returns a float score.
        """
        if self.use_mock:
            # Mock judge: return a score based on length similarity
            # This is just for testing; real judge would call GPT-4o
            len_sim = 1 - abs(len(candidate) - len(reference)) / max(len(reference), 1)
            mock_score = 5 + (len_sim * 4) + np.random.uniform(-1, 1)
            return min(10, max(0, mock_score))
        else:
            # Real implementation (requires API key)
            # We will implement later when keys are available
            return self._call_real_llm_judge(question, candidate, reference)
    
    def _call_real_llm_judge(self, question: str, candidate: str, reference: str) -> float:
        """
        Placeholder for real LLM-as-judge using GPT-4o.
        Not implemented yet – requires API key.
        """
        # TODO: Implement using your AsyncLLMClient with GPT-4o
        raise NotImplementedError("Real LLM judge requires API key")


# ============================================================
# Helper: Combine all three scores into one dictionary
# ============================================================
def evaluate_all(question: str, candidate: str, reference: str, judge=None) -> dict:
    """
    Calculate ROUGE-L, BLEU, and LLM-judge scores for a single QA pair.
    Returns a dictionary with keys: rouge_l, bleu, llm_judge
    """
    if judge is None:
        judge = LLMJudge(use_mock=True)
    
    rouge_l = calculate_rouge_l(candidate, reference)
    bleu = calculate_bleu(candidate, reference)
    llm_score = judge.score(question, candidate, reference)
    
    return {
        "rouge_l": rouge_l,
        "bleu": bleu,
        "llm_judge": llm_score
    }


# ============================================================
# Simple test
# ============================================================
if __name__ == "__main__":
    question = "What is the capital of France?"
    reference = "Paris"
    candidate = "Paris"
    
    print("Testing evaluation metrics...")
    print(f"Reference: '{reference}'")
    print(f"Candidate: '{candidate}'")
    
    rouge = calculate_rouge_l(candidate, reference)
    bleu = calculate_bleu(candidate, reference)
    judge = LLMJudge(use_mock=True)
    llm_score = judge.score(question, candidate, reference)
    
    print(f"ROUGE-L: {rouge:.4f}")
    print(f"BLEU: {bleu:.4f}")
    print(f"LLM Judge (mock): {llm_score:.2f}")
    
    # Test with a bad answer
    bad_candidate = "London"
    rouge_bad = calculate_rouge_l(bad_candidate, reference)
    bleu_bad = calculate_bleu(bad_candidate, reference)
    print(f"\nBad answer '{bad_candidate}':")
    print(f"ROUGE-L: {rouge_bad:.4f}, BLEU: {bleu_bad:.4f}")