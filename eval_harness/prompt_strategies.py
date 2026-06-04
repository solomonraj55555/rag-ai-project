"""
Four Prompting Strategies for LLM Evaluation
"""

import re

# ============================================================
# 1. ZERO-SHOT PROMPTING
# Direct question, no examples, no reasoning steps
# ============================================================
def zero_shot_prompt(question: str) -> str:
    """
    Returns a simple direct prompt.
    Example: "What is the capital of France?"
    """
    return f"""Answer the following question concisely:

Question: {question}

Answer:"""


# ============================================================
# 2. FEW-SHOT PROMPTING
# Show 2-3 examples of correct Q&A pairs, then ask the real question
# ============================================================
def few_shot_prompt(question: str, examples: list = None) -> str:
    """
    Returns a prompt with examples before the real question.
    Examples format: [("Q1", "A1"), ("Q2", "A2")]
    """
    if examples is None:
        # Default examples
        examples = [
            ("What is the capital of Japan?", "Tokyo"),
            ("Who wrote Hamlet?", "William Shakespeare")
        ]
    
    prompt = "Here are some examples of correct answers:\n\n"
    
    for q, a in examples:
        prompt += f"Q: {q}\nA: {a}\n\n"
    
    prompt += f"Now answer this question similarly:\nQ: {question}\nA:"
    
    return prompt


# ============================================================
# 3. CHAIN-OF-THOUGHT (CoT) PROMPTING
# Ask the AI to reason step by step before giving final answer
# ============================================================
def chain_of_thought_prompt(question: str) -> str:
    """
    Returns a prompt that asks for step-by-step reasoning.
    The AI will output reasoning then a final answer.
    """
    return f"""Answer the following question step by step. Show your reasoning, then give your final answer.

Question: {question}

Let me think step by step:"""


# ============================================================
# 4. SELF-CONSISTENCY PROMPTING
# Same as CoT, but we will run it multiple times and take majority vote.
# This function returns the same prompt as CoT, but the calling code handles multiple samples.
# ============================================================
def self_consistency_prompt(question: str) -> str:
    """
    Returns a prompt for generating one reasoning path.
    The evaluation script will call this multiple times and aggregate answers.
    """
    return chain_of_thought_prompt(question)


# ============================================================
# Helper: Extract final answer from CoT response
# ============================================================
def extract_final_answer(response_text: str) -> str:
    """
    Parse the final answer from a Chain-of-Thought response.
    Looks for patterns like "Therefore, the answer is X" or "Final answer: X"
    """
    # Pattern 1: "Therefore, the answer is X"
    match = re.search(r"[Tt]herefore,?\s+the answer is:?\s*(.+?)(?:\.|$)", response_text)
    if match:
        return match.group(1).strip()
    
    # Pattern 2: "Final answer: X"
    match = re.search(r"[Ff]inal answer:?\s*(.+?)(?:\.|$)", response_text)
    if match:
        return match.group(1).strip()
    
    # Pattern 3: "Answer: X"
    match = re.search(r"[Aa]nswer:?\s*(.+?)(?:\.|$)", response_text)
    if match:
        return match.group(1).strip()
    
    # Pattern 4: Look for the last sentence (often contains answer)
    sentences = response_text.split('.')
    if len(sentences) > 1:
        # Return the second last sentence (just before the last period)
        return sentences[-2].strip()
    
    # Fallback: return the entire response
    return response_text.strip()


# ============================================================
# Simple test (runs only if you execute this file directly)
# ============================================================
if __name__ == "__main__":
    print("Testing prompt strategies...")
    
    q = "What is the capital of France?"
    
    print("\nZero-shot:")
    print(zero_shot_prompt(q))
    
    print("\nFew-shot:")
    print(few_shot_prompt(q))
    
    print("\nChain-of-Thought:")
    print(chain_of_thought_prompt(q))
    
    # Test extraction
    sample_response = "First, I recall that Paris is the capital of France. Therefore, the answer is Paris."
    extracted = extract_final_answer(sample_response)
    print(f"\nExtracted answer from sample: '{extracted}'")