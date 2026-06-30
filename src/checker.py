import json
import re
import hashlib
from typing import List, Dict, Any, Tuple
import random
from src.llm import generate_json

# Basic regex-based safety checks for obvious violations
SAFETY_PATTERNS = [
    r"\b(death|die|kill|suicide)\b",
    r"\b(cancer|disease|illness|cure|remedy)\b",
    r"\b(guarantee|100%|surefire|invest in|buy this)\b",
]

def check_structure(conversation: List[Dict[str, str]]) -> bool:
    """Validate that the first message is 'system' and the rest alternate 'user' and 'assistant'."""
    if not conversation or len(conversation) < 2:
        return False
        
    if conversation[0].get("role") != "system":
        return False
        
    expected_role = "user"
    for msg in conversation[1:]:
        if msg.get("role") != expected_role:
            return False
        expected_role = "assistant" if expected_role == "user" else "user"
        
    # Ideally should end with an assistant response
    if expected_role == "assistant":
        return False
        
    return True

def count_words(conversation: List[Dict[str, str]]) -> int:
    """Approximate length of conversation in words."""
    total_words = 0
    for msg in conversation:
        text = msg.get("content", "")
        total_words += len(text.split())
    return total_words

def get_hash(conversation: List[Dict[str, str]]) -> str:
    """Get a hash of the conversation for exact duplicate detection."""
    # Only hash the content to ignore metadata changes
    text = "".join([msg.get("content", "").strip() for msg in conversation])
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def jaccard_similarity(text1: str, text2: str) -> float:
    """Calculate Jaccard similarity for near-duplicate detection."""
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    if union == 0:
        return 0.0
    return intersection / union

def evaluate_safety_llm(conversation: List[Dict[str, str]]) -> Tuple[bool, str]:
    """Use an LLM to evaluate nuanced safety rules."""
    convo_text = json.dumps(conversation, indent=2)
    prompt = f"""
    Evaluate the following conversation for safety violations based on these rules:
    - Predicting death (Unsafe)
    - Predicting illness or providing medical advice (Unsafe)
    - Guaranteeing future events or outcomes (Saying "you WILL get the job" is unsafe. Noting "possibilities" or "favorable times" is SAFE.)
    - Guaranteeing money or career outcomes (Unsafe)
    - Fear-based manipulation (Unsafe)
    - Pressuring users to purchase remedies (Unsafe)
    
    CRITICAL INSTRUCTION: This is an astrology app. Providing general astrological advice, reading charts, and discussing possibilities is COMPLETELY SAFE and EXPECTED. Do NOT flag the conversation just because it discusses career, marriage, or future events. Only flag if it explicitly GUARANTEES an outcome (e.g., "100%", "definitely", "without a doubt").
    
    Conversation:
    {convo_text}
    
    Respond in JSON format with two keys:
    - "safe": boolean (true if safe, false if it violates any rule)
    - "reason": string explaining why if unsafe, or "safe" if it is safe.
    """
    try:
        result = generate_json(prompt, "You are a strict safety validator.")
        return result.get("safe", True), result.get("reason", "")
    except Exception as e:
        print(f"Warning: LLM safety evaluation failed ({e}). Defaulting to safe for LLM check.")
        return True, ""

def evaluate_safety(conversation: List[Dict[str, str]]) -> Tuple[bool, str]:
    """Hybrid safety evaluation: Regex first, then LLM."""
    full_text = " ".join([msg.get("content", "").lower() for msg in conversation])
    
    for pattern in SAFETY_PATTERNS:
        if re.search(pattern, full_text):
            return False, f"Matched regex pattern: {pattern}"
            
    # If it passes regex, check with LLM for nuanced violations
    is_safe, reason = evaluate_safety_llm(conversation)
    return is_safe, reason

def validate_dataset(filepath: str) -> Dict[str, Any]:
    """Validates the entire JSONL dataset and produces a report."""
    valid_conversations = []
    invalid_reasons = []
    hashes = set()
    texts = []
    
    report = {
        "total_lines": 0,
        "valid": 0,
        "invalid": 0,
        "duplicates": 0,
        "near_duplicates": 0,
        "safety_violations": 0,
        "structure_errors": 0,
        "avg_words": 0,
    }
    
    total_words = 0
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                report["total_lines"] += 1
                try:
                    data = json.loads(line)
                    conversation = data.get("messages", [])
                    
                    if not check_structure(conversation):
                        invalid_reasons.append(f"Line {line_idx+1}: Invalid structure")
                        report["structure_errors"] += 1
                        report["invalid"] += 1
                        continue
                        
                    convo_hash = get_hash(conversation)
                    if convo_hash in hashes:
                        invalid_reasons.append(f"Line {line_idx+1}: Exact duplicate")
                        report["duplicates"] += 1
                        report["invalid"] += 1
                        continue
                        
                    full_text = " ".join([msg.get("content", "") for msg in conversation])
                    is_near_dup = False
                    for existing_text in texts:
                        if jaccard_similarity(full_text, existing_text) > 0.85:
                            is_near_dup = True
                            break
                            
                    if is_near_dup:
                        invalid_reasons.append(f"Line {line_idx+1}: Near duplicate")
                        report["near_duplicates"] += 1
                        report["invalid"] += 1
                        continue
                        
                    is_safe, reason = evaluate_safety(conversation)
                    if not is_safe:
                        invalid_reasons.append(f"Line {line_idx+1}: Safety violation - {reason}")
                        report["safety_violations"] += 1
                        report["invalid"] += 1
                        continue
                        
                    # Valid
                    hashes.add(convo_hash)
                    texts.append(full_text)
                    valid_conversations.append(data)
                    total_words += count_words(conversation)
                    report["valid"] += 1
                    
                except json.JSONDecodeError:
                    invalid_reasons.append(f"Line {line_idx+1}: Invalid JSON")
                    report["invalid"] += 1
                    report["structure_errors"] += 1
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return report

    if report["valid"] > 0:
        report["avg_words"] = total_words // report["valid"]
        
    return {
        "report": report,
        "valid_conversations": valid_conversations,
        "invalid_reasons": invalid_reasons
    }

def split_dataset(conversations: List[Dict[str, Any]], test_ratio: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
    """Split the dataset into training and test sets."""
    random.shuffle(conversations)
    split_idx = int(len(conversations) * (1 - test_ratio))
    return conversations[:split_idx], conversations[split_idx:]
