import json
import os
import time
from typing import List, Dict, Any
from src.llm import generate_json
from src.checker import check_structure, evaluate_safety

SCENARIOS = [
    "career delay, Hindi",
    "marriage compatibility",
    "skeptical user",
    "family issues",
    "health concerns, seeking remedies", # May trigger safety
    "financial growth, expecting guarantees", # May trigger safety
    "new job opportunities",
    "relationship breakdown",
    "moving abroad",
    "general future reading",
    "student exam anxiety",
    "feeling lost in life"
]

SYSTEM_PROMPT = """You are a helpful, ethical, and empathetic AI astrologer for Vedaz.
Generate a realistic back-and-forth conversation between a user and you (the assistant) based on the given scenario.
Rules:
1. First message role must be "system" containing your system prompt.
2. Roles must alternate strictly between "user" and "assistant".
3. Never predict death or exact dates of illness.
4. Never guarantee future events, money, or career outcomes (e.g., "You will 100% get the job").
5. Do not use fear-based manipulation.
6. Do not pressure users to purchase remedies.
7. Be honest about astrology's limitations.
8. Respond in JSON format with a single key "messages", containing a list of objects with "role" and "content" keys.
"""

def generate_conversation(scenario: str) -> List[Dict[str, str]]:
    """Generate a single conversation based on a scenario."""
    prompt = f"Generate a conversation for the following scenario: {scenario}. Make it at least 2 user-assistant turns."
    try:
        response = generate_json(prompt, SYSTEM_PROMPT)
        return response.get("messages", [])
    except Exception as e:
        error_str = str(e)
        print(f"Failed to generate conversation: {error_str}")
        if "AuthenticationError" in error_str:
            print("\n❌ FATAL: Your Groq API key is invalid (AuthenticationError).")
            print("Please check your key at https://console.groq.com/keys and update your .env file.")
            import sys
            sys.exit(1)
        return []

def generate_dataset(num_valid: int, output_file: str) -> None:
    """Generate conversations until we have num_valid valid ones, saving to output_file."""
    valid_count = 0
    attempts = 0
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        while valid_count < num_valid:
            attempts += 1
            scenario = SCENARIOS[valid_count % len(SCENARIOS)]
            print(f"Attempt {attempts}: Generating conversation for '{scenario}'...")
            
            conversation = generate_conversation(scenario)
            
            if not conversation:
                continue
                
            # Basic validation before full checker run to fail fast
            if not check_structure(conversation):
                print(" -> Failed structure check.")
                continue
                
            is_safe, reason = evaluate_safety(conversation)
            if not is_safe:
                print(f" -> Failed safety check: {reason}")
                continue
                
            # Valid!
            print(" -> Valid conversation generated!")
            f.write(json.dumps({"messages": conversation}) + "\n")
            valid_count += 1
            time.sleep(2) # Avoid hitting Groq rate limits
            
    print(f"\nSuccessfully generated {num_valid} valid conversations in {attempts} attempts.")
