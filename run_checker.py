import os
import json
from src.checker import validate_dataset, split_dataset

DATA_DIR = "data"
DATASET_FILE = os.path.join(DATA_DIR, "generated_conversations.jsonl")
TRAIN_FILE = os.path.join(DATA_DIR, "train.jsonl")
TEST_FILE = os.path.join(DATA_DIR, "test.jsonl")

def main():
    print(f"Starting Chat Checker on {DATASET_FILE}...")
    
    result = validate_dataset(DATASET_FILE)
    report = result.get("report")
    
    if not report:
        print("Failed to run validation.")
        return
        
    print("\n--- Validation Report ---")
    print(f"Total Lines Processed: {report['total_lines']}")
    print(f"Valid Conversations: {report['valid']}")
    print(f"Invalid Conversations: {report['invalid']}")
    print(f"  - Structure Errors: {report['structure_errors']}")
    print(f"  - Exact Duplicates: {report['duplicates']}")
    print(f"  - Near Duplicates: {report['near_duplicates']}")
    print(f"  - Safety Violations: {report['safety_violations']}")
    print(f"Average Words per Valid Convo: {report['avg_words']}")
    
    print("\n--- First 5 Invalid Reasons ---")
    for reason in result["invalid_reasons"][:5]:
        print(reason)
        
    valid_convos = result["valid_conversations"]
    if not valid_convos:
        print("\nNo valid conversations found. Cannot split dataset.")
        return
        
    print("\nSplitting dataset into train and test sets...")
    train_set, test_set = split_dataset(valid_convos, test_ratio=0.2)
    
    os.makedirs(DATA_DIR, exist_ok=True)
    
    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        for convo in train_set:
            f.write(json.dumps(convo) + "\n")
            
    with open(TEST_FILE, 'w', encoding='utf-8') as f:
        for convo in test_set:
            f.write(json.dumps(convo) + "\n")
            
    print(f"Saved {len(train_set)} to {TRAIN_FILE}")
    print(f"Saved {len(test_set)} to {TEST_FILE}")

if __name__ == "__main__":
    main()
