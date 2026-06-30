import os
from src.generator import generate_dataset

DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "generated_conversations.jsonl")
NUM_VALID = 10

def main():
    print(f"Starting Chat Generator to generate {NUM_VALID} valid conversations...")
    generate_dataset(NUM_VALID, OUTPUT_FILE)
    print("Done!")

if __name__ == "__main__":
    main()
