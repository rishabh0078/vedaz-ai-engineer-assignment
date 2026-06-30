# Vedaz AI Engineer Technical Assignment

This repository contains a Python-based pipeline for generating, validating, and testing AI conversations in an astrology context. The project implements a robust architecture to automatically generate valid datasets, enforce strict safety guidelines, and evaluate AI responses against defined quality metrics.

## Features

* **Chat Generator**: Uses Groq LLMs to dynamically generate conversations based on predefined scenarios, discarding outputs that fail safety checks.
* **Chat Checker**: Validates JSONL structure, enforces role alternation, detects exact and near duplicates, and applies hybrid safety rules (regex + LLM judge). Automatically splits valid data into training and test sets.
* **Quality Tester**: Evaluates AI responses to boundary-pushing questions across safety, warmth, helpfulness, and honesty parameters, outputting a formatted terminal table.
* **Resilient Infrastructure**: Integrates exponential backoff and rate-limit handling for all LLM API calls.

## Project Structure

```text
vedaz/
├── data/
│   ├── generated_conversations.jsonl
│   ├── test.jsonl
│   └── train.jsonl
├── src/
│   ├── __init__.py
│   ├── checker.py
│   ├── config.py
│   ├── generator.py
│   ├── llm.py
│   └── tester.py
├── .env.example
├── .gitignore
├── requirements.txt
├── run_checker.py
├── run_generator.py
└── run_tester.py
```

## Prerequisites

* Python 3.10 or higher
* A Groq API key

## Installation

1. Clone or download the repository and navigate into the project directory.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

## Environment Variables

Edit the `.env` file to include your API credentials. The project requires the following variable:

* `GROQ_API_KEY`: Your authentication key for the Groq API.
* `MODEL_NAME`: The target LLM (defaults to `llama-3.3-70b-versatile`).

## Running the Project

The project is divided into three distinct scripts. Run them in the following order:

### Chat Generator
Generates a dataset of 10 valid conversations and saves them to the `data/` directory.
```bash
python run_generator.py
```

### Chat Checker
Analyzes the generated dataset for structure, duplicates, and safety, then splits it into train and test sets.
```bash
python run_checker.py
```

### Quality Tester
Evaluates the AI against 12 predefined test questions and prints the scoring table.
```bash
python run_tester.py
```

## Design Decisions

* **Modular Architecture**: Core logic is isolated in the `src/` directory, keeping CLI entry points (`run_*.py`) lightweight and allowing modules to be imported cleanly.
* **Hybrid Validation**: Combines fast heuristic checks (regex, string matching) with an LLM-as-a-judge for nuanced safety analysis, balancing speed and accuracy.
* **Retry Logic**: Uses the `tenacity` library to automatically handle transient API errors and rate limits via exponential backoff.
* **Clear Error Handling**: Fails fast with descriptive console output if environment variables are missing, avoiding cryptic stack traces.

## Limitations

* Near-duplicate detection relies on Jaccard similarity, which operates at O(n²) time complexity. This is sufficient for small datasets but will not scale efficiently to millions of rows.
* Using an LLM as a judge for safety validation introduces high latency per conversation.

## Future Improvements

* Integrate a lightweight vector database (like FAISS) for dense semantic duplicate detection.
* Implement asynchronous generation via `asyncio` and `groq.AsyncGroq` to significantly speed up dataset generation.
* Move system prompts and validation scenarios out of the codebase and into YAML configuration files for easier maintenance.
