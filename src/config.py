import os
from dotenv import load_dotenv

# Try to load .env first, if it doesn't exist, fallback to .env.example
if not load_dotenv():
    load_dotenv('.env.example')

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
