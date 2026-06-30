import json
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential, RetryError
from src.config import GROQ_API_KEY, MODEL_NAME

if not GROQ_API_KEY:
    raise EnvironmentError(
        "\n\n❌  GROQ_API_KEY is not set!\n"
        "Please create a '.env' file in the project root with:\n"
        "  GROQ_API_KEY=your_actual_groq_key_here\n"
        "Get your free key at: https://console.groq.com/keys\n"
    )

client = Groq(api_key=GROQ_API_KEY)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def generate_text(prompt: str, system_prompt: str = "") -> str:
    if not client:
        raise ValueError("Groq client not initialized. Is GROQ_API_KEY set in .env?")
        
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,
    )
    return completion.choices[0].message.content

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def generate_json(prompt: str, system_prompt: str = "") -> dict:
    if not client:
        raise ValueError("Groq client not initialized. Is GROQ_API_KEY set in .env?")
        
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    # Ensure the prompt asks for JSON to use the JSON mode properly
    if "json" not in prompt.lower() and "json" not in system_prompt.lower():
        prompt += "\nOutput in JSON format."
        
    messages.append({"role": "user", "content": prompt})
    
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,
        response_format={"type": "json_object"}
    )
    
    response_content = completion.choices[0].message.content
    try:
        return json.loads(response_content)
    except json.JSONDecodeError:
        raise ValueError(f"Failed to parse JSON from response: {response_content}")
