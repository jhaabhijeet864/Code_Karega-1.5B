# scripts/00_generate_data.py

import os
import time

try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Please install the NEW Google GenAI package: pip install google-genai")
    exit(1)

# Configure your Google API key here
API_KEY = os.environ.get("GOOGLE_API_KEY", "your-google-api-key-here")

# Initialize the new Gemini client
client = genai.Client(api_key=API_KEY)

# Auto-detect a working model since 1.5-flash threw a 404 on this key
MODEL_NAME = "gemini-1.5-flash"
try:
    models = list(client.models.list())
    available = [m.name for m in models]
    fallback_candidates = ['models/gemini-2.5-flash', 'models/gemini-2.0-flash-exp', 'models/gemini-1.5-flash-latest', 'models/gemini-1.5-flash', 'models/gemini-1.5-pro-latest', 'models/gemini-1.5-pro', 'models/gemini-pro']
    for candidate in fallback_candidates:
        if candidate in available or candidate.replace('models/', '') in available:
            MODEL_NAME = candidate.replace('models/', '')
            break
    else:
        # Just pick the first gemini model if we can't find the exact matches
        for m in available:
            if 'gemini' in m.lower():
                MODEL_NAME = m.replace('models/', '')
                break
except Exception as e:
    print(f"Could not auto-detect models: {e}")

print(f"🧠 Auto-selected model: {MODEL_NAME}")

PROMPT_TEMPLATE = """You are an expert synthetic data engine generating a highly specialized training dataset for a 1.5B parameter AI/ML and Agentic Coding model.

Target Languages:
- Python (Focus: PyTorch, local LLM tooling, native OS-level automation, background daemon threading, OpenCV/MediaPipe).
- TypeScript (Focus: Zod schemas, Vercel AI SDK, strict agent state machines, local CLI tool interfaces).

Generate exactly 20 NEW, highly advanced examples. 
DO NOT generate anything related to basic JSON parsing, standard token bucket rate limiting, simple cosine similarity, basic RoPE embeddings, standard prompt truncation, standard API retries, or sliding window attention masks.

Focus entirely on unexplored edge cases for local, offline-first architectures running on mid-tier hardware (e.g., 4GB VRAM).

Output Format: You must output exactly ONE valid JSON array of objects. Do not write introductory or concluding conversational text. Do not wrap in markdown blocks, just raw JSON.

Each object must follow this exact schema:
{
  "instruction": "A clear, concise engineering task.",
  "context": "Specific frameworks and hardware boundaries.",
  "response": "Flawless, production-grade, highly optimized code. Max 15 lines. Golfed and dense."
}
"""

def generate_batch() -> str:
    print(f"Requesting batch from {MODEL_NAME}...")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=PROMPT_TEMPLATE,
        config=types.GenerateContentConfig(
            system_instruction="You are a specialized code data synthesis engine. Output ONLY valid JSON arrays. No markdown, no explanations.",
            temperature=0.7,
        )
    )
    return response.text

def main():
    # 10,000 lines in the raw file equals roughly 2,000 examples (5 lines per example).
    target_examples = 2000 
    batch_size = 20
    examples_generated = 0
    output_file = "data/raw/raw_generated_data.md"
    
    print(f"🚀 Starting synthetic data augmentation pipeline with the NEW Google GenAI SDK.")
    print(f"Target: {target_examples} examples (approx 10,000 lines).")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Open in append mode so we never overwrite your existing golden data!
    with open(output_file, "a", encoding="utf-8") as f:
        while examples_generated < target_examples:
            try:
                raw_json = generate_batch()
                
                # We wrap the LLM's raw JSON in markdown block so your 
                # 01_extract_to_jsonl.py script can isolate and parse it perfectly.
                f.write("\n```json\n")
                f.write(raw_json.strip())
                f.write("\n```\n")
                
                examples_generated += batch_size
                print(f"✅ Generated {examples_generated}/{target_examples} examples.")
                
                # Sleep to respect rate limits (adjust based on your Google API quota)
                time.sleep(4)
                
            except Exception as e:
                print(f"❌ Error during generation: {e}")
                print("Retrying in 5 seconds...")
                time.sleep(5)
                
    print("🎉 Data augmentation complete!")
    print("Run `make data` (or `python scripts/01_extract_to_jsonl.py`) to extract, lint, and move these into your final JSONL dataset.")

if __name__ == "__main__":
    main()
