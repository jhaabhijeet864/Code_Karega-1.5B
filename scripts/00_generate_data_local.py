# scripts/00_generate_data_local.py

import os
import time
import requests

MODEL_NAME = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"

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
    print(f"Requesting batch from local model {MODEL_NAME} via Ollama...")
    
    payload = {
        "model": MODEL_NAME,
        "prompt": PROMPT_TEMPLATE,
        "system": "You are a specialized code data synthesis engine. Output ONLY valid JSON arrays. No markdown, no explanations.",
        "stream": False,
        "options": {
            "temperature": 0.7
        }
    }
    
    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()
    
    data = response.json()
    return data.get("response", "")

def main():
    # 10,000 lines in the raw file equals roughly 2,000 examples (5 lines per example).
    target_examples = 2000 
    batch_size = 20
    examples_generated = 0
    output_file = "data/raw/raw_generated_data.md"
    
    print(f"Starting synthetic data augmentation pipeline with Local Ollama ({MODEL_NAME}).")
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
                f.flush() # Force write to disk so it updates immediately in VSCode/Editor
                
                examples_generated += batch_size
                print(f"Generated {examples_generated}/{target_examples} examples.")
                
            except requests.exceptions.ConnectionError:
                print("Error: Could not connect to Ollama. Make sure Ollama is running locally on port 11434.")
                print("Retrying in 5 seconds...")
                time.sleep(5)
            except Exception as e:
                print(f"Error during generation: {e}")
                print("Retrying in 5 seconds...")
                time.sleep(5)
                
    print("Data augmentation complete!")
    print("Run `make data` (or `python scripts/01_extract_to_jsonl.py`) to extract, lint, and move these into your final JSONL dataset.")

if __name__ == "__main__":
    main()
