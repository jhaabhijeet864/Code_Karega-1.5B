# scripts/02_filter_and_lint.py

import json
import os
import ast
from transformers import AutoTokenizer

def is_valid_python(code_str):
    """Lightweight syntax verification for Python."""
    try:
        ast.parse(code_str)
        return True
    except SyntaxError:
        return False

def filter_and_lint(input_jsonl, output_jsonl, max_tokens=1500):
    print(f"Loading tokenizer for Qwen/Qwen2.5-Coder-1.5B...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
    
    valid_entries = 0
    total_entries = 0
    
    seen_responses = set()
    syntax_dropped = 0
    duplicate_dropped = 0
    
    if not os.path.exists(input_jsonl):
        print(f"Input file {input_jsonl} not found. Run 01_extract_to_jsonl.py first.")
        return

    with open(input_jsonl, 'r', encoding='utf-8') as f_in, \
         open(output_jsonl, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            if not line.strip():
                continue
                
            total_entries += 1
            try:
                data = json.loads(line.strip())
            except json.JSONDecodeError:
                print("Skipping invalid JSON line.")
                continue
            
            # Basic validation of expected keys
            if not all(k in data for k in ["instruction", "context", "response"]):
                print("Skipping line with missing keys.")
                continue
                
            # Ensure the response is actually a string
            if not isinstance(data["response"], str):
                print("Skipping line: response is not a string.")
                continue
                
            response_text = data["response"].strip()
            
            # Syntax Scrubbing
            if "```" in response_text:
                syntax_dropped += 1
                continue
                
            # Exact Match Deduplication
            if response_text in seen_responses:
                duplicate_dropped += 1
                continue
            seen_responses.add(response_text)
                
            # Code Linter: Lightweight syntax verification
            # If the context mentions python, we do an AST check
            context_lower = data["context"].lower()
            if "python" in context_lower:
                if not is_valid_python(data["response"]):
                    print("Skipping line due to invalid Python syntax.")
                    continue
                
            # Count tokens of response
            tokens = tokenizer(data["response"])["input_ids"]
            if len(tokens) <= max_tokens:
                f_out.write(json.dumps(data) + "\n")
                valid_entries += 1
            else:
                print(f"Skipping line exceeding {max_tokens} tokens (Found {len(tokens)}).")
                
    print(f"Filtering complete. Processed {total_entries} entries.")
    print(f"  - Dropped (Markdown Fences): {syntax_dropped}")
    print(f"  - Dropped (Exact Duplicates): {duplicate_dropped}")
    print(f"  - Kept Valid Entries: {valid_entries}")

if __name__ == "__main__":
    input_file = "data/processed/staging_train_data.jsonl"
    output_file = "data/processed/final_train_data.jsonl"
    filter_and_lint(input_file, output_file)
