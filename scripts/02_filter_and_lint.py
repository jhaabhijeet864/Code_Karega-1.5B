# scripts/02_filter_and_lint.py

import json
import os
from transformers import AutoTokenizer

def filter_and_lint(input_jsonl, output_jsonl, max_tokens=1500):
    print(f"Loading tokenizer for Qwen/Qwen2.5-Coder-1.5B...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
    
    valid_entries = 0
    total_entries = 0
    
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
                
            # Count tokens of response
            tokens = tokenizer(data["response"])["input_ids"]
            if len(tokens) <= max_tokens:
                f_out.write(json.dumps(data) + "\n")
                valid_entries += 1
            else:
                print(f"Skipping line exceeding {max_tokens} tokens (Found {len(tokens)}).")
                
    print(f"Filtering complete. Processed {total_entries} entries, kept {valid_entries} valid entries.")

if __name__ == "__main__":
    input_file = "data/processed/final_train_data.jsonl"
    output_file = "data/processed/final_train_data_filtered.jsonl"
    filter_and_lint(input_file, output_file)
