import json
import os
from transformers import AutoTokenizer

def filter_and_lint(input_file, output_file, max_tokens=1500):
    print("Loading Qwen tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
    
    seen_responses = set()
    total_entries = 0
    valid_entries = 0
    duplicate_drops = 0
    token_drops = 0
    markdown_drops = 0

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    print(f"Processing {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            if not line.strip():
                continue
                
            total_entries += 1
            
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
                
            raw_response = data.get("response", "")
            if not isinstance(raw_response, str):
                continue
            response_text = raw_response.strip()
            
            # 1. Syntax Scrubbing (Markdown Fences)
            if "```" in response_text:
                markdown_drops += 1
                continue
                
            # 2. Exact Match Deduplication
            if response_text in seen_responses:
                duplicate_drops += 1
                continue
            
            # 3. VRAM Armor (Token Limit)
            full_text = f"{data.get('instruction', '')}\n{data.get('context', '')}\n{response_text}"
            token_count = len(tokenizer.encode(full_text))
            
            if token_count > max_tokens:
                token_drops += 1
                continue
                
            # Save golden data
            seen_responses.add(response_text)
            f_out.write(json.dumps(data) + "\n")
            valid_entries += 1

    print("\n" + "="*40)
    print(" [DATASET VALIDATION REPORT]")
    print("="*40)
    print(f"Total Raw Entries:       {total_entries}")
    print(f"Dropped (Duplicates):   -{duplicate_drops}")
    print(f"Dropped (Markdown):     -{markdown_drops}")
    print(f"Dropped (>1500 Tokens): -{token_drops}")
    print("-" * 40)
    print(f"Final Golden Dataset:    {valid_entries}")
    print("="*40)

if __name__ == "__main__":
    # Updated to point to the staging file created by 01_extract_to_jsonl.py
    input_path = "data/processed/staging_train_data.jsonl" 
    output_path = "data/processed/final_train_data.jsonl"
    
    filter_and_lint(input_path, output_path)
