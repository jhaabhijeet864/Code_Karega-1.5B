import json
import os
import random
from datasets import load_dataset

def format_magicoder(row):
    return {
        "messages": [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]}
        ]
    }

def format_custom_data(row):
    user_content = f"Context: {row.get('context', '')}\n\nInstruction: {row.get('instruction', '')}"
    
    raw_code = row.get("response", "")
    assistant_content = f"```python\n{raw_code}\n```"
    
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }

def main():
    output_file = "data/processed/v3_train_data.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    final_dataset = []
    
    print("Fetching and processing Magicoder-Evol-Instruct (Filtering purely for Python/TypeScript logic)...")
    magicoder = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    
    # We will aggressively filter to only include advanced backend languages and exclude web frameworks
    banned_keywords = ["html", "css", "react", "vue", "angular", "tailwind", "bootstrap", "jsx", "tsx", "component"]
    required_keywords = ["python", "typescript", "api", "cli", "agent", "tool", "parse", "algorithm", "json", "async"]
    
    filtered_magicoder = []
    for row in magicoder:
        text = (row["instruction"] + " " + row["response"]).lower()
        
        # Must NOT contain web dev stuff
        if any(b in text for b in banned_keywords):
            continue
            
        # MUST contain backend / agentic stuff
        if any(r in text for r in required_keywords):
            filtered_magicoder.append(row)

    print(f"Filtered Magicoder down to {len(filtered_magicoder)} high-IQ backend rows.")
    
    random.seed(42)
    random.shuffle(filtered_magicoder)
    
    # Select top 8000 for training to keep VRAM usage manageable
    for row in filtered_magicoder[:8000]:
        final_dataset.append(format_magicoder(row))
        
    print("Processing Custom Agentic Data...")
    custom_data_path = "data/raw/raw_generated_data.md"
    if os.path.exists(custom_data_path):
        with open(custom_data_path, 'r', encoding='utf-8') as f:
            content = f.read()
            import re
            pattern = re.compile(r'"instruction"\s*:\s*"(.*?)",\s*"context"\s*:\s*"(.*?)",\s*"response"\s*:\s*"(.*?)"', re.DOTALL)
            matches = pattern.findall(content)
            print(f"Regex extracted {len(matches)} custom agentic rows.")
            
            for inst, ctx, resp in matches:
                inst = inst.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t').replace('\\\\', '\\')
                ctx = ctx.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t').replace('\\\\', '\\')
                resp = resp.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t').replace('\\\\', '\\')
                
                # Filter out generic frontend data from custom data too!
                text = (inst + " " + ctx + " " + resp).lower()
                if any(b in text for b in banned_keywords):
                    continue
                    
                final_dataset.append(format_custom_data({
                    "instruction": inst,
                    "context": ctx,
                    "response": resp
                }))
    
    print("Shuffling final V3 dataset...")
    random.shuffle(final_dataset)
    
    print(f"Saving {len(final_dataset)} rows to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for row in final_dataset:
            f.write(json.dumps(row) + "\n")
            
    print("CodeKarega 3.0 Dataset preparation complete!")

if __name__ == "__main__":
    main()
