import json
import os
import random
from datasets import load_dataset

def format_magicoder(row):
    # Magicoder has 'instruction' and 'response'
    return {
        "messages": [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]}
        ]
    }

def format_codealpaca(row):
    # CodeAlpaca has 'instruction', 'input' (optional), and 'output'
    inst = row.get("instruction", "")
    inp = row.get("input", "")
    user_msg = f"{inst}\n{inp}".strip()
    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": row.get("output", "")}
        ]
    }

def format_custom_data(row):
    # Custom data has 'instruction', 'context', and 'response' (which is raw code)
    # We dynamically wrap the raw code in a markdown block based on the context to cure mode collapse.
    context = row.get("context", "").lower()
    
    lang = "python"
    if "typescript" in context or "vercel" in context:
        lang = "typescript"
    elif "sql" in context:
        lang = "sql"
    elif "html" in context:
        lang = "html"
        
    user_content = f"Context: {row.get('context', '')}\n\nInstruction: {row.get('instruction', '')}"
    
    # Wrap the raw code in markdown
    raw_code = row.get("response", "")
    assistant_content = f"```{(lang)}\n{raw_code}\n```"
    
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }

def main():
    output_file = "data/processed/v2_train_data.jsonl"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    final_dataset = []
    
    print("Fetching and processing Magicoder-Evol-Instruct (60%)...")
    magicoder = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    magicoder_sample = magicoder.shuffle(seed=42).select(range(9000))
    for row in magicoder_sample:
        final_dataset.append(format_magicoder(row))
        
    print("Fetching and processing CodeAlpaca (10%)...", flush=True)
    # Using CodeAlpaca instead of OpenHermes to avoid network streaming stalls
    alpaca = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    alpaca_sample = alpaca.shuffle(seed=42).select(range(1500))
    for row in alpaca_sample:
        final_dataset.append(format_codealpaca(row))

    print("Processing Custom Agentic Data (30%)...")
    custom_data_path = "data/raw/raw_generated_data.md"
    if os.path.exists(custom_data_path):
        with open(custom_data_path, 'r', encoding='utf-8') as f:
            content = f.read()
            import re
            # Extract all objects matching {"instruction": "...", "context": "...", "response": "..."}
            pattern = re.compile(r'"instruction"\s*:\s*"(.*?)",\s*"context"\s*:\s*"(.*?)",\s*"response"\s*:\s*"(.*?)"', re.DOTALL)
            matches = pattern.findall(content)
            print(f"Regex extracted {len(matches)} custom rows.")
            
            custom_count = 0
            for inst, ctx, resp in matches:
                # Unescape standard JSON string escapes
                inst = inst.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t').replace('\\\\', '\\')
                ctx = ctx.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t').replace('\\\\', '\\')
                resp = resp.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t').replace('\\\\', '\\')
                final_dataset.append(format_custom_data({
                    "instruction": inst,
                    "context": ctx,
                    "response": resp
                }))
                custom_count += 1
                if custom_count >= 4500:
                    break
    else:
        print(f"Warning: Custom data file not found at {custom_data_path}")
        
    print("Shuffling final dataset...")
    random.seed(42)
    random.shuffle(final_dataset)
    
    print(f"Saving {len(final_dataset)} rows to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for row in final_dataset:
            f.write(json.dumps(row) + "\n")
            
    print("CodeKarega 2.0 Dataset preparation complete!")

if __name__ == "__main__":
    main()
