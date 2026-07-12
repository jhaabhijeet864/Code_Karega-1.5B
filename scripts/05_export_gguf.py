# scripts/05_export_gguf.py
import torch
for _bits in range(1, 8):
    _attr = f"int{_bits}"
    if not hasattr(torch, _attr):
        setattr(torch, _attr, torch.int8)

import os
import yaml
from unsloth import FastLanguageModel

BASE_DIR = "D:/Coding/Projects/CodeKarega_1.5B"

def load_config(config_path=os.path.join(BASE_DIR, "config/unsloth_config.yaml")):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def export_model():
    config = load_config()
    adapter_path = os.path.join(BASE_DIR, config["training"]["output_dir"], "final_adapter")
    
    print(f"Loading model from {adapter_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = adapter_path,
        max_seq_length = config["model"]["max_seq_length"],
        load_in_4bit = True,
    )
    
    # Export to GGUF format for Ollama
    # q4_k_m is a great balance between size and quality
    output_gguf_path = "E:/CodeKarega_2.0_gguf"
    print(f"Exporting to GGUF (this will take a while as it merges the LoRA and converts formats)...")
    
    model.save_pretrained_gguf(
        output_gguf_path, 
        tokenizer, 
        quantization_method = "f16"
    )
    print(f"\n✅ Successfully exported GGUF to {output_gguf_path}")
    print("You can now import this into Ollama!")

if __name__ == "__main__":
    export_model()
