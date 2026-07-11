# scripts/03_train_model.py
import torch
for _bits in range(1, 8):
    _attr = f"int{_bits}"
    if not hasattr(torch, _attr):
        setattr(torch, _attr, torch.int8) # Monkey patch for torchao on torch 2.5.1


import os
import yaml
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments

def load_config(config_path="config/unsloth_config.yaml"):
    """Loads training hyperparameters from the YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing configuration file at {config_path}")
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def main():
    # 1. Load Configurations
    print("[1/5] Loading configurations...")
    config = load_config()
    
    # 2. Initialize the 4-bit Base Model
    print(f"[2/5] Loading base model {config['model']['base_name']} in 4-bit...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = config["model"]["base_name"],
        max_seq_length = config["model"]["max_seq_length"],
        load_in_4bit = config["model"]["load_in_4bit"],
        dtype = None, # Unsloth auto-detects the best precision for your GPU
    )

    # Apply Qwen's specific ChatML template to the tokenizer
    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "chatml",
    )

    # 3. Attach LoRA Adapters
    print("[3/5] Attaching LoRA adapters for VRAM optimization...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = config["lora"]["r"],
        target_modules = config["lora"]["target_modules"],
        lora_alpha = config["lora"]["alpha"],
        lora_dropout = config["lora"]["dropout"],
        bias = "none",
        use_gradient_checkpointing = "unsloth", # Critical: saves ~30% VRAM
        random_state = 3407,
    )

    # 4. Load and Format Dataset
    print("[4/5] Loading and formatting dataset...")
    dataset = load_dataset("json", data_files="data/processed/final_train_data.jsonl", split="train")

    def format_prompt(examples):
        """Transforms instruction/context/response into Qwen's native ChatML structure."""
        instructions = examples["instruction"]
        contexts = examples["context"]
        responses = examples["response"]
        
        formatted_texts = []
        for inst, ctx, resp in zip(instructions, contexts, responses):
            # Combine instruction and context for the user prompt
            user_content = f"{inst}\n\nContext:\n{ctx}" if ctx else inst
            
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": resp}
            ]
            # Convert to standard ChatML string
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            formatted_texts.append(text)
            
        return {"text": formatted_texts}

    # Apply formatting and drop the old columns to save memory
    dataset = dataset.map(format_prompt, batched=True, remove_columns=["instruction", "context", "response"])

    # 5. Initialize Trainer and Execute
    print("[5/5] Initializing SFTTrainer...")
    
    # Check if your specific RTX 2050 supports bfloat16 (Ampere architecture usually does)
    use_bf16 = is_bfloat16_supported()
    
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = config["model"]["max_seq_length"],
        dataset_num_proc = 2,
        packing = False, # Keep false to prevent unexpected memory spikes during token packing
        args = TrainingArguments(
            per_device_train_batch_size = config["training"]["batch_size"],
            gradient_accumulation_steps = config["training"]["gradient_accumulation_steps"],
            warmup_steps = 10,
            num_train_epochs = config["training"]["epochs"],
            learning_rate = float(config["training"]["learning_rate"]),
            # Automatically use the most efficient precision your GPU supports
            fp16 = not use_bf16,
            bf16 = use_bf16,
            logging_steps = 1,
            optim = "adamw_8bit", # Critical: Uses 8-bit Adam to significantly reduce optimizer VRAM state
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = config["training"]["output_dir"],
            report_to = "none", # Disable wandb for local-only logging
        ),
    )

    print("🚀 Starting training loop... Watch your VRAM!")
    trainer_stats = trainer.train()
    
    print("\n✅ Training Complete!")
    print(f"Time: {trainer_stats.metrics['train_runtime']} seconds")
    
    # Save the specialized adapter weights
    save_path = os.path.join(config["training"]["output_dir"], "final_adapter")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"💾 Adapters saved successfully to: {save_path}")

if __name__ == "__main__":
    main()