# scripts/04_evaluate_json.py

import os
import json
import yaml
import fastjsonschema
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

def load_config(config_path="config/unsloth_config.yaml"):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing configuration file at {config_path}")
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

# Example generic schema for testing if the model outputs a valid code block or JSON structure
# Adjust this schema based on exactly what your model is fine-tuned to output
schema = {
    "type": "object",
    "properties": {
        "status": {"type": "string"}
    },
    "required": ["status"],
    "additionalProperties": False
}
validator = fastjsonschema.compile(schema)

def evaluate_output(model_output):
    """Evaluates the model's output for valid JSON and schema adherence."""
    try:
        # Tier 1: Syntax
        parsed_data = json.loads(model_output)
        
        # Tier 2: Schema
        validator(parsed_data)
        
        return "PERFECT: Valid JSON matching schema."
    except json.JSONDecodeError as e:
        return f"SYNTAX_ERROR: Not valid JSON. {str(e)}"
    except fastjsonschema.JsonSchemaException as e:
        return f"SCHEMA_ERROR: Valid JSON, but failed schema validation. {str(e)}"

def run_evaluation():
    print("Loading configurations...")
    config = load_config()
    
    adapter_path = os.path.join(config["training"]["output_dir"], "final_adapter")
    
    if not os.path.exists(adapter_path):
        print(f"Error: Could not find fine-tuned adapter at {adapter_path}")
        print("Please run 03_train_model.py first to train and save the model.")
        return
        
    print(f"Loading fine-tuned model from {adapter_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = adapter_path,
        max_seq_length = config["model"]["max_seq_length"],
        load_in_4bit = config["model"]["load_in_4bit"],
    )
    
    # Enable native 2x faster inference
    FastLanguageModel.for_inference(model)
    
    # Use the same chat template used during training
    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "chatml",
    )
    
    # Define a test prompt
    instruction = "Construct a TypeScript application that leverages Zod for schema-driven state transitions in an offline-first architecture, focusing on robustness and flexibility."
    context = "Mid-tier hardware with 4GB VRAM constraints, focus on efficient validation logic and minimal resource usage."
    
    print("\n--- Test Prompt ---")
    print(f"Instruction: {instruction}")
    print(f"Context: {context}")
    print("-------------------\n")
    
    user_content = f"{instruction}\n\nContext:\n{context}" if context else instruction
    messages = [
        {"role": "user", "content": user_content}
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize = True,
        add_generation_prompt = True, # Must add generation prompt for inference
        return_tensors = "pt",
    ).to("cuda")
    
    print("Generating response (this may take a moment)...")
    outputs = model.generate(input_ids=inputs, max_new_tokens=256, use_cache=True)
    
    # Decode the output, stripping the prompt
    response_text = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    
    print("\n--- Model Response ---")
    print(response_text.strip())
    print("----------------------\n")
    
    # Check if the output contains markdown fences and extract inner code if so
    clean_text = response_text.strip()
    if clean_text.startswith("```json"):
        clean_text = clean_text.replace("```json", "").replace("```", "").strip()
    elif clean_text.startswith("```"):
        clean_text = clean_text.replace("```", "").strip()
        
    print("Evaluating Response...")
    result = evaluate_output(clean_text)
    print(f"Result: {result}")

if __name__ == "__main__":
    run_evaluation()
