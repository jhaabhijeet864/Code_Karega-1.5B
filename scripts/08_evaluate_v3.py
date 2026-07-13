import torch
from unsloth import FastLanguageModel

def main():
    print("🧠 Loading CodeKarega 3.0 (The Agentic Prodigy)...")
    
    # Load the base model with the V3 adapter applied
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="models/runs/v3/final_adapter",
        max_seq_length=512,
        dtype=None,
        load_in_4bit=True,
    )
    
    # Enable native 2x faster inference
    FastLanguageModel.for_inference(model)

    print("\n✅ Model Loaded Successfully!")
    
    # The ultimate Agentic Tool-Calling Test Prompt
    prompt = """You have access to the following two tools:
1. `get_stock_price(ticker: str)` -> Returns the current price of a stock in USD.
2. `execute_trade(action: str, ticker: str, amount: int)` -> Executes a buy or sell order.

User Request: "Check the price of NVDA. If it is below $100, buy 50 shares immediately."

Please output your reasoning inside a <thought> block before executing any code or tool calls.
"""

    messages = [
        {"role": "user", "content": prompt}
    ]
    
    # Apply ChatML format
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")
    
    print("\n🔍 Running Evaluation (Watch for the <thought> block)...\n")
    print("-" * 50)
    
    # Generate the response
    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=256,
        use_cache=True,
        temperature=0.3 # Low temp for logical consistency
    )
    
    response = tokenizer.batch_decode(outputs)[0]
    
    # Print only the assistant's response part to keep it clean
    response_clean = response.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "")
    print(response_clean)
    print("-" * 50)
    print("\n🏆 Evaluation Complete!")

if __name__ == "__main__":
    main()
