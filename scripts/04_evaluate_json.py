# scripts/04_evaluate_json.py

import torch
for _bits in range(1, 8):
    _attr = f"int{_bits}"
    if not hasattr(torch, _attr):
        setattr(torch, _attr, torch.int8) # Monkey patch for torchao on torch 2.5.1

import os
import yaml
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

# Rich for beautiful terminal output
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()

def load_config(config_path="config/unsloth_config.yaml"):
    if not os.path.exists(config_path):
        console.print(f"[bold red]Error:[/bold red] Missing configuration file at {config_path}")
        return None
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def run_evaluation():
    console.rule("[bold blue]🚀 CodeKarega 1.5B Evaluation 🚀[/bold blue]")
    
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        task1 = progress.add_task("[yellow]Loading configurations...", total=None)
        config = load_config()
        if not config: return
        
        adapter_path = os.path.join(config["training"]["output_dir"], "final_adapter")
        
        if not os.path.exists(adapter_path):
            progress.stop()
            console.print(f"[bold red]Error:[/bold red] Could not find fine-tuned adapter at {adapter_path}")
            console.print("Please run 03_train_model.py first to train and save the model.")
            return
            
        progress.update(task1, description=f"[green]Loading fine-tuned model from {adapter_path}...")
        
        # Suppress Unsloth print spam for a cleaner UI
        import sys, io
        original_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name = adapter_path,
                max_seq_length = config["model"]["max_seq_length"],
                load_in_4bit = config["model"]["load_in_4bit"],
            )
            FastLanguageModel.for_inference(model)
            tokenizer = get_chat_template(tokenizer, chat_template = "chatml")
        finally:
            sys.stdout = original_stdout

        progress.update(task1, description="[bold green]Model loaded successfully! ✔️[/bold green]")
        progress.stop()

    # Define a test prompt
    instruction = "Construct a TypeScript application that leverages Zod for schema-driven state transitions in an offline-first architecture, focusing on robustness and flexibility."
    context = "Mid-tier hardware with 4GB VRAM constraints, focus on efficient validation logic and minimal resource usage."
    
    prompt_text = Text()
    prompt_text.append("Instruction: ", style="bold cyan")
    prompt_text.append(f"{instruction}\n")
    prompt_text.append("Context: ", style="bold magenta")
    prompt_text.append(f"{context}")
    
    console.print(Panel(prompt_text, title="[bold]Test Prompt[/bold]", border_style="blue"))

    user_content = f"{instruction}\n\nContext:\n{context}" if context else instruction
    messages = [{"role": "user", "content": user_content}]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize = True,
        add_generation_prompt = True,
        return_tensors = "pt",
    ).to("cuda")
    
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        task2 = progress.add_task("[cyan]Generating response from model...", total=None)
        
        # Suppress huggingface warnings about attention_mask/max_length
        import warnings
        warnings.filterwarnings("ignore")
        
        outputs = model.generate(
            input_ids=inputs, 
            max_new_tokens=512, 
            use_cache=True, 
            pad_token_id=tokenizer.eos_token_id # Fix attention mask warning
        )
        
        response_text = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True).strip()
        response_text = response_text.replace("\\n", "\n")
        progress.update(task2, description="[bold green]Generation complete! ✔️[/bold green]")

    console.print("\n")
    
    # Beautiful Syntax Highlighting for the Code Output
    syntax = Syntax(response_text, "typescript", theme="monokai", line_numbers=True, word_wrap=True)
    console.print(Panel(syntax, title="[bold green]Model Output[/bold green]", border_style="green", expand=False))
    
    console.print("\n[bold yellow]🎉 Evaluation finished successfully![/bold yellow]\n")

if __name__ == "__main__":
    run_evaluation()
