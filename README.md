<div align="center">
  
# 🦥 CodeKarega:1.5B

**A 100% offline, hyper-optimized local machine learning model engineered for 4GB VRAM.**

[![License](https://img.shields.io/badge/License-Apache_2.0/AGPL--3.0-blue.svg)](#)
[![Model Size](https://img.shields.io/badge/Model_Size-1.5B-orange.svg)](#)
[![VRAM Config](https://img.shields.io/badge/VRAM_Config-4GB_QLoRA-green.svg)](#)
[![Build Status](https://img.shields.io/badge/Build_Status-In_Public-purple.svg)](#)

</div>

---

## 🛠 Building in Public: Engineering Under Hard Constraints

Training modern LLMs doesn't have to require an A100 cluster. CodeKarega:1.5B is built on the philosophy of **extreme efficiency**. It is a hyper-optimized "Micro-Expert" fine-tuned over a 1.5B base architecture (Qwen2.5 / Llama 3.2), designed to run entirely offline on a standard consumer laptop.

### The Hard Constraints Matrix

| Target Hardware Specs | Optimization Stack |
| :--- | :--- |
| **GPU:** NVIDIA RTX 2050 | **Engine:** Unsloth Core |
| **VRAM Limit:** 4GB | **Quantization:** 4-bit (NF4) |
| **Environment:** Consumer Laptop | **Memory:** Gradient Checkpointing |
| **Connectivity:** 100% Offline | **Max Seq Length:** 2048 Tokens |

> [!TIP]
> **VRAM Budget Allocation Breakdown (Max: 4096 MB)**
> - **Base Model (4-bit):** ~1200 MB
> - **LoRA Adapters:** ~300 MB
> - **Optimizer States (Paged 8-bit AdamW):** ~1500 MB
> - **Activations & Context (2048 ctx):** ~800 MB
> - **Buffer Margin:** ~296 MB

---

## ⚡ Core Capabilities

Designed to be a utility engine rather than a generic chatbot, CodeKarega:1.5B is relentlessly focused on developer tasks.

- **Ultra-Fast Offline System Routing:** Instantly classify, route, and map intents locally without network latency.
- **Structural JSON Formatting:** Guaranteed valid JSON structures out-of-the-box for seamless API integrations and tool usage.
- **Low-Latency Execution:** Runs on bare-metal laptop hardware without incurring cloud compute bills or data privacy risks.
- **"Zero-Noise" Data Architecture:** Trained on rigorously sanitized, high-signal instruction pairs. The dataset is stripped of conversational filler to aggressively prevent hallucination and maximize instruction-following precision.

---

## 🚀 Quickstart

Get the model running on your local machine in under two minutes.

### 1. Clone the Repository
```bash
git clone https://github.com/jhaabhijeet864/Code_Karega-1.5B.git
cd Code_Karega-1.5B
```

### 2. Install Dependencies
We recommend using [`uv`](https://github.com/astral-sh/uv) for lightning-fast environment setup.

```bash
# Using uv (Recommended)
uv venv
uv pip install -r requirements.txt

# Or using standard pip
pip install -r requirements.txt
```

### 3. Launch Local Inference
```python
from unsloth import FastLanguageModel

# Load the optimized 4-bit model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="CodeKarega-1.5B",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Run fast inference
inputs = tokenizer(["Route this command to the nearest service:"], return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=64, use_cache=True)
print(tokenizer.batch_decode(outputs))
```

---

## 📈 Build in Public Log

We document every failure, breakthrough, and optimization directly in the open. 

### Development Timeline & Benchmarks

| Date | Phase | Loss | Peak VRAM | Notes |
| :--- | :--- | :--- | :--- | :--- |
| *[YYYY-MM-DD]* | Initial Setup | - | 3.8GB | Validated Unsloth + RTX 2050 stack. |
| *[YYYY-MM-DD]* | Dataset Prep | - | - | Filtered 10k structural JSON pairs (Zero-Noise). |
| *[YYYY-MM-DD]* | QLoRA Training | *0.XX* | 3.9GB | Stable training run at 2048 ctx. |

> *"True engineering is what happens when you hit a wall and decide to build a door."*

Follow the journey on X (Twitter) and star this repository to support local, offline AI development.
