import torch
from transformers import BitsAndBytesConfig

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
DATASET_ID = "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0"
ADAPTER_PATH = "cybersec_lora_final"

def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

def format_chat_template(row, tokenizer):
    messages = [
        {"role": "system", "content": row['system']},
        {"role": "user", "content": row['user']},
        {"role": "assistant", "content": row['assistant']}
    ]
    result = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        padding="max_length", 
        truncation=True, 
        max_length=512, 
        return_tensors="pt"
    )
    result = result[0]
    return {
        "input_ids": result,
        "attention_mask": [1 if x != tokenizer.pad_token_id else 0 for x in result],
        "labels": result.clone()
    }

def get_lora_config():
    from peft import LoraConfig
    return LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
