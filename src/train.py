import torch
import gc
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForLanguageModeling
)
from peft import get_peft_model, prepare_model_for_kbit_training
from utils import MODEL_ID, DATASET_ID, ADAPTER_PATH, get_bnb_config, format_chat_template, get_lora_config

def main():
    print("Loading dataset...")
    dataset = load_dataset(DATASET_ID, split="train")
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    print(f"Train: {len(dataset['train'])}, Val: {len(dataset['test'])}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = get_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    peft_config = get_lora_config()
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    fmt_fn = lambda row: format_chat_template(row, tokenizer)
    train_dataset = dataset["train"].select(range(2500)).map(fmt_fn, remove_columns=dataset["train"].column_names)
    eval_dataset = dataset["test"].select(range(100)).map(fmt_fn, remove_columns=dataset["test"].column_names)

    training_args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=200,
        learning_rate=1e-4,
        logging_steps=20,
        optim="paged_adamw_8bit",
        fp16=True,
        report_to="none",
        warmup_steps=20,
        save_strategy="no",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Training...")
    trainer.train()

    model.save_pretrained(ADAPTER_PATH)
    tokenizer.save_pretrained(ADAPTER_PATH)
    print(f"Saved to {ADAPTER_PATH}")

    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    main()
