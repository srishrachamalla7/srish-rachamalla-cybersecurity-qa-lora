import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from utils import MODEL_ID, ADAPTER_PATH

def load_model():
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    return model, tokenizer

def generate_response(model, tokenizer, question, system_prompt=None):
    if system_prompt is None:
        system_prompt = "You are a cybersecurity expert. Provide accurate and helpful answers."
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
    
    input_ids = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids, 
            max_new_tokens=200, 
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("assistant")[-1].strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True, help="Cybersecurity question")
    args = parser.parse_args()
    
    print("Loading model...")
    model, tokenizer = load_model()
    
    print(f"\nQuestion: {args.query}")
    answer = generate_response(model, tokenizer, args.query)
    print(f"\nAnswer: {answer}")

if __name__ == "__main__":
    main()
