import torch
import json
import gc
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import evaluate
from utils import MODEL_ID, DATASET_ID, ADAPTER_PATH

def run_evaluation(model, tokenizer, data, num_samples=20):
    rouge = evaluate.load("rouge")
    preds, refs = [], []
    samples = data.select(range(num_samples))
    
    results_text = []
    
    for i, item in enumerate(samples):
        messages = [
            {"role": "system", "content": item['system']},
            {"role": "user", "content": item['user']}
        ]
        input_ids = tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, 
            return_tensors="pt"
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids, 
                max_new_tokens=100, 
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                temperature=0.1,
                top_p=0.9
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        pred = response.split("assistant")[-1].strip()
        
        preds.append(pred)
        refs.append(item['assistant'])
        
        results_text.append({
            "question": item['user'],
            "prediction": pred,
            "ground_truth": item['assistant']
        })
        
        if i < 5:
            print(f"\n[Sample {i+1}]")
            print(f"Q: {item['user'][:80]}...")
            print(f"Pred: {pred[:80]}...")
            print(f"True: {item['assistant'][:80]}...")

    return rouge.compute(predictions=preds, references=refs), results_text

def main():
    torch.cuda.empty_cache()
    gc.collect()
    
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("Loading adapter...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    print("Loading test data...")
    dataset = load_dataset(DATASET_ID, split="train")
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    
    metrics, sample_results = run_evaluation(model, tokenizer, dataset["test"], num_samples=20)
    
    baseline = {"rouge1": 0.1661, "rouge2": 0.0373, "rougeL": 0.0921}
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"{'Metric':<12} | {'Baseline':<10} | {'Fine-tuned':<10} | {'Gain':<10}")
    print("-" * 50)
    print(f"{'ROUGE-1':<12} | {baseline['rouge1']:<10.4f} | {metrics['rouge1']:<10.4f} | {metrics['rouge1'] - baseline['rouge1']:+.4f}")
    print(f"{'ROUGE-2':<12} | {baseline['rouge2']:<10.4f} | {metrics['rouge2']:<10.4f} | {metrics['rouge2'] - baseline['rouge2']:+.4f}")
    print(f"{'ROUGE-L':<12} | {baseline['rougeL']:<10.4f} | {metrics['rougeL']:<10.4f} | {metrics['rougeL'] - baseline['rougeL']:+.4f}")
    print("="*50)

    output = {
        "baseline": baseline,
        "fine_tuned": {k: round(v, 4) for k, v in metrics.items()},
        "improvement": {
            "rouge1": round(metrics['rouge1'] - baseline['rouge1'], 4),
            "rouge2": round(metrics['rouge2'] - baseline['rouge2'], 4),
            "rougeL": round(metrics['rougeL'] - baseline['rougeL'], 4)
        }
    }
    
    with open("results/metrics.json", "w") as f:
        json.dump(output, f, indent=2)
    
    with open("results/sample_predictions.txt", "w") as f:
        for i, r in enumerate(sample_results[:10]):
            f.write(f"[Sample {i+1}]\n")
            f.write(f"Question: {r['question']}\n")
            f.write(f"Prediction: {r['prediction']}\n")
            f.write(f"Ground Truth: {r['ground_truth']}\n")
            f.write("-"*50 + "\n\n")
    
    print("Results saved to results/")

if __name__ == "__main__":
    main()
