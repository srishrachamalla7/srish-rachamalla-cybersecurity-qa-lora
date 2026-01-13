# Cybersecurity Q&A Fine-Tuning with LoRA

Fine-tuned LLaMA-3.2-1B on cybersecurity Q&A using LoRA and 4-bit quantization.

## Dataset

**Source:** [Cybersecurity-Dataset-Fenrir-v2.0](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0)

| Split | Samples |
|-------|---------|
| Train | 2500 |
| Validation | 100 |
| Total (original) | 4000+ |

**Preprocessing:**
- 80/20 train/validation split with seed=42
- Chat template formatting with system/user/assistant roles
- Tokenized with padding to max_length=512

## Model

**Base Model:** [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)

**Why this model:**
- 1B parameters fits well under 3B limit
- Instruction-tuned variant works better for Q&A
- Efficient enough to train on free T4 GPU with 4-bit quantization

**Hardware:** Google Colab T4 GPU (15GB VRAM)

## LoRA Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Rank (r) | 32 | Higher rank for better adaptation capacity |
| Alpha | 64 | 2x rank for stable scaling |
| Dropout | 0.05 | Light regularization |
| Target Modules | q_proj, v_proj, k_proj, o_proj, gate_proj, up_proj, down_proj | All attention + MLP layers |

**Trainable Parameters:** 22,544,384 / 1,258,358,784 (1.79%)

## Training

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 2 |
| Gradient Accumulation | 4 |
| Effective Batch | 8 |
| Learning Rate | 1e-4 |
| Max Steps | 200 |
| Warmup Steps | 20 |
| Optimizer | paged_adamw_8bit |

**Quantization:** 4-bit NF4 (bitsandbytes)

**Training Time:** ~10 minutes on T4

**Loss Progression:**
```
Step 20:  2.7315
Step 100: 1.0724
Step 200: 0.9478
```

## Results

| Metric | Baseline | Fine-tuned | Improvement |
|--------|----------|------------|-------------|
| ROUGE-1 | 0.1661 | 0.2382 | +0.0721 |
| ROUGE-2 | 0.0373 | 0.0801 | +0.0428 |
| ROUGE-L | 0.0921 | 0.1394 | +0.0473 |

**Analysis:**
- ~43% improvement in ROUGE-1 over baseline
- Model learned domain-specific terminology and response patterns
- No overfitting observed (train loss steadily decreased)
- Some responses still verbose compared to ground truth

**Limitations:**
- Limited to 512 token context
- May hallucinate on topics outside training distribution
- Responses can be generic for highly specific technical questions

## Setup

```bash
pip install -r requirements.txt
```

Note: Tested on Google Colab with T4 GPU. For local setup, ensure CUDA is available.

## Usage

### Training
```bash
python src/train.py
```

### Evaluation
```bash
python src/evaluate.py
```

### Inference
```bash
python src/inference.py --query "What is a SQL injection attack?"
```

## Project Structure

```
cybersecurity-qa-lora/
├── src/
│   ├── train.py          # Training script
│   ├── evaluate.py       # Evaluation with ROUGE metrics
│   ├── inference.py      # Interactive inference
│   └── utils.py          # Shared config and helpers
├── results/
│   ├── metrics.json      # Evaluation metrics
│   ├── sample_predictions.txt
│   └── training_logs.txt
├── requirements.txt
└── README.md
```
