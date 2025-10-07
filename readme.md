# 🌈 Rainbow Padding: Official PyTorch Implementation

Official PyTorch implementation of **Rainbow Padding**,  a simple yet powerful strategy that resolves `<eos>` overflow in diffusion language models (dLLMs).  

Visit our [Project page](https://ai-isl.github.io/rainbow-padding.html) and [arxiv](https://arxiv.org/abs/2510.03680) for paper if you are interested!

This repository provides a **step-by-step pipeline** for SFT LoRA training, evaluation using Rainbow Padding.

If you have any questions for training, please contact Dongjae (dongjae0324@yonsei.ac.kr)
for evaluation, contact Bumjun (quasar529@yonsei.ac.kr). 

---

## 1. Setup

### 1️⃣ Create the Conda Environment
```bash
conda env create -f environment.yml
```

### 2️⃣ Activate the Environment
```bash
conda activate rainbow
```

---

## 2. Dataset Preparation

We follow the curation recipe introduced in [Dream (arXiv:2508.15487)](https://arxiv.org/pdf/2508.15487).  
The training corpus consists of **0.5M public examples** curated from:

- [Tulu3 SFT Mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
- [SmolLM2 / SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)

Details are provided in *Appendix C.1* of the paper.

> ⚠️ Note: Specific SFT configurations for both **Dream** and **LLaDA** were not publicly released (to the best of our knowledge).

### 🔹 Option 1: Build the dataset from scratch
You can generate the tokenized dataset by running training code.  
However, curation with tokenization is time-consuming.

### 🔹 Option 2: Download pre-tokenized data (recommended)
You can directly download our preprocessed datasets from Google Drive:

```bash
# Same data with tokenization per model type.

# Dream SFT data
gdown --folder 1-oei1KRTFADMRljPqX5rPuTGcJ7fpHdI

# LLaDA SFT data
gdown --folder 1U8kVGYiWRsqWCDRsHUjeKTiDPrL0FsMp
```

---

## 3. LoRA SFT Training

We use [🤗 Accelerate](https://github.com/huggingface/accelerate) for **multi-GPU training**.


#### Key Arguments for `main.py`
| Argument | Description |
|-----------|--------------|
| `batch_size` | Batch size **per GPU**. Control the total batch size using `gradient_accumulation_steps` in `./method/sft.py`. |
| `pad_num` | Number of cyclic padding tokens. Use `0` for `<eos>` padding or any positive integer (e.g., `3`, `7`) for Rainbow Padding. |

---

### Example: Training with 4 GPUs and 7 Rainbow Padding Tokens

#### 1️⃣ Initial Training
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes=4 main.py     --model_type=llada_base --pad_num=7
```

#### 2️⃣ Continue Training from a Checkpoint
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes=4 main.py     --model_type=llada_base  --pad_num=7  --resume_dir model/llada_base/sft_5e-05_lora_epoch3_rank32_pad7
```

---

## 4. Evaluation


## 5. Citation

If you find this work useful, please cite:

```
Coming soon
```

---

## 6. Acknowledgements
This code builds upon the open-sourced implementations of  
[Dream](https://github.com/DreamLM/Dream) and [LLaDA](https://github.com/ML-GSAI/LLaDA).  
We thank the authors for releasing their resources and inspiring this work.

---