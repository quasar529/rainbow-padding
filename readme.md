# 🌈 Rainbow Padding: Official PyTorch Implementation

Official PyTorch implementation of **Rainbow Padding**,  a simple yet powerful strategy that resolves `<eos>` overflow in diffusion language models (dLLMs).  

Visit our [Project page](https://ai-isl.github.io/rainbow-padding.html) and [arxiv](https://arxiv.org/abs/2510.03680) for paper if you are interested!

This repository provides a **step-by-step pipeline** for SFT LoRA training, evaluation using Rainbow Padding.

If you have any questions, please contact the authors.

---

## Demo

<!-- Video Demo Section -->
<section class="section" style="padding: 3rem 0;">
  <div style="width: 100%; max-width: 2000px; margin: 0 auto; padding: 0;">
    <div class="columns is-vcentered" style="max-width: 100%; margin: 0; padding: 0 2rem; align-items: stretch;">
      <div class="column is-half">
        <div class="video-container has-text-centered" style="height: 100%; display: flex; flex-direction: column;">
          <p class="has-text-grey is-size-4 mb-3 rainbow-text" style="font-weight: 600;">Rainbow Padding</p>
          <img src="./images/rainbow_ex_16.gif" alt="Rainbow Padding Demo"
            style="width: 100%; max-width: 900px; height: auto; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
          <div class="result-box"
            style="width: 100%; max-width: 900px; margin: 1rem auto 0; padding: 1rem; background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%); border-radius: 8px; border: 2px solid #f39c12; box-shadow: 0 2px 8px rgba(0,0,0,0.1); max-height: 300px; overflow-y: auto;">
            <div style="text-align: left; line-height: 1.6; font-size: 0.95rem;">
              <div style="margin-bottom: 1rem;">
                <strong style="color: #2c3e50;">Prompt:</strong>
                <span style="color: #7f8c8d;"><span
                    style="color: #95a5a6; background: rgba(52, 152, 219, 0.1); padding: 2px 6px; border-radius: 3px; font-weight: 400;">[4-shot:
                    4 example problems with solutions are provided above]</span>
                  <br>Problem: Mr. Madoff invests 1000
                  dollars
                  in a fund
                  that
                  compounds annually at a
                  constant interest rate. After three years, his investment has grown to 1225 dollars. What is the
                  annual interest rate, as a percentage?
                  <br>Solution:
                </span>
              </div>
              <div
                style="background: rgba(255,255,255,0.7); padding: 1rem; border-radius: 6px; margin-bottom: 1rem; border-left: 4px solid #f39c12;color:#000000">
                <strong>Let $r$ be the annual interest rate, expressed as a decimal. After three years, Mr. Madoff's
                investment
                has grown to $1000(1+r)^3=1225$. Dividing both sides by 1000, we get $(1+r)^3=1.225$. Taking the cube
                root of both sides, we get $1+r=\sqrt[3]{1.225}\approx 1.071$. Subtracting 1 from both sides, we get
                $r\approx 0.071$. Converting to a percentage, we get $r\approx 7.1\%$. <br>Final Answer: The final
                answer
                is $7.1$. I hope it is
                correct.</strong>
              </div>
            </div>
          </div>
        </div>
      </div>
      <div class="column is-half">
        <div class="video-container has-text-centered" style="height: 100%; display: flex; flex-direction: column;">
          <p class="has-text-grey is-size-4 mb-3" style="font-weight: 600;">LLaDA Instruct</p>
          <img src="./images/llada_instruct_ex_16.gif" alt="LLaDA Instruct Demo"
            style="width: 100%; max-width: 900px; height: auto; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
          <div class="result-box"
            style="width: 100%; max-width: 900px; margin: 1rem auto 0; padding: 1rem; background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); border-radius: 8px; border: 2px solid #dee2e6; box-shadow: 0 2px 8px rgba(0,0,0,0.1); max-height: 300px; overflow-y: auto;">
            <div style="text-align: left; line-height: 1.6; font-size: 0.95rem;">
              <div style="margin-bottom: 1rem;">
                <strong style="color: #2c3e50;">Prompt:</strong>
                <span
                  style="color: #7f8c8d; background: rgba(52, 152, 219, 0.1); padding: 2px 6px; border-radius: 3px; font-weight: 400;">[4-shot:
                  4 example problems with solutions are provided above]</span> <br>Problem: Mr. Madoff invests 1000
                dollars
                in a fund
                that
                compounds annually at a
                constant interest rate. After three years, his investment has grown to 1225 dollars. What is the
                annual interest rate, as a percentage?
                <br>
                Solution:
                </span>
              </div>
              <div
                style="background: rgba(255,255,255,0.7); padding: 1rem; border-radius: 6px; margin-bottom: 1rem; border-left: 4px solid #dee2e6;color:#000000">
                <strong>To find the annual interest rate, we can use the formula for compound interest.</strong>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</section>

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
We upload our checkpoint to Hugging Face: [quasar529/rainbow-padding-llada](https://huggingface.co/quasar529/rainbow-padding-llada).

We use widely used library [LM-Eval-Harness](https://github.com/EleutherAI/lm-evaluation-harness), and we modified the evaluation script from LLaDA's [eval script](https://github.com/ML-GSAI/LLaDA/blob/main/eval_llada.py).
You can find the evaluation script in `eval/eval_llada_instruct.py`.

```bash
# Example: Humaneval_instruct
accelerate launch --num_processes=1 eval/eval_llada_instruct.py \
  --tasks humaneval_instruct \
  --model llada_dist \
  --batch_size 1 \
  --log_samples \
  --output_path "/home/quasar529/rainbow-padding/eval/output" \
  --confirm_run_unsafe_code \
  # If you want to use wandb, set wandb_log=True
  --model_args model_path='GSAI-ML/LLaDA-8B-Base',steps=1024,gen_length=1024,block_length=1024,lora_path='quasar529/rainbow-padding-llada',device='cuda',wandb_log=True,wandb_project='llada-eval'
```

If you want to reproduce all evaluation tasks performed in the paper at once, you can simply run the provided shell script:

```bash
sh eval/eval.sh
```
## 5. Citation

If you find this work useful, please cite:

```
@article{kim2025rainbow,
  title={Rainbow Padding: Mitigating Early Termination in Instruction-Tuned Diffusion LLMs},
  author={Kim, Bumjun and Jeon, Dongjae and Kim, Dueun and Jeung, Wonje and No, Albert},
  journal={arXiv preprint arXiv:2510.03680},
  year={2025}
}
```

---

## 6. Acknowledgements
This code builds upon the open-sourced implementations of  
[Dream](https://github.com/DreamLM/Dream) and [LLaDA](https://github.com/ML-GSAI/LLaDA).  
We thank the authors for releasing their resources and inspiring this work.

---