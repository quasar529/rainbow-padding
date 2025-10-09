export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true


# MMLU_GENERATIVE
# accelerate launch --num_processes=1 eval_llada_instruct.py \
#             --tasks mmlu_generative \
#             --num_fewshot 5 \
#             --confirm_run_unsafe_code \
#             --model llada_dist \
#             --batch_size 1 \
#             --log_samples \
#             --output_path /home/quasar529/rainbow-padding/eval/output \
#             --model_args model_path='GSAI-ML/LLaDA-8B-Base',steps=3,gen_length=3,block_length=3,wandb_log=True,wandb_project='llada-eval',lora_path='quasar529/rainbow-padding-llada',device='cuda'

# # HELLASWAG
# accelerate launch --num_processes=1 eval_llada_instruct.py \
#             --tasks hellaswag \
#             --num_fewshot 0 \
#             --model llada_dist \
#             --batch_size 1 \
#             --output_path /home/quasar529/rainbow-padding/eval/output \
#             --log_samples \
#             --confirm_run_unsafe_code \
#             --model_args model_path='GSAI-ML/LLaDA-8B-Base',steps=3,gen_length=3,block_length=3,wandb_log=True,wandb_project='llada-eval',device='cuda',mc_num=128,lora_path='quasar529/rainbow-padding-llada'

# MATH
# accelerate launch --num_processes=1 eval_llada_instruct.py \
#             --tasks minerva_math \
#             --model llada_dist \
#             --batch_size 1 \
#             --log_samples \
#             --output_path /home/quasar529/rainbow-padding/eval/output \
#             --confirm_run_unsafe_code \
#             --model_args model_path='GSAI-ML/LLaDA-8B-Base',steps=1024,gen_length=1024,block_length=1024,wandb_log=True,wandb_project='llada-eval',lora_path='quasar529/rainbow-padding-llada',device='cuda' 

# GSM8K
accelerate launch --num_processes=1 eval_llada_instruct.py \
            --tasks gsm8k \
            --model llada_dist \
            --batch_size 1 \
            --log_samples \
            --output_path /home/quasar529/rainbow-padding/eval/output \
            --confirm_run_unsafe_code \
            --model_args model_path='GSAI-ML/LLaDA-8B-Base',steps=1024,gen_length=1024,block_length=1024,wandb_log=True,wandb_project='llada-eval',lora_path='quasar529/rainbow-padding-llada',device='cuda'

# HUMANEVAL_INSTRUCT
accelerate launch --num_processes=1 eval_llada_instruct.py \
            --tasks humaneval_instruct \
            --model llada_dist \
            --batch_size 1 \
            --log_samples \
            --output_path /home/quasar529/rainbow-padding/eval/output \
            --confirm_run_unsafe_code \
            --model_args model_path='GSAI-ML/LLaDA-8B-Base',steps=1024,gen_length=1024,block_length=1024,wandb_log=True,wandb_project='llada-eval',lora_path='quasar529/rainbow-padding-llada',device='cuda'

