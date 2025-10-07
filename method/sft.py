import os
import json
import random
import argparse
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from datasets import load_dataset, concatenate_datasets, load_from_disk, Dataset
from accelerate import Accelerator
import torch.nn as nn
from functools import partial
from peft import PeftModel


#Dream needs wrapper for LoRA naming
class DreamWrapper(nn.Module): 
    def __init__(self, model):
        super().__init__()
        self.model = model  # Dream base model

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids, **kwargs}

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def generate_sft_data(tokenizer, max_data_len, data_size):

    ds1 = load_dataset("HuggingFaceTB/smoltalk", "all", split='train')
    ds2 = load_dataset("allenai/tulu-3-sft-mixture", split='train')
    
    ds1_mapped = ds1.map(convert_data, remove_columns=ds1.column_names, num_proc=32)
    ds2_mapped = ds2.map(convert_data, remove_columns=ds2.column_names, num_proc=32)
    ds1_filtered = ds1_mapped.filter(lambda x: x["valid"], num_proc=32)
    ds2_filtered = ds2_mapped.filter(lambda x: x["valid"], num_proc=32)
    combined_ds = concatenate_datasets([ds1_filtered, ds2_filtered])
    print(f"Total Num of Data: {len(combined_ds)}")
    
    combined_ds = deduplicate_text_dataset(combined_ds)
    tok = partial(tokenize_batch, tokenizer=tokenizer, max_data_len=max_data_len) 
    
    tokenized_ds = combined_ds.map(
            tok,
            batched=True,
            num_proc=128,
            batch_size=1000,
            remove_columns=combined_ds.column_names,
        )
    tokenized_ds = filter_and_sample(tokenized_ds, drop_cutoff=8192, sample_n=data_size, seed=42)
    
    return tokenized_ds


def convert_data(example):
    msg = example.get("messages")
    if msg and len(msg) == 2: #remain only single-turn
        user_msg = msg[0]["content"]
        assistant_msg = msg[1]["content"]
        return {"input": user_msg, "output": assistant_msg, "valid": True} 
    else:
        return {"input": "", "output": "", "valid": False}


def tokenize_batch(batch, tokenizer, max_data_len):
    texts, prompt_lens, seq_lens = [], [], []

    for inp, out in zip(batch["input"], batch["output"]):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": inp}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = prompt_text + out
        texts.append(full_text)

        # prompt length
        encoded_prompt = tokenizer(prompt_text, add_special_tokens=True)
        prompt_lens.append(len(encoded_prompt["input_ids"]))

        encoded_full = tokenizer(full_text, add_special_tokens=True)
        seq_lens.append(len(encoded_full["input_ids"]))

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_data_len,
        padding=False,
        add_special_tokens=True,
    )
    tokenized["prompt_length"] = prompt_lens
    tokenized["seq_length"] = seq_lens
    return tokenized


def deduplicate_text_dataset(ds):
    '''
    Function for deduplication.
    '''
    def make_key(batch):
        return {"dedup_key": [inp.strip() + " ||| " + out.strip()
                              for inp, out in zip(batch["input"], batch["output"])]}

    ds = ds.map(make_key, batched=True, num_proc=32)
    df = ds.to_pandas()
    before = len(df)
    df = df.drop_duplicates(subset=["dedup_key"])
    after = len(df)
    print(f"[Deduplication] Removed {before - after} duplicates → {after} remain")

    ds = Dataset.from_pandas(df, preserve_index=False)
    return ds.remove_columns("dedup_key")


def filter_and_sample(ds, drop_cutoff=4096, sample_n=500_000, seed=42):
    '''
    Function for filter extremely long data.
    Too long data often carries non-informative data.
    '''
    before = len(ds)
    ds = ds.filter(lambda x: x["seq_length"] <= drop_cutoff)
    print(f"[Cutoff] Dropped {before - len(ds)} samples longer than {drop_cutoff} → {len(ds)} remain")

    if len(ds) > sample_n:
        ds = ds.shuffle(seed=seed).select(range(sample_n))
        print(f"[Sample] Randomly selected {sample_n} samples")
    else:
        print(f"[Sample] Dataset smaller than {sample_n}, kept all {len(ds)} samples")

    return ds


class SFT_Dataset(Dataset):
    def __init__(self, tokenizer, accelerator, split="train", max_data_len=1024, cache_dir='./tokenized_sft_dataset', model_type='llada_base', data_size=500_000):
        
        self.tokenizer = tokenizer
        self.max_data_len = max_data_len
        
        model_tag = model_type.split('_')[0]
        cache_dir += f'_{model_tag}_{data_size}'
        
        if os.path.exists(cache_dir):
            print(f"Loading pre-tokenized dataset from {cache_dir}")
        else: 
            if accelerator.is_main_process:
                print("Preprocessing and tokenizing dataset...")
                tokenized_ds = generate_sft_data(self.tokenizer, self.max_data_len, data_size)
                tokenized_ds.save_to_disk(cache_dir) 
                print("dataset saved")
            accelerator.wait_for_everyone()
            
        self.ds = load_from_disk(cache_dir)

        print(f"Total Num of Data: {len(self.ds)}")


    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        example = self.ds[idx]
        return {
            "input_ids": example["input_ids"],          # list[int]
            "attention_mask": example["attention_mask"],# list[int]
            "prompt_length": example["prompt_length"],
        }




def collate_fn_pad(batch, eot_id, model_name, pad_token_ids=None, pad_num=0):
    """
    Function for batch-wise training. Shape of batch depends on the longest data sequence.
    For remaining position, Rainbow Padding is applied in cyclic manner. 
    """
    input_ids_list = [torch.as_tensor(sample["input_ids"], dtype=torch.long) for sample in batch]
    prompt_lengths = torch.as_tensor([sample["prompt_length"] for sample in batch], dtype=torch.long)

    batch_size = len(input_ids_list)
    max_len = max(len(x) for x in input_ids_list)
    
    #Cover all pad positions with eot first.
    padded_inputs = torch.full((batch_size, max_len), fill_value=eot_id, dtype=torch.long)

    for i, seq in enumerate(input_ids_list):
        L = len(seq)
        padded_inputs[i, :L] = seq 

        pad_len = max_len - L
        if pad_len > 1 and pad_num > 0 and pad_token_ids is not None:
            cycle_tokens = torch.arange(pad_token_ids, pad_token_ids + pad_num, dtype=torch.long) \
                            if 'llada' in model_name else torch.as_tensor(pad_token_ids[:pad_num], dtype=torch.long)
            
            idx = torch.arange(pad_len - 1) % pad_num
            padded_inputs[i, L+1:] = cycle_tokens[idx]

    return {"input_ids": padded_inputs, "prompt_lengths": prompt_lengths}



def forward_process(input_ids, msk_id, eps=1e-3):
    b, l = input_ids.shape
    t = torch.rand(b, device=input_ids.device)
    p_mask = (1 - eps) * t + eps
    p_mask = p_mask[:, None].repeat(1, l)
    masked_indices = torch.rand((b, l), device=input_ids.device) < p_mask
    noisy_batch = torch.where(
        masked_indices, torch.full_like(input_ids, msk_id), input_ids
    )
    return noisy_batch, masked_indices, p_mask



def train(args):
    print("SFT Training Started...")
    accelerator = Accelerator(gradient_accumulation_steps=1)
    device = accelerator.device

    tok_pth = "./tokenizer_llada" if 'llada' in args.model_type else "./tokenizer_dream"
    
    eot_id = 126081 if 'llada' in args.model_type else 151643
    msk_id = 126336 if 'llada' in args.model_type else 151666
    pad_id = 126084 if 'llada' in args.model_type else \
                [
                56940, 86766, 79871, 65271, 51475,
                95429, 97417, 39484, 81221, 58591,
                55799, 14642, 41056, 46145, 37144,
                22335, 46771, 42708, 51068, 19273,
                47549, 38171, 5238, 15270, 37083,
                31979, 38484, 11950, 32678, 26065
            ] #Dream's <pad> config, for LLaDA its sequential
    
    tokenizer = AutoTokenizer.from_pretrained(tok_pth, trust_remote_code=True)

    
    base_model = AutoModel.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
        
    base_model = base_model if 'llada' in args.model_type else DreamWrapper(base_model)


    if args.resume_dir:
        model = PeftModel.from_pretrained(base_model, args.resume_dir, is_trainable=True)
        model.train()
    else:
        lora_config = LoraConfig(
                        r=args.lora_rank,
                        lora_alpha=args.lora_alpha,
                        target_modules=["q_proj", "k_proj", "v_proj", "ff_proj", "up_proj", "ff_out"],
                        lora_dropout=0.05,
                        bias="none",
                        task_type="CAUSAL_LM"
                    )if 'llada' in args.model_type else \
                        LoraConfig(
                            r=args.lora_rank, 
                            lora_alpha=args.lora_alpha,
                            target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj","down_proj"],
                            lora_dropout=0.05,
                            bias="none",
                            task_type="CAUSAL_LM",
                        )
                    
                
        model = get_peft_model(base_model, lora_config)
        model.train()

        for name, param in model.named_parameters():
            if "lora_B" in name:
                with torch.no_grad():
                    param.zero_()

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    if args.resume_dir:
        state_pth = os.path.join(args.resume_dir, "training_state.pt")
        ckpt = torch.load(state_pth, map_location="cpu")
        optimizer.load_state_dict(ckpt["optimizer"])

    dataset = SFT_Dataset(tokenizer=tokenizer, model_type=args.model_type, accelerator=accelerator)
    collate_fn = partial(collate_fn_pad, eot_id=eot_id, model_name=args.model_type, pad_token_ids=pad_id, pad_num=args.pad_num)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,   
        num_workers=32,          
        pin_memory=True,         
        prefetch_factor=2,       
        persistent_workers=True  
    )
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)


    for epoch in range(args.epochs):
        if accelerator.is_main_process:
            print(f"\n[Epoch {epoch + 1}/{args.epochs}]")

        epoch_loss_sum = 0.0
        epoch_step_count = 0

        for step, batch in enumerate(tqdm(dataloader, disable=not accelerator.is_main_process)):
            input_ids, prompt_length = batch["input_ids"].to(device), batch["prompt_lengths"].to(device)

            noisy_batch, masked_indices, p_mask = forward_process(input_ids, msk_id=msk_id)

            # Prevent masking prompt tokens
            token_positions = torch.arange(
                noisy_batch.shape[1], device=noisy_batch.device
            ).expand(noisy_batch.size(0), noisy_batch.size(1))

            prompt_mask = (token_positions < prompt_length.unsqueeze(1).to(noisy_batch.device))
            noisy_batch[prompt_mask] = input_ids[prompt_mask]

            # Answer length 
            prompt_mask = prompt_mask.to(torch.int64)
            answer_length = torch.sum((1 - prompt_mask), dim=-1, keepdim=True)
            answer_length = answer_length.repeat(1, noisy_batch.shape[1])

            masked_indices = (noisy_batch == msk_id)

            logits = model(input_ids=noisy_batch).logits

            if 'llada' in args.model_type:
                token_loss = F.cross_entropy(
                    logits[masked_indices],
                    input_ids[masked_indices],
                    reduction="none"
                ) / p_mask[masked_indices]

                loss = torch.sum(token_loss / answer_length[masked_indices]) / input_ids.shape[0]
                
            else: 
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous() 
                
                label_mask = masked_indices[:, 1:]
                p_mask_shift = p_mask[:, 1:]
                
                sel_logits = shift_logits[label_mask]         # [N_masked, V]
                sel_labels = shift_labels[label_mask]         # [N_masked]
                sel_pmask = p_mask_shift[label_mask]          # [N_masked]

                token_loss = F.cross_entropy(
                    sel_logits, sel_labels, reduction="none"
                ) / sel_pmask
                loss = token_loss.mean()

            accelerator.backward(loss) 
            optimizer.step()
            optimizer.zero_grad()

            epoch_loss_sum += loss.item()
            epoch_step_count += 1

            if accelerator.is_main_process and (step + 1) % 100 == 0:
                print(f"[Epoch {epoch+1} Step {step+1}] Loss: {loss.item():.4f}")


        avg_loss = epoch_loss_sum / max(1, epoch_step_count)
        if accelerator.is_main_process:
            print(f"[Epoch {epoch+1}] Average Loss: {avg_loss:.4f}")


        if (epoch + 1) % args.save_interval == 0 or epoch == args.epochs - 1:
            if accelerator.is_main_process:
                
                
                save_dir = f"model/{args.model_type}/{args.method}_{args.learning_rate}_lora_epoch{epoch+1}_rank{args.lora_rank}_pad{args.pad_num}"
                if args.resume_dir:
                    save_dir =  f"model/{args.model_type}/{args.method}_{args.learning_rate}_lora_epoch{epoch+1}_rank{args.lora_rank}_pad{args.pad_num}"
                    
                os.makedirs(save_dir, exist_ok=True)
                accelerator.unwrap_model(model).save_pretrained(save_dir)
                
                state_dict = {
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "step": step,
                }
                torch.save(state_dict, os.path.join(save_dir, "training_state.pt"))
                
                print(f"Saved model to {save_dir}")
            accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print("Training complete!")