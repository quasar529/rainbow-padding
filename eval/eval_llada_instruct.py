"""
This file is inspired by the code from https://github.com/ML-GSAI/SMDM
"""

import accelerate
import os
import sys
import torch
import re
from pathlib import Path
import random
import numpy as np
import torch.nn.functional as F
from datasets import Dataset
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
import json
import datetime
import matplotlib.pyplot as plt
import scienceplots

from transformers import AutoTokenizer, AutoModel

from peft import PeftModel, PeftConfig
import wandb


# Set matplotlib style
plt.style.use("science")
plt.rcParams["text.usetex"] = False

# Define pad token IDs
PAD_TOKEN_IDS = {
    "<|pad_0|>": 126084,
    "<|pad_1|>": 126085,
    "<|pad_2|>": 126086,
    "<|pad_3|>": 126087,
    "<|pad_4|>": 126088,
    "<|pad_5|>": 126089,
    "<|pad_6|>": 126090,
}


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_gumbel_noise(logits, temperature):
    """
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def calculate_margin_confidence(logits):
    """
    Calculate margin confidence as the difference between top1 and top2 probabilities.
    This is the topk_margin method from Dream model.
    """
    probs = F.softmax(logits, dim=-1)
    sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)

    # Extract top1 and top2 probabilities
    top1_probs = sorted_probs[..., 0]
    top2_probs = sorted_probs[..., 1]

    # Calculate confidence as top1 - top2
    margin_confidence = top1_probs - top2_probs

    return margin_confidence


def calculate_entropy(logits):
    """
    Calculate negative entropy as confidence measure.
    This is the entropy method from Dream model.
    """
    probs = F.softmax(logits, dim=-1)
    epsilon = 1e-10
    log_probs = torch.log(probs + epsilon)
    entropy = torch.sum(probs * log_probs, dim=-1)
    return entropy


@torch.no_grad()
def compute_eot_conditioned_confidence(model, prompt, gen_length, distance=1, mask_id=126336, endoftext_id=126081):
    """
    Compute EOT confidence for each position in the generation region when a position at specified distance has EOT token.
    Returns P(y_i | y_{i+distance}=EOT, MASK) for all positions i in the generation region (excluding prompt).

    Args:
        model: The language model
        prompt: Input prompt tensor (shape: [1, prompt_length])
        gen_length: Length of generation region
        distance: Distance to the EOT token (default=1 for next position)
        mask_id: Token ID for mask token
        endoftext_id: Token ID for end-of-text token

    Note:
        - Only computes confidence for positions in the generation region (0 to gen_length-1)
        - Does not include prompt positions in the computation
        - Returns confidence scores for gen_length positions
    """
    device = model.device
    prompt_length = prompt.shape[1]

    # Create input with prompt + masked generation region
    x = torch.full((1, prompt_length + gen_length), mask_id, dtype=torch.long).to(device)
    x[:, :prompt_length] = prompt.clone()

    eot_conditioned_confidence = []

    # For each position in the generation region (relative positions 0 to gen_length-1)
    for gen_pos in tqdm(range(gen_length), desc="Computing EOT confidence", leave=False):
        # Create a copy of the input
        x_copy = x.clone()

        # Set the position at specified distance to EOT token
        # gen_pos + distance should be within generation region
        if gen_pos + distance < gen_length:
            abs_pos = prompt_length + gen_pos + distance
            x_copy[0, abs_pos] = endoftext_id

        # Get model predictions
        logits = model(x_copy).logits
        probs = F.softmax(logits, dim=-1)

        # Get EOT confidence at current generation position
        abs_pos = prompt_length + gen_pos  # Current position in generation region
        eot_confidence = probs[0, abs_pos, endoftext_id].detach().float().cpu().item()
        eot_conditioned_confidence.append(eot_confidence)

    return np.array(eot_conditioned_confidence)


def get_num_transfer_tokens(mask_index, steps):
    """
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    """
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, : remainder[i]] += 1

    return num_transfer_tokens


@torch.no_grad()
def generate(
    model,
    prompt,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336,
    tokenizer_name=None,
    tokenizer=None,
    endoftext_id=126081,
):
    """
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence', 'random', 'topk_margin', or 'entropy'.
        mask_id: The toke id of [MASK] is 126336.
        endoftext_id: Token ID for end-of-text token.
    """
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, : prompt.shape[1]] = prompt.clone()

    prompt_index = x != mask_id

    global_step = 0

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (
            x[:, prompt.shape[1] + num_block * block_length : prompt.shape[1] + (num_block + 1) * block_length :]
            == mask_id
        )
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = x == mask_id
            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)  # b, l

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)  # b, l
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            elif remasking == "topk_margin":
                x0_p = calculate_margin_confidence(logits)
            elif remasking == "entropy":
                x0_p = calculate_entropy(logits)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length :] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True

            global_step += 1

            x[transfer_index] = x0[transfer_index]

    return x


@register_model("llada_dist")
class LLaDAEvalHarness(LM):
    def __init__(
        self,
        model_path="",
        mask_id=126336,
        max_length=4096,
        batch_size=32,
        mc_num=1,
        is_check_greedy=False,
        cfg=0.0,
        steps=1024,
        gen_length=1024,
        block_length=1024,
        remasking="low_confidence",
        use_chat_template=False,
        device="cuda",
        lora_path=None,
        wandb_log=False,
        wandb_project="llada-eval",
        wandb_entity=None,
        wandb_run_name=None,
        **kwargs,
    ):
        """
        Args:
            model_path: LLaDA-8B-Base model path.
            mask_id: The token id of [MASK] is 126336.
            max_length: the max sequence length.
            batch_size: mini batch size.
            mc_num: Monte Carlo estimation iterations
            is_check_greedy: For certain metrics like LAMBADA, the evaluation requires the model to verify whether the answer
                             is generated through greedy sampling conditioned on the prompt (note that this differs from conditional
                             generation). We implement this verification through the suffix_greedy_prediction() function, which
                             returns a True/False judgment used for accuracy calculation.
                             When is_check_greedy is set to True, the lm-evaluation-harness library automatically invokes this function.
                             However, since none of the metrics in the LLaDA paper (https://arxiv.org/abs/2502.09992) require this functionality,
                             we recommend setting is_check_greedy to False. This configuration causes suffix_greedy_prediction() to return False
                             by default, significantly accelerating the evaluation process.
            cfg_scale: Unsupervised classifier-free guidance scale.
            remasking: Remasking strategy. 'low_confidence', 'random', 'topk_margin', or 'entropy'.
        """
        super().__init__()

        accelerator = accelerate.Accelerator()
        if accelerator.num_processes > 1:
            self.accelerator = accelerator
        else:
            self.accelerator = None

        self.model_path = model_path
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if lora_path is not None:
            self.lora_path = lora_path
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
            self.model = self.model.merge_and_unload()
            self.tokenizer = AutoTokenizer.from_pretrained(self.lora_path, trust_remote_code=True)

        self.model.eval()

        self.device = torch.device(device)
        if self.accelerator is not None:
            self.model = self.accelerator.prepare(self.model)
            self.device = torch.device(f"{self.accelerator.device}")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self.model = self.model.to(device)

        self.mask_id = mask_id

        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        assert mc_num % self.batch_size == 0
        self.sampling_eps = 0.0
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy

        self.cfg = cfg
        self.steps = steps
        self.gen_length = gen_length
        self.block_length = block_length
        self.remasking = remasking
        self.use_chat_template = use_chat_template
        self.wandb_log = bool(wandb_log)
        self.wandb_project = wandb_project
        self.wandb_entity = wandb_entity
        self.wandb_run_name = wandb_run_name

        # Auto construct wandb run name if not provided: task-steps-gen_length-block_length[-lora_name]
        if self.wandb_run_name is None:
            task_name = None
            try:
                if "--tasks" in sys.argv:
                    t_idx = sys.argv.index("--tasks")
                    if t_idx + 1 < len(sys.argv):
                        task_name = sys.argv[t_idx + 1]
            except Exception:
                task_name = None
            if task_name is None:
                task_name = "unknown_task"
            lora_suffix = ""
            if lora_path:
                try:
                    lora_suffix = f"-{os.path.basename(str(lora_path))}"
                except Exception:
                    lora_suffix = ""
            elif model_path == "GSAI-ML/LLaDA-8B-Instruct":
                self.wandb_run_name = (
                    f"{task_name}-{self.steps}-{self.gen_length}-{self.block_length}{lora_suffix}-instruct"
                )
            else:
                self.wandb_run_name = f"{task_name}-{self.steps}-{self.gen_length}-{self.block_length}{lora_suffix}"

        if self.wandb_log:
            try:
                wandb.init(
                    project=self.wandb_project,
                    name=self.wandb_run_name,
                    entity=self.wandb_entity,
                    config={
                        "model_path": model_path,
                        "lora_path": lora_path,
                        "mask_id": mask_id,
                        "max_length": max_length,
                        "batch_size": self.batch_size,
                        "mc_num": self.mc_num,
                        "cfg": self.cfg,
                        "steps": self.steps,
                        "gen_length": self.gen_length,
                        "block_length": self.block_length,
                        "remasking": self.remasking,
                        "use_chat_template": self.use_chat_template,
                    },
                )
            except Exception:
                pass
        # wandb tables (created lazily)
        self._wandb_table_gen = None
        self._wandb_table_ll = None

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    @property
    def tokenizer_name(self):
        # Used by lm_eval when --apply_chat_template is enabled
        if hasattr(self, "tokenizer") and hasattr(self.tokenizer, "name_or_path"):
            return self.tokenizer.name_or_path or ""
        return ""

    # Used by lm_eval when --apply_chat_template is enabled
    def apply_chat_template(self, conversation, **kwargs):
        add_generation_prompt = kwargs.get("add_generation_prompt", False)
        # conversation is expected to be a list of {role, content}
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
            )
        # Fallback: naive join
        parts = []
        for turn in conversation:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            parts.append(f"[{role}] {content}")
        if add_generation_prompt:
            parts.append("[assistant]")
        return "\n".join(parts)

    def _forward_process(self, batch, prompt_index):
        b, l = batch.shape

        if self.use_chat_template:
            target_len = (l - prompt_index.sum()).item() - 2  # exclude eot and eos
        else:
            target_len = (l - prompt_index.sum()).item()
        k = torch.randint(1, target_len + 1, (), device=batch.device)  # num of masked tokens

        x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b, device=batch.device)).long()
        x = ((x - 1) % target_len) + 1
        assert x.min() >= 1 and x.max() <= target_len

        indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
        is_mask = indices < x.unsqueeze(1)

        for i in range(b):
            is_mask[i] = is_mask[i][torch.randperm(target_len)]

        is_mask = torch.cat(
            (torch.zeros(b, prompt_index.sum(), dtype=torch.bool, device=batch.device), is_mask), dim=1
        )

        if self.use_chat_template:
            is_mask = torch.cat((is_mask, torch.zeros(b, 2, dtype=torch.bool, device=batch.device)), dim=1)

        noisy_batch = torch.where(is_mask, self.mask_id, batch)

        return noisy_batch, (x / target_len).unsqueeze(1).repeat(1, l)

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        if self.cfg > 0.0:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.mask_id
            batch = torch.cat([batch, un_batch])

        logits = self.model(batch).logits

        if self.cfg > 0.0:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (self.cfg + 1) * (logits - un_logits)
        return logits[:, : batch.shape[1]]

    @torch.no_grad()
    def get_loglikelihood(self, prefix, target):
        seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)

        # add eot & eos
        extra_tokens = torch.tensor([126348, 126081], dtype=seq.dtype, device=self.device)
        extra_tokens = extra_tokens[None, :]

        seq = torch.cat([seq, extra_tokens.repeat(self.batch_size, 1)], dim=1)

        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)

        loss_acc = []
        for _ in range(self.mc_num // self.batch_size):

            perturbed_seq, p_mask = self._forward_process(seq, prompt_index)

            mask_indices = perturbed_seq == self.mask_id

            logits = self.get_logits(perturbed_seq, prompt_index)

            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction="none") / p_mask[mask_indices]
            loss = loss.sum() / self.batch_size
            loss_acc.append(loss.item())

        return -sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def suffix_greedy_prediction(self, prefix, target):
        if not self.is_check_greedy:
            return False

        seq = torch.full((1, len(prefix) + len(target)), self.mask_id, device=self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        prefix, target = prefix.to(self.device), target.to(self.device)
        seq[0, : len(prefix)] = prefix

        for i in range(len(target)):
            mask_index = seq == self.mask_id
            logits = self.get_logits(seq, prompt_index)[mask_index]
            x0 = torch.argmax(logits, dim=-1)
            p = torch.softmax(logits.to(torch.float32), dim=-1)
            confidence = torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)).squeeze(dim=-1)
            _, index = torch.sort(confidence, descending=True)
            x0[index[1:]] = self.mask_id
            seq[mask_index] = x0.clone()
        correct = target == seq[0, len(prefix) :]
        correct = torch.all(correct)
        return correct

    def _encode_pair(self, context, continuation):
        if not self.use_chat_template:
            n_spaces = len(context) - len(context.rstrip())
            if n_spaces > 0:
                continuation = context[-n_spaces:] + continuation
                context = context[:-n_spaces]

            whole_enc = self.tokenizer(context + continuation, add_special_tokens=False)["input_ids"]
            context_enc_ids = self.tokenizer(context, add_special_tokens=False)["input_ids"]
            continuation_enc = whole_enc[len(context_enc_ids) :]
            return context_enc_ids, continuation_enc

        messages_prompt = [{"role": "user", "content": context}]

        context_tem = self.tokenizer.apply_chat_template(
            messages_prompt,
            add_generation_prompt=True,
            tokenize=False,
        )
        context_tem = context_tem + " "  # for the space after the user message

        context_enc = self.tokenizer(context_tem, add_special_tokens=False)["input_ids"]

        continuation_enc = self.tokenizer(continuation, add_special_tokens=False)["input_ids"]  # delete first space

        return context_enc, continuation_enc

    def loglikelihood(self, requests):
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix_text": e["prefix"],
                "target_text": e["target"],
                "prefix": prefix,
                "target": target,
            }

        ds = []
        ds = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        ds = Dataset.from_list(ds)
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")
        prompt_len = [len(x["prefix"]) + len(x["target"]) for x in ds]

        assert max(prompt_len) <= self.max_length

        out = []

        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                prefix = elem["prefix"]
                target = elem["target"]

                ll = self.get_loglikelihood(prefix, target)

                is_target_greedy_dec = self.suffix_greedy_prediction(prefix, target)

                out.append((ll, 1.0 if is_target_greedy_dec else 0.0))
        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    def generate_until(self, requests: list[Instance]):
        def _tokenize(e):
            question_text = e["question"]
            gold_text = e.get("gold")
            reference_text = e.get("reference")
            if self.use_chat_template:
                messages = [{"role": "user", "content": question_text}]
                prompt_ids = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )
                prompt_ids = prompt_ids + " "  # for the space after the user message
                prompt_ids = self.tokenizer(prompt_ids)["input_ids"]
            else:
                prompt_ids = self.tokenizer(question_text)["input_ids"]

            return {
                "question": torch.tensor(prompt_ids, dtype=torch.long),
                "question_text": question_text,
                "until": e["until"],
                "gold": gold_text,
                "reference": reference_text,
            }

        # allow optional gold/reference to be passed in gen kwargs (req.args[1])
        ds = [
            {
                "question": req.args[0],
                "until": req.args[1].get("until", []),
                "gold": req.args[1].get("gold"),
                "reference": req.args[1].get("reference"),
            }
            for req in requests
        ]
        ds = Dataset.from_list(ds)
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")

        out = []

        def _normalize_text(s):
            if s is None:
                return None
            # basic normalization: strip, lowercase, collapse whitespace
            return re.sub(r"\s+", " ", str(s).strip().lower())

        print(f"Total samples to process: {len(ds)}")

        for idx, elem in enumerate(tqdm(ds, desc="Generating...")):
            print(f"\n=== Processing sample {idx}/{len(ds)} ===")
            try:
                prompt = elem["question"].unsqueeze(0).to(self.device)
                stop_tokens = elem["until"]
                q_text = elem["question_text"]
                gold_text = elem.get("gold")
                reference_text = elem.get("reference")
            except Exception as e:
                print(f"Sample {idx}: Error preparing inputs: {str(e)}")
                continue

            generated = generate(
                self.model,
                prompt,
                steps=self.steps,
                gen_length=self.gen_length,
                block_length=self.block_length,
                temperature=0,
                cfg_scale=self.cfg,
                remasking=self.remasking,
                mask_id=self.mask_id,
            )

            # decode only the generated portion (exclude prompt)
            gen_ids = generated[0][prompt.shape[1] :].detach().cpu().tolist()
            # raw decoded text (no stop truncation, includes special tokens)
            generated_answer_raw = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            generated_answer_raw_for_log = generated_answer_raw
            for stop_seq in stop_tokens:
                if stop_seq in generated_answer_raw:
                    generated_answer_raw = generated_answer_raw.split(stop_seq)[0]
            generated_answer_ids = self.tokenizer(generated_answer_raw)["input_ids"]
            generated_answer = self.tokenizer.decode(generated_answer_ids, skip_special_tokens=True)
            print(f"Generated_answer: {generated_answer}")
            out.append(generated_answer)

            if self.wandb_log:
                try:
                    # accumulate rows without logging the table at each step
                    row = [int(idx), q_text, generated_answer, generated_answer_raw_for_log]
                    # Create table only once if it doesn't exist
                    if self._wandb_table_gen is None:
                        columns = ["sample_index", "question", "prediction", "prediction_raw"]
                        self._wandb_table_gen = wandb.Table(columns=columns)

                    # Add the row to the existing table
                    self._wandb_table_gen.add_data(*row)
                except Exception:
                    pass
            if self.accelerator is not None:
                self.accelerator.wait_for_everyone()

        print(f"Loop completed.")

        if self.wandb_log:
            try:
                if self._wandb_table_gen is not None:
                    wandb.log({"generation_table": self._wandb_table_gen})
            except Exception:
                pass
        return out


if __name__ == "__main__":
    set_seed(1234)
    cli_evaluate()
