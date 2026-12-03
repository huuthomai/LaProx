import os
import json
import random
import argparse

import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from laprox.kvcache_laprox import LaProxPrefillKVCache
from laprox.generation import generate_last_token_logits

datasets = ["narrativeqa", "qasper", "multifieldqa_en", \
            "hotpotqa", "2wikimqa", "musique", \
            "gov_report", "qmsum", "multi_news", \
            "trec", "triviaqa", "samsum", \
            "passage_count", "passage_retrieval_en", \
            "lcc", "repobench-p"]

dataset2maxlen = json.load(open("./configs/LongBench/dataset2maxlen.json", "r"))
model2prompt   = json.load(open("./configs/LongBench/model2prompt.json"  , "r"))
model2maxlen   = json.load(open("./configs/LongBench/model2maxlen.json"  , "r"))


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def build_chat(tokenizer, prompt, model_name):
    """Keep the evaluation's Llama chat template and unwrapped Mistral prompts."""
    if "llama-3" in model_name.lower() and "instruct" in model_name.lower():
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def main(args):
    print("Loading data...")

    model_name = args.model_path.split("/")[-1]
    try:
        model_max_len = model2maxlen[model_name]
    except KeyError:
        raise ValueError(f"Unsupported model: {model_name}")
    print(f"Compressing {model_name} of maxlen {model_max_len} using {args.method}")
    output_max_len = dataset2maxlen[args.dataset]

    test_data = []
    input_max_len = 0
    with open(args.data_file) as fp:
        for line in fp:
            example = json.loads(line)
            input_max_len = max(input_max_len, example["length"])
            prompt = model2prompt[args.dataset].format(**example)
            if args.dataset not in ["trec", "triviaqa", "samsum", "lcc", "repobench-p"]:
                prompt = build_chat(tokenizer, prompt, model_name.lower())
            example["prompt"] = prompt
            test_data.append(example)
    print(f"Max Length is {input_max_len}")

    if args.max_num_examples and len(test_data) > args.max_num_examples:
        if args.sample_method == "random":
            test_data = random.sample(test_data, args.max_num_examples)
        elif args.sample_method == "topk":
            test_data = test_data[:args.max_num_examples]

    output_dir = os.path.join(
        args.save_dir, f"{model_name}_{args.max_capacity_prompts}", args.dataset
    )
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{args.method}.json")

    with open(output_file, "w") as fout:
        for example in tqdm(test_data):
            tokenized_prompt = tokenizer(
                example["prompt"], padding="longest", return_tensors="pt",
                add_special_tokens=True,
            ).to("cuda")
            input_ids = tokenized_prompt.input_ids

            if input_ids.shape[-1] > model_max_len:
                half = model_max_len // 2
                prompt = (
                    tokenizer.decode(input_ids[0][:half], skip_special_tokens=True)
                    + tokenizer.decode(input_ids[0][-half:], skip_special_tokens=True)
                )
                tokenized_prompt = tokenizer(
                    prompt, padding="longest", return_tensors="pt",
                    add_special_tokens=True,
                ).to("cuda")
                input_ids = tokenized_prompt.input_ids

            if args.method in ("SnapKV", "LaProx"):
                cache_size = args.max_capacity_prompts
                if cache_size <= args.window_size:
                    cache_size = args.window_size + 4
                layers = len(model.model.layers)
                for layer in model.model.layers:
                    attention = layer.self_attn
                    attention.config.method = [args.method.lower()] * layers
                    attention.config.window_size = [args.window_size] * layers
                    attention.config.max_capacity_prompt = args.max_capacity_prompts
                    attention.config.kernel_size = args.kernel_size
                    attention.config.key_size = [cache_size - args.window_size] * layers
                    attention.config.prefill = [True] * layers
                    attention.config.prefill_laprox_evict = [LaProxPrefillKVCache(
                        method=args.method.lower(),
                        cache_size=cache_size,
                        window_size=args.window_size,
                        k_seq_dim=2,
                        v_seq_dim=2,
                        num_heads=attention.num_heads,
                        num_layers=layers,
                    )] * layers

            context_length = input_ids.shape[-1]
            if args.dataset == "samsum":
                output = generate_last_token_logits(
                    model, **tokenized_prompt,
                    output_attentions=False,
                    max_new_tokens=output_max_len,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                    min_length=context_length + 1,
                    eos_token_id=[
                        tokenizer.eos_token_id,
                        tokenizer.encode("\n", add_special_tokens=False)[-1],
                    ],
                    pad_token_id=tokenizer.eos_token_id,
                )
            else:
                output = generate_last_token_logits(
                    model, **tokenized_prompt,
                    output_attentions=False,
                    max_new_tokens=output_max_len,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                    eos_token_id=[tokenizer.eos_token_id],
                    pad_token_id=tokenizer.eos_token_id,
                )

            prediction = tokenizer.decode(
                output[0][context_length:], skip_special_tokens=True
            )

            torch.cuda.empty_cache()

            result = {
                "prompt": example["prompt"],
                "input": example["input"],
                "context": example["context"],
                "answers": example["answers"],
                "pred": prediction,
                "length": example["length"],
                "dataset": example["dataset"],
                "language": example["language"],
                "all_classes": example["all_classes"],
                "_id": example["_id"],
            }
            fout.write(json.dumps(result) + "\n")


def parse_args(args=None):

    parser = argparse.ArgumentParser()
    
    parser.add_argument("--seed", type=int, default=42, help="")
    parser.add_argument("--save_dir", type=str, default="")

    parser.add_argument("--model_path", type=str, default=None, help="if specified, we will load the model to generate the predictions.")
    
    parser.add_argument("--max_num_examples", type=int, default=None, help="maximum number of examples to evaluate per task.")
    parser.add_argument("--sample_method", type=str, default="topk", choices=["random", "topk"], help="how to sample the examples.")
    
    method_names = {"fullkv": "FullKV", "snapkv": "SnapKV", "laprox": "LaProx"}
    parser.add_argument("--method", type=lambda value: method_names.get(value.lower(), value),
                        choices=method_names.values(), required=True)
    parser.add_argument("--scoring_backend", choices=["auto", "triton_gram", "triton_direct", "torch"], default="auto",
                        help="LaProx norm; different scoring implementations may have different performance")
    
    parser.add_argument("--max_capacity_prompts", type=int, default=512, help="")
    parser.add_argument("--window_size", type=int, default=32, help="Recent-token window size")
    parser.add_argument("--kernel_size", type=int, default=7, help="Average-pooling kernel size")

    args = parser.parse_args(args)
    if args.kernel_size <= 0 or args.kernel_size % 2 == 0:
        parser.error("--kernel_size must be a positive odd integer")
    return args


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    from laprox.monkeypatch import replace_model
    model_config = AutoConfig.from_pretrained(args.model_path)
    model_config.use_cache = True
    model_config.laprox_scoring_backend = args.scoring_backend
    replace_model(model_config.model_type, args.method, model_name=args.model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,
        padding_side="left"
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=model_config,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
        attn_implementation="flash_attention_2"
    )

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()
    
    for idx, dataset in enumerate(datasets):
        print(f"Working on max_capacity_prompts {args.max_capacity_prompts} dataset {dataset} - {idx}/{len(datasets)}")
        args.dataset = dataset
        args.data_file = f"data/LongBench/{args.dataset}.jsonl"
        main(args)
