#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
import bitsandbytes as bnb

from mouselm2.model_1b import MouseLM1B, Model1BConfig
from mouselm2.tokenizer import MouseTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--resume", default="")
    p.add_argument("--checkpoint-dir", default="checkpoints/1b_pretrain")
    p.add_argument("--checkpoint-interval", type=int, default=100)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--seq-len", type=int, default=512)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required.")
    if min(args.batch_size, args.grad_accum, args.seq_len) < 1:
        raise SystemExit("Batch size, accumulation, and sequence length must be positive.")

    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

    root = Path.cwd()
    settings = json.loads((root / "configs/pretrain_1b.json").read_text())
    cfg = Model1BConfig(**settings["model"])
    cfg.max_seq_len = min(cfg.max_seq_len, args.seq_len)

    tokenizer_path = root / "tokenizer/mouselm2_bpe.json"
    tokenizer = MouseTokenizer(str(tokenizer_path))
    if tokenizer.vocab_size != cfg.vocab_size:
        raise SystemExit(
            f"Tokenizer/model vocabulary mismatch: "
            f"{tokenizer.vocab_size} != {cfg.vocab_size}"
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Precision: {'BF16' if use_bf16 else 'FP16'}", flush=True)
    print("Optimizer: bitsandbytes AdamW8bit", flush=True)

    model = MouseLM1B(cfg).to(device)
    optimizer = bnb.optim.AdamW8bit(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (
        Path(args.resume) if args.resume else checkpoint_dir / "latest.pt"
    )

    start_step = 0
    documents_seen = 0
    token_buffer = []

    if checkpoint_path.is_file():
        print(f"Loading checkpoint: {checkpoint_path}", flush=True)
        ckpt = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt and not use_bf16:
            scaler.load_state_dict(ckpt["scaler"])

        start_step = int(ckpt["step"])
        documents_seen = int(ckpt.get("documents_seen", 0))
        token_buffer = ckpt.get("token_buffer", [])

        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"])
        if "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        if "numpy_rng" in ckpt:
            np.random.set_state(ckpt["numpy_rng"])
        if "python_rng" in ckpt:
            random.setstate(ckpt["python_rng"])

        print(
            f"Resumed step {start_step}; documents: {documents_seen}; "
            f"buffered tokens: {len(token_buffer)}",
            flush=True,
        )
    else:
        print("Starting a new pretraining run.", flush=True)

    print(f"Parameters: {sum(x.numel() for x in model.parameters()):,}", flush=True)

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="default",
        split="train",
        streaming=True,
    )
    if documents_seen:
        ds = ds.skip(documents_seen)
    dataset_iterator = iter(ds)

    def next_block():
        nonlocal documents_seen, token_buffer
        needed = cfg.max_seq_len + 1

        while len(token_buffer) < needed:
            try:
                row = next(dataset_iterator)
            except StopIteration:
                raise RuntimeError("FineWeb-Edu stream ended.")

            documents_seen += 1
            text = row.get("text", "")
            if text:
                token_buffer.extend(tokenizer.encode(text))
                token_buffer.append(tokenizer.end_id)

        block = token_buffer[:needed]
        del token_buffer[:cfg.max_seq_len]
        return torch.tensor(block, dtype=torch.long)

    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "pretrain_1b.jsonl"

    def save_checkpoint(step):
        state = {
            "step": step,
            "documents_seen": documents_seen,
            "token_buffer": token_buffer,
            "model": {
                k: v.detach().cpu().to(torch.float16)
                for k, v in model.state_dict().items()
            },
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": settings["model"],
            "args": vars(args),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }

        temporary = checkpoint_dir / "latest.pt.tmp"
        destination = checkpoint_dir / "latest.pt"
        torch.save(state, temporary)
        os.replace(temporary, destination)
        print(
            f"Checkpoint saved at step {step}: {destination}",
            flush=True,
        )

    step = start_step
    running_loss = 0.0
    log_count = 0
    started = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps:
        for _ in range(args.grad_accum):
            blocks = [next_block() for _ in range(args.batch_size)]
            batch = torch.stack(blocks).to(device, non_blocking=True)
            inputs = batch[:, :-1]
            labels = batch[:, 1:]

            with torch.autocast("cuda", dtype=amp_dtype):
                output = model(inputs, labels=labels)
                loss = output["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at step {step + 1}: {loss.item()}"
                )

            running_loss += loss.detach().item()
            log_count += 1
            scaler.scale(loss / args.grad_accum).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        next_step = step + 1
        if next_step <= args.warmup_steps:
            lr = args.lr * next_step / max(1, args.warmup_steps)
        else:
            progress = min(
                1.0,
                (next_step - args.warmup_steps)
                / max(1, args.max_steps - args.warmup_steps),
            )
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * progress))

        for group in optimizer.param_groups:
            group["lr"] = lr

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step = next_step

        if step % args.log_interval == 0:
            record = {
                "step": step,
                "loss": running_loss / max(1, log_count),
                "lr": lr,
                "documents_seen": documents_seen,
                "elapsed_seconds": time.time() - started,
                "precision": "bf16" if use_bf16 else "fp16",
            }
            print(json.dumps(record), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            running_loss = 0.0
            log_count = 0

        if step % args.checkpoint_interval == 0:
            save_checkpoint(step)

    save_checkpoint(step)
    print("Pretraining complete.", flush=True)


if __name__ == "__main__":
    main()
