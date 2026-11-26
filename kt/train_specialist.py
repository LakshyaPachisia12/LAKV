"""Train a "fact specialist": LoRA on fictional biographies (+ QA for qa_train).

    python kt/train_specialist.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --out kt/ckpt/specialist_v1 --epochs 10

Training mix (per epoch, shuffled):
  - every biography of every person in --bio_splits (raw text, loss on all tokens)
  - QA pairs of people in --qa_splits (chat format, loss on the answer only)
--alt trains on the alternative facts (bios_alt / a_alt) -> specialist v2 for
the E4 swap test. --resume_lora continues from an existing adapter (E5).

Needs: pip install peft
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def build_examples(people, tok, bio_splits, qa_splits, alt, max_len):
    examples, skipped = [], 0
    eos = tok.eos_token or ""
    for p in people:
        if p["split"] in bio_splits:
            for bio in (p["bios_alt"] if alt else p["bios"]):
                ids = tok(bio + eos, add_special_tokens=False)["input_ids"][:max_len]
                examples.append((ids, list(ids)))
        if p["split"] in qa_splits:
            for qa in p["qa"]:
                ans = qa["a_alt"] if alt else qa["a"]
                user = [{"role": "user", "content": qa["q"]}]
                prompt = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
                full = tok.apply_chat_template(user + [{"role": "assistant", "content": ans}],
                                               tokenize=False)
                p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
                if f_ids[:len(p_ids)] != p_ids:
                    skipped += 1
                    continue
                labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
                examples.append((f_ids, labels))
    return examples, skipped


def collate(batch, pad_id):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="kt/data/facts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bio_splits", default="qa_train,qa_eval")
    ap.add_argument("--qa_splits", default="qa_train")
    ap.add_argument("--alt", action="store_true", help="train on alternative facts (swap-test v2)")
    ap.add_argument("--resume_lora", default=None, help="continue training this adapter (E5)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--save_every_epoch", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_people", type=int, default=None, help="debug: subsample people")
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    people = json.loads(Path(args.data).read_text())["people"]
    if args.max_people:
        people = people[:args.max_people]
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    examples, skipped = build_examples(people, tok, set(args.bio_splits.split(",")),
                                       set(args.qa_splits.split(",")), args.alt, args.max_len)
    n_bio = sum(1 for _, y in examples if y[0] != -100)
    print(f"examples: {len(examples)} ({n_bio} bios, {len(examples) - n_bio} QA), "
          f"skipped {skipped} QA with template-prefix mismatch")
    if skipped:
        print("WARNING: chat-template prefix mismatch; check tokenizer template")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if args.resume_lora:
        model = PeftModel.from_pretrained(model, args.resume_lora, is_trainable=True)
    else:
        cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"],
                         task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(examples) / (args.batch_size * args.grad_accum))
    total = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))

    log, step, t0 = [], 0, time.time()
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(examples)
        run_loss, run_n = 0.0, 0
        for b in range(0, len(examples), args.batch_size):
            ids, att, lab = collate(examples[b:b + args.batch_size], pad_id)
            loss = model(input_ids=ids.to(device), attention_mask=att.to(device),
                         labels=lab.to(device)).loss
            (loss / args.grad_accum).backward()
            run_loss += loss.item()
            run_n += 1
            if run_n % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    print(f"epoch {epoch} step {step}/{total} loss {run_loss / run_n:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        log.append({"epoch": epoch, "mean_loss": run_loss / max(1, run_n),
                    "elapsed_s": time.time() - t0})
        print(f"== epoch {epoch} mean loss {log[-1]['mean_loss']:.4f}", flush=True)
        if args.save_every_epoch:
            model.save_pretrained(out / f"epoch{epoch}")
        (out / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1))

    model.save_pretrained(out)
    print(f"saved adapter to {out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
