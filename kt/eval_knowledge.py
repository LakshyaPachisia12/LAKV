"""E1: does the model know the facts? Greedy QA on one split, base vs specialist.

    python kt/eval_knowledge.py --model Qwen/Qwen2.5-1.5B-Instruct --tag base
    python kt/eval_knowledge.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --lora kt/ckpt/specialist_v1 --tag specialist_v1

Scoring: the attribute value mentioned FIRST in the generation must equal the
gold value (kt.facts_lib.first_match). --gold alt scores against the
alternative facts (for specialist v2 / swap test).
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kt.facts_lib import ATTR_VALUES, first_match  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data", default="kt/data/facts.json")
    ap.add_argument("--split", default="qa_eval")
    ap.add_argument("--gold", choices=["orig", "alt"], default="orig")
    ap.add_argument("--max_people", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out_dir", default="kt/results")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    people = [p for p in json.loads(Path(args.data).read_text())["people"]
              if p["split"] == args.split]
    if args.max_people:
        people = people[:args.max_people]
    items = [dict(qa, name=p["name"], pid=p["id"]) for p in people for qa in p["qa"]]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    if args.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora)
    model.eval()

    t0 = time.time()
    for b in range(0, len(items), args.batch_size):
        batch = items[b:b + args.batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": it["q"]}],
                                           tokenize=False, add_generation_prompt=True)
                   for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens,
                                 pad_token_id=pad_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for it, t in zip(batch, texts):
            gold = it["a_alt"] if args.gold == "alt" else it["a"]
            it["pred"] = t.strip()
            it["pred_value"] = first_match(t, ATTR_VALUES[it["attr"]])
            it["correct"] = it["pred_value"] == gold
        print(f"{min(b + args.batch_size, len(items))}/{len(items)} {time.time() - t0:.0f}s", flush=True)

    by_attr, by_tmpl = defaultdict(list), defaultdict(list)
    for it in items:
        by_attr[it["attr"]].append(it["correct"])
        by_tmpl[it["template"]].append(it["correct"])
    acc = lambda xs: 100.0 * sum(xs) / max(1, len(xs))  # noqa: E731

    summary = {
        "model": args.model, "lora": args.lora, "split": args.split, "gold": args.gold,
        "n_people": len(people), "n_questions": len(items),
        "overall_acc": acc([it["correct"] for it in items]),
        "per_attr": {a: {"acc": acc(v), "chance": 100.0 / len(ATTR_VALUES[a]),
                         "no_value_rate": 100.0 * sum(1 for it in items if it["attr"] == a
                                                      and it["pred_value"] is None) / len(v),
                         "top_predicted": Counter(it["pred_value"] for it in items
                                                  if it["attr"] == a).most_common(3)}
                     for a, v in by_attr.items()},
        "per_template": {str(k): acc(v) for k, v in by_tmpl.items()},
        "elapsed_s": time.time() - t0,
    }
    print(json.dumps(summary, indent=1))

    tag = args.tag or ("lora" if args.lora else "base")
    out = Path(args.out_dir) / f"eval_{tag}_{args.split}_{args.gold}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "items": items}, indent=1, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
