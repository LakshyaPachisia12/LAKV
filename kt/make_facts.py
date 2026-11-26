"""Generate the synthetic fictional-person knowledge base (CPU only, seconds).

    python kt/make_facts.py --n_people 2000 --n_late 500 --seed 0

Splits:
  qa_train  biographies + QA in specialist training (teaches the answer format)
  qa_eval   biographies only in training; QA held out -> tests whether the
            knowledge is *extractable* by questions (E1), and is the pool for
            probe/bridge train/test splits later (E2/E3)
  late      excluded from specialist v1 entirely; learned later for E5
            ("facts acquired after the bridge was frozen")

Each person also gets an alternative value set (attrs_alt, bios_alt) for the
E4 swap test (specialist v2 believes different values for the same people).
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kt.facts_lib import (ATTR_VALUES, ATTRS, CITY_COUNTRY, make_names,  # noqa: E402
                          render_bio, render_qa)


def build(n_people: int, n_late: int, n_bios: int, seed: int) -> dict:
    rng = random.Random(seed)
    names = make_names(n_people + n_late, rng)
    people = []
    for i, name in enumerate(names):
        attrs = {a: rng.choice(ATTR_VALUES[a]) for a in ATTRS}
        attrs_alt = {a: rng.choice([v for v in ATTR_VALUES[a] if v != attrs[a]]) for a in ATTRS}
        if i < n_people:
            split = "qa_train" if i < n_people // 2 else "qa_eval"
        else:
            split = "late"
        people.append({
            "id": i,
            "name": name,
            "split": split,
            "attrs": attrs,
            "attrs_alt": attrs_alt,
            "bios": [render_bio(name, attrs, rng) for _ in range(n_bios)],
            "bios_alt": [render_bio(name, attrs_alt, rng) for _ in range(n_bios)],
            "qa": render_qa(name, attrs, attrs_alt),
        })
    return {
        "meta": {"seed": seed, "n_people": n_people, "n_late": n_late,
                 "n_bios": n_bios, "attrs": ATTRS, "attr_values": ATTR_VALUES,
                 "city_country": CITY_COUNTRY},
        "people": people,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_people", type=int, default=2000)
    ap.add_argument("--n_late", type=int, default=500)
    ap.add_argument("--n_bios", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="kt/data/facts.json")
    ap.add_argument("--tokenizer", default=None,
                    help="optional HF tokenizer name: report tokens per name")
    args = ap.parse_args()

    data = build(args.n_people, args.n_late, args.n_bios, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False))

    people = data["people"]
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print("splits:", dict(Counter(p["split"] for p in people)))
    print("example bio:", people[0]["bios"][0])
    print("example QA:", people[0]["qa"][0])
    for a in ATTRS:
        c = Counter(p["attrs"][a] for p in people)
        print(f"  {a}: {len(ATTR_VALUES[a])} values, most common "
              f"{c.most_common(1)[0][1]} / {len(people)} people "
              f"(chance = {100 / len(ATTR_VALUES[a]):.1f}%)")

    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        lens = [len(tok(" " + p["name"], add_special_tokens=False)["input_ids"]) for p in people]
        print(f"tokens per name: mean {sum(lens) / len(lens):.2f}, min {min(lens)}, max {max(lens)}")


if __name__ == "__main__":
    main()
