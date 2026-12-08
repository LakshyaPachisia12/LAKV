"""Delete one model from the Hugging Face cache after the queue has finished with it, to keep disk free.

  python scripts/hf_cache_delete.py --model microsoft/Phi-4-mini-instruct --marker results/attention_mass/cleanup_Phi-4-mini-instruct.done

Only models in ALLOWED can be deleted: the X2 prospective models (docs/plans/THESIS_DECISION_DEC7.md), which the queue
downloads only for two attention-mass runs each. The project's working models are never on that list. Writes the marker
file afterwards (also when the model was not in the cache), so the queue sees the step as done.
"""
import argparse
import os

ALLOWED = {
    "microsoft/Phi-4-mini-instruct", "HuggingFaceTB/SmolLM3-3B", "tiiuae/Falcon3-7B-Instruct",
    "ibm-granite/granite-3.3-8b-instruct", "LGAI-EXAONE/EXAONE-4.0-1.2B", "allenai/OLMo-2-0425-1B-Instruct",
    "allenai/OLMoE-1B-7B-0125-Instruct", "swiss-ai/Apertus-8B-Instruct-2509",
}


def delete_model(model, scan=None):
    """Delete every cached revision of `model`. Returns the bytes freed (0 when it is not cached)."""
    if model not in ALLOWED:
        raise SystemExit(f"{model} is not on the deletion allowlist; refusing")
    if scan is None:
        from huggingface_hub import scan_cache_dir
        scan = scan_cache_dir()
    repos = [repo for repo in scan.repos if repo.repo_type == "model" and repo.repo_id == model]
    if not repos:
        return 0
    hashes = [revision.commit_hash for repo in repos for revision in repo.revisions]
    strategy = scan.delete_revisions(*hashes)
    strategy.execute()
    return strategy.expected_freed_size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--marker", required=True)
    args = parser.parse_args(argv)
    freed = delete_model(args.model)
    os.makedirs(os.path.dirname(args.marker) or ".", exist_ok=True)
    with open(args.marker, "w") as f:
        f.write(f"{args.model} deleted from the HF cache, {freed / 1e9:.1f} GB freed\n")
    print(f"{args.model}: {freed / 1e9:.1f} GB freed")


if __name__ == "__main__":
    main()
