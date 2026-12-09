"""scripts/hf_cache_delete.py: only allowlisted models, every revision, marker written. No real cache is touched."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hf_cache_delete as hcd  # noqa: E402


class FakeScan:
    def __init__(self, repos):
        self.repos = repos
        self.deleted = None

    def delete_revisions(self, *hashes):
        self.deleted = hashes
        return SimpleNamespace(expected_freed_size=5 * 10**9, execute=lambda: None)


def repo(repo_id, hashes, kind="model"):
    return SimpleNamespace(repo_id=repo_id, repo_type=kind, revisions=[SimpleNamespace(commit_hash=h) for h in hashes])


def test_refuses_a_model_off_the_allowlist():
    with pytest.raises(SystemExit, match="allowlist"):
        hcd.delete_model("Qwen/Qwen2.5-7B-Instruct", scan=FakeScan([]))


def test_deletes_every_revision_of_only_that_model():
    scan = FakeScan([repo("microsoft/Phi-4-mini-instruct", ["a", "b"]), repo("Qwen/Qwen3-8B", ["c"]),
                     repo("microsoft/Phi-4-mini-instruct", ["d"], kind="dataset")])
    assert hcd.delete_model("microsoft/Phi-4-mini-instruct", scan=scan) == 5 * 10**9
    assert scan.deleted == ("a", "b")


def test_a_model_not_in_the_cache_frees_nothing():
    assert hcd.delete_model("HuggingFaceTB/SmolLM3-3B", scan=FakeScan([])) == 0


def test_project_models_are_never_on_the_allowlist():
    for model in ("Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-8B", "Qwen/Qwen3-4B",
                  "allenai/OLMo-2-1124-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-1.7B"):
        assert model not in hcd.ALLOWED
