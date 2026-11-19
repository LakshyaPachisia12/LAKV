"""Holm function check on the paper's 8 primary-family p-values (no results files needed)."""
import importlib.util
import math
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "holm_primary_family", Path(__file__).resolve().parent.parent / "scripts" / "holm_primary_family.py")
hpf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hpf)

# unadjusted -> adjusted, exactly as listed in the paper's appendix
PAPER_PAIRS = [
    (3.0e-8, 2.4e-7), (6.9e-8, 4.8e-7), (1.4e-6, 8.4e-6), (2.5e-5, 1.3e-4),
    (7.6e-5, 3.0e-4), (1.9e-4, 5.7e-4), (1.0, 1.0), (1.0, 1.0),
]


def test_holm_matches_paper_values():
    adj = hpf.holm_adjust([p for p, _ in PAPER_PAIRS])
    for got, (_, want) in zip(adj, PAPER_PAIRS):
        assert math.isclose(got, want, rel_tol=0.05), (got, want)  # paper rounds to 2 sig. figs


def test_holm_input_order_does_not_matter():
    ps = [p for p, _ in PAPER_PAIRS]
    forward = hpf.holm_adjust(ps)
    backward = hpf.holm_adjust(ps[::-1])[::-1]
    assert forward == backward


def test_holm_monotone_capped_and_never_below_raw():
    ps = [0.01, 0.04, 0.03, 0.5]
    adj = hpf.holm_adjust(ps)
    assert all(a >= p for a, p in zip(adj, ps))
    assert all(a <= 1.0 for a in adj)
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    assert [adj[i] for i in order] == sorted(adj)
