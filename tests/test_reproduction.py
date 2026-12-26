"""The pieces that let others check the results: compact maps, the comparison, stored files and pinned models."""
import numpy as np

from llm_maze import compare
from llm_maze.compact import pack, unpack
from llm_maze.config import MODELS
from llm_maze.hypotheses import FILE, source_hash
from llm_maze.maptests import place_test, sr_code
from llm_maze.paths import PROBES, REFERENCE, model_sources


def test_compact_map_gives_the_same_scores(maze):
    C = sr_code(maze) + np.random.default_rng(0).normal(0, 1e-3, (maze.n, maze.n))
    C[[3, 77]] = np.nan                     # two places never visited
    D = unpack(pack(C))
    assert (np.isnan(D).all(1) == np.isnan(C).all(1)).all()
    a, b = place_test(C, maze), place_test(D, maze)
    assert all(abs(a[k] - b[k]) < 1e-4 for k in ("rsa_sr", "rsa_hops", "walls"))


def test_compare_finds_changed_and_missing_values():
    ref = {"a": [1.0, 2.0], "ok": True, "seconds": 5, "s": "x"}
    assert not compare.compare({"a": [1.0, 2.0 + 1e-12], "ok": True, "seconds": 9, "s": "x"}, ref)["diff"]
    c = compare.compare({"a": [1.5], "ok": False, "seconds": 5, "s": "x"}, ref)
    assert c["diff"] == {("a", "0"): 0.5, ("ok",): float("inf")} and c["missing"] == [("a", "1")]


def test_reference_and_locks_are_complete():
    assert {m["name"] for m in model_sources()} == set(MODELS) == {f.stem for f in PROBES.glob("*.npz")}
    assert all(m["gguf_digest"].startswith("sha256:") and len(m["safetensors_sha256"]) == 64 for m in model_sources())
    assert source_hash() in FILE.read_text()
    listed = {ln.split("  ", 1)[1] for ln in (REFERENCE / "SHA256SUMS").read_text().splitlines()}
    assert listed == {str(f.relative_to(REFERENCE)) for f in REFERENCE.rglob("*") if f.is_file()} - {"SHA256SUMS"}
