"""Download the four language models and convert them to the form the engine loads.

    python scripts/fetch_models.py [NAME ...] [--keep-gguf]

Source: Docker Hub `ai/` images, F16 weights, no account needed. Every file is checked against models.lock.json and a
finished model is skipped, so the script can be stopped and started again. About 18 GB is downloaded in all; each
download is deleted after conversion unless --keep-gguf is given."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import requests

from llm_maze.paths import MODEL_DIR, model_sources

HUB = "https://registry-1.docker.io/v2"
# The GGUF reader drops Llama's long-context position scaling, which changes the model's output. These are the published values.
LLAMA3_ROPE = {"rope_type": "llama3", "factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
               "original_max_position_embeddings": 8192, "rope_theta": 500000.0}


def sha256(f: Path) -> str:
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def download(m: dict, dst: Path, tries: int = 6) -> None:
    part = dst.with_suffix(".part")
    for k in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have >= m["gguf_bytes"]:
            break
        try:
            tok = requests.get("https://auth.docker.io/token", timeout=60,
                               params={"service": "registry.docker.io", "scope": f"repository:{m['repo']}:pull"})
            tok.raise_for_status()
            head = {"Authorization": f"Bearer {tok.json()['token']}"} | ({"Range": f"bytes={have}-"} if have else {})
            with requests.get(f"{HUB}/{m['repo']}/blobs/{m['gguf_digest']}", headers=head, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(part, "ab" if r.status_code == 206 else "wb") as f:
                    for block in r.iter_content(1 << 22):
                        f.write(block)
        except requests.RequestException as e:
            print(f"  attempt {k + 1} of {tries} stopped: {e}", flush=True)
    got = sha256(part) if part.exists() else "nothing"
    if f"sha256:{got}" != m["gguf_digest"]:
        part.unlink(missing_ok=True)
        raise SystemExit(f"{m['name']}: checksum of the download is wrong ({got}); the file was removed, run again")
    part.rename(dst)


def convert(m: dict, gguf: Path, out: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(gguf.parent, gguf_file=gguf.name)
    model = AutoModelForCausalLM.from_pretrained(gguf.parent, gguf_file=gguf.name, dtype=torch.bfloat16)
    cfg = model.config
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.clone().contiguous() for k, v in model.state_dict().items() if not (k == "lm_head.weight" and cfg.tie_word_embeddings)},
              out / "model.safetensors", metadata={"format": "pt"})
    cfg.save_pretrained(out)
    tok.save_pretrained(out)
    if m["rope_fix"] == "llama3":
        f = out / "config.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | {"rope_parameters": LLAMA3_ROPE}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--keep-gguf", action="store_true")
    a = ap.parse_args()
    src = {m["name"]: m for m in model_sources()}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for n in a.names or src:
        m, out, gguf = src[n], MODEL_DIR / n, MODEL_DIR / f"{n}.gguf"
        done = out / "converted.json"
        if done.exists():
            print(n, "is ready", flush=True)
            continue
        if not gguf.exists():
            print(n, f"downloading {m['gguf_bytes'] / 1e9:.1f} GB", flush=True)
            download(m, gguf)
        print(n, "converting", flush=True)
        convert(m, gguf, out)
        got = {"safetensors_sha256": sha256(out / "model.safetensors"), "tokenizer_sha256": sha256(out / "tokenizer.json")}
        same = {k: got[k] == m[k] for k in got}
        print(n, "converted;", "identical to the original run" if all(same.values()) else f"NOT identical to the original run: {same}", flush=True)
        done.write_text(json.dumps(got | {"identical_to_v1.0.0": same}, indent=1))
        if not a.keep_gguf:
            gguf.unlink()


if __name__ == "__main__":
    main()
