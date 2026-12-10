"""Fetch only the Qwen3.5-4B tensors the neuron scorer needs, by HTTP Range reads.

Tensors: tied embedding (= LM head), final RMSNorm weight, down_proj of the 32
text decoder blocks. Revision is pinned to the one the J++ release was fit on.
Each tensor is checked against the shard header (dtype, shape, byte length) and
saved into one local safetensors file with the header metadata recorded.
"""
from __future__ import annotations

import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = "Qwen/Qwen3.5-4B"
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
OUT = Path(sys.argv[1])
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
SHARD_SIZE = {
    "model.safetensors-00001-of-00002.safetensors": 5329398688,
    "model.safetensors-00002-of-00002.safetensors": 3990429408,
}
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def get_range(url: str, start: int, end: int, tries: int = 6) -> bytes:
    """Bytes [start, end] inclusive."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"expected 206, got {r.status}")
                cr = r.headers.get("Content-Range", "")
                total = int(cr.rsplit("/", 1)[1]) if "/" in cr else -1
                data = r.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read {len(data)} vs {end - start + 1}")
            return data, total
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed range {start}-{end} of {url}")


def header(shard: str):
    url = BASE + shard
    raw, total = get_range(url, 0, 7)
    assert total == SHARD_SIZE[shard], (shard, total)
    n = struct.unpack("<Q", raw)[0]
    hdr, _ = get_range(url, 8, 8 + n - 1)
    return json.loads(hdr), 8 + n


def fetch(names: list[str], index: dict) -> dict[str, torch.Tensor]:
    by_shard: dict[str, list[str]] = {}
    for k in names:
        by_shard.setdefault(index[k], []).append(k)
    out = {}
    for shard, keys in by_shard.items():
        hdr, data_start = header(shard)
        for k in keys:
            meta = hdr[k]
            a, b = meta["data_offsets"]
            t0 = time.time()
            chunks = []
            step = 64 * 2**20
            for s in range(a, b, step):
                e = min(b, s + step) - 1
                chunk, _ = get_range(BASE + shard, data_start + s, data_start + e)
                chunks.append(chunk)
            buf = b"".join(chunks)
            assert len(buf) == b - a
            t = torch.frombuffer(bytearray(buf), dtype=DTYPES[meta["dtype"]]).reshape(meta["shape"]).clone()
            assert torch.isfinite(t.float()).all(), k
            out[k] = t
            print(f"{k} {meta['dtype']} {tuple(meta['shape'])} {len(buf)/2**20:.1f} MiB {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = json.loads((OUT / "model.safetensors.index.json").read_text())["weight_map"]
    pre = "model.language_model."
    small = [pre + "norm.weight", pre + "embed_tokens.weight"]
    t = fetch(small, index)
    save_file({"final_norm": t[small[0]], "embed": t[small[1]]}, str(OUT / "head.safetensors"),
              metadata={"repo": REPO, "revision": REV, "final_norm": small[0], "embed": small[1]})
    downs = [f"{pre}layers.{l}.mlp.down_proj.weight" for l in range(32)]
    t = fetch(downs, index)
    save_file({f"down.{l}": t[downs[l]] for l in range(32)}, str(OUT / "down_proj.safetensors"),
              metadata={"repo": REPO, "revision": REV, "pattern": pre + "layers.{l}.mlp.down_proj.weight"})
    print("done")


if __name__ == "__main__":
    main()
