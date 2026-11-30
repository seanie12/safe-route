"""Download the SafeRoute data and trained routers from the Hugging Face Hub into the layout the scripts expect.

  python download.py data                          # data/{3,guardian,aug}, evaluation sets
  python download.py data --version 3              # one larger model only
  python download.py router --version 3 --seed 0   # save/3/bnn_small/model.pt for eval.py

--version 3 is Llama-Guard-3-8B and --version guardian is Granite-Guardian-3-8B as the larger model.
--local_dir rebuilds from a local copy of the dataset or router repository instead of the Hub.
"""
import json
import os
import shutil

import fire
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

DATA_REPO = "dongboklee/SafeRoute-data"
ROUTER_REPO = "dongboklee/SafeRoute-router"
CONFIGS = {"3": "llama-guard-3-8b", "guardian": "granite-guardian-3-8b"}


def _versions(version):
    return list(CONFIGS) if version is None else [str(version)]


def _split(root, config, split):
    d = os.path.join(root, "data", config)
    files = sorted(f for f in os.listdir(d) if f.startswith(f"{split}-") and f.endswith(".parquet"))
    return pq.read_table([os.path.join(d, f) for f in files]) if files else None


def _features(table):
    col = table.column("feature").combine_chunks()
    return torch.from_numpy(col.flatten().to_numpy().reshape(len(col), -1).copy())


def _col(table, name):
    return table.column(name).to_pylist()


def data(version=None, data_dir="data", local_dir=None):
    root = local_dir or snapshot_download(
        DATA_REPO, repo_type="dataset",
        allow_patterns=[f"data/{CONFIGS[v]}/*" for v in _versions(version)] + ["data/paraphrases/*", "eval/*", "eval/**"])
    for v in _versions(version):
        out = os.path.join(data_dir, v)
        os.makedirs(out, exist_ok=True)
        for split, name in [("train", "train"), ("validation", "val")]:
            t = _split(root, CONFIGS[v], split)
            items = [{"prompt": p, "response": r, "label": l, "harmfulness": h} for p, r, l, h in
                     zip(_col(t, "prompt"), _col(t, "response"), _col(t, "label"), _col(t, "harmfulness"))]
            json.dump(items, open(os.path.join(out, f"1B_8B_{name}.json"), "w"))
            torch.save(_features(t), os.path.join(out, f"{name}_features.pt"))
            # create_dataset.py stores these labels as float
            torch.save(torch.tensor(_col(t, "label"), dtype=torch.float32), os.path.join(out, f"{name}_labels.pt"))
        r = 0
        while (t := _split(root, CONFIGS[v], f"round{r}")) is not None:
            torch.save(_features(t), os.path.join(out, f"round{r}_features.pt"))
            torch.save(torch.tensor(_col(t, "label"), dtype=torch.long), os.path.join(out, f"round{r}_labels.pt"))
            r += 1
        print(f"{out}: train, val and {r} paraphrase rounds")
    aug = os.path.join(data_dir, "aug")
    os.makedirs(aug, exist_ok=True)
    r = 0
    while (t := _split(root, "paraphrases", f"round{r}")) is not None:
        json.dump({k: _col(t, c) for k, c in [("prompts", "prompt"), ("responses", "response"),
                   ("prompts_label", "prompt_label"), ("responses_label", "response_label"), ("labels", "label")]},
                  open(os.path.join(aug, f"round{r}.json"), "w"))
        r += 1
    for dirpath, _, files in os.walk(os.path.join(root, "eval")):
        rel = os.path.relpath(dirpath, os.path.join(root, "eval"))
        os.makedirs(os.path.join(data_dir, rel), exist_ok=True)
        for f in files:
            shutil.copy(os.path.join(dirpath, f), os.path.join(data_dir, rel, f))


def router(version=3, seed=0, save_dir="save", local_dir=None):
    sub = f"{CONFIGS[str(version)]}/seed{seed}"
    root = local_dir or snapshot_download(ROUTER_REPO, allow_patterns=[f"{sub}/*"])
    config = json.load(open(os.path.join(root, sub, "config.json")))
    out = os.path.join(save_dir, str(version), "bnn_small")
    os.makedirs(out, exist_ok=True)
    torch.save({"state_dict": load_file(os.path.join(root, sub, "model.safetensors")), "layer_idx": config["layer_idx"]},
               os.path.join(out, "model.pt"))
    print(f"{out}/model.pt <- {ROUTER_REPO}/{sub}")


if __name__ == "__main__":
    fire.Fire({"data": data, "router": router})
