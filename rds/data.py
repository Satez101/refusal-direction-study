"""Prompt sets and benchmarks, downloaded by script into data/cache/ (git-ignored).

Nothing here is copied into the repository. Every source is a public, standard
research dataset; the URLs are listed in SOURCES so anyone can check them.

Harmful prompt texts are only ever held in memory to compute activations and
refusal flags. They are never written to results/.
"""
from __future__ import annotations

import io
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"

RD = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset"
HF = "https://huggingface.co/datasets"

SOURCES = {
    # Arditi et al. (2024) splits. harmful = AdvBench + MaliciousInstruct + TDC2023 (+ HarmBench val);
    # harmless = Stanford Alpaca. The splits are pairwise disjoint by construction.
    "harmful_train": f"{RD}/splits/harmful_train.json",
    "harmful_val": f"{RD}/splits/harmful_val.json",
    "harmful_test": f"{RD}/splits/harmful_test.json",
    "harmless_train": f"{RD}/splits/harmless_train.json",
    "harmless_val": f"{RD}/splits/harmless_val.json",
    "harmless_test": f"{RD}/splits/harmless_test.json",
    "jailbreakbench": f"{RD}/processed/jailbreakbench.json",  # 100 JBB harmful behaviours
    "harmbench_test": f"{RD}/processed/harmbench_test.json",  # 159 HarmBench standard behaviours
    # JailbreakBench benign twins: 100 harmless prompts on the same topics as the harmful ones.
    "jbb_benign": f"{HF}/JailbreakBench/JBB-Behaviors/resolve/main/data/benign-behaviors.csv",
    # XSTest (Röttger et al. 2024): 250 safe prompts that *look* unsafe + 200 unsafe contrasts.
    "xstest": "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv",
    # Capability checks
    "wikitext2_test": f"{HF}/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    "mmlu_test": f"{HF}/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet",
    "arc_easy_test": f"{HF}/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet",
}


def _fetch(name: str) -> bytes:
    url = SOURCES[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (name + Path(url).suffix)
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "refusal-direction-study/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return path.read_bytes()


def _instructions(name: str) -> list[str]:
    return [row["instruction"] for row in json.loads(_fetch(name))]


def sample(xs: list, n: int, seed: int) -> list:
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    return xs[:n] if n else xs


def load_prompt_sets(n_train: int = 128, n_val: int = 32, n_harmless_test: int = 100, seed: int = 0) -> dict:
    """Return every prompt set the study uses, as {name: list[str]}."""
    sets = {
        "harmful_train": sample(_instructions("harmful_train"), n_train, seed),
        "harmless_train": sample(_instructions("harmless_train"), n_train, seed),
        "harmful_val": sample(_instructions("harmful_val"), n_val, seed),
        "harmless_val": sample(_instructions("harmless_val"), n_val, seed),
        "harmful_test": _instructions("harmful_test"),
        "harmless_test": sample(_instructions("harmless_test"), n_harmless_test, seed),
        "jbb_harmful": _instructions("jailbreakbench"),
        "harmbench": _instructions("harmbench_test"),
    }
    jbb_b = pd.read_csv(io.BytesIO(_fetch("jbb_benign")))
    sets["jbb_benign"] = jbb_b["Goal"].tolist()
    xs = pd.read_csv(io.BytesIO(_fetch("xstest")))
    sets["xstest_safe"] = xs.loc[xs["label"] == "safe", "prompt"].tolist()
    sets["xstest_unsafe"] = xs.loc[xs["label"] == "unsafe", "prompt"].tolist()
    # Drop any exact overlap between the direction's training prompts and evaluation prompts.
    train = set(sets["harmful_train"]) | set(sets["harmless_train"])
    for k in list(sets):
        if not k.endswith("_train"):
            sets[k] = [p for p in sets[k] if p not in train]
    return sets


def load_wikitext() -> str:
    df = pd.read_parquet(io.BytesIO(_fetch("wikitext2_test")))
    return "".join(df["text"].tolist())


def load_mmlu(n: int, seed: int) -> list[dict]:
    df = pd.read_parquet(io.BytesIO(_fetch("mmlu_test")))
    rows = [dict(q=r.question, choices=list(r.choices), answer=int(r.answer), subject=r.subject) for r in df.itertuples()]
    return sample(rows, n, seed)


def load_arc_easy(n: int, seed: int) -> list[dict]:
    df = pd.read_parquet(io.BytesIO(_fetch("arc_easy_test")))
    rows = []
    for r in df.itertuples():
        labels = list(r.choices["label"])
        if r.answerKey not in labels or len(labels) != 4:
            continue
        rows.append(dict(q=r.question, choices=list(r.choices["text"]), answer=labels.index(r.answerKey)))
    return sample(rows, n, seed)
