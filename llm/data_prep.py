"""Data loading, author-level split and excerpt sampling for the LLM experiments.

Each file in data/blogs/ holds every post by one blogger. The filename carries
the labels: <id>.<gender>.<age>.<industry>.<sign>.xml, so the split can be made
from filenames alone and only the bloggers we actually prompt need their text
parsed.

Run from the repo root:
    python -m llm.data_prep                       # default split, 500 bloggers
    python -m llm.data_prep --split-file splits.csv   # reuse the team's split

Outputs (in llm/data/):
    llm_sample.csv        test bloggers with a ~500-token excerpt each
    fewshot_examples.json five labelled training excerpts per task
"""

import argparse
import html
import json
import random
import re
import zlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parent.parent
BLOG_DIR = REPO / "data" / "blogs"
OUT_DIR = REPO / "llm" / "data"

AGE_LABELS = ["13-17", "23-27", "33+"]
GENDER_LABELS = ["female", "male"]
SEED = 42
EXCERPT_TOKENS = 500


def age_group(age: int) -> str:
    """Map a raw age to one of the corpus's three age bands."""
    if 13 <= age <= 17:
        return "13-17"
    if 23 <= age <= 27:
        return "23-27"
    if 33 <= age <= 48:
        return "33+"
    raise ValueError(f"age {age} is outside the corpus's bands")


def load_metadata(blog_dir: Path = BLOG_DIR) -> pd.DataFrame:
    """One row per blogger, read from filenames only."""
    rows = []
    for path in sorted(blog_dir.glob("*.xml")):
        blogger_id, gender, age, industry, sign = path.stem.split(".")
        rows.append({
            "blogger_id": blogger_id,
            "gender": gender,
            "age": int(age),
            "age_group": age_group(int(age)),
            "industry": industry,
            "sign": sign,
            "path": str(path.relative_to(REPO).as_posix()),
        })
    return pd.DataFrame(rows)


def make_split(meta: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """80/10/10 split by author, stratified on age group x gender.

    This follows the split described in the check-in. If the team saved its own
    split, pass it with --split-file instead so every model uses the same bloggers.
    """
    strata = meta["age_group"] + "_" + meta["gender"]
    train_ids, rest_ids = train_test_split(
        meta["blogger_id"], test_size=0.2, stratify=strata, random_state=seed)
    rest_strata = strata[meta["blogger_id"].isin(rest_ids)]
    val_ids, test_ids = train_test_split(
        rest_ids, test_size=0.5, stratify=rest_strata, random_state=seed)
    split = pd.Series("train", index=meta["blogger_id"].values)
    split[val_ids.values] = "val"
    split[test_ids.values] = "test"
    return split


POST_RE = re.compile(r"<post>(.*?)</post>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")


def read_posts(path: Path) -> list[str]:
    """Return a blogger's cleaned, non-empty posts in file order.

    The files are not valid XML (stray markup, mixed encodings), so posts are
    pulled out with a regex rather than an XML parser. Leftover HTML tags are
    removed; slang, misspellings and emoticons are kept on purpose because they
    are age and gender signals.
    """
    data = path.read_bytes()
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("cp1252", errors="replace")  # most non-UTF-8 files are Windows-1252
    posts = []
    for body in POST_RE.findall(raw):
        text = TAG_RE.sub(" ", html.unescape(body))
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            posts.append(text)
    return posts


def excerpt(posts: list[str], blogger_id: str, n_tokens: int = EXCERPT_TOKENS) -> str:
    """Take about n_tokens whitespace tokens starting at a random post.

    The start post is chosen with a seed derived from the blogger id, so the
    same blogger always gets the same excerpt (the linear models can be scored
    on exactly this text). Bloggers with less text get everything they wrote.
    """
    rng = random.Random(zlib.crc32(blogger_id.encode()) ^ SEED)
    tokens_per_post = [p.split() for p in posts]
    total = sum(len(t) for t in tokens_per_post)
    if total <= n_tokens:
        return " ".join(tok for t in tokens_per_post for tok in t)
    # Only start where at least n_tokens remain, so excerpts are full length.
    remaining, starts = total, []
    for i, t in enumerate(tokens_per_post):
        if remaining >= n_tokens:
            starts.append(i)
        remaining -= len(t)
    start = rng.choice(starts)
    out = []
    for t in tokens_per_post[start:]:
        out.extend(t)
        if len(out) >= n_tokens:
            break
    return " ".join(out[:n_tokens])


def sample_test(meta: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Draw n test bloggers, stratified on age group x gender.

    Proportional stratification keeps the class mix of the full test set
    (about 15.5% in 33+), so LLM scores compare directly with the other models.
    """
    test = meta[meta["split"] == "test"]
    if n >= len(test):
        return test.copy()
    strata = test["age_group"] + "_" + test["gender"]
    sample, _ = train_test_split(test, train_size=n, stratify=strata, random_state=seed)
    return sample.sort_values("blogger_id")


FEWSHOT_ORDER = {
    # Five examples per task. Every class appears at least once, and the order
    # is mixed so the model can't learn "the last label shown is the answer".
    "age": ["23-27", "13-17", "33+", "13-17", "23-27"],
    "gender": ["female", "male", "male", "female", "female"],
}


def pick_fewshot(meta: pd.DataFrame, seed: int = SEED) -> dict:
    """Choose fixed five-shot examples from the training split.

    Only bloggers with at least a full excerpt of text are used, and no blogger
    appears in both tasks' example sets.
    """
    train = meta[meta["split"] == "train"].sample(frac=1, random_state=seed)
    used, examples = set(), {}
    for task, order in FEWSHOT_ORDER.items():
        column = "age_group" if task == "age" else "gender"
        examples[task] = []
        for label in order:
            for row in train[train[column] == label].itertuples():
                if row.blogger_id in used:
                    continue
                posts = read_posts(REPO / row.path)
                if sum(len(p.split()) for p in posts) < EXCERPT_TOKENS:
                    continue
                used.add(row.blogger_id)
                examples[task].append({
                    "blogger_id": row.blogger_id,
                    "label": label,
                    "excerpt": excerpt(posts, row.blogger_id),
                })
                break
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=500, help="test bloggers to sample")
    parser.add_argument("--split-file", type=Path,
                        help="CSV with blogger_id,split columns to reuse an existing split")
    args = parser.parse_args()

    meta = load_metadata()
    if args.split_file:
        given = pd.read_csv(args.split_file, dtype={"blogger_id": str})
        meta = meta.merge(given[["blogger_id", "split"]], on="blogger_id", how="left")
        missing = meta["split"].isna().sum()
        if missing:
            raise SystemExit(f"{missing} bloggers are missing from {args.split_file}")
    else:
        meta["split"] = meta["blogger_id"].map(make_split(meta))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta[["blogger_id", "gender", "age", "age_group", "split"]].to_csv(
        OUT_DIR / "split.csv", index=False)

    sample = sample_test(meta, args.n)
    sample["excerpt"] = [excerpt(read_posts(REPO / p), b)
                         for p, b in zip(sample["path"], sample["blogger_id"])]
    sample["n_tokens"] = sample["excerpt"].str.split().str.len()
    sample = sample[sample["n_tokens"] > 0]
    cols = ["blogger_id", "age_group", "gender", "n_tokens", "excerpt"]
    sample[cols].to_csv(OUT_DIR / "llm_sample.csv", index=False)

    fewshot = pick_fewshot(meta)
    (OUT_DIR / "fewshot_examples.json").write_text(json.dumps(fewshot, indent=2), encoding="utf-8")

    print(f"split: {meta['split'].value_counts().to_dict()}")
    print(f"sample: {len(sample)} bloggers, age mix {sample['age_group'].value_counts().to_dict()}, "
          f"gender mix {sample['gender'].value_counts().to_dict()}")
    print(f"excerpt length: median {int(sample['n_tokens'].median())}, "
          f"{(sample['n_tokens'] < EXCERPT_TOKENS).sum()} shorter than {EXCERPT_TOKENS}")


if __name__ == "__main__":
    main()
