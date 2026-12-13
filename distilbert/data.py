# Cut each blogger's text into 512-token chunks for DistilBERT.
#
# A blogger's posts (cleaned by llm.data_prep.read_posts) are joined and tokenized once. The token list is cut into pieces of 510
# word-pieces; [CLS] and [SEP] are added when a batch is built, giving 512.
# Every chunk inherits its blogger's label.
#
#   train: keep K chunks per blogger, picked at random with a fixed seed per blogger
#   val:   keep up to `val_cap` chunks (only used to pick the best epoch)
#   test:  keep all chunks.
#
import pickle
import random
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from llm.data_prep import BLOG_DIR, read_posts
from llm.prompts import LABELS

REPO = Path(__file__).resolve().parent.parent
SPLIT_FILE = REPO / "llm" / "data" / "split.csv"
CACHE = REPO / "distilbert" / "cache"
CHUNK = 510  # + [CLS] + [SEP] = 512


def load_split():
    return pd.read_csv(SPLIT_FILE, dtype={"blogger_id": str})


def author_chunks(blogger_id, tokenizer, files):
    # All 510-token chunks of one blogger, in text order.
    text = " ".join(read_posts(files[blogger_id]))
    ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    return [np.array(ids[i:i + CHUNK], dtype=np.int32) for i in range(0, len(ids), CHUNK)]


def pick(chunks, blogger_id, limit, seed):
    # Random `limit` chunks (kept in text order), same choice on every run.
    if limit is None or len(chunks) <= limit:
        return chunks
    rng = random.Random(zlib.crc32(blogger_id.encode()) ^ seed)
    keep = sorted(rng.sample(range(len(chunks)), limit))
    return [chunks[i] for i in keep]


def build_split(split, tokenizer, per_author, seed=42):
    # Returns a DataFrame: blogger_id, gender, age_group, chunk (np array of token ids).
    name = f"{split}_{per_author}_{seed}.pkl"
    cache = CACHE / name
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    sp = load_split()
    sp = sp[sp["split"] == split]
    files = {p.name.split(".")[0]: p for p in BLOG_DIR.glob("*.xml")}
    rows = []
    for r in sp.itertuples():
        for c in pick(author_chunks(r.blogger_id, tokenizer, files), r.blogger_id, per_author, seed):
            rows.append((r.blogger_id, r.gender, r.age_group, c))
    df = pd.DataFrame(rows, columns=["blogger_id", "gender", "age_group", "chunk"])
    CACHE.mkdir(exist_ok=True)
    cache.write_bytes(pickle.dumps(df))
    return df


class Chunks(Dataset):
    def __init__(self, df, task):
        self.chunks = df["chunk"].tolist()
        self.y = [LABELS[task].index(v) for v in df["age_group" if task == "age" else "gender"]]

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        return self.chunks[i], self.y[i]


def collate(batch, cls_id, sep_id, pad_id):
    longest = max(len(c) for c, _ in batch) + 2
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), longest), dtype=torch.long)
    for i, (c, _) in enumerate(batch):
        seq = [cls_id, *c.tolist(), sep_id]
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
    return ids, mask, torch.tensor([y for _, y in batch])
