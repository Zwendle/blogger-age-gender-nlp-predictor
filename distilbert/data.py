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
    """Load team's author split.

    Returns:
        pandas.DataFrame: One row per blogger, read from ``llm/data/split.csv``, with
        ``blogger_id`` (as a string), ``gender``, ``age``, ``age_group`` and ``split``
        (one of ``"train"``, ``"val"`` or ``"test"``)
    """
    return pd.read_csv(SPLIT_FILE, dtype={"blogger_id": str})


def author_chunks(blogger_id, tokenizer, files):
    """Tokenize one blogger's posts and cut them into 510-token chunks.
    Posts are cleaned by ``llm.data_prep.read_posts`` and joined with spaces,
    then tokenized once without special tokens or truncation.

    Args:
        blogger_id (str): blogger's id, as in the split file.
        tokenizer: HuggingFace tokenizer, e.g. ``distilbert-base-uncased``.
        files (dict[str, pathlib.Path]): maps each blogger id to their xml file in ``data/blogs/``.

    Returns:
        list[numpy.ndarray]: blogger's chunks in text order, each an array of
        up to ``CHUNK`` (510) token ids. Only the last chunk can be shorter. The list is
        empty if the blogger has no text
    """
    text = " ".join(read_posts(files[blogger_id]))
    ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    return [np.array(ids[i:i + CHUNK], dtype=np.int32) for i in range(0, len(ids), CHUNK)]


def pick(chunks, blogger_id, limit, seed):
    """Choose up to ``limit`` of a blogger's chunks at random, the same way on every run.
    The random generator is seeded from the blogger id and ``seed``, so a blogger always
    gets the same chunks, whatever order the bloggers are processed in.

    Args:
        chunks (list[numpy.ndarray]): blogger's chunks, as returned by ``author_chunks``.
        blogger_id (str): blogger's id, used to seed the choice.
        limit (int | None): most chunks to keep. ``None`` keeps all.
        seed (int): run's seed, mixed into the per-blogger seed.

    Returns:
        list[numpy.ndarray]: The chosen chunks, still in text order. All of ``chunks`` if
        ``limit`` is ``None`` or there are no more than ``limit`` of them
    """
    if limit is None or len(chunks) <= limit:
        return chunks
    rng = random.Random(zlib.crc32(blogger_id.encode()) ^ seed)
    keep = sorted(rng.sample(range(len(chunks)), limit))
    return [chunks[i] for i in keep]


def build_split(split, tokenizer, per_author, seed=42):
    """Build the chunks for every blogger in one split, using the cache when it exists.
    The result is cached in ``distilbert/cache/<split>_<per_author>_<seed>.pkl``. A later
    call with the same arguments loads that file instead of tokenizing again. Delete the
    file to rebuild it.

    Args:
        split (str): which split to build: ``"train"``, ``"val"`` or ``"test"``.
        tokenizer: HuggingFace tokenizer, e.g. ``distilbert-base-uncased``.
        per_author (int | None): most chunks to keep per blogger (see ``pick``). ``None`` keeps every chunk.
        seed (int): seed for choosing chunks. Defaults to 42.

    Returns:
        pandas.DataFrame: one row per chunk, with columns ``blogger_id``, ``gender``,
        ``age_group`` and ``chunk`` (a ``numpy.ndarray`` of token ids). A blogger's rows
        are consecutive and in text order
    """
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
    """A PyTorch dataset of token chunks and their labels for one task."""

    def __init__(self, df, task):
        """Store the chunks and turn each label into its index.

        Args:
            df (pandas.DataFrame): chunks as returned by ``build_split``.
            task (str): ``"age"`` or ``"gender"``. Picks the label column and the label order from ``llm.prompts.LABELS``
        """
        self.chunks = df["chunk"].tolist()
        self.y = [LABELS[task].index(v) for v in df["age_group" if task == "age" else "gender"]]

    def __len__(self):
        """Return the number of chunks.

        Returns:
            int: how many chunks the dataset holds.
        """
        return len(self.chunks)

    def __getitem__(self, i):
        """Return one chunk and its label.

        Args:
            i (int): chunk's position in the dataset.

        Returns:
            tuple[numpy.ndarray, int]: chunk's token ids (without special tokens) and the
            index of its label in ``LABELS[task]``
        """
        return self.chunks[i], self.y[i]


def collate(batch, cls_id, sep_id, pad_id):
    """Turn a list of chunks into padded model inputs.
    Adds ``[CLS]`` at the start and ``[SEP]`` at the end of each chunk, then pads every
    sequence to the longest one in the batch.

    Args:
        batch (list[tuple[numpy.ndarray, int]]): items from a ``Chunks`` dataset.
        cls_id (int): token id of ``[CLS]``.
        sep_id (int): token id of ``[SEP]``.
        pad_id (int): token id used for padding.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - ``ids``: token ids, shape ``(batch size, longest chunk + 2)``.
            - ``mask``: attention mask of the same shape, 1 for real tokens and 0 for padding.
            - ``labels``: the label index of each chunk, shape ``(batch size,)``
    """
    longest = max(len(c) for c, _ in batch) + 2
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), longest), dtype=torch.long)
    for i, (c, _) in enumerate(batch):
        seq = [cls_id, *c.tolist(), sep_id]
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
    return ids, mask, torch.tensor([y for _, y in batch])
