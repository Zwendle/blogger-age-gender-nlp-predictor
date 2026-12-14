# Fine-tune distilbert-base-uncased on blogger chunks, then predict per blogger.
#
# Run from the repo root (one run per task / loss setting):
#     python -m distilbert.train --task age --weighted
#     python -m distilbert.train --task age
#     python -m distilbert.train --task gender
#
# Training uses K random chunks per blogger. After every epoch the model is scored
# on the validation bloggers (blogger-level macro-F1, chunk probabilities averaged
# per blogger) and the best epoch is kept. The test split is scored once, at the
# end, with every chunk of every blogger.
#
# Outputs in distilbert/results/<out>/: predictions.csv, metrics.json, run_info.json, best.pt.
# A run that stops early (Colab disconnect) continues from the last finished epoch when started again.
#
import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from llm.evaluate_llm import score
from llm.prompts import LABELS

from .data import REPO, Chunks, build_split, collate, load_split

MODEL = "distilbert-base-uncased"


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, df, task, loader_fn, dev, use_amp):
    # average softmax over each blogger's chunks. Returns one row per blogger
    model.eval()
    probs = []
    for ids, mask, _ in loader_fn(Chunks(df, task), shuffle=False):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    p = pd.DataFrame(np.concatenate(probs), columns=LABELS[task])
    p["blogger_id"] = df["blogger_id"].values
    by = p.groupby("blogger_id", sort=False)[LABELS[task]].mean()
    meta = df.groupby("blogger_id", sort=False)[["gender", "age_group"]].first()
    out = by.join(meta)
    out["true"] = out["age_group" if task == "age" else "gender"]
    out["pred"] = [LABELS[task][i] for i in by.values.argmax(1)]
    out["n_chunks"] = df.groupby("blogger_id", sort=False).size()
    return out.reset_index()


def main():
    # parse command-line options
    ap = argparse.ArgumentParser(description="Fine-tune distilbert-base-uncased on blogger chunks, then predict per blogger.")
    ap.add_argument("--task", choices=["age", "gender"], required=True)
    ap.add_argument("--weighted", action="store_true", help="class-weighted loss")
    ap.add_argument("--k", type=int, default=3, help="chunks per training blogger")
    ap.add_argument("--val-cap", type=int, default=10, help="max chunks per validation blogger")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", help="folder name under distilbert/results/")
    args = ap.parse_args()
    # name run by loss setting, create results folder
    setting = "weighted" if args.weighted else "unweighted"
    out_dir = REPO / "distilbert" / "results" / (args.out or f"{args.task}_{setting}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # seed torch, pick device, load tokenizer; mixed precision only on CUDA
    torch.manual_seed(args.seed)
    dev = device()
    use_amp = dev.type == "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    # batch builder: adds [CLS]/[SEP], pads to longest chunk
    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          collate_fn=partial(collate, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id))

    # tokenize and chunk each split, cached after first run
    t0 = time.time()
    train = build_split("train", tok, args.k, args.seed)
    val = build_split("val", tok, args.val_cap, args.seed)
    test = build_split("test", tok, None, args.seed)
    print(f"chunks: train {len(train)}, val {len(val)}, test {len(test)} "
          f"(prepared in {time.time() - t0:.0f}s); device {dev}")

    # count training chunks per class for inverse-frequency loss weights
    labels = LABELS[args.task]
    ytr = Chunks(train, args.task).y
    counts = np.bincount(ytr, minlength=len(labels))
    weights = torch.tensor(len(ytr) / (len(labels) * np.maximum(counts, 1)), dtype=torch.float)
    print("training chunks per class:", dict(zip(labels, counts.tolist())),
          "| loss weights:", dict(zip(labels, weights.tolist())) if args.weighted else "none")
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(dev) if args.weighted else None)

    # pretrained model with new classification head
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(labels)).to(dev)
    # optimizer and schedule: linear warmup over first 10% of steps, then linear decay
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * -(-len(train) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    # gradient scaling keeps float16 gradients from underflowing, CUDA only
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # training state, overwritten when resuming
    history, best_f1, best_epoch, done_epochs, spent = [], -1.0, 0, 0, 0.0
    last = out_dir / "last.pt"
    # resume after last finished epoch if Colab session ended mid-run
    if last.exists():
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        history, best_f1, best_epoch = ck["history"], ck["best_f1"], ck["best_epoch"]
        done_epochs, spent = ck["epoch"], ck["spent"]
        print(f"resuming after epoch {done_epochs}")
    # count time already spent before resume
    train_start = time.time() - spent
    for epoch in range(done_epochs + 1, args.epochs + 1):
        # one pass over training chunks, reshuffled each epoch
        model.train()
        total = 0.0
        for ids, mask, y in loader(Chunks(train, args.task), shuffle=True):
            opt.zero_grad()
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
            loss = loss_fn(logits.float(), y.to(dev))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
        # score validation bloggers, log epoch
        v = predict(model, val, args.task, loader, dev, use_amp)
        f1 = f1_score(v["true"], v["pred"], labels=labels, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": round(total / len(train), 4),
                        "val_macro_f1": round(f1, 4), "elapsed_s": round(time.time() - train_start)})
        print(history[-1], flush=True)
        # keep weights from best epoch so far
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            torch.save(model.state_dict(), out_dir / "best.pt")
        # save resume checkpoint for this epoch
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "history": history, "best_f1": best_f1, "best_epoch": best_epoch,
                    "spent": time.time() - train_start}, last.with_suffix(".tmp"))
        # write temp file then rename, so disconnect can't leave corrupt checkpoint
        last.with_suffix(".tmp").replace(last)
    train_seconds = time.time() - train_start

    # reload best epoch, predict every test chunk, time inference
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    t1 = time.time()
    res = predict(model, test, args.task, loader, dev, use_amp)
    infer_seconds = time.time() - t1

    # score test set; for age, also macro-F1 per gender and fairness gap
    metrics = score(res, labels)
    if args.task == "age":
        by_gender = {g: score(part, labels)["macro_f1"] for g, part in res.groupby("gender")}
        metrics["age_macro_f1_by_gender"] = by_gender
        if {"female", "male"} <= by_gender.keys():
            metrics["fairness_gap_female_minus_male"] = round(by_gender["female"] - by_gender["male"], 4)
            
    # save metrics, per-blogger predictions, run settings
    (out_dir / "metrics.json").write_text(json.dumps({f"{args.task}_{setting}": metrics}, indent=2))
    pred = res.assign(task=args.task, setting=setting)
    pred[["blogger_id", "task", "setting", "true", "pred", *labels, "n_chunks"]].sort_values("blogger_id") \
        .to_csv(out_dir / "predictions.csv", index=False)
    info = {"model": MODEL, "task": args.task, "setting": setting, "k": args.k, "val_cap": args.val_cap,
            "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
            "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "chunks": {"train": len(train), "val": len(val), "test": len(test)},
            "class_weights": weights.tolist() if args.weighted else None,
            "history": history, "best_epoch": best_epoch,
            "train_seconds": round(train_seconds), "test_inference_seconds": round(infer_seconds, 1),
            "test_bloggers": len(res)}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    # run finished, resume checkpoint no longer needed
    last.unlink(missing_ok=True)
    print(f"test: acc {metrics['accuracy']}, macro-F1 {metrics['macro_f1']} (best epoch {best_epoch}); "
          f"train {train_seconds:.0f}s, test inference {infer_seconds:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
