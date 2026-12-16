import argparse
import json
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    brier_score_loss
)

SETS = {
    "actual": [4],
    "uncertainty": list(range(3)),
    "visual": [3],
    "observable_pre": list(range(4)),
    "observable_all": list(range(5)),
    "intermediate": list(range(5, 2053)),
    "final": list(range(2053, 4101)),
    "hidden": list(range(5, 4101)),
    "combined_pre": list(range(4)) + list(range(5, 4101)),
    "candidate": list(range(4101))
}


def load(a, out):
    rows = json.loads(Path(a.annotations).read_text())
    original = json.loads(Path(a.original).read_text())

    random.Random(42).shuffle(original)

    pilot = {
        str(r["image_id"])
        for r in original[:200]
    }

    images = sorted({
        str(r["image_id"])
        for r in rows
    })

    rng = np.random.default_rng(42)

    eligible = np.array(sorted(set(images) - pilot))
    rng.shuffle(eligible)

    n = round(0.15 * len(images))

    test = set(eligible[:n])
    val = set(eligible[n:2*n])
    train = set(images) - test - val

    assert not train & val
    assert not train & test
    assert not val & test
    assert not pilot & test
    assert not pilot & val

    splits = {
        "train": sorted(train),
        "validation": sorted(val),
        "test": sorted(test)
    }

    (out / "splits.json").write_text(
        json.dumps(splits, indent=2)
    )

    lookup = {
        g: k
        for k, gs in splits.items()
        for g in gs
    }

    records = []
    total = 0

    print("Loading token metadata...", flush=True)

    for i, r in enumerate(rows, 1):
        g = str(r["image_id"])
        rid = str(r["id"])

        key = hashlib.sha256(
            (g + "|" + rid).encode()
        ).hexdigest()

        f = Path(a.features) / (key + ".npz")

        with np.load(f, allow_pickle=False) as d:
            y = d["y"]
            cats = d["categories"]

            assert str(d["image"].item()) == g
            assert str(d["response"].item()) == rid

            onset = (y == 1) & np.r_[True, y[:-1] == 0]

            records.append(pd.DataFrame({
                "image": g,
                "response": rid,
                "token": np.arange(len(y)),
                "label": y,
                "category": cats,
                "onset": onset,
                "split": lookup[g]
            }))

            total += len(y)

        if i % 1000 == 0:
            print(
                f"Metadata: {i}/{len(rows)}",
                flush=True
            )

    meta = pd.concat(records, ignore_index=True)
    meta.to_csv(out / "tokens.csv", index=False)

    print(
        f"Creating memory-mapped matrix: {total} tokens",
        flush=True
    )

    z = np.lib.format.open_memmap(
        out / "matrix.npy",
        mode="w+",
        dtype="float16",
        shape=(total, 4101)
    )

    obs = np.empty((total, 5), np.float32)
    pos = 0

    for i, r in enumerate(rows, 1):
        key = hashlib.sha256(
            (
                str(r["image_id"])
                + "|"
                + str(r["id"])
            ).encode()
        ).hexdigest()

        f = Path(a.features) / (key + ".npz")

        with np.load(f, allow_pickle=False) as d:
            n = len(d["y"])

            obs[pos:pos+n] = d["x"]
            z[pos:pos+n, 5:] = d["h"]

            pos += n

        if i % 1000 == 0:
            print(
                f"Matrix: {i}/{len(rows)}",
                flush=True
            )

    z.flush()
    np.save(out / "observable.npy", obs)

    return z, obs, meta


def batch(z, obs, idx, cols):
    x = np.empty(
        (len(idx), len(cols)),
        dtype=np.float32
    )

    c = np.asarray(cols)
    mask = c < 5

    if mask.any():
        x[:, mask] = obs[np.ix_(idx, c[mask])]

    if (~mask).any():
        x[:, ~mask] = z[np.ix_(idx, c[~mask])]

    return x


def fit(
    z, obs, y, tr, v, cols,
    kind, seed, epochs, bs, device
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    gpu_mode = isinstance(z, torch.Tensor)

    if gpu_mode:
        col_gpu = torch.as_tensor(
            cols, dtype=torch.long, device=device
        )

        tr_gpu = torch.as_tensor(
            tr, dtype=torch.long, device=device
        )

        # Training-only normalization statistics.
        sums = torch.zeros(
            len(cols), dtype=torch.float64,
            device=device
        )
        squares = torch.zeros_like(sums)

        for i in range(0, len(tr_gpu), bs):
            idx = tr_gpu[i:i+bs]

            x = z[
                idx[:, None],
                col_gpu[None, :]
            ].double()

            sums += x.sum(dim=0)
            squares += x.square().sum(dim=0)

        mean_gpu = (sums / len(tr)).float()

        scale_gpu = torch.sqrt(
            torch.clamp(
                squares / len(tr)
                - (sums / len(tr)).square(),
                min=1e-12
            )
        ).float()

        scale_gpu[scale_gpu < 1e-5] = 1

        mean = mean_gpu.cpu().numpy()
        scale = scale_gpu.cpu().numpy()

        # Standardize this feature configuration once.
        X = torch.empty(
            (len(z), len(cols)),
            dtype=torch.float32,
            device=device
        )

        for i in range(0, len(z), 8192):
            j = min(i + 8192, len(z))

            X[i:j] = (
                z[i:j].index_select(1, col_gpu)
                - mean_gpu
            ) / scale_gpu

        y_gpu = torch.as_tensor(
            y, dtype=torch.float32, device=device
        )

        def tensor(idx):
            idx = torch.as_tensor(
                idx, dtype=torch.long, device=device
            )
            return X.index_select(0, idx)

    else:
        sums = np.zeros(len(cols))
        squares = sums.copy()

        for i in range(0, len(tr), bs):
            x = batch(z, obs, tr[i:i+bs], cols)
            sums += x.sum(0, dtype=np.float64)
            squares += np.square(
                x, dtype=np.float64
            ).sum(0)

        mean = sums / len(tr)
        scale = np.sqrt(
            np.maximum(
                squares / len(tr) - mean**2,
                1e-12
            )
        )

        scale[scale < 1e-5] = 1
        mean = mean.astype("float32")
        scale = scale.astype("float32")

        def tensor(idx):
            x = batch(z, obs, idx, cols)
            x = (x - mean) / scale
            return torch.from_numpy(x).to(device)

    if kind == "logistic":
        model = nn.Linear(len(cols), 1)
    else:
        model = nn.Sequential(
            nn.Linear(len(cols), 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

    model = model.to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    positive = int((y[tr] == 1).sum())
    negative = int((y[tr] == 0).sum())

    assert positive > 0
    assert negative > 0

    weight = torch.tensor(
        negative / positive,
        device=device,
        dtype=torch.float32
    )

    loss = nn.BCEWithLogitsLoss(
        pos_weight=weight
    )

    def predict(idx):
        model.eval()

        with torch.no_grad():
            return np.concatenate([
                torch.sigmoid(
                    model(
                        tensor(idx[i:i+bs])
                    ).flatten()
                ).cpu().numpy()
                for i in range(0, len(idx), bs)
            ])

    best = -1
    state = None
    stale = 0

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(tr)

        if gpu_mode:
            order = torch.as_tensor(
                order,
                dtype=torch.long,
                device=device
            )

        running_loss = (
            torch.zeros((), device=device)
            if gpu_mode else 0.0
        )
        batches = 0

        for i in range(0, len(order), bs):
            idx = order[i:i+bs]

            opt.zero_grad()

            if gpu_mode:
                target = y_gpu.index_select(0, idx)
            else:
                target = torch.tensor(
                    y[idx],
                    dtype=torch.float32,
                    device=device
                )

            l = loss(
                model(tensor(idx)).flatten(),
                target
            )

            l.backward()
            opt.step()

            running_loss += (
                l.detach() if gpu_mode else l.item()
            )
            batches += 1

        if gpu_mode:
            running_loss = running_loss.item()

        ap = average_precision_score(
            y[v], predict(v)
        )

        print(
            f"  Epoch {epoch+1}/{epochs} "
            f"loss={running_loss/batches:.5f} "
            f"validation_AP={ap:.5f}",
            flush=True
        )

        if ap > best + 1e-6:
            best = ap

            state = {
                k: w.detach().cpu().clone()
                for k, w in model.state_dict().items()
            }

            stale = 0
        else:
            stale += 1

        if stale >= 4:
            print("  Early stopping", flush=True)
            break

    model.load_state_dict(state)

    checkpoint = {
        "state": state,
        "mean": mean,
        "scale": scale,
        "cols": cols,
        "kind": kind,
        "seed": seed
    }

    return predict, checkpoint, best


def metrics(y, s, threshold):
    p, r, f, _ = precision_recall_fscore_support(
        y,
        s >= threshold,
        average="binary",
        zero_division=0
    )

    return {
        "ap": average_precision_score(y, s),
        "auroc": roc_auc_score(y, s),
        "precision": p,
        "recall": r,
        "f1": f,
        "brier_raw": brier_score_loss(y, s)
    }


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--annotations",
        default="data_available.json"
    )
    p.add_argument("--original", default="data.json")
    p.add_argument("--features", default="features")
    p.add_argument("--out", default="final_results")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")

    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44]
    )

    p.add_argument(
        "--sets",
        nargs="+",
        choices=SETS,
        default=list(SETS)
    )

    p.add_argument(
        "--kinds",
        nargs="+",
        choices=["logistic", "mlp"],
        default=["logistic", "mlp"]
    )

    p.add_argument(
        "--skip-learning",
        action="store_true"
    )

    a = p.parse_args()

    torch.set_num_threads(a.threads)

    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)

    (out / "models").mkdir(exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True)

    z, obs, m = load(a, out)

    if a.device.startswith("cuda"):
        assert torch.cuda.is_available()

        print("Loading feature matrix into VRAM...",
              flush=True)

        gpu_z = torch.empty(
            z.shape,
            dtype=torch.float32,
            device=a.device
        )

        for i in range(0, len(z), 8192):
            j = min(i + 8192, len(z))

            gpu_z[i:j, 5:] = torch.from_numpy(
                np.array(z[i:j, 5:], dtype=np.float32)
            ).to(a.device)

        gpu_z[:, :5] = torch.from_numpy(obs).to(a.device)

        z = gpu_z
        obs = None

        print(
            f"GPU matrix: {tuple(z.shape)}",
            flush=True
        )
        print(
            f"VRAM allocated: "
            f"{torch.cuda.memory_allocated()/2**30:.2f} GiB",
            flush=True
        )

    y = m.label.to_numpy()

    tr, v, t = [
        np.flatnonzero(m.split.to_numpy() == k)
        for k in ["train", "validation", "test"]
    ]

    assert all(
        len(np.unique(y[i])) == 2
        for i in [tr, v, t]
    )

    stats = m.groupby("split").agg(
        tokens=("label", "size"),
        positives=("label", "sum"),
        images=("image", "nunique"),
        responses=("response", "nunique")
    )

    stats["prevalence"] = (
        stats["positives"] / stats["tokens"]
    )

    stats.to_csv(out / "split_stats.csv")

    print("\nDATASET PARTITIONS", flush=True)
    print(stats.to_string(), flush=True)

    results = []
    learning = []

    def run(name, kind, seed, idx, curve=False):
        tag = f"{name}_{kind}_{seed}"

        print(
            f"\nTraining {tag}: {len(idx)} tokens",
            flush=True
        )

        predict, model, ap = fit(
            z, obs, y, idx, v,
            SETS[name], kind, seed,
            a.epochs, a.batch, a.device
        )

        sv = predict(v)

        pp, rr, th = precision_recall_curve(
            y[v], sv
        )

        f1 = (
            2 * pp[:-1] * rr[:-1]
            / np.maximum(
                pp[:-1] + rr[:-1],
                1e-12
            )
        )

        threshold = float(th[np.argmax(f1)])

        row = {
            "features": name,
            "model": kind,
            "seed": seed,
            "validation_ap": ap,
            "threshold": threshold,
            "train_tokens": len(idx),
            "train_images": m.image.iloc[idx].nunique()
        }

        if curve:
            learning.append(
                dict(
                    row,
                    **metrics(y[v], sv, threshold)
                )
            )

            pd.DataFrame(learning).to_csv(
                out / "learning.csv",
                index=False
            )

            return

        st = predict(t)

        result = dict(
            row,
            **metrics(y[t], st, threshold)
        )

        results.append(result)

        np.savez_compressed(
            out / "predictions" / f"{tag}.npz",
            score=st,
            threshold=threshold
        )

        torch.save(
            model,
            out / "models" / f"{tag}.pt"
        )

        pd.DataFrame(results).to_csv(
            out / "metrics.csv",
            index=False
        )

        print(
            json.dumps(result, indent=2),
            flush=True
        )

    for name in a.sets:
        for kind in a.kinds:
            for seed in a.seeds:
                run(name, kind, seed, tr)

    if not a.skip_learning:
        gs = np.array(
            sorted(m.image.iloc[tr].unique())
        )

        np.random.default_rng(42).shuffle(gs)

        sizes = sorted(set(
            min(len(gs), k)
            for k in [
                40, 100, 200, 400,
                800, 1200, len(gs)
            ]
        ))

        for n in sizes:
            idx = tr[
                np.isin(
                    m.image.iloc[tr],
                    gs[:n]
                )
            ]

            for name in [
                "uncertainty",
                "hidden",
                "combined_pre"
            ]:
                run(
                    name,
                    "logistic",
                    42,
                    idx,
                    curve=True
                )

    print("\nEVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
