import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_classifier(model, loader, device, max_batches=None):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_goodness_context_chunked(model, loader, device, vocab_size=256, candidate_chunk=64, max_batches=20):
    model.eval()
    correct, total = 0, 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        x, y = x.to(device), y.to(device)
        context_repr = model.encode_context(x)
        batch_size = x.size(0)
        score_chunks = []

        for start in range(0, vocab_size, candidate_chunk):
            end = min(start + candidate_chunk, vocab_size)
            candidates = torch.arange(start, end, device=device)
            context_expand = context_repr[:, None, :].expand(batch_size, end - start, context_repr.size(-1))
            context_expand = context_expand.reshape(-1, context_repr.size(-1))
            y_expand = candidates[None, :].expand(batch_size, end - start).reshape(-1)
            scores = model.score_context_candidates(context_expand, y_expand)
            score_chunks.append(scores.view(batch_size, end - start))

        scores = torch.cat(score_chunks, dim=1)
        pred = scores.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += batch_size

    return correct / max(total, 1)


@torch.no_grad()
def context_sensitivity_probe(model, loader, device, vocab_size=256, max_batches=1):
    model.eval()
    for batch_idx, (x, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        if x.size(1) < 2:
            continue
        x = x.to(device)
        mutated = x.clone()
        mutated[:, 0] = (mutated[:, 0] + 1) % vocab_size

        if hasattr(model, "head"):
            delta = (model(x) - model(mutated)).abs().sum().item()
        else:
            base = model.encode_context(x)
            alt = model.encode_context(mutated)
            delta = (base - alt).abs().sum().item()
        return delta > 0, float(delta)
    return False, 0.0


def make_claim_table(results: pd.DataFrame) -> pd.DataFrame:
    table = results.pivot(index="num_blocks", columns="method", values="train_peak_memory_mb").reset_index()
    if "Backprop full-network" in table.columns and "LPC-FF v3 local-block" in table.columns:
        table["memory_saving_mb"] = table["Backprop full-network"] - table["LPC-FF v3 local-block"]
        table["memory_saving_percent"] = table["memory_saving_mb"] / table["Backprop full-network"] * 100
        table["lpc_over_backprop_ratio"] = table["LPC-FF v3 local-block"] / table["Backprop full-network"]
    return table


def benchmark_probe_summary_from_tables(phase_e_tables: dict) -> pd.DataFrame:
    rows = []
    for name, df in phase_e_tables.items():
        if len(df) == 0:
            continue
        if "correct" in df.columns:
            accuracy = float(df["correct"].mean())
        else:
            accuracy = None
        rows.append({"benchmark_table": name, "num_rows": int(len(df)), "mean_correct": accuracy})
    return pd.DataFrame(rows)
