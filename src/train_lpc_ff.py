import time

import torch
import torch.nn.functional as F

from .benchmarks import context_sensitivity_probe, evaluate_classifier, evaluate_goodness_context_chunked
from .memory import count_trainable_params, cuda_sync, get_peak_memory_mb, reset_cuda_memory
from .models import BackpropByteContextModel, PublicCorpusLPCFFModel
from .optim_zeroth_order import ZerothOrderLocalOptimizer


def run_public_backprop_adamw_pretraining(
    train_loader,
    valid_loader,
    cfg,
):
    model = BackpropByteContextModel(
        vocab_size=cfg.vocab_size,
        seq_len=cfg.seq_len,
        dim=cfg.dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        context_hidden_dim=cfg.context_hidden_dim,
    ).to(cfg.device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_trace = []
    total_update_steps = 0
    examples_seen = 0

    reset_cuda_memory()
    cuda_sync()
    t0 = time.time()
    for _ in range(cfg.main_epochs):
        model.train()
        for batch_idx, (x, y) in enumerate(train_loader):
            if cfg.main_max_batches is not None and batch_idx >= cfg.main_max_batches:
                break
            x, y = x.to(cfg.device), y.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_trace.append(float(loss.detach().cpu()))
            total_update_steps += 1
            examples_seen += x.size(0)
    cuda_sync()
    train_runtime = time.time() - t0
    train_peak = get_peak_memory_mb()

    reset_cuda_memory()
    cuda_sync()
    t0 = time.time()
    valid_loss, valid_acc = evaluate_classifier(model, valid_loader, cfg.device, max_batches=cfg.eval_max_batches)
    context_probe_passed, context_probe_delta = context_sensitivity_probe(
        model, valid_loader, cfg.device, vocab_size=cfg.vocab_size
    )
    cuda_sync()
    eval_runtime = time.time() - t0
    eval_peak = get_peak_memory_mb()

    row = dict(
        method="AdamW full backprop public corpus",
        benchmark="public-byte-pretraining-main",
        num_blocks=cfg.num_blocks,
        seq_len=cfg.seq_len,
        epochs=cfg.main_epochs,
        max_batches=cfg.main_max_batches,
        total_update_steps=total_update_steps,
        examples_seen=examples_seen,
        candidate_chunk=cfg.candidate_chunk,
        valid_acc=valid_acc,
        valid_loss=valid_loss,
        train_peak_memory_mb=train_peak,
        eval_peak_memory_mb=eval_peak,
        train_runtime_sec=train_runtime,
        eval_runtime_sec=eval_runtime,
        total_runtime_sec=train_runtime + eval_runtime,
        trainable_params=count_trainable_params(model),
        loss_first=loss_trace[0] if loss_trace else None,
        loss_last=loss_trace[-1] if loss_trace else None,
        context_probe_passed=context_probe_passed,
        context_probe_delta=context_probe_delta,
    )
    return row, loss_trace


def run_public_lpc_ff_v3_pretraining(train_loader, valid_loader, cfg, make_negative_labels):
    model = PublicCorpusLPCFFModel(
        vocab_size=cfg.vocab_size,
        seq_len=cfg.seq_len,
        dim=cfg.dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_blocks,
        context_hidden_dim=cfg.context_hidden_dim,
    ).to(cfg.device)

    total_train_runtime = 0.0
    block_peaks = []
    loss_trace = []
    total_update_steps = 0
    examples_seen = 0

    for block_idx, block in enumerate(model.blocks):
        params = list(block.parameters())
        if block_idx == 0:
            params += list(model.context_encoder.parameters()) + list(model.y_emb.parameters())
        opt = torch.optim.AdamW(params, lr=cfg.lr)

        reset_cuda_memory()
        cuda_sync()
        t0 = time.time()
        for _ in range(cfg.lpc_block_epochs):
            model.train()
            for batch_idx, (x, y) in enumerate(train_loader):
                if cfg.lpc_max_batches_per_block is not None and batch_idx >= cfg.lpc_max_batches_per_block:
                    break
                x, y = x.to(cfg.device), y.to(cfg.device)
                context_repr = model.encode_context(x)
                y_neg = make_negative_labels(y, cfg.vocab_size)
                h_pos = model.pair_embedding(context_repr, y)
                h_neg = model.pair_embedding(context_repr, y_neg)
                h_pos = model.forward_until(h_pos, block_idx)
                h_neg = model.forward_until(h_neg, block_idx)
                opt.zero_grad(set_to_none=True)
                loss = block.ff_loss(block(h_pos), block(h_neg), threshold=cfg.threshold)
                loss.backward()
                opt.step()
                loss_trace.append(float(loss.detach().cpu()))
                total_update_steps += 1
                examples_seen += x.size(0)
        cuda_sync()
        total_train_runtime += time.time() - t0
        block_peaks.append(get_peak_memory_mb())

    reset_cuda_memory()
    cuda_sync()
    t0 = time.time()
    valid_acc = evaluate_goodness_context_chunked(
        model,
        valid_loader,
        cfg.device,
        vocab_size=cfg.vocab_size,
        candidate_chunk=cfg.candidate_chunk,
        max_batches=cfg.eval_max_batches,
    )
    context_probe_passed, context_probe_delta = context_sensitivity_probe(
        model, valid_loader, cfg.device, vocab_size=cfg.vocab_size
    )
    cuda_sync()
    eval_runtime = time.time() - t0
    eval_peak = get_peak_memory_mb()

    row = dict(
        method="LPC-FF v3 public corpus local-block",
        benchmark="public-byte-pretraining-main",
        num_blocks=cfg.num_blocks,
        seq_len=cfg.seq_len,
        epochs=cfg.lpc_block_epochs,
        max_batches=cfg.lpc_max_batches_per_block,
        total_update_steps=total_update_steps,
        examples_seen=examples_seen,
        candidate_chunk=cfg.candidate_chunk,
        valid_acc=valid_acc,
        valid_loss=None,
        train_peak_memory_mb=max([m for m in block_peaks if m is not None]) if any(m is not None for m in block_peaks) else None,
        eval_peak_memory_mb=eval_peak,
        train_runtime_sec=total_train_runtime,
        eval_runtime_sec=eval_runtime,
        total_runtime_sec=total_train_runtime + eval_runtime,
        trainable_params=count_trainable_params(model),
        loss_first=loss_trace[0] if loss_trace else None,
        loss_last=loss_trace[-1] if loss_trace else None,
        context_probe_passed=context_probe_passed,
        context_probe_delta=context_probe_delta,
    )
    return row, loss_trace


def run_public_lpc_ff_zo_smoke_test(train_loader, valid_loader, cfg, make_negative_labels):
    model = PublicCorpusLPCFFModel(
        vocab_size=cfg.vocab_size,
        seq_len=cfg.seq_len,
        dim=cfg.dim,
        hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.zo_num_blocks,
        context_hidden_dim=cfg.context_hidden_dim,
    ).to(cfg.device)
    total_train_runtime = 0.0
    block_peaks = []
    loss_trace = []
    total_update_steps = 0
    examples_seen = 0

    for block_idx, block in enumerate(model.blocks):
        params = list(block.parameters())
        if block_idx == 0:
            params += list(model.context_encoder.parameters()) + list(model.y_emb.parameters())
        zo_opt = ZerothOrderLocalOptimizer(
            params,
            lr=cfg.zo_lr,
            eps=cfg.zo_eps,
            directions_per_step=cfg.zo_directions_per_step,
        )
        reset_cuda_memory()
        cuda_sync()
        t0 = time.time()
        model.train()
        for _ in range(cfg.zo_block_epochs):
            for batch_idx, (x, y) in enumerate(train_loader):
                if cfg.zo_max_batches_per_block is not None and batch_idx >= cfg.zo_max_batches_per_block:
                    break
                x, y = x.to(cfg.device), y.to(cfg.device)
                context_repr = model.encode_context(x)
                y_neg = make_negative_labels(y, cfg.vocab_size)

                def local_loss_fn():
                    with torch.no_grad():
                        h_pos = model.pair_embedding(context_repr, y)
                        h_neg = model.pair_embedding(context_repr, y_neg)
                        h_pos = model.forward_until(h_pos, block_idx)
                        h_neg = model.forward_until(h_neg, block_idx)
                        return block.ff_loss(block(h_pos), block(h_neg), threshold=cfg.threshold)

                loss_trace.append(float(zo_opt.step(local_loss_fn)))
                total_update_steps += 1
                examples_seen += x.size(0)
        cuda_sync()
        total_train_runtime += time.time() - t0
        block_peaks.append(get_peak_memory_mb())

    reset_cuda_memory()
    cuda_sync()
    t0 = time.time()
    valid_acc = evaluate_goodness_context_chunked(
        model,
        valid_loader,
        cfg.device,
        vocab_size=cfg.vocab_size,
        candidate_chunk=cfg.candidate_chunk,
        max_batches=cfg.zo_eval_max_batches,
    )
    context_probe_passed, context_probe_delta = context_sensitivity_probe(
        model, valid_loader, cfg.device, vocab_size=cfg.vocab_size
    )
    cuda_sync()
    eval_runtime = time.time() - t0
    eval_peak = get_peak_memory_mb()

    row = dict(
        method="LPC-FF-ZO public corpus strict zero-gradient",
        benchmark="public-byte-pretraining-zo-smoke",
        num_blocks=cfg.zo_num_blocks,
        seq_len=cfg.seq_len,
        epochs=cfg.zo_block_epochs,
        max_batches=cfg.zo_max_batches_per_block,
        total_update_steps=total_update_steps,
        examples_seen=examples_seen,
        candidate_chunk=cfg.candidate_chunk,
        valid_acc=valid_acc,
        valid_loss=None,
        train_peak_memory_mb=max([m for m in block_peaks if m is not None]) if any(m is not None for m in block_peaks) else None,
        eval_peak_memory_mb=eval_peak,
        train_runtime_sec=total_train_runtime,
        eval_runtime_sec=eval_runtime,
        total_runtime_sec=total_train_runtime + eval_runtime,
        trainable_params=count_trainable_params(model),
        loss_first=loss_trace[0] if loss_trace else None,
        loss_last=loss_trace[-1] if loss_trace else None,
        context_probe_passed=context_probe_passed,
        context_probe_delta=context_probe_delta,
    )
    return row, loss_trace
