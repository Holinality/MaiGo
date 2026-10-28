# -*- coding: utf-8 -*-
"""Train the full-chart compound-event Transformer with song-safe validation."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from chart_schema_v2 import FIELD_SIZES, KINDS, MAX_SLOTS
from dataset_v2 import ChartCacheDataset, build_cache, collate_compound
from model_v2 import ChartTransformerV2, ModelConfig, compound_loss, parameter_count


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def move(value, device):
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value.to(device, non_blocking=True) if torch.is_tensor(value) else value


def device_report() -> dict:
    result = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        result.update(name=props.name, vram_gb=props.total_memory / 2**30,
                      capability=list(torch.cuda.get_device_capability(0)),
                      arch_list=torch.cuda.get_arch_list())
    return result


def evaluate(model, loader, device, max_batches=0, shuffled_audio=False):
    model.eval()
    totals, correct, count = 0.0, {name: 0 for name in FIELD_SIZES}, {name: 0 for name in FIELD_SIZES}
    illegal_slides = slide_predictions = 0
    with torch.no_grad():
        for batch_index, raw in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            batch = move(raw, device)
            audio = batch["audio"]
            if shuffled_audio and len(audio) > 1:
                audio = audio[torch.randperm(len(audio), device=device)]
            logits = model(audio, batch["audio_lengths"], batch["global_audio"], batch["metadata"],
                           batch["previous"], previous_padding=~batch["valid"])
            loss, _ = compound_loss(logits, batch["target"], batch["valid"])
            totals += float(loss)
            for name in FIELD_SIZES:
                mask = batch["valid"]
                prediction = logits[name].argmax(-1)
                correct[name] += int(((prediction == batch["target"][name]) & mask).sum())
                count[name] += int(mask.sum())
            for slot in range(MAX_SLOTS):
                kind = logits[f"kind_{slot}"].argmax(-1)
                start = logits[f"key_{slot}"].argmax(-1)
                end = logits[f"end_{slot}"].argmax(-1)
                slide = batch["valid"] & (kind == KINDS.index("slide"))
                distance = torch.minimum((start - end).remainder(8), (end - start).remainder(8))
                illegal_slides += int((slide & (distance <= 1)).sum())
                slide_predictions += int(slide.sum())
    batches = max(1, min(len(loader), max_batches or len(loader)))
    return {"loss": totals / batches,
            "field_accuracy": {name: correct[name] / max(1, count[name]) for name in FIELD_SIZES},
            "predicted_illegal_slide_rate": illegal_slides / max(1, slide_predictions)}


def train(config: dict, resume: Path | None = None):
    seed = int(config["training"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware = device_report()
    print(json.dumps({"hardware": hardware}, ensure_ascii=False), flush=True)
    if device.type == "cuda" and hardware.get("capability", [0])[0] < 7:
        print("Maxwell/Pascal profile: FP32 enabled; AMP/BF16/Flash disabled.", flush=True)

    cache_dir = Path(config["cache_dir"])
    train_set = ChartCacheDataset(cache_dir, "train")
    validation_set = ChartCacheDataset(cache_dir, "validation")
    if not train_set or not validation_set:
        raise RuntimeError("cache has no train/validation samples; run --prepare first")
    settings = config["training"]
    loader_args = dict(batch_size=int(settings["batch_size"]), num_workers=int(settings["num_workers"]),
                       collate_fn=collate_compound, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_args)

    model_config = ModelConfig(**config["model"])
    model = ChartTransformerV2(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]),
                                  weight_decay=float(settings["weight_decay"]), betas=(0.9, 0.98))
    accumulation = int(settings["gradient_accumulation"])
    total_updates = math.ceil(len(train_loader) / accumulation) * int(settings["epochs"])
    warmup = int(settings["warmup_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, warmup)) *
        (0.5 + 0.5 * math.cos(math.pi * max(0, step - warmup) / max(1, total_updates - warmup))))
    output = Path(config["output_dir"]); output.mkdir(parents=True, exist_ok=True)
    start_epoch = update = 0; best_loss = float("inf"); stale = 0
    if resume and resume.is_file():
        # PyTorch 2.6+ uses the restricted weights-only loader by default.
        # Allow only the TorchVersion metadata type stored by older checkpoints.
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1; update = checkpoint["update"]
        best_loss = checkpoint.get("best_loss", best_loss)
        print(f"resumed {resume} at epoch={start_epoch} update={update}", flush=True)
    print(f"model parameters={parameter_count(model):,} train={len(train_set)} val={len(validation_set)}", flush=True)

    progress_path = output / "progress.json"
    for epoch in range(start_epoch, int(settings["epochs"])):
        model.train(); optimizer.zero_grad(set_to_none=True); running = 0.0; started = time.time()
        for batch_index, raw in enumerate(train_loader):
            batch = move(raw, device)
            logits = model(batch["audio"], batch["audio_lengths"], batch["global_audio"], batch["metadata"],
                           batch["previous"], previous_padding=~batch["valid"])
            loss, parts = compound_loss(logits, batch["target"], batch["valid"])
            (loss / accumulation).backward(); running += float(loss.detach())
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["clip_grad_norm"]))
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); update += 1
            if (batch_index + 1) % 50 == 0:
                gpu = (torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0)
                status = {"stage": "train", "epoch": epoch, "batch": batch_index + 1,
                          "batches": len(train_loader), "loss": running / (batch_index + 1),
                          "lr": scheduler.get_last_lr()[0], "gpu_memory_gb": gpu,
                          "elapsed_seconds": time.time() - started, "update": update}
                progress_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps(status, ensure_ascii=False), flush=True)
        metrics = evaluate(model, validation_loader, device)
        shuffled = evaluate(model, validation_loader, device, max_batches=min(20, len(validation_loader)),
                            shuffled_audio=True)
        metrics["audio_shuffle_loss_delta"] = shuffled["loss"] - metrics["loss"]
        metrics.update(epoch=epoch, train_loss=running / max(1, len(train_loader)), update=update)
        print(json.dumps({"validation": metrics}, ensure_ascii=False), flush=True)
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "epoch": epoch, "update": update,
                      "best_loss": min(best_loss, metrics["loss"]), "model_config": asdict(model_config),
                      "schema": FIELD_SIZES, "config": config, "metrics": metrics, "hardware": hardware}
        torch.save(checkpoint, output / "latest.pt")
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]; stale = 0; torch.save(checkpoint, output / "best.pt")
        else:
            stale += 1
            if stale >= int(settings["early_stopping_patience"]):
                print(f"early stop after {stale} stale epochs", flush=True); break
    return output / "best.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config_m40_24gb.json"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(); config = load_config(args.config)
    if args.prepare:
        summary = build_cache([Path(item) for item in config["chart_roots"]], Path(config["cache_dir"]),
                              int(config.get("max_songs", 0)), bool(config.get("include_banquet", False)))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.train:
        print("best checkpoint:", train(config, args.resume))
    if not args.prepare and not args.train:
        parser.error("select --prepare and/or --train")


if __name__ == "__main__":
    main()
