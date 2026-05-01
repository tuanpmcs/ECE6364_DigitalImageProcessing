from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from xbd_project.config import dump_config
from xbd_project.dataset import make_eval_dataset, make_train_loader
from xbd_project.evaluator import evaluate_model
from xbd_project.models import build_model
from xbd_project.utils import ensure_dir, read_json, set_seed, timestamp_string, write_json


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_weights(config: dict[str, Any], device: torch.device) -> torch.Tensor:
    stats_path = Path(config["data"]["stats_path"])
    if not stats_path.exists():
        return torch.ones(int(config["data"]["num_classes"]), dtype=torch.float32, device=device)
    stats = read_json(stats_path)
    weights = stats.get("train_class_weights", [1.0] * int(config["data"]["num_classes"]))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def resolve_run_dir(config: dict[str, Any], model_name: str) -> Path:
    run_root = ensure_dir(config["training"]["run_root"])
    configured_name = config["training"].get("run_name")
    if configured_name:
        run_name = configured_name
    else:
        sampler = config["training"].get("sampler", "uniform")
        run_name = f"{model_name}_{sampler}_{timestamp_string()}"
    return ensure_dir(run_root / run_name)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
    model_name: str,
    config: dict[str, Any],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "model_name": model_name,
            "config": config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_weights: torch.Tensor,
    device: torch.device,
    amp: bool,
    epoch: int,
    log_every: int = 20,
) -> float:
    model.train()
    running_loss = 0.0
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)

    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if amp and device.type == "cuda"
            else contextlib.nullcontext()
        )
        with autocast_context:
            logits = model(images)
            loss = F.cross_entropy(logits, masks, weight=loss_weights)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += float(loss.item())
        if log_every and step % log_every == 0:
            print(f"epoch={epoch} step={step}/{len(loader)} loss={running_loss / step:.4f}")
    return running_loss / max(len(loader), 1)


def train_model(config: dict[str, Any], model_name: str) -> Path:
    set_seed(int(config.get("seed", 42)))
    device = get_device()
    run_dir = resolve_run_dir(config, model_name)
    checkpoints_dir = ensure_dir(run_dir / "checkpoints")
    val_dir = ensure_dir(run_dir / "eval" / "val")

    resolved_config = dict(config)
    resolved_config["training"] = dict(config["training"])
    resolved_config["training"]["run_name"] = run_dir.name
    dump_config(run_dir / "config_resolved.yaml", resolved_config)

    model = build_model(model_name, resolved_config).to(device)
    _, train_loader = make_train_loader(resolved_config, split="train")
    val_dataset = make_eval_dataset(resolved_config, split="val")
    loss_weights = load_class_weights(resolved_config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(resolved_config["training"]["learning_rate"]),
        weight_decay=float(resolved_config["training"]["weight_decay"]),
    )

    best_miou = float("-inf")
    best_epoch = -1
    patience = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(resolved_config["training"]["max_epochs"]) + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_weights=loss_weights,
            device=device,
            amp=bool(resolved_config["training"].get("amp", False)),
            epoch=epoch,
            log_every=int(resolved_config["training"].get("log_every", 20)),
        )
        val_summary = evaluate_model(
            model=model,
            dataset=val_dataset,
            config=resolved_config,
            device=device,
            output_dir=val_dir,
            split="val",
        )
        val_miou = float(val_summary["pixel"]["miou"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_miou": val_miou})
        write_json(run_dir / "history.json", {"history": history})
        save_checkpoint(
            checkpoints_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_miou,
            model_name=model_name,
            config=resolved_config,
        )
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_miou={val_miou:.4f}")
        if val_miou > best_miou:
            best_miou = val_miou
            best_epoch = epoch
            patience = 0
            save_checkpoint(
                checkpoints_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_miou,
                model_name=model_name,
                config=resolved_config,
            )
        else:
            patience += 1
            if patience >= int(resolved_config["training"]["early_stopping_patience"]):
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    write_json(
        run_dir / "train_summary.json",
        {
            "model_name": model_name,
            "best_epoch": best_epoch,
            "best_val_miou": best_miou,
            "device": str(device),
        },
    )
    return run_dir


def evaluate_checkpoint(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    split: str,
    model_name_override: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    device = get_device()
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    resolved_config = checkpoint.get("config", config)
    model_name = model_name_override or checkpoint["model_name"]
    model = build_model(model_name, resolved_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    dataset = make_eval_dataset(resolved_config, split=split)
    run_dir = Path(checkpoint_path).resolve().parents[1]
    eval_dir = ensure_dir(run_dir / "eval" / split)
    summary = evaluate_model(
        model=model,
        dataset=dataset,
        config=resolved_config,
        device=device,
        output_dir=eval_dir,
        split=split,
    )
    return run_dir, summary
