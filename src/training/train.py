import copy
from pathlib import Path

import torch
import torch.nn as nn
from ignite.engine import Engine, Events
from ignite.handlers import EarlyStopping
from ignite.metrics import Accuracy, Loss, Metric


class BinaryMAccMetric(Metric):
    """Computes official PhysioNet MAcc = 0.5 * (Sensitivity + Specificity) for binary logits."""
    def reset(self):
        self._tp = 0
        self._tn = 0
        self._fp = 0
        self._fn = 0

    def update(self, output):
        logits, y = output
        preds = logits.argmax(dim=-1)
        self._tp += int(((preds == 1) & (y == 1)).sum().item())
        self._tn += int(((preds == 0) & (y == 0)).sum().item())
        self._fp += int(((preds == 1) & (y == 0)).sum().item())
        self._fn += int(((preds == 0) & (y == 1)).sum().item())

    def compute(self):
        pos = self._tp + self._fn
        neg = self._tn + self._fp
        sens = (self._tp / pos) if pos > 0 else 0.0
        spec = (self._tn / neg) if neg > 0 else 0.0
        if pos > 0 and neg > 0:
            return 0.5 * (sens + spec)
        return sens if pos > 0 else spec


# ==============================================================================
# Variable-Length Collate Function
# ==============================================================================
def audio_collate_fn(batch):
    """
    Pads audio waveforms in the batch to the maximum length of that specific batch.
    Input batch: list of (waveform_tensor, label)
    Output:
      - x: [B, 1, max_len_in_batch]
      - y: [B]
    """
    waveforms, labels = zip(*batch)
    # Ensure all waveforms are 1D
    waveforms = [w.squeeze(0) if w.ndim > 1 else w for w in waveforms]

    # Pad with 0s to max sequence length in this batch
    padded_waveforms = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True, padding_value=0.0)

    # Add channel dimension: [B, 1, L]
    x = padded_waveforms.unsqueeze(1)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


# ==============================================================================
# Training Loop (PyTorch-Ignite)
# ==============================================================================
def train_model(
    model,
    train_loader,
    val_loader=None,
    optimizer=None,
    criterion=None,
    num_epochs=20,
    lr=1e-3,
    device=None,
    checkpoint_path="checkpoints/best_model.pt",
    patience=5,
    min_delta=0.0,
    trial=None,
    monitor="loss",
    verbose=True,
    warm_start_from=None,
    warm_start_load_optimizer=True,
):
    if monitor not in ("loss", "accuracy", "macc"):
        raise ValueError(f"Unsupported monitor='{monitor}'. Expected 'loss', 'accuracy', or 'macc'.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"Training on device: {device} (monitor={monitor})")

    model = model.to(device)

    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    warm_ckpt_loaded = False
    if warm_start_from is not None:
        warm_path = Path(warm_start_from)
        if not warm_path.exists():
            raise FileNotFoundError(f"warm_start_from checkpoint not found: '{warm_path}'")
        warm_ckpt = torch.load(warm_path, map_location=device, weights_only=True)
        model.load_state_dict(warm_ckpt["model_state_dict"])
        if warm_start_load_optimizer and warm_ckpt.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(warm_ckpt["optimizer_state_dict"])
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
            except Exception as exc:
                if verbose:
                    print(f"Note: could not restore optimizer state ({exc}); continuing with fresh optimizer.")
        warm_ckpt_loaded = True

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Ignite Engines ---
    def train_step(engine, batch):
        model.train()
        x, y = batch
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        return logits.detach().float(), y

    trainer = Engine(train_step)
    Accuracy().attach(trainer, "accuracy")
    Loss(criterion).attach(trainer, "loss")
    BinaryMAccMetric().attach(trainer, "macc")

    evaluator = None
    if val_loader is not None:
        def eval_step(engine, batch):
            model.eval()
            with torch.no_grad():
                x, y = batch
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    logits = model(x)
                return logits.float(), y

        evaluator = Engine(eval_step)
        Accuracy().attach(evaluator, "accuracy")
        Loss(criterion).attach(evaluator, "loss")
        BinaryMAccMetric().attach(evaluator, "macc")

    # --- Best Checkpoint Tracking & Loss Gap History ---
    best_state = {
        "loss": float("inf"),
        "train_loss": float("inf"),
        "train_acc": 0.0,
        "train_macc": 0.0,
        "val_acc": 0.0,
        "val_macc": 0.0,
        "epoch": 0,
        "state_dict": None,
    }
    history = {
        "train_loss": [],
        "train_acc": [],
        "train_macc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macc": [],
    }

    init_es_score = None
    if warm_ckpt_loaded:
        best_state["state_dict"] = copy.deepcopy(model.state_dict())
        if evaluator is not None:
            # Evaluate warm-started weights BEFORE epoch 1 so Dev MAcc can never regress
            evaluator.run(val_loader)
            init_loss = float(evaluator.state.metrics["loss"])
            init_acc = float(evaluator.state.metrics["accuracy"])
            init_macc = float(evaluator.state.metrics["macc"])
            best_state["loss"] = init_loss
            best_state["val_acc"] = init_acc
            best_state["val_macc"] = init_macc
            best_state["epoch"] = 0
            init_es_score = (
                init_macc if monitor == "macc"
                else (init_acc if monitor == "accuracy" else -init_loss)
            )
            if checkpoint_path is not None:
                torch.save(
                    {
                        "epoch": 0,
                        "model_config": getattr(model, "config", None),
                        "model_state_dict": best_state["state_dict"],
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_loss": init_loss,
                        "best_val_acc": init_acc,
                        "best_dev_macc": init_macc,
                        "monitor": monitor,
                        "warm_started_from": str(warm_start_from),
                    },
                    checkpoint_path,
                )
            if verbose:
                print(
                    f"Warm-started from '{warm_start_from}' (lr={lr:.2e}) -> "
                    f"Baseline [ep 00]: Dev MAcc: {init_macc * 100:.2f}% | "
                    f"Dev Acc: {init_acc * 100:.2f}% | Dev Loss: {init_loss:.4f} "
                    f"(saved baseline to '{checkpoint_path}')"
                )

    def save_best_checkpoint(engine):
        monitored_loss = engine.state.metrics["loss"]
        monitored_acc = engine.state.metrics["accuracy"]
        monitored_macc = engine.state.metrics["macc"]
        prefix = "dev" if evaluator is not None else "train"

        if monitor == "macc":
            improved = (
                (monitored_macc > best_state["val_macc"] + min_delta)
                or (
                    abs(monitored_macc - best_state["val_macc"]) <= 1e-12
                    and monitored_acc > best_state["val_acc"] + 1e-12
                )
                or (
                    abs(monitored_macc - best_state["val_macc"]) <= 1e-12
                    and abs(monitored_acc - best_state["val_acc"]) <= 1e-12
                    and monitored_loss < best_state["loss"]
                )
            )
        elif monitor == "accuracy":
            improved = (monitored_acc > best_state["val_acc"] + min_delta) or (
                abs(monitored_acc - best_state["val_acc"]) <= 1e-12
                and monitored_loss < best_state["loss"]
            )
        else:
            improved = monitored_loss < best_state["loss"] - min_delta

        if improved:
            best_state["loss"] = monitored_loss
            best_state["train_loss"] = trainer.state.metrics["loss"]
            best_state["train_acc"] = trainer.state.metrics["accuracy"]
            best_state["train_macc"] = trainer.state.metrics["macc"]
            best_state["val_acc"] = monitored_acc
            best_state["val_macc"] = monitored_macc
            best_state["epoch"] = trainer.state.epoch
            best_state["state_dict"] = copy.deepcopy(model.state_dict())

            if checkpoint_path is not None:
                torch.save(
                    {
                        "epoch": trainer.state.epoch,
                        "model_config": getattr(model, "config", None),
                        "model_state_dict": best_state["state_dict"],
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_loss": monitored_loss,
                        "best_val_acc": monitored_acc,
                        "best_dev_macc": monitored_macc,
                        "monitor": monitor,
                    },
                    checkpoint_path,
                )
                if verbose:
                    if monitor == "macc":
                        print(
                            f"  -> Checkpoint saved to '{checkpoint_path}' "
                            f"({prefix}_macc: {monitored_macc * 100:.2f}%, {prefix}_acc: {monitored_acc * 100:.2f}%, {prefix}_loss: {monitored_loss:.4f})"
                        )
                    elif monitor == "accuracy":
                        print(
                            f"  -> Checkpoint saved to '{checkpoint_path}' "
                            f"({prefix}_acc: {monitored_acc * 100:.2f}%, {prefix}_loss: {monitored_loss:.4f})"
                        )
                    else:
                        print(f"  -> Checkpoint saved to '{checkpoint_path}' ({prefix}_loss: {monitored_loss:.4f})")

    # --- Epoch Logging & Dev Evaluation Trigger ---
    if evaluator is not None:
        @trainer.on(Events.EPOCH_COMPLETED)
        def run_validation(engine):
            evaluator.run(val_loader)

        @evaluator.on(Events.COMPLETED)
        def log_validation_results(engine):
            epoch = trainer.state.epoch
            train_loss = trainer.state.metrics["loss"]
            train_acc = trainer.state.metrics["accuracy"]
            train_macc = trainer.state.metrics["macc"]
            dev_loss = engine.state.metrics["loss"]
            dev_acc = engine.state.metrics["accuracy"]
            dev_macc = engine.state.metrics["macc"]
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["train_macc"].append(train_macc)
            history["val_loss"].append(dev_loss)
            history["val_acc"].append(dev_acc)
            history["val_macc"].append(dev_macc)
            if verbose:
                print(
                    f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | Train MAcc: {train_macc * 100:.2f}% | "
                    f"Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc * 100:.2f}% | Dev MAcc: {dev_macc * 100:.2f}%"
                )
    else:
        @trainer.on(Events.EPOCH_COMPLETED)
        def log_training_results(engine):
            epoch = engine.state.epoch
            train_loss = engine.state.metrics["loss"]
            train_acc = engine.state.metrics["accuracy"]
            train_macc = engine.state.metrics["macc"]
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["train_macc"].append(train_macc)
            if verbose:
                print(
                    f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | Train MAcc: {train_macc * 100:.2f}%"
                )

    # --- Official PyTorch-Ignite EarlyStopping ---
    def score_function(engine):
        if monitor == "macc":
            return engine.state.metrics["macc"]
        if monitor == "accuracy":
            return engine.state.metrics["accuracy"]
        return -engine.state.metrics["loss"]

    monitor_engine = evaluator if evaluator is not None else trainer
    monitor_event = Events.COMPLETED if evaluator is not None else Events.EPOCH_COMPLETED

    monitor_engine.add_event_handler(monitor_event, save_best_checkpoint)

    if trial is not None:
        import optuna

        def report_to_optuna(engine):
            if monitor == "macc":
                monitored_val = engine.state.metrics["macc"]
            elif monitor == "accuracy":
                monitored_val = engine.state.metrics["accuracy"]
            else:
                monitored_val = engine.state.metrics["loss"]
            trial.report(monitored_val, step=trainer.state.epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        monitor_engine.add_event_handler(monitor_event, report_to_optuna)

    if patience is not None:
        early_stopping = EarlyStopping(
            patience=patience,
            score_function=score_function,
            trainer=trainer,
            threshold=min_delta,
        )
        early_stopping.attach(monitor_engine, event=monitor_event, reset_engine=trainer)

        if init_es_score is not None:
            @trainer.on(Events.STARTED)
            def _seed_early_stopping(engine):
                early_stopping.best_score = init_es_score
                early_stopping.counter = 0

        @trainer.on(Events.TERMINATE)
        def on_terminate(engine):
            if verbose:
                print(
                    f"Early stopping triggered at epoch {engine.state.epoch:02d} "
                    f"(no improvement for {patience} epochs)."
                )

    trainer.run(train_loader, max_epochs=num_epochs)

    if best_state["state_dict"] is not None:
        model.load_state_dict(best_state["state_dict"])

    model.best_loss = best_state["loss"]
    model.best_train_loss = best_state["train_loss"]
    model.best_train_acc = best_state["train_acc"]
    model.best_train_macc = best_state["train_macc"]
    model.best_val_acc = best_state["val_acc"]
    model.best_val_macc = best_state["val_macc"]
    model.best_dev_macc = best_state["val_macc"]
    model.best_epoch = best_state["epoch"]
    model.history = history
    return model
