# leakvision/cli/train.py

import json
import logging
import os
from typing import Any, Dict, List

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Subset, TensorDataset

from leakvision.config.defaults import DEFAULT_CONFIG, DATA_DIR, DICT_PATH, MANIFEST_PATH
from leakvision.data.manifest_arrays import preparar_dataset
from leakvision.data.splits_manifest_crops import split_from_manifest_with_crops
from leakvision.train.metrics_eval import evaluate
from leakvision.train.pipeline_hybrid_cli import (
    SingleBackboneModel,
    get_transforms,
    set_seed,
    train_one_epoch,
)
from leakvision.viz.run_artifacts import make_run_dir, save_eval_bundle, save_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def count_trainable_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def remap_8_to_3(y: np.ndarray) -> np.ndarray:
    """
    old 0,1,2,3 -> new 0
    old 4 -> new 1
    old 5 -> new 1
    old 6 -> new 2
    old 7 -> new 2
    """
    y = np.asarray(y, dtype=np.int64)
    mapping = np.array([0, 0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
    if y.size and (y.min() < 0 or y.max() >= len(mapping)):
        raise ValueError(f"Labels fuera de rango para mapping: min={y.min()} max={y.max()}")
    return mapping[y]


def build_optimizer_staged(model: nn.Module, config: Dict[str, Any], stage: str) -> torch.optim.Optimizer:
    """
    stage:
      - "head"
      - "head+backbone"

    Asume SingleBackboneModel con:
      - model.head
      - model.backbone
    """
    base_lr = float(config["learning_rate"])
    wd = float(config["weight_decay"])

    param_groups = [{"params": model.head.parameters(), "lr": base_lr}]

    if stage == "head+backbone":
        param_groups.append({"params": model.backbone.parameters(), "lr": base_lr * 0.05})

    return torch.optim.AdamW(param_groups, weight_decay=wd)


def _mlflow_safe_params(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    MLflow params deben ser escalares (str/int/float/bool).
    Convertimos lo demás a str.
    """
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def resolve_model_names(config: Dict[str, Any]) -> List[str]:
    model_names = config.get("model_names", None)

    if model_names is None:
        raise KeyError("Falta 'model_names' en config.")

    if isinstance(model_names, str):
        model_names = [model_names]

    if not isinstance(model_names, (list, tuple)):
        raise TypeError("'model_names' debe ser list[str], tuple[str] o str.")

    model_names = [str(m).strip() for m in model_names if str(m).strip()]
    if not model_names:
        raise ValueError("'model_names' está vacío.")

    return model_names


def train_single_fold(
    current_model_name: str,
    fold: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    ds_train: TensorDataset,
    ds_test: TensorDataset,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    groups_test: np.ndarray,
    config: Dict[str, Any],
    device: torch.device,
    model_run_dir: str,
) -> Dict[str, Any]:
    with mlflow.start_run(run_name=f"fold_{fold}", nested=True):
        fold_dir = os.path.join(model_run_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        # anti-leakage por paciente
        train_p = set(groups_train[tr_idx])
        val_p = set(groups_train[va_idx])
        if train_p.intersection(val_p):
            raise RuntimeError(f"LEAKAGE fold {fold}: pacientes repetidos entre train y val")

        logger.info(
            f"Model={current_model_name} | Fold {fold}: "
            f"train={len(tr_idx)} val={len(va_idx)} test={len(ds_test)}"
        )

        train_loader = DataLoader(
            Subset(ds_train, tr_idx),
            batch_size=int(config["batch_size"]),
            shuffle=True,
            num_workers=int(config["num_workers"]),
        )
        val_loader = DataLoader(
            Subset(ds_train, va_idx),
            batch_size=int(config["batch_size"]),
            shuffle=False,
            num_workers=int(config["num_workers"]),
        )
        test_loader = DataLoader(
            ds_test,
            batch_size=int(config["batch_size"]),
            shuffle=False,
            num_workers=int(config["num_workers"]),
        )

        model = SingleBackboneModel(
            model_name=current_model_name,
            num_classes=int(config["num_classes"]),
            pretrained=bool(config.get("pretrained", True)),
            freeze_backbone=True,
        ).to(device)

        logger.info(
            f"Model: {current_model_name} | Trainable params start: "
            f"{count_trainable_params(model):,}"
        )

        # class weights por fold
        y_tr_fold = np.asarray(y_train)[tr_idx]
        C = int(config["num_classes"])
        counts = np.bincount(y_tr_fold, minlength=C).astype(np.float32)
        counts[counts == 0] = 1.0
        weights = counts.sum() / counts
        weights = weights / weights.mean()
        weights = np.clip(weights, 0.25, 4.0)

        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )

        logger.info(f"Model={current_model_name} | Fold {fold} class counts: {counts.tolist()}")
        logger.info(f"Model={current_model_name} | Fold {fold} class weights: {weights.tolist()}")

        # optimizer staged
        stage = "head"
        optimizer = build_optimizer_staged(model, config, stage)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config["step_size"]),
            gamma=float(config["gamma"]),
        )
        scaler = torch.cuda.amp.GradScaler() if bool(config["mixed_precision"]) else None

        history = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "train_balanced_acc": [],
            "train_f1_macro": [],
            "val_log_loss": [],
            "val_acc": [],
            "val_balanced_acc": [],
            "val_f1_macro": [],
        }

        best_val_f1 = -1.0
        best_epoch = -1
        best_state = None

        # early stopping
        use_es = bool(config.get("early_stopping", False))
        es_metric = str(config.get("early_stopping_metric", "f1_macro"))
        es_mode = str(config.get("early_stopping_mode", "max")).lower()
        es_patience = int(config.get("early_stopping_patience", 10))
        es_min_delta = float(config.get("early_stopping_min_delta", 0.0))
        es_min_epochs = int(config.get("early_stopping_min_epochs", 0))
        es_reset_on_unfreeze = bool(config.get("early_stopping_reset_on_unfreeze", True))

        if es_mode not in ("max", "min"):
            raise ValueError("early_stopping_mode debe ser 'max' o 'min'")

        best_es_value = -float("inf") if es_mode == "max" else float("inf")
        no_improve = 0
        early_stopped = False
        early_stop_epoch = None

        unfreeze_backbone_epoch = int(
            config.get("unfreeze_backbone_epoch", int(config.get("freeze_epochs", 10)))
        )

        for epoch in range(int(config["num_epochs"])):

            # unfreeze backbone
            if epoch == unfreeze_backbone_epoch:
                logger.info(
                    f"[Model {current_model_name} | Fold {fold}] "
                    f"Unfreeze BACKBONE at epoch {epoch + 1}"
                )
                if hasattr(model, "unfreeze_backbone"):
                    model.unfreeze_backbone()
                else:
                    for p in model.backbone.parameters():
                        p.requires_grad = True

                stage = "head+backbone"
                optimizer = build_optimizer_staged(model, config, stage)
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=int(config["step_size"]),
                    gamma=float(config["gamma"]),
                )
                logger.info(f"Trainable params: {count_trainable_params(model):,}")

                if use_es and es_reset_on_unfreeze:
                    no_improve = 0

            train_out = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                bool(config["mixed_precision"]),
                config=config,
            )

            val_out = evaluate(
                model,
                val_loader,
                device,
                config=config,
                verbose=False,
                return_dict=True,
            )

            # early stopping check
            if use_es:
                current = val_out.get(es_metric, None)

                if current is None:
                    raise KeyError(
                        f"early_stopping_metric='{es_metric}' no está en val_out. "
                        f"Keys: {list(val_out.keys())}"
                    )

                current = float(current)
                if current == current:  # no NaN
                    if es_mode == "max":
                        improved = current > best_es_value + es_min_delta
                    else:
                        improved = current < best_es_value - es_min_delta

                    if improved:
                        best_es_value = current
                        no_improve = 0
                    else:
                        no_improve += 1

                    mlflow.log_metric("es_no_improve", float(no_improve), step=epoch + 1)
                    mlflow.log_metric(
                        f"es_best_{es_metric}",
                        float(best_es_value),
                        step=epoch + 1,
                    )

                    if (epoch + 1) >= es_min_epochs and no_improve >= es_patience:
                        early_stopped = True
                        early_stop_epoch = epoch + 1
                        logger.info(
                            f"[Model {current_model_name} | Fold {fold}] EARLY STOPPING "
                            f"at epoch {early_stop_epoch} "
                            f"(best {es_metric}={best_es_value:.4f}, patience={es_patience})"
                        )
                        break

            # log por época
            mlflow.log_metric("train_loss", float(train_out["train_loss"]), step=epoch + 1)
            mlflow.log_metric("train_acc", float(train_out["train_acc"]), step=epoch + 1)
            mlflow.log_metric("train_f1_macro", float(train_out["train_f1_macro"]), step=epoch + 1)

            mlflow.log_metric(
                "val_log_loss",
                float(val_out.get("log_loss", float("nan"))),
                step=epoch + 1,
            )
            mlflow.log_metric(
                "val_acc",
                float(val_out.get("acc", float("nan"))),
                step=epoch + 1,
            )
            mlflow.log_metric(
                "val_f1_macro",
                float(val_out.get("f1_macro", float("nan"))),
                step=epoch + 1,
            )

            history["epoch"].append(epoch + 1)
            history["train_loss"].append(train_out["train_loss"])
            history["train_acc"].append(train_out["train_acc"])
            history["train_balanced_acc"].append(train_out["train_balanced_acc"])
            history["train_f1_macro"].append(train_out["train_f1_macro"])
            history["val_log_loss"].append(val_out.get("log_loss"))
            history["val_acc"].append(val_out.get("acc"))
            history["val_balanced_acc"].append(val_out.get("balanced_acc"))
            history["val_f1_macro"].append(val_out.get("f1_macro"))

            logger.info(
                f"Model={current_model_name} | Fold {fold} | Epoch {epoch + 1}: "
                f"train_acc={train_out['train_acc']:.4f} "
                f"train_f1={train_out['train_f1_macro']:.4f} | "
                f"val_acc={val_out.get('acc', float('nan')):.4f} "
                f"val_f1={val_out.get('f1_macro', float('nan')):.4f}"
            )

            # best checkpoint by val f1 macro
            val_f1 = val_out.get("f1_macro", float("nan"))
            if val_f1 == val_f1 and float(val_f1) > best_val_f1:
                best_val_f1 = float(val_f1)
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            scheduler.step()

        # save curves
        save_history(history, fold_dir, prefix="fold")

        # load best checkpoint
        if best_state is not None:
            model.load_state_dict(best_state)
            logger.info(
                f"Model={current_model_name} | Fold {fold}: "
                f"loaded BEST checkpoint from epoch {best_epoch} "
                f"(val_f1={best_val_f1:.4f})"
            )

        mlflow.log_metric("best_val_f1_macro", float(best_val_f1))
        mlflow.log_metric("best_epoch", float(best_epoch))
        mlflow.log_metric("early_stopped", float(1.0 if early_stopped else 0.0))
        if early_stop_epoch is not None:
            mlflow.log_metric("early_stop_epoch", float(early_stop_epoch))

        # TRAIN bundle
        train_eval_loader = DataLoader(
            Subset(ds_train, tr_idx),
            batch_size=int(config["batch_size"]),
            shuffle=False,
            num_workers=int(config["num_workers"]),
        )
        train_eval = evaluate(
            model,
            train_eval_loader,
            device,
            config=config,
            verbose=False,
            return_dict=True,
        )
        save_eval_bundle(train_eval, fold_dir, split_name="train", groups=groups_train[tr_idx])

        # VAL bundle
        val_best = evaluate(
            model,
            val_loader,
            device,
            config=config,
            verbose=False,
            return_dict=True,
        )
        save_eval_bundle(val_best, fold_dir, split_name="val_best", groups=groups_train[va_idx])

        # TEST bundle
        test_out = evaluate(
            model,
            test_loader,
            device,
            config=config,
            verbose=False,
            return_dict=True,
        )
        save_eval_bundle(test_out, fold_dir, split_name="test", groups=groups_test)

        mlflow.log_metric("test_acc", float(test_out["acc"]))
        mlflow.log_metric("test_f1_macro", float(test_out["f1_macro"]))
        mlflow.log_metric(
            "test_auc_ovr_macro",
            float(test_out.get("auc_ovr_macro", float("nan"))),
        )

        mlflow.log_artifacts(fold_dir, artifact_path=f"fold_{fold}")

        fold_summary = {
            "fold": fold,
            "best_epoch": int(best_epoch),
            "best_val_f1_macro": float(best_val_f1),
            "test_acc": float(test_out["acc"]),
            "test_f1_macro": float(test_out["f1_macro"]),
            "test_auc_ovr_macro": float(test_out.get("auc_ovr_macro", float("nan"))),
            "early_stopped": bool(early_stopped),
            "early_stop_epoch": int(early_stop_epoch) if early_stop_epoch is not None else None,
        }

        logger.info(
            f"[Model {current_model_name} | Fold {fold}] "
            f"TEST acc={fold_summary['test_acc']:.4f} "
            f"f1={fold_summary['test_f1_macro']:.4f} "
            f"auc={fold_summary['test_auc_ovr_macro']:.4f}"
        )

        return fold_summary


def main(config: Dict[str, Any]) -> None:
    logger.info(f"Config: {config}")
    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_names = resolve_model_names(config)
    logger.info(f"Models to train: {model_names}")

    # Run dir + config enriquecida con rutas
    config_run = dict(config)
    config_run["data_dir"] = DATA_DIR
    config_run["dict_path"] = DICT_PATH
    config_run["manifest_path"] = MANIFEST_PATH

    run_dir = make_run_dir(config["save_dir"], config_run)
    logger.info(f"RUN DIR: {run_dir}")

    # MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("leakvision_experiments")

    with mlflow.start_run(run_name=os.path.basename(run_dir)):
        mlflow.log_params(_mlflow_safe_params(config_run))

        # compat
        _ = get_transforms(int(config["image_size"]))

        # data
        data = preparar_dataset(DATA_DIR, DICT_PATH, image_size=int(config["image_size"]))
        images, labels = data.images, data.labels

        (
            X_train, X_val, X_test,
            y_train, y_val, y_test,
            df_split,
            groups_train, groups_val, groups_test,
        ) = split_from_manifest_with_crops(
            images=images,
            labels=labels,
            df_images=data.df,
            manifest_path=MANIFEST_PATH,
            df_image_col="imagen",
            manifest_image_col="file_name",
            split_col="split",
            group_col="anon_slide_id",
            train_name="train",
            val_name="val",
            test_name="test",
        )

        if int(config["num_classes"]) == 3:
            y_train = remap_8_to_3(y_train)
            y_val = remap_8_to_3(y_val)
            y_test = remap_8_to_3(y_test)

        ds_train = TensorDataset(torch.tensor(X_train).permute(0, 3, 1, 2), torch.tensor(y_train))
        ds_test = TensorDataset(torch.tensor(X_test).permute(0, 3, 1, 2), torch.tensor(y_test))

        n = len(ds_train)
        gkf = GroupKFold(n_splits=int(config["num_folds"]))

        all_model_summaries = []

        for current_model_name in model_names:
            logger.info(f"========== TRAINING MODEL: {current_model_name} ==========")

            model_tag = current_model_name.replace("/", "_")
            model_run_dir = os.path.join(run_dir, model_tag)
            os.makedirs(model_run_dir, exist_ok=True)

            fold_summaries = []

            with mlflow.start_run(run_name=f"model_{model_tag}", nested=True):
                mlflow.log_param("current_model_name", current_model_name)

                for fold, (tr_idx, va_idx) in enumerate(
                    gkf.split(np.arange(n), y_train, groups_train), 1
                ):
                    fold_summary = train_single_fold(
                        current_model_name=current_model_name,
                        fold=fold,
                        tr_idx=tr_idx,
                        va_idx=va_idx,
                        ds_train=ds_train,
                        ds_test=ds_test,
                        y_train=y_train,
                        groups_train=groups_train,
                        groups_test=groups_test,
                        config=config,
                        device=device,
                        model_run_dir=model_run_dir,
                    )
                    fold_summaries.append(fold_summary)

                model_summary = {
                    "model_name": current_model_name,
                    "folds": fold_summaries,
                    "mean_test_acc": float(np.mean([f["test_acc"] for f in fold_summaries])) if fold_summaries else float("nan"),
                    "mean_test_f1_macro": float(np.mean([f["test_f1_macro"] for f in fold_summaries])) if fold_summaries else float("nan"),
                    "mean_test_auc_ovr_macro": float(np.nanmean([f["test_auc_ovr_macro"] for f in fold_summaries])) if fold_summaries else float("nan"),
                }

                model_summary_path = os.path.join(model_run_dir, "summary.json")
                with open(model_summary_path, "w", encoding="utf-8") as f:
                    json.dump(model_summary, f, indent=2, ensure_ascii=False)

                mlflow.log_metric("mean_test_acc", float(model_summary["mean_test_acc"]))
                mlflow.log_metric("mean_test_f1_macro", float(model_summary["mean_test_f1_macro"]))
                mlflow.log_metric("mean_test_auc_ovr_macro", float(model_summary["mean_test_auc_ovr_macro"]))

                mlflow.log_artifacts(model_run_dir, artifact_path=f"model_{model_tag}")

                logger.info(
                    f"[MODEL {current_model_name}] "
                    f"mean_test_acc={model_summary['mean_test_acc']:.4f} "
                    f"mean_test_f1={model_summary['mean_test_f1_macro']:.4f} "
                    f"mean_test_auc={model_summary['mean_test_auc_ovr_macro']:.4f}"
                )

                all_model_summaries.append(model_summary)

        summary = {
            "models": all_model_summaries,
            "best_model_by_f1_macro": None,
        }

        if all_model_summaries:
            best_idx = int(np.nanargmax([m["mean_test_f1_macro"] for m in all_model_summaries]))
            summary["best_model_by_f1_macro"] = all_model_summaries[best_idx]["model_name"]

        summary_path = os.path.join(run_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved summary to: {summary_path}")

        mlflow.log_artifacts(run_dir, artifact_path="run_files")


if __name__ == "__main__":
    cfg = DEFAULT_CONFIG.copy()
    main(cfg)