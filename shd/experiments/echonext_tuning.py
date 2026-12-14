"""Bounded validation-only hyperparameter selection for EchoNext A/B/C/D.

Development only reads T_expert, T_fusion and validation. A fixed final test is
permitted after all recipe/seed selection has been committed to disk.
"""
from __future__ import annotations

import copy
import gc
import math
from pathlib import Path

from shd.experiments import echonext_abcd as b

np, torch, F = b.np, b.torch, b.F
SEEDS = b.SEEDS
GATES = (
    {"id": "F0", "loss": "asl", "penalty": 0., "epochs": 0},
    {"id": "G_asl", "loss": "asl", "penalty": 0., "epochs": 100},
    {"id": "G_asl_shrink", "loss": "asl", "penalty": .1, "epochs": 100},
    {"id": "G_bce", "loss": "bce", "penalty": 0., "epochs": 100},
    {"id": "G_bce_shrink01", "loss": "bce", "penalty": .01, "epochs": 100},
    {"id": "G_bce_shrink10", "loss": "bce", "penalty": .1, "epochs": 100},
)


def markdown(lines):
    return "".join(("\n" if i and line.startswith("|") and lines[i-1].startswith("|") else "\n\n" if i else "")+line
                   for i, line in enumerate(lines))+"\n"


def specifications():
    specs = []
    def add(ident, description, trainer=None, model=None, loss=None):
        group = ident[0]
        defaults = {"epochs": 40 if group == "C" else 32, "patience": 8 if group != "B" else 6,
                    "min_epochs": 12 if group != "B" else 8}
        defaults.update(trainer or {})
        specs.append({"id": ident, "group": group, "description": description, "trainer": defaults,
                      "model": model or {}, "loss_config": {"kind": "asl", "gamma_pos": 0., "gamma_neg": 4., "clip": .05, **(loss or {})}})
    add("C01", "Lower N16 and task LR", {"specialist_lr": 2e-4, "task_lr": 2e-4})
    add("C02", "Higher N16 and task LR", {"specialist_lr": 1e-3, "task_lr": 5e-4})
    add("C03", "Default N16 LR, up to 40 epochs with early stopping")
    add("C04", "Stronger weight decay", {"weight_decay": .005})
    add("C05", "N16 backbone and task dropout reduced to 0.15", model={"resnet_dropout": .15, "dropout": .15})
    add("C06", "N16 backbone and task dropout increased to 0.50", model={"resnet_dropout": .5, "dropout": .5})
    add("C07", "ASL negative focusing gamma_neg reduced from 4 to 2", loss={"gamma_neg": 2.})
    add("C08", "Standard BCE replacing ASL", loss={"kind": "bce"})
    add("C09", "Sqrt pos-weighted BCE on T_expert capped at 8", loss={"kind": "weighted_bce", "positive_weight_power": .5, "positive_weight_cap": 8.})
    add("C10", "ASL gamma_neg=2 without probability clipping", loss={"gamma_neg": 2., "clip": 0.})
    add("B01", "Pretrained backbone LR 1e-5, task LR 1e-4", {"ecgfounder_lr": 1e-5, "task_lr": 1e-4})
    add("B02", "Pretrained backbone LR 3e-6, task LR 3e-4", {"ecgfounder_lr": 3e-6, "task_lr": 3e-4})
    add("B03", "Lower backbone LR with stronger weight decay and dropout", {"ecgfounder_lr": 1e-5, "task_lr": 1e-4, "weight_decay": .005}, {"dropout": .5})
    add("B04", "Lower backbone LR with ASL gamma_neg=2", {"ecgfounder_lr": 1e-5, "task_lr": 1e-4}, loss={"gamma_neg": 2.})
    add("A01", "Frozen readout LR reduced to 1e-4", {"task_lr": 1e-4})
    add("A02", "Frozen readout LR 3e-4 with stronger dropout and weight decay", {"task_lr": 3e-4, "weight_decay": .005}, {"dropout": .5})
    return specs


def config_path(root, condition, seed):
    return Path(root) / f"configs/{condition}_seed{seed}.json"


def reference(root, condition, seed):
    root = Path(root)
    group = condition[0]
    if condition.endswith("00"):
        origin = Path(b.read(root / "campaign.json")["baseline_root"])
        folder = origin / f"tasks/{group}_seed{seed}"
        config = origin / f"configs/{group}_seed{seed}.json"
    else:
        folder = root / f"trials/{condition}_seed{seed}"
        config = config_path(root, condition, seed)
    done = b.read(folder / "completed.json")
    assert done["passed"] and done["group"] == group and done["seed"] == seed
    return {"condition": condition, "group": group, "seed": seed, "folder": str(folder), "config": str(config),
            "checkpoint": str(folder / "best_model.pt"), "checkpoint_sha256": done["checkpoint_sha256"],
            "validation_macro_ap": done["best_validation_mean_auprc"]}


def positive_weights(root, loss_cfg):
    if loss_cfg["kind"] != "weighted_bce":
        return None
    root = Path(root)
    y = np.load(root / "manifests/train_labels.npy")[np.load(root / "manifests/expert_indices.npy")]
    count = y.sum(0, dtype=np.float64)
    w = ((len(y) - count) / np.maximum(count, 1)) ** loss_cfg.get("positive_weight_power", .5)
    return torch.tensor(np.clip(w, 1, loss_cfg.get("positive_weight_cap", 8.)), dtype=torch.float32)


def objective(logits, labels, cfg, pos_weight=None):
    if cfg["kind"] == "asl":
        return b.masked_asymmetric_loss(logits.float(), labels.float(), gamma_pos=cfg.get("gamma_pos", 0.),
                                       gamma_neg=cfg.get("gamma_neg", 4.), clip=cfg.get("clip", .05))
    if cfg["kind"] in ("bce", "weighted_bce"):
        return F.binary_cross_entropy_with_logits(logits.float(), labels.float(), pos_weight=pos_weight)
    raise ValueError(cfg)


def train(root, condition, seed):
    root = Path(root)
    cfg = b.read(config_path(root, condition, seed))
    group = cfg["group"]
    out = root / f"trials/{condition}_seed{seed}"
    if (out / "completed.json").exists():
        return b.read(out / "completed.json")
    with b.run_lock(out):
        b.seed_all(seed)
        device = torch.device("cuda:0")
        model = b.make_model(cfg).to(device)
        loaders = b.loaders_for(root, seed, batch_size=cfg["trainer"]["batch_size"])
        tc = b.TrainerConfig.from_dict(cfg["trainer"])
        optimizer = b._build_optimizer(model, tc)
        scheduler = b._ratio_cosine_scheduler(optimizer, tc)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = positive_weights(root, cfg["loss_config"])
        weights = weights.to(device) if weights is not None else None
        initial_founder = b.state_digest(model.ecgfounder.state_dict()) if model.ecgfounder is not None else None
        signature = b.fingerprint(cfg)
        source_fingerprint = b.read(root / "campaign.json")["source_fingerprint"]
        history, start, best, best_epoch, bad = [], 1, -math.inf, 0, 0
        def bundle(epoch):
            return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best, "best_epoch": best_epoch, "bad_epochs": bad,
                    "rng_state": b.rng_state(loaders), "history": history, "config_fingerprint": signature,
                    "source_fingerprint": source_fingerprint, "initial_founder_state": initial_founder,
                    "label_columns": b.LABEL_COLUMNS, "loss_config": cfg["loss_config"]}
        last = out / "last_model.pt"
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
            assert saved["config_fingerprint"] == signature and saved["source_fingerprint"] == source_fingerprint
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            start, best, best_epoch, bad = saved["epoch"]+1, saved["best_score"], saved["best_epoch"], saved["bad_epochs"]
            history, initial_founder = saved["history"], saved["initial_founder_state"]
            b.restore_rng(saved["rng_state"], loaders)
            del saved
        else:
            b.write(out / "resolved_config.json", cfg)
            b.write(out / "initialization_audit.json", {"group": group, "seed": seed, "condition": condition,
                "parameters": b.parameter_count(model), "trainable_parameters": b.parameter_count(model, True),
                "initial_founder_state": initial_founder, "pretrained_load_report": getattr(model.ecgfounder, "pretrained_load_report", None),
                "positive_class_weights": None if weights is None else weights.cpu().tolist(),
                "dropout_probabilities": {n: m.p for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout)},
                "optimizer_groups": [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]})
            b.checkpoint(last, bundle(0))
        epoch = start - 1
        if not (epoch >= tc.min_epochs and bad >= tc.patience):
            for epoch in range(start, tc.epochs+1):
                b.check_stop()
                model.train()
                t0, total, count = b.time.monotonic(), 0., 0
                rates = {"lr_"+g["name"]: g["lr"] for g in optimizer.param_groups}
                for batch, (_, wave, labels, tab) in enumerate(loaders["expert"], 1):
                    b.check_stop()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = b.extract_logits(model((b.resample(wave, device), tab.to(device))))
                    loss = objective(logits.float(), labels.to(device), cfg["loss_config"], weights)
                    assert torch.isfinite(loss)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if batch == 1:
                        b.write(out / "latest_gradient_audit.json", {"epoch": epoch, "passed": True, **b.gradient_audit(model, group)})
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip_norm, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    total += float(loss.detach()) * len(wave)
                    count += len(wave)
                    if batch == 1 or batch % 100 == 0:
                        progress = {"status": "training", "condition": condition, "seed": seed, "epoch": epoch, "batch": batch,
                                    "batches": len(loaders["expert"]), "train_loss": total/count, "time": b.now()}
                        b.write(out / "progress.json", progress)
                        print(b.json.dumps(progress), flush=True)
                train_seconds = b.time.monotonic()-t0
                val = b.predict(model, loaders["val"], device)
                metrics = b.metrics_for(val["labels"], val["probs"])
                val_loss = float(objective(torch.from_numpy(val["logits"]).to(device), torch.from_numpy(val["labels"]).to(device), cfg["loss_config"], weights))
                improved = metrics["mean_auprc"] > best
                if improved:
                    best, best_epoch, bad = metrics["mean_auprc"], epoch, 0
                else:
                    bad += 1
                if group == "A":
                    assert b.state_digest(model.ecgfounder.state_dict()) == initial_founder
                scheduler.step()
                record = {"epoch": epoch, "train_loss": total/count, "val_loss": val_loss, "val_mean_auprc": metrics["mean_auprc"],
                          "val_mean_auroc": metrics["mean_auroc"], "best_score": best, "best_epoch": best_epoch, "bad_epochs": bad,
                          "train_seconds": train_seconds, "epoch_seconds": b.time.monotonic()-t0, **rates}
                history.append(record)
                state = bundle(epoch)
                if improved:
                    b.checkpoint(out / "best_model.pt", state)
                    b.save_prediction(out, "val", val)
                b.checkpoint(last, state)
                b.rows_csv(out / "history.csv", history)
                b.write(out / "progress.json", {"status": "epoch_completed", "time": b.now(), **record})
                print(b.json.dumps({"condition": condition, "seed": seed, **record}), flush=True)
                if epoch >= tc.min_epochs and bad >= tc.patience:
                    break
        saved = torch.load(out / "best_model.pt", map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(saved["model"], strict=True)
        del saved
        model.requires_grad_(False).eval()
        state_hash = b.state_digest(model.state_dict())
        for split, loader in b.loaders_for(root, seed, splits=("val", "fusion"), batch_size=tc.batch_size).items():
            pred = b.predict(model, loader, device)
            if split == "val":
                np.testing.assert_allclose(pred["probs"], np.load(out / "val_probs.npy"), rtol=0, atol=2e-6)
            b.save_prediction(out, split, pred)
        assert b.state_digest(model.state_dict()) == state_hash
        if group == "A":
            assert b.state_digest(model.ecgfounder.state_dict()) == initial_founder
        elif group == "B":
            assert b.state_digest(model.ecgfounder.state_dict()) != initial_founder
        done = {"passed": True, "group": group, "condition": condition, "seed": seed, "completed_epoch": epoch,
                "max_epochs": tc.epochs, "early_stopped": epoch < tc.epochs, "best_epoch": best_epoch,
                "best_validation_mean_auprc": best, "parameters": b.parameter_count(model),
                "checkpoint_sha256": b.file_sha256(out / "best_model.pt"), "model_state_sha256": state_hash,
                "frozen_backbone_verified": group == "A", "test_evaluated": False, "finished_london": b.now()}
        b.write(out / "completed.json", done)
        return done


def cache(ref, split="val"):
    return b.matched_cache(Path(ref["folder"]), split)


def averaged_score(a, c):
    av, cv = cache(a), cache(c)
    b.match(av, cv)
    return b.metrics_for(av["labels"], (av["probs"] + cv["probs"]) * .5)["mean_auprc"]


def screen(root):
    root = Path(root)
    cfg = b.read(root / "campaign.json")
    records = []
    for group in "ABC":
        conditions = [group+"00"] + [s["id"] for s in cfg["trial_specifications"] if s["group"] == group]
        for ident in conditions:
            ref = reference(root, ident, 2026)
            score = ref["validation_macro_ap"]
            if group == "C":
                blend = averaged_score(reference(root, "A00", 2026), ref)
            elif group == "A":
                blend = averaged_score(ref, reference(root, "C00", 2026))
            else:
                blend = None
            records.append({"group": group, "condition": ident, "seed": 2026, "val_macro_ap": score,
                            "fixed_average_with_original_other_branch_val_ap": blend, "folder": ref["folder"]})
    per_group = {g: [r for r in records if r["group"] == g] for g in "ABC"}
    own_key = lambda r: (-r["val_macro_ap"], r["condition"])
    blend_key = lambda r: (-r["fixed_average_with_original_other_branch_val_ap"], -r["val_macro_ap"], r["condition"])
    best_a = sorted(per_group["A"], key=blend_key)[0]["condition"]
    best_b = sorted(per_group["B"], key=own_key)[0]["condition"]
    best_c = sorted(per_group["C"], key=blend_key)[0]["condition"]
    other_c = next(r["condition"] for r in sorted(per_group["C"], key=own_key) if r["condition"] != best_c)
    result = {"passed": True, "selected_london": b.now(), "A": [best_a], "B": [best_b], "C": [best_c, other_c],
              "selection_data": "validation only, seed2026", "C_selection": "best fixed average with original A, plus best distinct standalone AP",
              "new_test_metrics_read": False}
    b.rows_csv(root / "report/screening_ranking.csv", records)
    b.write(root / "selection/screening.json", result)
    return result


def confirm(root, group, slot, seed):
    root = Path(root)
    condition = b.read(root / "selection/screening.json")[group][slot]
    if condition.endswith("00"):
        ref = reference(root, condition, seed)
        result = {"passed": True, "reused_existing_baseline": True, **ref, "finished_london": b.now()}
    else:
        result = train(root, condition, seed)
    b.write(root / f"confirmation/{group}{slot}_seed{seed}.json", result)
    return result


def select_branches(root):
    root = Path(root)
    chosen = b.read(root / "selection/screening.json")
    ac = sorted(set(chosen["A"]+["A00"]))
    cc = sorted(set(chosen["C"]+["C00"]))
    pairs = []
    for aid in ac:
        for cid in cc:
            scores = [averaged_score(reference(root, aid, s), reference(root, cid, s)) for s in SEEDS]
            pairs.append({"A": aid, "C": cid, "val_F0_macro_ap_mean": float(np.mean(scores)),
                          "val_F0_macro_ap_sd": float(np.std(scores, ddof=1)), **{f"seed{s}": v for s, v in zip(SEEDS, scores)}})
    pairs.sort(key=lambda r: (-r["val_F0_macro_ap_mean"], r["A"], r["C"]))
    br = []
    for ident in sorted(set(chosen["B"]+["B00"])):
        scores = [reference(root, ident, s)["validation_macro_ap"] for s in SEEDS]
        br.append({"condition": ident, "val_macro_ap_mean": float(np.mean(scores)), "val_macro_ap_sd": float(np.std(scores, ddof=1))})
    br.sort(key=lambda r: (-r["val_macro_ap_mean"], r["condition"]))
    pair = pairs[0]
    result = {"passed": True, "selected_london": b.now(), "A": pair["A"], "B": br[0]["condition"], "C": pair["C"],
              "A_C_selection": "highest three-seed validation fixed-average AP among promoted and original recipes",
              "B_selection": "highest three-seed validation standalone AP including original recipe", "test_metrics_used": False,
              "pairs": pairs, "B_candidates": br}
    b.rows_csv(root / "report/three_seed_pair_selection.csv", pairs)
    b.rows_csv(root / "report/three_seed_B_selection.csv", br)
    b.write(root / "selection/branches.json", result)
    return result


def fit_gates(root, seed):
    root = Path(root)
    chosen = b.read(root / "selection/branches.json")
    a, c = [reference(root, chosen[g], seed) for g in ("A", "C")]
    train_a, train_c = cache(a, "fusion"), cache(c, "fusion")
    av, cv = cache(a), cache(c)
    b.match(train_a, train_c)
    b.match(av, cv)
    pa, pc, y = [torch.from_numpy(x).float() for x in (train_a["probs"], train_c["probs"], train_a["labels"])]
    result = []
    for spec in GATES:
        b.check_stop()
        out = root / f"fusion/seed{seed}/{spec['id']}"
        if (out / "completed.json").exists():
            result.append(b.read(out / "completed.json"))
            continue
        with b.run_lock(out):
            b.seed_all(seed)
            gate = b.LabelGate()
            optimizer = torch.optim.AdamW(gate.parameters(), lr=.01, weight_decay=0)
            best, best_epoch, bad, history = -math.inf, 0, 0, []
            loss_cfg = {"kind": spec["loss"], "gamma_pos": 0., "gamma_neg": 4., "clip": .05}
            for epoch in range(spec["epochs"]+1):
                b.check_stop()
                losses = []
                if epoch:
                    order = np.random.default_rng(seed+epoch).permutation(len(y))
                    for start in range(0, len(order), 1024):
                        ids = order[start:start+1024]
                        optimizer.zero_grad(set_to_none=True)
                        p = gate(pa[ids], pc[ids])
                        raw = objective(torch.logit(p.clamp(1e-6, 1-1e-6)), y[ids], loss_cfg)
                        loss = raw + spec["penalty"] * (gate.w.sigmoid()-.5).square().mean()
                        assert torch.isfinite(loss)
                        loss.backward()
                        assert gate.w.grad is not None and torch.isfinite(gate.w.grad).all()
                        optimizer.step()
                        losses.append(float(loss.detach()))
                with torch.no_grad():
                    probs = gate(torch.from_numpy(av["probs"]), torch.from_numpy(cv["probs"])).numpy()
                    alpha = gate.w.sigmoid().numpy()
                metrics = b.metrics_for(av["labels"], probs)
                if metrics["mean_auprc"] > best:
                    best, best_epoch, bad = metrics["mean_auprc"], epoch, 0
                    b.checkpoint(out / "best_model.pt", {"gate_state": gate.state_dict(), "epoch": epoch, "label_columns": b.LABEL_COLUMNS,
                        "A_checkpoint_sha256": a["checkpoint_sha256"], "C_checkpoint_sha256": c["checkpoint_sha256"], "gate_specification": spec})
                    b.save_prediction(out, "val", {**av, "probs": probs})
                    np.save(out / "val_gate_weights.npy", alpha)
                elif epoch:
                    bad += 1
                history.append({"epoch": epoch, "fit_loss": None if not losses else float(np.mean(losses)), "val_mean_auprc": metrics["mean_auprc"]})
                b.rows_csv(out / "history.csv", history)
                if epoch >= 10 and bad >= 10:
                    break
            done = {"passed": True, "group": "D", "seed": seed, "gate_id": spec["id"], "best_epoch": best_epoch,
                    "best_validation_mean_auprc": best, "gate_parameters": 12, "expert_updates": 0, "fit_subset": "T_fusion",
                    "test_evaluated": False, "checkpoint_sha256": b.file_sha256(out / "best_model.pt"), "gate_specification": spec,
                    "A": a, "C": c, "finished_london": b.now()}
            b.write(out / "completed.json", done)
            result.append(done)
    b.write(root / f"fusion/seed{seed}/completed.json", {"passed": True, "seed": seed, "results": result, "finished_london": b.now()})
    return {"passed": True, "seed": seed, "gate_recipes": len(result)}


def link_file(target, path):
    target, path = Path(target).resolve(), Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        assert path.resolve() == target, str(path)
    else:
        path.symlink_to(target, target_is_directory=target.is_dir())


def lock_final(root):
    root = Path(root)
    cfg = b.verify_sources(root)
    final = root / "final"
    if (final / "test_evaluation_lock.json").exists():
        b.verify_sources(final)
        return {"passed": True, "final_root": str(final), "selection": b.read(root / "selection/final.json")}
    branches = b.read(root / "selection/branches.json")
    rows = []
    for gate in GATES:
        scores = [b.read(root / f"fusion/seed{s}/{gate['id']}/completed.json")["best_validation_mean_auprc"] for s in SEEDS]
        rows.append({"gate": gate["id"], "val_macro_ap_mean": float(np.mean(scores)), "val_macro_ap_sd": float(np.std(scores, ddof=1)),
                     "A": branches["A"], "C": branches["C"]})
    baseline = Path(cfg["baseline_root"])
    old = [b.read(baseline / f"tasks/D_seed{s}/completed.json")["best_validation_mean_auprc"] for s in SEEDS]
    rows.append({"gate": "original_D", "val_macro_ap_mean": float(np.mean(old)), "val_macro_ap_sd": float(np.std(old, ddof=1)), "A": "A00", "C": "C00"})
    rows.sort(key=lambda r: (-r["val_macro_ap_mean"], r["gate"]))
    winner = rows[0]
    selected = {"passed": True, "locked_london": b.now(), "A": winner["A"], "B": branches["B"], "C": winner["C"], "gate": winner["gate"],
                "validation_macro_ap_mean": winner["val_macro_ap_mean"], "gate_candidates": rows, "test_performance_used": False,
                "test_previously_reported": True, "evaluation_policy": "one final fixed test evaluation; no further selection after testing"}
    b.write(root / "selection/final.json", selected)
    b.rows_csv(root / "report/gate_recipe_selection.csv", rows)
    final.mkdir(exist_ok=True)
    link_file(root / "source", final / "source")
    link_file(root / "tuning_protocol.md", final / "protocol.md")
    (final / "manifests").mkdir(exist_ok=True)
    for path in (root / "manifests").iterdir():
        link_file(path, final / "manifests" / path.name)
    # Test files become available only after validation-only final selection.
    for name in ("test_indices.npy", "test_labels.npy", "test_tabular_raw.npy", "test_row_map.csv"):
        link_file(baseline / "manifests" / name, final / "manifests" / name)
    for seed in SEEDS:
        for group in "ABC":
            ref = reference(root, selected[group], seed)
            assert b.file_sha256(Path(ref["checkpoint"])) == ref["checkpoint_sha256"]
            b.write(final / f"configs/{group}_seed{seed}.json", b.read(ref["config"]))
            link_file(ref["folder"], final / f"tasks/{group}_seed{seed}")
        gate_folder = baseline / f"tasks/D_seed{seed}" if selected["gate"] == "original_D" else root / f"fusion/seed{seed}/{selected['gate']}"
        link_file(gate_folder, final / f"tasks/D_seed{seed}")
    final_cfg = copy.deepcopy(cfg)
    final_cfg.update(root=str(final), groups=["A", "B", "C", "D"], seeds=list(SEEDS), selected_parameters=selected)
    final_cfg["configuration_files"] += [{"path": str(p), "sha256": b.file_sha256(p)} for p in sorted((final / "configs").glob("*.json"))]
    b.write(final / "campaign.json", final_cfg)
    lock = b.lock_test(final)
    assert lock["training_and_gate_jobs_completed"] == 12
    b.write(root / "selection/test_ready.json", {"passed": True, "final_root": str(final), "selected": selected, "finished_london": b.now()})
    return {"passed": True, "final_root": str(final), "selection": selected}


def qa(root):
    root = Path(root)
    original = b.qa(root)
    loader = b.loaders_for(root, 2026, splits=("expert",), limit=16, batch_size=16)["expert"]
    _, wave, y, tab = next(iter(loader))
    device = torch.device("cuda:0")
    checks = []
    for spec in b.read(root / "campaign.json")["trial_specifications"]:
        b.check_stop()
        cfg = b.read(config_path(root, spec["id"], 2026))
        b.seed_all(2026)
        model = b.make_model(cfg).to(device).train()
        opt = b._build_optimizer(model, b.TrainerConfig.from_dict(cfg["trainer"]))
        rates = {g["name"]: g["lr"] for g in opt.param_groups}
        assert rates["task"] == cfg["trainer"]["task_lr"]
        if spec["group"] == "C":
            assert rates["specialist"] == cfg["trainer"]["specialist_lr"]
            dropouts = [m.p for m in model.local_branch.dilated.modules() if isinstance(m, torch.nn.Dropout)]
            assert len(dropouts) == 4 and all(p == cfg["model"]["resnet_dropout"] for p in dropouts)
        elif spec["group"] == "B":
            assert rates["ecgfounder"] == cfg["trainer"]["ecgfounder_lr"]
        weights = positive_weights(root, cfg["loss_config"])
        weights = weights.to(device) if weights is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = b.extract_logits(model((b.resample(wave, device), tab.to(device))))
        loss = objective(logits, y.to(device), cfg["loss_config"], weights)
        assert logits.shape == (16, 12) and torch.isfinite(loss)
        loss.backward()
        b.gradient_audit(model, spec["group"])
        checks.append({"condition": spec["id"], "loss": float(loss.detach()), "optimizer_rates": rates,
                       "objective": cfg["loss_config"], "passed": True})
        del model, opt, logits, loss
        gc.collect()
        torch.cuda.empty_cache()
    # Equal-weight fusion remains the exact common initialization for all recipes.
    z = torch.tensor([[-3., 0., 2., -1.], [.3, -2., 1., 4.]])
    targets = torch.tensor([[0., 1., 1., 0.], [1., 0., 0., 1.]])
    gamma4 = objective(z, targets, {"kind": "asl", "gamma_neg": 4.})
    gamma2 = objective(z, targets, {"kind": "asl", "gamma_neg": 2.})
    bce = objective(z, targets, {"kind": "bce"})
    assert abs(float(gamma4-gamma2)) > 1e-5 and abs(float(bce-gamma4)) > 1e-5
    errors = {}
    for group in "ABC":
        ref = reference(root, group+"00", 2026)
        assert b.file_sha256(Path(ref["checkpoint"])) == ref["checkpoint_sha256"]
        model = b.make_model(b.read(ref["config"]))
        saved = torch.load(ref["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(saved["model"], strict=True)
        del saved
        model.requires_grad_(False).eval().to(device)
        loader = b.loaders_for(root, 2026, splits=("val",))["val"]
        prediction = b.predict(model, loader, device)
        cached = cache(ref)
        b.match(prediction, cached)
        errors[group] = float(np.abs(prediction["probs"]-cached["probs"]).max())
        np.testing.assert_allclose(prediction["probs"], cached["probs"], rtol=0, atol=2e-6)
        del model, prediction, loader
        gc.collect()
        torch.cuda.empty_cache()
    result = {"passed": True, "finished_london": b.now(), "full_batch_and_resume_QA": original,
              "all_16_configuration_gradients_verified": True, "N16_configurable_dropout_verified": True,
              "loss_hyperparameters_change_objective": True, "baseline_full_validation_reproduction_errors": errors,
              "test_data_read": False, "conditions": checks}
    b.write(root / "qa/tuning_verification.json", result)
    return result


def report(root):
    root = Path(root)
    final = root / "final"
    baseline = Path(b.read(root / "campaign.json")["baseline_root"])
    selected = b.read(root / "selection/final.json")
    summary = b.summarize(final, require_complete=True)
    def metric_summary(path, split, group):
        rows = []
        for seed in SEEDS:
            folder = path / f"tasks/{group}_seed{seed}" if split == "val" else path / f"evaluation/seed{seed}/{group}"
            y, p = [np.load(folder / f"{split}_{k}.npy") for k in ("labels", "probs")]
            rows.append(b.metrics_for(y, p))
        keys = ("mean_auroc", "mean_auprc", b.LABEL_COLUMNS[-1]+"_auroc", b.LABEL_COLUMNS[-1]+"_auprc")
        return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))) for k in keys}
    lines = ["# EchoNext-Mini: Hyperparameter Tuning & Final Results", f"Completed: {b.now()} (Europe/London).",
             "Sixteen candidate recipes screened on validation, top picks expanded to 3 seeds, and locked before final evaluation.",
             "## Final Selection", f"A={selected['A']}; B={selected['B']}; C={selected['C']}; Fusion={selected['gate']}.", "## Before vs After Summary"]
    comparison_rows = []
    for split in ("val", "test"):
        lines += [f"### {split}", "| Group | Old Macro AP | New Macro AP | Delta AP | Old Macro AUROC | New Macro AUROC |",
                  "|---|---:|---:|---:|---:|---:|"]
        for group in "ABCD":
            old, new = metric_summary(baseline, split, group), metric_summary(final, split, group)
            fmt = lambda vals: f"{vals[0]:.5f} +/- {vals[1]:.5f}"
            delta = new["mean_auprc"][0]-old["mean_auprc"][0]
            lines.append(f"| {group} | {fmt(old['mean_auprc'])} | {fmt(new['mean_auprc'])} | {delta:+.5f} | {fmt(old['mean_auroc'])} | {fmt(new['mean_auroc'])} |")
            comparison_rows.append({"split": split, "group": group, "old_macro_AP": old["mean_auprc"][0], "new_macro_AP": new["mean_auprc"][0],
                                    "delta_macro_AP": delta, "old_macro_AUROC": old["mean_auroc"][0], "new_macro_AUROC": new["mean_auroc"][0]})
    lines += ["## Selected Hyperparameters", "| Group | Recipe | Backbone LR | Task LR | Weight Decay | Backbone Dropout | Task Dropout | Max Epochs | Loss |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for group in "ABC":
        config = b.read(final / f"configs/{group}_seed2026.json")
        tc, mc = config["trainer"], config["model"]
        loss = config.get("loss_config", {"kind": "asl", "gamma_neg": 4., "clip": .05})
        backbone = "frozen" if group == "A" else tc["ecgfounder_lr"] if group == "B" else tc["specialist_lr"]
        lines.append(f"| {group} | {selected[group]} | {backbone} | {tc['task_lr']} | {tc['weight_decay']} | {mc['resnet_dropout']} | {mc['dropout']} | {tc['epochs']} | {b.json.dumps(loss, ensure_ascii=False)} |")
    lines += ["## Partitioning and Protocol", "Patient splits and normalization statistics are reused: T_expert 22,285 patients / 61,431 ECGs; T_fusion 3,933 patients / 11,044 ECGs; val 4,626 patients; test 5,442 patients. Base learners train on T_expert only; fusion is fit on T_fusion only.",
              "```mermaid\nflowchart LR\n  A[16 recipes, seed 2026] --> B[Val screening]\n  B --> C[Expand winners to seeds 2027/2028]\n  C --> D[Select A/C pair and B on 3-seed val]\n  D --> E[Fit 6 fusion recipes on T_fusion]\n  E --> F[Select on 3-seed val]\n  F --> G[Lock 12 checkpoints and fusion]\n  G --> H[Final evaluation and report]\n```",
              "## Detailed Artifacts", f"- [Full validation/test metrics]({final/'report/results_summary.md'})",
              f"- [Before vs after CSV]({root/'report/baseline_vs_tuned.csv'})", f"- [Initial screening ranking]({root/'report/screening_ranking.csv'})",
              f"- [Three-seed A/C selection]({root/'report/three_seed_pair_selection.csv'})", f"- [Three-seed B selection]({root/'report/three_seed_B_selection.csv'})",
              f"- [Fusion selection]({root/'report/gate_recipe_selection.csv'})", f"- [Final selection JSON]({root/'selection/final.json'})",
              f"- [Final test lock]({final/'test_evaluation_lock.json'})", f"- [Tuning protocol]({root/'tuning_protocol.md'})",
              "See CSVs for per-label and per-seed breakdowns; 3-seed SD reflects seed variability rather than patient sampling confidence intervals."]
    b.rows_csv(root / "report/baseline_vs_tuned.csv", comparison_rows)
    (root / "report/tuning_report.md").write_text(markdown(lines))
    result = {"passed": True, "finished_london": b.now(), "selected": selected, "comparison": comparison_rows,
              "report": str(root / "report/tuning_report.md"), **summary}
    b.write(root / "report/completed.json", result)
    return result
