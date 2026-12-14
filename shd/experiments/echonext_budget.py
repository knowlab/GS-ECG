"""Five-hour N16 development: bounded search, calibrated fusion, locked testing."""
from __future__ import annotations

import copy
import gc
import math
import time
from pathlib import Path

from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from shd.experiments import echonext_tuning as t
from shd.models.n16_configurable import ConfiguredN16

b, np, torch, F = t.b, t.np, t.torch, t.F
SEEDS = b.SEEDS
FUSIONS = ('raw_equal', 'raw_asl', 'raw_bce', 'cal_equal', 'cal_bce',
           'raw_ap_grid', 'cal_ap_grid', 'logit_r01', 'logit_r10')


def specifications():
    specs = []
    def add(description, trainer=None, model=None, loss=None, n16=None, aug=None, ema=0.):
        specs.append(dict(id=f'X{len(specs)+1:02d}', description=description,
            trainer=trainer or {}, model=model or {}, n16_options=n16 or {},
            loss_config={'kind': 'bce', **(loss or {})}, augmentation=aug or {}, ema_decay=ema))
    add('BCE: backbone/task LR 2e-4', {'specialist_lr': 2e-4, 'task_lr': 2e-4})
    add('BCE: backbone LR 8e-4', {'specialist_lr': 8e-4})
    add('BCE: task LR 1e-4', {'task_lr': 1e-4})
    add('BCE: task LR 5e-4', {'task_lr': 5e-4})
    add('BCE: weight decay 0.005', {'weight_decay': .005})
    add('BCE: weight decay 0.00005', {'weight_decay': .00005})
    add('BCE: backbone/task dropout 0.15', model={'resnet_dropout': .15, 'dropout': .15})
    add('BCE: backbone/task dropout 0.45', model={'resnet_dropout': .45, 'dropout': .45})
    add('ASL: gamma_neg 1, clip 0', loss={'kind': 'asl', 'gamma_neg': 1., 'clip': 0.})
    add('ASL: gamma_neg 2, clip 0', loss={'kind': 'asl', 'gamma_neg': 2., 'clip': 0.})
    add('0.5 BCE + 0.5 ASL', loss={'kind': 'hybrid', 'bce_fraction': .5})
    add('0.75 BCE + 0.25 ASL', loss={'kind': 'hybrid', 'bce_fraction': .75})
    add('BCE: positive weight power 0.25, cap 3', loss={'kind': 'weighted_bce', 'positive_weight_power': .25, 'positive_weight_cap': 3.})
    add('BCE: positive weight power 0.5, cap 3', loss={'kind': 'weighted_bce', 'positive_weight_power': .5, 'positive_weight_cap': 3.})
    add('Focal: positive/negative gamma 1, clip 0', loss={'kind': 'asl', 'gamma_pos': 1., 'gamma_neg': 1., 'clip': 0.})
    add('BCE: child-SHD consistency penalty 0.05', loss={'hierarchy_weight': .05})
    add('BCE: EMA 0.995', ema=.995)
    add('BCE: EMA 0.999', ema=.999)
    add('BCE: gain SD 0.05 + noise SD 0.01', aug={'gain': .05, 'noise': .01})
    add('BCE: time shift up to 200 ms', aug={'shift': 100})
    add('BCE: one-lead masking probability 0.15', aug={'lead_drop': .15})
    add('BCE: 200 ms temporal masking probability 0.3', aug={'time_mask': 100, 'time_mask_probability': .3})
    add('BCE: waveform/tabular/label Mixup alpha 0.1', aug={'mixup': .1})
    add('BCE: light gain/noise + EMA 0.995', aug={'gain': .05, 'noise': .01}, ema=.995)
    add('BCE: N16 width 192', n16={'width': 192})
    add('BCE: N16 width 256', n16={'width': 256})
    add('BCE: dilation 1,2,4,8,16', n16={'dilations': [1,2,4,8,16]})
    add('BCE: two dilation cycles', n16={'dilations': [1,2,4,8,1,2,4,8]})
    add('BCE: dilated kernel 5', n16={'kernel': 5})
    add('BCE: dilated kernel 11', n16={'kernel': 11})
    add('BCE: stem stride 5', n16={'stride': 5})
    add('BCE: stem kernel 63', n16={'stem_kernel': 63})
    add('BCE: parallel stem kernels 15/31/63', n16={'multiscale': True})
    add('BCE: global pooling mean/std', n16={'pooling': 'mean_std'})
    add('BCE: global attention pooling', n16={'pooling': 'attention'})
    add('BCE: task feature dimension 256', model={'fusion_dim': 256})
    add('BCE: label-query head, dimension 256', model={'fusion_dim': 256, 'classifier_type': 'label_query'})
    add('BCE: attention-pool head, dimension 256', model={'fusion_dim': 256, 'classifier_type': 'attn_pool'})
    add('BCE: per-record lead centering', n16={'center': True})
    add('BCE: width 192, five dilation levels', n16={'width': 192, 'dilations': [1,2,4,8,16]})
    add('BCE: LR 2e-4, WD 0.005, dropout 0.15, EMA', {'specialist_lr': 2e-4, 'task_lr': 2e-4, 'weight_decay': .005}, {'resnet_dropout': .15, 'dropout': .15}, ema=.995)
    add('BCE: width 192 + EMA', n16={'width': 192}, ema=.995)
    add('BCE: five dilation levels + EMA', n16={'dilations': [1,2,4,8,16]}, ema=.995)
    add('Hybrid BCE/ASL + EMA', loss={'kind': 'hybrid', 'bce_fraction': .5}, ema=.995)
    add('BCE: light augmentation, WD 0.005, dropout 0.15', {'weight_decay': .005}, {'resnet_dropout': .15, 'dropout': .15}, aug={'gain': .05, 'noise': .01})
    add('BCE: Mixup + EMA', aug={'mixup': .1}, ema=.995)
    add('BCE: label-query head + EMA', model={'fusion_dim': 256, 'classifier_type': 'label_query'}, ema=.995)
    add('Original ASL + light gain + EMA', loss={'kind': 'asl', 'gamma_neg': 4., 'clip': .05}, aug={'gain': .05}, ema=.995)
    assert len(specs) == 48
    # Interleave families so a deadline does not systematically exclude architecture trials.
    return [specs[i] for i in [k+8*j for k in range(8) for j in range(6)]]


def baseline_specifications():
    return [
        dict(id='E01', description='EchoNext-Mini: existing local EchoNext weighted-BCE recipe',
             trainer={'epochs':100, 'min_epochs':5, 'patience':4, 'lr':1e-3, 'task_lr':1e-3, 'weight_decay':.01, 'warmup_epochs':0},
             loss_config={'kind':'weighted_bce', 'positive_weight_power':1., 'positive_weight_cap':100.}, schedule='constant'),
        dict(id='E02', description='EchoNext-Mini: plain BCE, LR 3e-4, cosine and extended early stopping',
             trainer={'epochs':48, 'min_epochs':16, 'patience':10, 'lr':3e-4, 'task_lr':3e-4, 'weight_decay':.01},
             loss_config={'kind':'bce'}, schedule='cosine')]


def config_path(root, condition, seed):
    return Path(root) / f'configs/{condition}_seed{seed}.json'


def reference(root, condition, seed):
    root = Path(root)
    campaign = b.read(root/'campaign.json')
    if condition in ('A00','B00','C00'):
        origin = Path(campaign['baseline_root'])
        folder, cfg = origin/f'tasks/{condition[0]}_seed{seed}', origin/f'configs/{condition[0]}_seed{seed}.json'
    elif condition in ('C01','C08'):
        origin = Path(campaign['previous_tuning_root'])
        folder, cfg = origin/f'trials/{condition}_seed{seed}', origin/f'configs/{condition}_seed{seed}.json'
    else:
        folder, cfg = root/f'trials/{condition}_seed{seed}', config_path(root, condition, seed)
    done = b.read(folder/'completed.json')
    assert done['passed'] and done['seed'] == seed
    return dict(condition=condition, seed=seed, group=done['group'], folder=str(folder), config=str(cfg),
                checkpoint=str(folder/'best_model.pt'), checkpoint_sha256=done['checkpoint_sha256'],
                validation_macro_ap=done['best_validation_mean_auprc'])


def make_model(cfg):
    if cfg['group'] == 'E':
        from shd.models import ModelConfig, build_model
        return build_model(ModelConfig.from_dict(cfg['model']))
    model = b.make_model(cfg)
    if cfg.get('n16_options'):
        assert cfg['group'] == 'C'
        model.local_branch = model._initialize('local_branch', lambda: ConfiguredN16(
            dropout=cfg['model']['resnet_dropout'], **cfg['n16_options']))
    return model


def objective(z, y, cfg, weights=None):
    if cfg['kind'] == 'hybrid':
        f = cfg['bce_fraction']
        value = f * F.binary_cross_entropy_with_logits(z.float(), y.float()) + (1-f) * t.objective(z, y, {'kind':'asl'})
    else:
        value = t.objective(z, y, cfg, weights)
    if cfg.get('hierarchy_weight', 0):
        p = z.float().sigmoid()
        value = value + cfg['hierarchy_weight'] * (p[:,:11]-p[:,11:]).clamp_min(0).square().mean()
    return value


def augment(x, tab, y, cfg):
    """Training only. Apply Mixup consistently to all inputs and all labels."""
    n, _, length, leads = x.shape
    device = x.device
    if cfg.get('gain'):
        x = x * (1 + cfg['gain']*torch.randn(n,1,1,leads,device=device)).clamp(.75,1.25)
    if cfg.get('noise'):
        x = x + cfg['noise'] * torch.randn_like(x)
    if cfg.get('shift'):
        shifts = torch.randint(-cfg['shift'], cfg['shift']+1, (n,1,1,1),device=device)
        ix = (torch.arange(length,device=device)[None,None,:,None]+shifts).clamp(0,length-1)
        x = x.gather(2, ix.expand(-1,1,-1,leads))
    if cfg.get('lead_drop'):
        mask = torch.ones(n,1,1,leads,device=device)
        selected = torch.rand(n,device=device)<cfg['lead_drop']
        mask[torch.arange(n,device=device),0,0,torch.randint(leads,(n,),device=device)] = (~selected).float()
        x = x * mask
    if cfg.get('time_mask'):
        start = torch.randint(length-cfg['time_mask']+1,(n,1,1,1),device=device)
        ix = torch.arange(length,device=device)[None,None,:,None]
        enabled = torch.rand(n,1,1,1,device=device)<cfg.get('time_mask_probability',.3)
        x = x.masked_fill(enabled & (ix>=start) & (ix<start+cfg['time_mask']),0.)
    if cfg.get('mixup'):
        lam = float(np.random.beta(cfg['mixup'],cfg['mixup']))
        order = torch.randperm(n,device=device)
        x, tab, y = [lam*v + (1-lam)*v[order] for v in (x,tab,y)]
    return x, tab, y


@torch.no_grad()
def ema_update(ema, model, decay, step):
    decay = min(decay, (1+step)/(10+step))
    for p, q in zip(ema.parameters(),model.parameters()):
        p.lerp_(q.detach(), 1-decay)
    for p,q in zip(ema.buffers(),model.buffers()):
        p.copy_(q)


def gradient_audit(model, group):
    if group != 'E':
        return b.gradient_audit(model, group)
    result = {}
    for name in ('backbone','output'):
        grads = [p.grad for p in getattr(model,name).parameters() if p.grad is not None]
        norm = math.sqrt(sum(float(g.float().square().sum()) for g in grads))
        assert math.isfinite(norm) and norm > 0
        result[name] = {'gradient_tensors':len(grads),'gradient_norm':norm}
    return result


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
        model = make_model(cfg).to(device)
        ema = copy.deepcopy(model).requires_grad_(False).eval() if cfg.get("ema_decay") else None
        ema_steps = 0
        loaders = b.loaders_for(root, seed, batch_size=cfg["trainer"]["batch_size"])
        tc = b.TrainerConfig.from_dict(cfg["trainer"])
        optimizer = b._build_optimizer(model, tc)
        scheduler = (torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.)
                     if cfg.get('schedule') == 'constant' else b._ratio_cosine_scheduler(optimizer, tc))
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = t.positive_weights(root, cfg["loss_config"])
        weights = weights.to(device) if weights is not None else None
        initial_founder = b.state_digest(model.ecgfounder.state_dict()) if getattr(model, "ecgfounder", None) is not None else None
        signature = b.fingerprint(cfg)
        source_fingerprint = b.read(root / "campaign.json")["source_fingerprint"]
        history, start, best, best_epoch, bad = [], 1, -math.inf, 0, 0
        def bundle(epoch, selected=False):
            return {"model": (ema if selected and ema is not None else model).state_dict(),
                    "ema": None if ema is None else ema.state_dict(), "ema_steps": ema_steps, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best, "best_epoch": best_epoch, "bad_epochs": bad,
                    "rng_state": b.rng_state(loaders), "history": history, "config_fingerprint": signature,
                    "source_fingerprint": source_fingerprint, "initial_founder_state": initial_founder,
                    "label_columns": b.LABEL_COLUMNS, "loss_config": cfg["loss_config"]}
        last = out / "last_model.pt"
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
            assert saved["config_fingerprint"] == signature and saved["source_fingerprint"] == source_fingerprint
            model.load_state_dict(saved["model"], strict=True)
            if ema is not None:
                ema.load_state_dict(saved["ema"], strict=True)
            ema_steps = saved.get("ema_steps", 0)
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
                "initial_founder_state": initial_founder, "pretrained_load_report": getattr(getattr(model, "ecgfounder", None), "pretrained_load_report", None),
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
                    x, aux, target = augment(b.resample(wave, device), tab.to(device), labels.to(device), cfg.get("augmentation", {}))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = b.extract_logits(model((x, aux)))
                    loss = objective(logits.float(), target, cfg["loss_config"], weights)
                    assert torch.isfinite(loss)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if batch == 1:
                        b.write(out / "latest_gradient_audit.json", {"epoch": epoch, "passed": True, **gradient_audit(model, group)})
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip_norm, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    ema_steps += 1
                    if ema is not None:
                        ema_update(ema, model, cfg["ema_decay"], ema_steps)
                    total += float(loss.detach()) * len(wave)
                    count += len(wave)
                    if batch == 1 or batch % 100 == 0:
                        progress = {"status": "training", "condition": condition, "seed": seed, "epoch": epoch, "batch": batch,
                                    "batches": len(loaders["expert"]), "train_loss": total/count, "time": b.now()}
                        b.write(out / "progress.json", progress)
                        print(b.json.dumps(progress), flush=True)
                train_seconds = b.time.monotonic()-t0
                val = b.predict(ema if ema is not None else model, loaders["val"], device)
                metrics = b.metrics_for(val["labels"], val["probs"])
                val_loss = float(objective(torch.from_numpy(val["logits"]).to(device), torch.from_numpy(val["labels"]).to(device), cfg["loss_config"], weights))
                selection_metric = cfg.get("selection_metric", "mean_auprc")
                selection_score = metrics[selection_metric]
                improved = selection_score > best
                if improved:
                    best, best_epoch, bad = selection_score, epoch, 0
                else:
                    bad += 1
                if group == "A":
                    assert b.state_digest(model.ecgfounder.state_dict()) == initial_founder
                scheduler.step()
                record = {"epoch": epoch, "train_loss": total/count, "val_loss": val_loss, "val_mean_auprc": metrics["mean_auprc"],
                          "val_mean_auroc": metrics["mean_auroc"], "best_score": best, "best_epoch": best_epoch, "bad_epochs": bad,
                          "selection_metric": selection_metric, "selection_score": selection_score,
                          "train_seconds": train_seconds, "epoch_seconds": b.time.monotonic()-t0, **rates}
                history.append(record)
                state = bundle(epoch)
                if improved:
                    b.checkpoint(out / "best_model.pt", bundle(epoch, selected=True))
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
                "best_validation_mean_auprc": b.read(out / "val_summary.json")["mean_auprc"],
                "best_validation_score": best, "selection_metric": cfg.get("selection_metric", "mean_auprc"),
                "parameters": b.parameter_count(model),
                "checkpoint_sha256": b.file_sha256(out / "best_model.pt"), "model_state_sha256": state_hash,
                "frozen_backbone_verified": group == "A", "ema_decay": cfg.get("ema_decay", 0), "test_evaluated": False, "finished_london": b.now()}
        b.write(out / "completed.json", done)
        return done




def patient_weights(root, indices):
    frame = b.pd.read_csv(Path(root)/'manifests/train_row_map.csv')
    patients = frame.iloc[indices].patient_key
    counts = patients.value_counts()
    w = (1. / patients.map(counts).to_numpy()).astype(np.float64)
    return w/w.sum()


def logistic_fit(features, y, weights, ridge, target, bounds):
    """Convex, per-label affine logistic fit using T_fusion only."""
    x = np.asarray(features, np.float64)  # N, labels, predictors including intercept
    target = np.broadcast_to(np.asarray(target,np.float64),x.shape[1:]).copy()
    y = np.asarray(y,np.float64)
    def fun(flat):
        coef = flat.reshape(target.shape)
        z = (x*coef[None]).sum(-1)
        loss = (weights[:,None]*(np.logaddexp(0.,z)-y*z)).sum()/y.shape[1]
        loss += ridge*np.mean((coef-target)**2)
        gradient = (weights[:,None,None]*(expit(z)-y)[:,:,None]*x).sum(0)/y.shape[1]
        gradient += 2*ridge*(coef-target)/coef.size
        return float(loss), gradient.ravel()
    result = minimize(fun,target.ravel(),jac=True,method='L-BFGS-B',
                      bounds=bounds*y.shape[1],options={'maxiter':180,'ftol':1e-10,'gtol':1e-7})
    assert np.isfinite(result.x).all() and np.isfinite(result.fun)
    return result.x.reshape(target.shape), {'converged': bool(result.success), 'iterations':int(result.nit), 'message':str(result.message), 'objective':float(result.fun)}


def calibrate(p, y, weights):
    z = logit(np.clip(p.astype(np.float64),1e-6,1-1e-6))
    return logistic_fit(np.stack((z,np.ones_like(z)),-1),y,weights,.001,[1.,0.],[(.05,8.),(-12.,12.)])


def calibrated(p, coefficients):
    c = np.asarray(coefficients)
    return expit(logit(np.clip(p.astype(np.float64),1e-6,1-1e-6))*c[:,0]+c[:,1])


def apply_fusion(a, c, params):
    if params['calibration']:
        a, c = calibrated(a,params['A_calibration']), calibrated(c,params['C_calibration'])
    if params['kind'] == 'stack':
        z = np.stack((logit(np.clip(a,1e-6,1-1e-6)),logit(np.clip(c,1e-6,1-1e-6)),np.ones_like(a)),-1)
        return expit((z*np.asarray(params['coefficients'])[None]).sum(-1)).astype(np.float32)
    alpha = np.asarray(params['alpha'])
    return (alpha*a+(1-alpha)*c).astype(np.float32)


def fusion_fit(root, condition, seed):
    root = Path(root)
    out = root/f'fusion/{condition}_seed{seed}'
    if (out/'completed.json').exists():
        return b.read(out/'completed.json')
    a, c = reference(root,'A00',seed), reference(root,condition,seed)
    af, cf, av, cv = [t.cache(ref,split) for split in ('fusion','val') for ref in (a,c)]
    b.match(af,cf); b.match(av,cv)
    weights = patient_weights(root,af['indices'])
    ca, audit_a = calibrate(af['probs'],af['labels'],weights)
    cc, audit_c = calibrate(cf['probs'],cf['labels'],weights)
    y = af['labels'].astype(np.float64)
    records = []
    for name in FUSIONS:
        b.check_stop()
        folder = out/name
        if (folder/'completed.json').exists():
            records.append(b.read(folder/'completed.json')); continue
        use_cal = name.startswith('cal_') or name.startswith('logit_')
        pa, pc = [calibrated(v['probs'],coef) if use_cal else v['probs'].astype(np.float64) for v,coef in ((af,ca),(cf,cc))]
        params = {'kind':'probability','calibration':use_cal,'alpha':[.5]*12,
                  'A_calibration':ca.tolist(),'C_calibration':cc.tolist(),
                  'fit_subset':'T_fusion','patient_equal_fit_weights':True,'A':a,'C':c,'recipe':name,
                  'calibration_audit':{'A':audit_a,'C':audit_c}}
        if name.endswith('ap_grid'):
            grid = np.array([.05,.2,.35,.5,.65,.8,.95])
            alpha = []
            for j in range(12):
                values = [average_precision_score(y[:,j],v*pa[:,j]+(1-v)*pc[:,j],sample_weight=weights)-.01*(v-.5)**2 for v in grid]
                alpha.append(float(grid[np.argmax(values)]))
            params['alpha'] = alpha
        elif name.endswith('bce'):
            def objective_gate(alpha):
                p = np.clip(alpha*pa+(1-alpha)*pc,1e-7,1-1e-7)
                loss = -(weights[:,None]*(y*np.log(p)+(1-y)*np.log1p(-p))).sum()/12 + .01*np.mean((alpha-.5)**2)
                grad = (weights[:,None]*(p-y)/(p*(1-p))*(pa-pc)).sum(0)/12 + .02*(alpha-.5)/12
                return float(loss),grad
            fit = minimize(objective_gate,np.full(12,.5),jac=True,bounds=[(.02,.98)]*12,method='L-BFGS-B')
            assert np.isfinite(fit.x).all()
            params['alpha'] = fit.x.tolist()
            params['fit_converged'] = bool(fit.success)
        elif name == 'raw_asl':
            # Full-batch, patient-weighted ASL gate. Validation chooses an epoch; labels used in gradients are fusion-only.
            ta,tc,ty,tw = [torch.from_numpy(x).float() for x in (pa,pc,y,weights[:,None])]
            w = torch.nn.Parameter(torch.zeros(12)); opt = torch.optim.Adam([w],lr=.05)
            best = -math.inf
            for epoch in range(81):
                b.check_stop()
                if epoch:
                    p = (w.sigmoid()*ta+(1-w.sigmoid())*tc).clamp(1e-6,1-1e-6)
                    neg = (1-p+.05).clamp(max=1.)
                    focus = (1-(p*ty+neg*(1-ty))).pow(4*(1-ty)).detach()
                    loss = -(tw*(ty*torch.log(p)+(1-ty)*torch.log(neg))*focus).sum()/12
                    loss = loss + .01*(w.sigmoid()-.5).square().mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                if epoch % 10 == 0:
                    temp = {**params,'alpha':w.detach().sigmoid().numpy().tolist()}
                    score = b.metrics_for(av['labels'],apply_fusion(av['probs'],cv['probs'],temp))['mean_auprc']
                    if score > best:
                        best=score; params.update(alpha=temp['alpha'],selected_epoch=epoch)
        elif name.startswith('logit_'):
            x = np.stack((logit(np.clip(pa,1e-6,1-1e-6)),logit(np.clip(pc,1e-6,1-1e-6)),np.ones_like(pa)),-1)
            coef,audit = logistic_fit(x,y,weights,.01 if name=='logit_r01' else .1,[.5,.5,0.],[(0.,4.),(0.,4.),(-10.,10.)])
            params.update(kind='stack',coefficients=coef.tolist(),fit_audit=audit)
        folder.mkdir(parents=True,exist_ok=True)
        b.write(folder/'model.json',params)
        probs = apply_fusion(av['probs'],cv['probs'],params)
        metrics = b.save_prediction(folder,'val',{'indices':av['indices'],'labels':av['labels'],'probs':probs})
        row = dict(passed=True,condition=condition,seed=seed,recipe=name,validation_macro_ap=metrics['mean_auprc'],
                   validation_macro_auroc=metrics['mean_auroc'],model_sha256=b.file_sha256(folder/'model.json'),
                   folder=str(folder),test_evaluated=False,finished_london=b.now())
        b.write(folder/'completed.json',row); records.append(row)
    result = {'passed':True,'condition':condition,'seed':seed,'recipes':records,'finished_london':b.now()}
    b.write(out/'completed.json',result)
    return result


def promote(root):
    root=Path(root)
    rows=[]
    for spec in specifications():
        ident=spec['id']; path=root/f'trials/{ident}_seed2026/completed.json'
        if not path.exists() or not b.read(path).get('passed'): continue
        fusion=root/f'fusion/{ident}_seed2026/completed.json'
        rows.append({'condition':ident,'standalone_val_ap':b.read(path)['best_validation_mean_auprc'],
                     'best_fusion_val_ap':max(x['validation_macro_ap'] for x in b.read(fusion)['recipes']) if fusion.exists() else None})
    ranked=sorted(rows,key=lambda x:(-x['standalone_val_ap'],x['condition']))
    # User's primary endpoint: standalone N16 superiority. Four slots for standalone, two for complementary fusion.
    chosen=[x['condition'] for x in ranked[:4]]
    complementary=sorted([x for x in rows if x['best_fusion_val_ap'] is not None],key=lambda x:(-x['best_fusion_val_ap'],x['condition']))
    for item in complementary+ranked:
        if len(chosen)>=6: break
        if item['condition'] not in chosen: chosen.append(item['condition'])
    result={'passed':True,'chosen':chosen,'ranked':ranked,'primary_endpoint':'standalone 12-label macro AP',
            'test_used':False,'time':b.now()}
    b.rows_csv(root/'report/screening.csv',ranked); b.write(root/'selection/promoted.json',result)
    return result


def three_seed_candidates(root):
    root=Path(root); conditions=['C00','C01','C08']+[s['id'] for s in specifications()]
    result=[]
    for ident in conditions:
        try: refs=[reference(root,ident,s) for s in SEEDS]
        except FileNotFoundError: continue
        values=[r['validation_macro_ap'] for r in refs]
        result.append({'condition':ident,'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1)), 'scores':values,'references':refs})
    return sorted(result,key=lambda r:(-r['mean'],r['condition']))


def lock_final(root):
    root=Path(root)
    if (root/'selection/final.json').exists(): return b.read(root/'selection/final.json')
    campaign=b.verify_sources(root); original=Path(campaign['baseline_root'])
    standalone=three_seed_candidates(root)
    baselines=[]
    for ident in ('E01','E02'):
        try: refs=[reference(root,ident,s) for s in SEEDS]
        except FileNotFoundError: continue
        scores=[r['validation_macro_ap'] for r in refs]
        baselines.append({'condition':ident,'mean':float(np.mean(scores)),'sd':float(np.std(scores,ddof=1)),'references':refs})
    baselines.sort(key=lambda r:(-r['mean'],r['condition']))
    fusions=[]
    for item in standalone:
        for name in FUSIONS:
            paths=[root/f"fusion/{item['condition']}_seed{s}/{name}/completed.json" for s in SEEDS]
            if not all(p.exists() for p in paths): continue
            records=[b.read(p) for p in paths]; scores=[r['validation_macro_ap'] for r in records]
            fusions.append({'condition':item['condition'],'recipe':name,'mean':float(np.mean(scores)),
                            'sd':float(np.std(scores,ddof=1)),'records':records})
    old_scores=[b.read(original/f'tasks/D_seed{s}/completed.json')['best_validation_mean_auprc'] for s in SEEDS]
    fusions.append({'condition':'C00','recipe':'original_D','mean':float(np.mean(old_scores)), 'sd':float(np.std(old_scores,ddof=1))})
    fusions.sort(key=lambda r:(-r['mean'],r['condition'],r['recipe']))
    locked=[]
    for seed in SEEDS:
        ids={'A00','B00','C00',standalone[0]['condition'],fusions[0]['condition']}
        if baselines: ids.add(baselines[0]['condition'])
        for ident in sorted(ids):
            ref=reference(root,ident,seed)
            assert b.file_sha256(ref['checkpoint'])==ref['checkpoint_sha256']
            locked.append(ref)
        if fusions[0]['recipe']=='original_D':
            path=original/f'tasks/D_seed{seed}/best_model.pt'
        else:
            path=root/f"fusion/{fusions[0]['condition']}_seed{seed}/{fusions[0]['recipe']}/model.json"
        locked.append({'condition':'D','seed':seed,'checkpoint':str(path),'checkpoint_sha256':b.file_sha256(path)})
    result={'passed':True,'locked_london':b.now(),'standalone':standalone[0],'fusion':fusions[0],
            'echonext_baseline':baselines[0] if baselines else None,'all_standalone':standalone,'all_baselines':baselines,'all_fusions':fusions,
            'locked_models':locked,'test_used_for_selection':False,'test_previously_reported':True,
            'primary_comparison':'N16 alone versus matched EchoNext-Mini, three-seed validation selected configuration'}
    b.write(root/'selection/model_lock.json',result)
    b.rows_csv(root/'report/three_seed_standalone.csv',[{k:v for k,v in r.items() if k!='references'} for r in standalone])
    b.rows_csv(root/'report/three_seed_fusion.csv',[{k:v for k,v in r.items() if k!='records'} for r in fusions])
    # Only now expose held-out manifests to a dedicated inference worker.
    for name in ('test_indices.npy','test_labels.npy','test_tabular_raw.npy','test_row_map.csv'):
        t.link_file(original/'manifests'/name,root/'manifests'/name)
    b.write(root/'selection/final.json',result)
    return result


def evaluate(root,seed):
    root=Path(root); locked=b.read(root/'selection/final.json'); out=root/f'evaluation/seed{seed}'
    refs=[r for r in locked['locked_models'] if r['seed']==seed]
    for r in refs: assert b.file_sha256(r['checkpoint'])==r['checkpoint_sha256']
    loaders=b.loaders_for(root,seed,splits=('val','test'),allow_test=True)
    predictions={}; validations={}; errors={}
    for ref in refs:
        ident=ref['condition']
        if ident=='D': continue
        b.check_stop(); cfg=b.read(ref['config']); model=make_model(cfg)
        saved=torch.load(ref['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
        model.load_state_dict(saved['model'],strict=True); del saved
        model.requires_grad_(False).eval().to('cuda:0'); digest=b.state_digest(model.state_dict())
        val=b.predict(model,loaders['val'],torch.device('cuda:0')); cached=t.cache(ref)
        b.match(val,cached); np.testing.assert_allclose(val['probs'],cached['probs'],atol=2e-6,rtol=0)
        errors[ident]=float(np.abs(val['probs']-cached['probs']).max()); validations[ident]=val
        pred=b.predict(model,loaders['test'],torch.device('cuda:0'))
        b.save_prediction(out/ident,'test',pred); predictions[ident]=pred
        assert digest==b.state_digest(model.state_dict())
        del model; gc.collect(); torch.cuda.empty_cache()
    dref=next(r for r in refs if r['condition']=='D')
    a=predictions['A00']; c=predictions[locked['fusion']['condition']]; b.match(a,c)
    if locked['fusion']['recipe']=='original_D':
        state=torch.load(dref['checkpoint'],map_location='cpu',weights_only=False)
        gate=b.LabelGate(); gate.load_state_dict(state['gate_state']); gate.requires_grad_(False)
        with torch.no_grad(): probs=gate(torch.from_numpy(a['probs']),torch.from_numpy(c['probs'])).numpy()
    else:
        probs=apply_fusion(a['probs'],c['probs'],b.read(dref['checkpoint']))
    va=validations['A00']; vc=validations[locked['fusion']['condition']]; b.match(va,vc)
    if locked['fusion']['recipe']=='original_D':
        with torch.no_grad(): vp=gate(torch.from_numpy(va['probs']),torch.from_numpy(vc['probs'])).numpy()
        vp_old=np.load(Path(dref['checkpoint']).parent/'val_probs.npy')
    else:
        vp=apply_fusion(va['probs'],vc['probs'],b.read(dref['checkpoint']))
        vp_old=np.load(Path(dref['checkpoint']).parent/'val_probs.npy')
    np.testing.assert_allclose(vp,vp_old,rtol=0,atol=2e-6);errors['D']=float(np.abs(vp-vp_old).max())
    b.save_prediction(out/'D','test',{'indices':a['indices'],'labels':a['labels'],'probs':probs})
    result={'passed':True,'seed':seed,'n_patients':len(probs),'validation_reproduction_errors':errors,
            'optimizer_steps':0,'model_states_unchanged':True,'finished_london':b.now()}
    b.write(out/'completed.json',result); return result


def qa(root):
    root=Path(root); device=torch.device('cuda:0'); b.seed_all(2026)
    loader=b.loaders_for(root,2026,splits=('expert',),limit=128,batch_size=128)['expert']
    _,wave,y,tab=next(iter(loader)); x=b.resample(wave,device); y=y.to(device); tab=tab.to(device)
    checks=[]
    for spec in specifications()+baseline_specifications():
        b.check_stop(); cfg=b.read(config_path(root,spec['id'],2026)); b.seed_all(2026)
        model=make_model(cfg).to(device).train()
        opt=b._build_optimizer(model,b.TrainerConfig.from_dict(cfg['trainer']))
        weights=t.positive_weights(root,cfg['loss_config']); weights=None if weights is None else weights.to(device)
        count=128 if spec['id'] in ('X26','X31','X37','E01') else 16
        xx,tt,yy=augment(x[:count],tab[:count],y[:count],cfg.get('augmentation',{}))
        with torch.autocast('cuda',dtype=torch.bfloat16): z=b.extract_logits(model((xx,tt)))
        loss=objective(z,yy,cfg['loss_config'],weights); assert torch.isfinite(loss) and z.shape==(count,12)
        loss.backward(); grads=gradient_audit(model,cfg['group'])
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
        checks.append({'condition':spec['id'],'batch':count,'parameters':b.parameter_count(model),'loss':float(loss.detach()),
                       'gradient_audit':grads,'passed':True,'peak_cuda_mib':torch.cuda.max_memory_allocated()/1024**2})
        del model,opt,z,loss,xx,tt,yy; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    # A default configurable N16 is numerically identical to the existing implementation.
    ref=reference(root,'C08',2026); cfg=b.read(ref['config']); old=make_model(cfg)
    configured=make_model({**cfg,'n16_options':{'width':128}})
    configured.load_state_dict(old.state_dict(),strict=True)
    old.eval().to(device); configured.eval().to(device)
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        a=b.extract_logits(old((x[:16],tab[:16]))); c=b.extract_logits(configured((x[:16],tab[:16])))
    torch.testing.assert_close(a,c,rtol=0,atol=0)
    del old,configured,a,c
    # Full validation reproduction verifies the reused BCE checkpoint with this source snapshot.
    model=make_model(cfg); state=torch.load(ref['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    model.load_state_dict(state['model']); del state
    model.requires_grad_(False).eval().to(device)
    val=b.predict(model,b.loaders_for(root,2026,splits=('val',))['val'],device); previous=t.cache(ref)
    b.match(val,previous); np.testing.assert_allclose(val['probs'],previous['probs'],atol=2e-6,rtol=0)
    repro=float(np.abs(val['probs']-previous['probs']).max()); del model,val
    # Exact next-step restart with augmentation, optimizer, EMA and all RNG streams.
    cfg=b.read(config_path(root,'X46',2026)); b.seed_all(2026)
    model=make_model(cfg).to(device).train(); ema=copy.deepcopy(model).requires_grad_(False).eval()
    opt=b._build_optimizer(model,b.TrainerConfig.from_dict(cfg['trainer']))
    def step(number):
        model.train(); opt.zero_grad(set_to_none=True)
        xx,tt,yy=augment(x[:16],tab[:16],y[:16],cfg['augmentation'])
        with torch.autocast('cuda',dtype=torch.bfloat16): z=b.extract_logits(model((xx,tt)))
        loss=objective(z,yy,cfg['loss_config']); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); ema_update(ema,model,cfg['ema_decay'],number)
        return float(loss.detach())
    step(1); path=root/'qa/resume_check.pt'; path.parent.mkdir(exist_ok=True)
    b.checkpoint(path,{'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'rng':b.rng_state({'expert':loader})})
    expected=step(2); expected_model=b.state_digest(model.state_dict()); expected_ema=b.state_digest(ema.state_dict())
    saved=torch.load(path,map_location='cpu',weights_only=False); model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
    opt.load_state_dict(saved['optimizer']); b.restore_rng(saved['rng'],{'expert':loader}); del saved
    actual=step(2)
    assert actual==expected and b.state_digest(model.state_dict())==expected_model and b.state_digest(ema.state_dict())==expected_ema
    path.unlink()
    result={'passed':True,'conditions':checks,'default_N16_identical':True,'C08_validation_max_error':repro,
            'EMA_augmentation_optimizer_RNG_resume_exact':True,'test_read':False,'finished_london':b.now()}
    b.write(root/'qa/verification.json',result); return result


def bootstrap_ap_difference(labels, predictions_a, predictions_b, repetitions=1000):
    """Paired patient bootstrap, averaging metrics over seeds; tie-correct AP."""
    caches=[]
    for predictions in (predictions_a,predictions_b):
        entries=[]
        for p in predictions:
            for j in range(12):
                order=np.argsort(-p[:,j],kind='stable'); scores=p[order,j]
                ends=np.r_[np.flatnonzero(np.diff(scores)),len(scores)-1]
                entries.append((order,labels[order,j],ends))
        caches.append(entries)
    def score(entries,weights):
        aps=[]
        for order,y,ends in entries:
            w=weights[order]; total=np.cumsum(w)[ends]; positive=np.cumsum(w*y)[ends]
            if positive[-1]==0: return None
            precision=positive/np.maximum(total,1e-12)
            aps.append(float(np.sum(np.diff(np.r_[0,positive])*precision)/positive[-1]))
        return float(np.mean(aps))
    ones=np.ones(len(labels)); point=score(caches[0],ones)-score(caches[1],ones)
    # Verify the optimized weighted implementation against sklearn on a nonuniform patient draw.
    rng=np.random.default_rng(20261019); w=np.bincount(rng.integers(len(labels),size=len(labels)),minlength=len(labels))
    for cache,pred in zip(caches,(predictions_a,predictions_b)):
        expected=float(np.mean([average_precision_score(labels[:,j],p[:,j],sample_weight=w) for p in pred for j in range(12)]))
        assert abs(score(cache,w)-expected)<1e-12
    values=[]
    for _ in range(repetitions):
        b.check_stop()
        w=np.bincount(rng.integers(len(labels),size=len(labels)),minlength=len(labels))
        a,c=[score(cache,w) for cache in caches]
        if a is not None and c is not None: values.append(a-c)
    lo,hi=np.quantile(values,[.025,.975])
    return {'point_difference':point,'ci95_lower':float(lo),'ci95_upper':float(hi),'replicates':len(values),
            'method':'paired patient bootstrap of mean per-seed macro AP; no probability ensemble','seed':20261019}


def report(root, final=False):
    root=Path(root); state=b.read(root/'controller_state.json') if (root/'controller_state.json').exists() else {}
    cfg=b.read(root/'campaign.json'); lock=b.read(root/'selection/final.json') if (root/'selection/final.json').exists() else None
    rows=[]; per_label=[]
    conditions=['C00','C01','C08','E01','E02']+[s['id'] for s in specifications()]
    for ident in conditions:
        for seed in SEEDS:
            try: ref=reference(root,ident,seed)
            except FileNotFoundError: continue
            row={'condition':ident,'seed':seed,'split':'val',**b.read(Path(ref['folder'])/'val_summary.json')}
            rows.append(row)
    if lock:
        for seed in SEEDS:
            for folder in sorted((root/f'evaluation/seed{seed}').glob('*')):
                if not folder.is_dir() or not (folder/'test_probs.npy').exists(): continue
                y,p=[np.load(folder/f'test_{k}.npy') for k in ('labels','probs')]
                m=b.metrics_for(y,p); rows.append({'condition':folder.name,'seed':seed,'split':'test',**m})
                per_label.extend({'condition':folder.name,'seed':seed,'label':label,'n_positive':int(y[:,j].sum()),
                                  'auroc':m[label+'_auroc'],'auprc':m[label+'_auprc']} for j,label in enumerate(b.LABEL_COLUMNS))
    b.rows_csv(root/'report/per_seed_metrics.csv',rows); b.rows_csv(root/'report/per_label_test.csv',per_label)
    groups=[]
    for split in ('val','test'):
        for ident in sorted(set(r['condition'] for r in rows if r['split']==split)):
            items=[r for r in rows if r['condition']==ident and r['split']==split]
            groups.append({'condition':ident,'split':split,'n_seeds':len(items),
                'macro_AP':float(np.mean([r['mean_auprc'] for r in items])),
                'macro_AP_SD':float(np.std([r['mean_auprc'] for r in items],ddof=1)) if len(items)>1 else None,
                'macro_AUROC':float(np.mean([r['mean_auroc'] for r in items]))})
    b.rows_csv(root/'report/aggregate_metrics.csv',groups)
    lines=['# Time-Budgeted DGRNet vs EchoNext-Mini Comparison',f'Updated: {b.now()}. Status: {state.get("status","unknown")}.',
        'Objective: compare standalone DGRNet (N16) against EchoNext-Mini under identical patient splits, 12 labels, and 7 tabular features; G+S fusion is reported separately.',
        '## Budget and Data',f'48 N16 candidates and 2 EchoNext-Mini controls x 3 seeds; up to 6 top N16 candidates completed across all 3 seeds within {cfg["budget_seconds"]/3600:g} h wall-clock budget.',
        'T_expert: 22,285 patients / 61,431 ECGs; T_fusion: 3,933 patients / 11,044 ECGs; val: 4,626 patients; test: 5,442 patients. Normalization and pos_weight use T_expert only; fusion is fit on T_fusion with equal patient weights.',
        'All candidate selection uses validation metrics only.',
        '## Standalone Model Summary',
        '| Recipe | Split | Seeds | Macro AP | Seed SD | Macro AUROC |','|---|---|---:|---:|---:|---:|']
    for r in sorted(groups,key=lambda x:(x['split'],-x['macro_AP'])):
        lines.append(f"| {r['condition']} | {r['split']} | {r['n_seeds']} | {r['macro_AP']:.5f} | {r['macro_AP_SD']:.5f} | {r['macro_AUROC']:.5f} |" if r['macro_AP_SD'] is not None else f"| {r['condition']} | {r['split']} | {r['n_seeds']} | {r['macro_AP']:.5f} | - | {r['macro_AUROC']:.5f} |")
    if lock:
        lines += ['## Locked Selection',f"DGRNet standalone: {lock['standalone']['condition']}; EchoNext-Mini: {lock['echonext_baseline']['condition'] if lock['echonext_baseline'] else 'incomplete'}; G+S fusion: A00 + {lock['fusion']['condition']} / {lock['fusion']['recipe']}."]
        if lock['echonext_baseline']:
            s,e=lock['standalone']['condition'],lock['echonext_baseline']['condition']
            complete=all((root/f'evaluation/seed{seed}/completed.json').exists() for seed in SEEDS)
            if complete:
                ay=[np.load(root/f'evaluation/seed{seed}/{s}/test_labels.npy') for seed in SEEDS]
                for y in ay[1:]: np.testing.assert_array_equal(ay[0],y)
                pa=[np.load(root/f'evaluation/seed{seed}/{s}/test_probs.npy') for seed in SEEDS]
                pc=[np.load(root/f'evaluation/seed{seed}/{e}/test_probs.npy') for seed in SEEDS]
                for seed in SEEDS:
                    np.testing.assert_array_equal(ay[0],np.load(root/f'evaluation/seed{seed}/{e}/test_labels.npy'))
                path=root/'report/N16_vs_EchoNext_patient_bootstrap.json'
                stats=b.read(path) if path.exists() else bootstrap_ap_difference(ay[0],pa,pc)
                b.write(path,stats)
                direction='higher point estimate' if stats['point_difference']>0 else 'not higher'
                lines += ['## Primary Contrast',f"DGRNet minus EchoNext-Mini test Macro AP delta: {stats['point_difference']:+.5f}, paired patient bootstrap 95% CI [{stats['ci95_lower']:+.5f}, {stats['ci95_upper']:+.5f}] ({direction})."]
    if not lock: lines += ['Selection not yet locked; validation results only.']
    lines += ['## Artifacts and Provenance',f'- Configs: {root/"configs"}',f'- Plan: {root/"budget_plan.md"}',f'- Campaign manifest: {root/"campaign.json"}',f'- State: {root/"controller_state.json"}',f'- Logs: {root/"logs"}',f'- Per-label test CSV: {root/"report/per_label_test.csv"}',
        '## Workflow','```mermaid\nflowchart LR\n Q[Batch and resume QA] --> S[48 N16 candidates seed 2026]\n Q --> E[EchoNext controls 3 seeds]\n S --> R[Top standalone and fusion picks]\n R --> C[Complete 3 seeds]\n C --> L[Lock on val]\n E --> L\n L --> T[Single locked test evaluation]\n T --> B[Paired patient bootstrap]\n```']
    (root/'report/budget_experiment_results.md').write_text(t.markdown(lines))
    result={'passed':True,'final':final,'completed_evaluations':sum((root/f'evaluation/seed{s}/completed.json').exists() for s in SEEDS),
            'finished_london':b.now(),'report':str(root/'report/budget_experiment_results.md')}
    if final: b.write(root/'report/completed.json',result)
    return result
