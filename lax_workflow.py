"""2D LAX registration: tfx moving, tf0 fixed, independent 2CH/4CH pairs."""
import json
import random
from pathlib import Path
import nibabel as nib
import numpy as np
import openpyxl
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from workflow import ROOT, RESULTS, make, warp2, score_ncc_2d, format_losses, save_checkpoint, group_for

DATA = ROOT / 'resampled_data' / 'LAX'
TERMS = ('similarity', 'smoothness', 'diffusion', 'dice')


def load_views(cases):
    data = []
    for case in cases:
        group = group_for(case)
        for view in ('2CH', '4CH'):
            folder = DATA / f'{view}_{group}' / case
            ip, ap = folder / f'CINE_{view}_img.nii.gz', folder / f'CINE_{view}_anno.nii.gz'
            if not ip.exists() or not ap.exists():
                print(f'SKIPPED {case} {view}: missing prepared input', flush=True)
                continue
            image, mask = nib.load(ip), nib.load(ap)
            if image.shape[:2] != (128, 128) or len(image.shape) != 3 or image.shape != mask.shape or not np.allclose(image.affine, mask.affine, atol=1e-4):
                raise ValueError(f'Invalid geometry: {case} {view}')
            raw = image.get_fdata(dtype=np.float32).transpose(2, 0, 1)
            anno = np.asarray(mask.dataobj, dtype=np.uint8).transpose(2, 0, 1)
            if len(raw) < 2 or anno.max() > (2 if view == '2CH' else 3):
                raise ValueError(f'Invalid labels or frame count: {case} {view}')
            lo, hi = np.percentile(raw[0], [0.5, 99.5])
            norm = np.clip((raw - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)
            data.append({'case': case, 'view': view, 'raw': raw, 'anno': anno, 'norm': norm, 'affine': image.affine})
    if not data:
        raise ValueError('No prepared LAX views found')
    return data


def batch_tensor(arrays):
    return torch.from_numpy(np.ascontiguousarray(np.stack(arrays))).float().cuda()[:, None]


def loss_batch(model, batch, weights):
    fixed = batch_tensor([d['norm'][0] for d, t in batch]) * 2 - 1
    moving = batch_tensor([d['norm'][t] for d, t in batch]) * 2 - 1
    fm = batch_tensor([d['anno'][0] for d, t in batch]).long()
    mm = batch_tensor([d['anno'][t] for d, t in batch]).long()
    tau = torch.randint(0, model.num_timesteps, (len(batch),), device=fixed.device)
    noise = torch.randn_like(fixed)
    noisy = model.q_sample(fixed, tau, noise)
    score, flow = model.denoise_fn(torch.cat((moving, fixed, noisy), 1), moving, tau)
    warped = warp2((moving + 1) / 2, flow)
    similarity = score_ncc_2d(warped, fixed, score)
    smoothness = sum(torch.diff(flow, dim=k).square().mean() for k in (2, 3)) / 2
    diffusion = F.mse_loss(score, noise)
    pred = warp2(F.one_hot(mm[:, 0], 4).movedim(-1, 1).float(), flow)[:, 1:]
    true = F.one_hot(fm[:, 0], 4).movedim(-1, 1).float()[:, 1:]
    target_sum = true.sum((2, 3))
    valid = target_sum > 0
    dice_scores = (2 * (pred * true).sum((2, 3)) + 1e-5) / (pred.sum((2, 3)) + target_sum + 1e-5)
    dice = (1 - dice_scores)[valid].mean() if valid.any() else pred.sum() * 0
    terms = dict(similarity=similarity, smoothness=smoothness, diffusion=diffusion, dice=dice)
    return sum(weights[k] * terms[k] for k in TERMS), terms


def run_epoch(model, data, weights, batch_size, optimizer=None):
    training = optimizer is not None
    model.train(training)
    pairs = [(d, t) for d in data for t in range(1, len(d['raw']))]
    if training: random.shuffle(pairs)
    sums = {k: 0.0 for k in ('total', *TERMS)}
    with torch.set_grad_enabled(training):
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            if training: optimizer.zero_grad(set_to_none=True)
            loss, terms = loss_batch(model, batch, weights)
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            if training:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm): raise ValueError('Non-finite gradient')
                optimizer.step()
            sums['total'] += loss.item() * len(batch)
            for k in TERMS: sums[k] += terms[k].item() * len(batch)
    return {k: v / len(pairs) for k, v in sums.items()}


def train(train_cases, val_cases, epochs, every, lr, batch_size, weights, overfit=False, patience=20, pretrained_checkpoint=None):
    if epochs < 1 or every < 1 or batch_size < 1 or (overfit and patience < 1):
        raise ValueError('Invalid training settings')
    if not overfit and set(train_cases) & set(val_cases): raise ValueError('Train and validation overlap')
    torch.manual_seed(42); random.seed(42)
    train_data = load_views(train_cases)
    val_data = [] if overfit else load_views(val_cases)
    if overfit and {d['view'] for d in train_data} != {'2CH', '4CH'}:
        raise ValueError('Overfit requires both 2CH and 4CH')
    out = RESULTS / 'FSD_lax_overfit' / train_cases[0] if overfit else RESULTS / 'FSD_lax'
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    model = make(2)
    if pretrained_checkpoint is not None:
        state = torch.load(pretrained_checkpoint, map_location='cpu', weights_only=False)
        cfg = state['config']
        if cfg.get('task') != 'LAX' or cfg.get('dim') != 2 or cfg.get('direction') != 'tfx moving, tf0 fixed':
            raise ValueError('Incompatible pretrained checkpoint')
        model.load_state_dict(state['model'], strict=True)
        print(f'Loaded pretrained model: {pretrained_checkpoint} (epoch {state["epoch"]})', flush=True)
    (out / 'log').mkdir(parents=True); (out / 'model_weights').mkdir()
    config = {'dim': 2, 'task': 'LAX', 'direction': 'tfx moving, tf0 fixed', 'train': train_cases,
              'val': val_cases, 'weights': weights, 'pretrained': str(pretrained_checkpoint) if pretrained_checkpoint is not None else None, 'batch_size': batch_size}
    (out / 'log' / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    book = openpyxl.Workbook(); sheet = book.active
    sheet.append(['epoch', 'phase', 'total', *TERMS, *['weighted_' + k for k in TERMS]])
    def record(epoch, phase, v):
        sheet.append([epoch, phase, v['total'], *[v[k] for k in TERMS], *[v[k] * weights[k] for k in TERMS]])
        book.save(out / 'log' / 'train_log.xlsx')
        print(f'epoch {epoch} {phase}: {format_losses(v)}', flush=True)
    best, stale = float('inf'), 0
    for ep in range(1, epochs + 1):
        values = run_epoch(model, train_data, weights, batch_size, optimizer)
        record(ep, 'train', values)
        if not overfit and (ep % every == 0 or ep == epochs):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(42)
                record(ep, 'val', run_epoch(model, val_data, weights, batch_size))
        if ep % every == 0 or (not overfit and ep == epochs):
            save_checkpoint(out / 'model_weights' / f'epoch_{ep:03d}.pt', model, optimizer, ep, config)
        if overfit:
            if values['total'] < best - 0.0001: best, stale = values['total'], 0
            else: stale += 1
            print(f'patience {stale}/{patience}', flush=True)
            if stale >= patience: break
    if overfit: save_checkpoint(out / 'model_weights' / 'last.pt', model, optimizer, ep, config)
    return model, out, train_data


def predict(model, data, root, sigma, batch_size, case_subfolder=True):
    if batch_size < 1 or sigma < 0: raise ValueError('Invalid prediction settings')
    model.eval()
    with torch.no_grad():
        for d in data:
            dest = (root / d['case'] if case_subfolder else root) / d['view']
            if dest.exists() and any(dest.iterdir()): raise FileExistsError(dest)
            dest.mkdir(parents=True, exist_ok=True)
            raw, anno = d['raw'], d['anno']; count = len(raw)
            flows = np.zeros((128, 128, count, 2), np.float32)
            images = np.zeros((128, 128, count), np.float32)
            masks = np.zeros((128, 128, count), np.uint8)
            images[:, :, 0], masks[:, :, 0] = raw[0], anno[0]
            book = openpyxl.Workbook(); sheet = book.active
            sheet.append(['tf', 'mae_before', 'mae_after', 'dice_label_1', 'dice_label_2', 'dice_label_3'])
            for start in range(1, count, batch_size):
                frames = list(range(start, min(start + batch_size, count)))
                fixed = batch_tensor([d['norm'][0] for t in frames]) * 2 - 1
                moving = batch_tensor([d['norm'][t] for t in frames]) * 2 - 1
                _, flow = model.denoise_fn(torch.cat((moving, fixed, fixed), 1), moving,
                                            torch.zeros(len(frames), device=moving.device, dtype=torch.long))
                arr = flow.cpu().numpy()
                smooth = np.stack([[gaussian_filter(v, sigma=sigma, mode='reflect') for v in sample] for sample in arr])
                smooth = torch.from_numpy(np.ascontiguousarray(smooth)).to(flow.device)
                wi = warp2(batch_tensor([raw[t] for t in frames]), smooth)[:, 0].cpu().numpy()
                wa = warp2(batch_tensor([anno[t] for t in frames]), smooth, 'nearest')[:, 0].cpu().numpy().astype(np.uint8)
                for i, t in enumerate(frames):
                    flows[:, :, t, :] = arr[i].transpose(1, 2, 0)
                    images[:, :, t], masks[:, :, t] = wi[i], wa[i]
                    scores = []
                    for label in (1, 2, 3):
                        target = anno[0] == label; warped = wa[i] == label
                        scores.append(float(2 * (target & warped).sum() / (target.sum() + warped.sum())) if target.any() else None)
                    sheet.append([t, float(np.abs(raw[t] - raw[0]).mean()), float(np.abs(wi[i] - raw[0]).mean()), *scores])
            original_img = np.repeat(raw[0][:, :, None], count, axis=2)
            original_anno = np.repeat(anno[0][:, :, None], count, axis=2)
            for name, array in [('mvf', flows), ('warped_img', images), ('warped_anno', masks),
                                ('tf0_original_img', original_img), ('tf0_original_anno', original_anno)]:
                nib.save(nib.Nifti1Image(array, d['affine']), dest / f'{name}.nii.gz')
            book.save(dest / 'metrics.xlsx')
            (dest / 'config.json').write_text(json.dumps({'saved_mvf': 'raw', 'warped_gaussian_sigma': sigma,
                'flow_components': ['dx_axis0', 'dy_axis1'], 'direction': 'tfx moving, tf0 fixed'}, indent=2))
            print('Saved:', dest, flush=True)


def predict_checkpoint(checkpoint, cases, output, sigma, batch_size):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = state['config']
    if cfg.get('task') != 'LAX' or cfg.get('dim') != 2 or cfg.get('direction') != 'tfx moving, tf0 fixed':
        raise ValueError('Incompatible checkpoint')
    model = make(2); model.load_state_dict(state['model'], strict=True)
    predict(model, load_views(cases), output, sigma, batch_size)
