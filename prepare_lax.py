"""Resample LAX in-plane only; the third array axis is time."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import affine_transform
from cmr_fsd_common import ROOT

SOURCE = ROOT / 'LAX'
OUTPUT = ROOT / 'resampled_data' / 'LAX'
SPACING = 1.25
SHAPE = np.array([128, 128])


def prepare(view, group, case):
    src = SOURCE / f'{view}_{group}' / case
    dest = OUTPUT / f'{view}_{group}' / case
    if dest.exists():
        return {'status': 'skipped_existing'}
    img = nib.load(src / f'CINE_{view}_img.nii.gz')
    anno = nib.load(src / f'CINE_{view}_anno.nii.gz')
    if len(img.shape) != 3 or img.shape != anno.shape or img.shape[2] < 2:
        raise ValueError('Image and annotation dimensions differ or fewer than two frames')
    if not np.allclose(img.affine, anno.affine, atol=1e-4):
        raise ValueError('Image and annotation geometry differs')
    spacing = np.asarray(img.header.get_zooms()[:2], dtype=float)
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('Invalid in-plane spacing')
    image = img.get_fdata(dtype=np.float32)
    labels = anno.get_fdata(dtype=np.float32)
    if not np.isfinite(image).all() or not np.isfinite(labels).all():
        raise ValueError('Non-finite input')
    if not np.allclose(labels, np.rint(labels)):
        raise ValueError('Non-integer annotation labels')
    labels = np.rint(labels).astype(np.int16)
    kept = 2 if view == '2CH' else 3
    labels[(labels < 0) | (labels > kept)] = 0
    scale = SPACING / spacing
    resampled_shape = np.maximum(1, np.ceil((np.array(img.shape[:2]) - 1) / scale).astype(int) + 1)
    def resample(a, order):
        return np.stack([affine_transform(a[:, :, t], np.diag(scale), output_shape=tuple(resampled_shape),
                                         order=order, mode='nearest', prefilter=False)
                         for t in range(a.shape[2])], axis=2)
    mask = resample(labels, 0).astype(np.uint8)
    coords = np.argwhere(mask > 0)
    if not len(coords):
        raise ValueError('No retained annotation labels')
    bounds_min, bounds_max = coords[:, :2].min(0), coords[:, :2].max(0)
    if np.any(bounds_max - bounds_min + 1 > SHAPE):
        raise ValueError(f'Annotation extent exceeds 128x128: {(bounds_max - bounds_min + 1).tolist()}')
    start = np.floor((bounds_min + bounds_max) / 2 - (SHAPE - 1) / 2).astype(int)
    start = np.maximum(bounds_max - SHAPE + 1, np.minimum(start, bounds_min))
    lo, hi = np.maximum(start, 0), np.minimum(start + SHAPE, resampled_shape)
    target_lo = lo - start
    srcsl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(2))
    dstsl = tuple(slice(int(target_lo[i]), int(target_lo[i] + hi[i] - lo[i])) for i in range(2))
    aff = img.affine.copy()
    aff[:3, :2] = img.affine[:3, :2] * scale
    aff[:3, 3] = img.affine[:3, 3] + aff[:3, :2] @ start
    out_img = np.zeros((*SHAPE, img.shape[2]), np.float32)
    out_mask = np.zeros((*SHAPE, img.shape[2]), np.uint8)
    sampled_img = resample(image, 1)
    out_img[dstsl] = sampled_img[srcsl]
    out_mask[dstsl] = mask[srcsl]
    dest.mkdir(parents=True)
    try:
        nib.save(nib.Nifti1Image(out_img, aff), dest / f'CINE_{view}_img.nii.gz')
        nib.save(nib.Nifti1Image(out_mask, aff), dest / f'CINE_{view}_anno.nii.gz')
    except Exception:
        # Do not mistake a partial output for a completed case on resume.
        for f in dest.glob('*'): f.unlink()
        dest.rmdir()
        raise
    return {'status': 'done', 'input_shape': list(img.shape), 'input_spacing': spacing.tolist(),
            'frames': img.shape[2], 'output_shape': list(out_img.shape), 'crop_start': start.tolist(),
            'labels': np.unique(out_mask).tolist()}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = OUTPUT / f'prepare_report_{datetime.now():%Y%m%d_%H%M%S}.json'
    results = []
    for view in ('2CH', '4CH'):
        for group in ('TR', 'VAL'):
            folder = SOURCE / f'{view}_{group}'
            for case in sorted(p.name for p in folder.iterdir() if p.is_dir()):
                try:
                    result = prepare(view, group, case)
                except Exception as exc:
                    result = {'status': 'error', 'error': str(exc)}
                row = {'view': view, 'group': group, 'case': case, **result}
                results.append(row)
                report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
                print(row, flush=True)
    print('Report:', report, flush=True)


if __name__ == '__main__':
    main()
