"""Invert saved FSD sampling fields onto the tf0 voxel grid for strain analysis."""
import argparse
import csv
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from openpyxl import Workbook
from cmr_fsd_common import RESULTS, as_tensor, warp

def invert(field, device, iterations=120, relaxation=0.5):
    """Solve y + backward(y) = x for y = x + forward(x), in voxel units."""
    nx, ny, nz, channels = field.shape
    if channels != 3:
        raise ValueError(f'Expected x,y,z,3 field, got {field.shape}')
    b = torch.as_tensor(np.ascontiguousarray(field.transpose(3,2,0,1)), device=device)[None]
    z,x,y=torch.meshgrid(torch.arange(nz,device=device),torch.arange(nx,device=device),torch.arange(ny,device=device),indexing='ij')
    coords=torch.stack((x,y,z)).to(b.dtype)[None]
    denom=torch.tensor([ny-1,nx-1,nz-1],device=device,dtype=b.dtype).view(1,3,1,1,1)
    def sample(v):
        xyz=coords+v
        grid=(2*xyz[:,[1,0,2]]/denom-1).permute(0,2,3,4,1)
        return F.grid_sample(b,grid,mode='bilinear',padding_mode='border',align_corners=True)
    with torch.no_grad():
        v=-b.clone()
        for _ in range(iterations):
            v=(1-relaxation)*v-relaxation*sample(v)
        residual=torch.linalg.vector_norm(v+sample(v),dim=1)[0]
        mapped=coords+v
        inside=((mapped[:,0]>=0)&(mapped[:,0]<=nx-1)&(mapped[:,1]>=0)&(mapped[:,1]<=ny-1)&(mapped[:,2]>=0)&(mapped[:,2]<=nz-1))[0]
    return (v[0].cpu().numpy().transpose(2,3,1,0), residual.cpu().numpy().transpose(1,2,0), inside.cpu().numpy().transpose(1,2,0))

def self_test(device):
    a=np.zeros((12,13,10,3),np.float32);a[:]=[1.25,-0.4,0.75]
    f,r,inside=invert(a,device,iterations=60)
    assert np.max(np.abs(f[inside]+a[inside]))<1e-4
    assert np.max(r[inside])<1e-4
    print('Translation inversion self-test passed',flush=True)

def process(case, device):
    pred=RESULTS/case/'predictions'
    reference=nib.load(pred/'tf_0_original_anno.nii.gz')
    mask=np.asanyarray(reference.dataobj)==1
    if not mask.any(): raise ValueError(f'{case}: tf0 myocardial label 1 is empty')
    paths=sorted(pred.glob('mvf_moving0_fixed*.nii.gz'),key=lambda p:int(p.name.split('fixed')[1].split('.')[0]))
    if not paths: raise FileNotFoundError(f'No sampling fields in {pred}')
    frames=[int(p.name.split('fixed')[1].split('.')[0]) for p in paths]
    targets=[pred/f'mvf_tf0_to_tf{tf}_for_strain.nii.gz' for tf in frames]
    annos=[pred/f'tf_{tf}_anno_warped_to_tf0.nii.gz' for tf in frames]
    residuals=[pred/f'tf_{tf}_inverse_residual_voxel.nii.gz' for tf in frames]
    qc=pred/'inverse_validation_metrics.csv'; xlsx=pred/'inverse_validation_metrics.xlsx'
    if qc.exists() or xlsx.exists() or any(p.exists() for p in targets+annos+residuals): raise FileExistsError(f'Inverse validation results already exist in {pred}')
    ref_arr=np.asanyarray(reference.dataobj)
    rows=[]
    for path,target,anno_out,residual_out,tf in zip(paths,targets,annos,residuals,frames):
        nii=nib.load(path); field=nii.get_fdata(dtype=np.float32)
        if field.shape != reference.shape+(3,) or not np.allclose(nii.affine,reference.affine): raise ValueError(f'Geometry mismatch: {path}')
        if not np.isfinite(field).all(): raise ValueError(f'Non-finite field: {path}')
        forward,residual,inside=invert(field,device)
        r=residual[mask]; valid=inside[mask]
        row={'tf':tf,'myocardium_voxels':int(mask.sum()),'inside_percent':float(100*valid.mean()),'residual_mean_voxel':float(r.mean()),'residual_p95_voxel':float(np.percentile(r,95)),'residual_max_voxel':float(r.max()),'residual_over_0_05_voxel_percent':float(100*(r>0.05).mean())}
        nib.save(nib.Nifti1Image(forward.astype(np.float32),reference.affine),target)
        nib.save(nib.Nifti1Image(residual.astype(np.float32),reference.affine),residual_out)
        moving=nib.load(pred/f'tf_{tf}_original_anno.nii.gz')
        if moving.shape != reference.shape or not np.allclose(moving.affine,reference.affine): raise ValueError(f'Annotation geometry mismatch: {tf}')
        moving_arr=np.asarray(moving.dataobj,dtype=np.uint8)
        flow=torch.from_numpy(np.ascontiguousarray(forward[:,:,:,[2,0,1]].transpose(3,2,0,1))).to(device)[None]
        with torch.no_grad(): warped=warp(as_tensor(moving_arr),flow,'nearest')[0,0].cpu().numpy().transpose(1,2,0).astype(np.uint8)
        nib.save(nib.Nifti1Image(warped,reference.affine),anno_out)
        for label,name in [(1,'lv_myocardium'),(2,'lv_cavity'),(3,'rv')]:
            a=warped==label; b=ref_arr==label; original=moving_arr==label
            den=int(a.sum()+b.sum()); den_before=int(original.sum()+b.sum())
            row[f'dice_{name}']=float(2*np.count_nonzero(a & b)/den) if den else None
            row[f'dice_before_{name}']=float(2*np.count_nonzero(original & b)/den_before) if den_before else None
        rows.append(row)
        print(case, row,flush=True)
    with qc.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    book=Workbook();sheet=book.active;sheet.title='Inverse validation';sheet.append(list(rows[0]))
    for row in rows:sheet.append(list(row.values()))
    sheet.freeze_panes='B2';book.save(xlsx)
    print(f'{case}: {len(rows)} forward fields saved',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='+',default=[f'{i:03}' for i in range(1,12)]);parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args();device='cuda' if torch.cuda.is_available() else 'cpu'
    self_test(device)
    if not args.self_test:
        for case in args.cases: process(case,device)
