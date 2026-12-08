"""Shared data, loss and prediction operations for FSD experiments."""
import csv,json,random
from pathlib import Path
import numpy as np
import nibabel as nib
import openpyxl
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from cmr_fsd_common import ROOT,PRETRAINED,make_model,warp as warp3

DATA=ROOT/'resampled_data'/'SAX'
TABLE=ROOT/'resampled_SAX_slice_info.xlsx'
RESULTS=Path('/mnt/d/projects/CMR_4D/models')

def case_ids_for_group(group):
    book=openpyxl.load_workbook(ROOT/'original_data_info.xlsx',read_only=True,data_only=True)
    try:ids=[str(r[0]).zfill(3) for r in list(book['Original data'].values)[1:] if r[1]==group]
    finally:book.close()
    if not ids or len(set(ids))!=len(ids):raise ValueError(f'Empty group or duplicate IDs: {group}')
    return ids

def group_for(case):
    if case=='ID_0488':return 'TR'
    book=openpyxl.load_workbook(ROOT/'original_data_info.xlsx',read_only=True,data_only=True)
    try:matches=[r[1] for r in list(book['Original data'].values)[1:] if str(r[0]).zfill(3)==case]
    finally:book.close()
    if len(matches)!=1:raise ValueError(f'Case {case} not uniquely found in original_data_info.xlsx')
    return matches[0]

def load(case,dim):
    group=group_for(case);p=DATA/f'SAX_{group}'/case
    if not p.is_dir():raise FileNotFoundError(f'No resampled case: {p}')
    paths=sorted(p.glob('tf_*_img.nii.gz'),key=lambda x:int(x.name.split('_')[1]))
    if len(paths)<2 or [int(x.name.split('_')[1]) for x in paths]!=list(range(len(paths))):raise ValueError(f'Incomplete time frames: {case}')
    raw=[];masks=[];aff=None;spacing=None
    for t,x in enumerate(paths):
        a=nib.load(x);b=nib.load(p/f'tf_{t}_anno.nii.gz')
        if a.shape!=(128,128,32) or b.shape!=a.shape or not np.allclose(a.affine,b.affine):raise ValueError(f'Geometry mismatch {case} tf{t}')
        if aff is not None and not np.allclose(a.affine,aff):raise ValueError(f'Frame affine mismatch {case} tf{t}')
        aff=a.affine;spacing=a.header.get_zooms()[:3];raw.append(a.get_fdata(dtype=np.float32));masks.append(np.asarray(b.dataobj,dtype=np.uint8))
    raw=np.stack(raw);masks=np.stack(masks);zs=list(range(32))
    if dim==2:
        book=openpyxl.load_workbook(TABLE,read_only=True,data_only=True)
        try:
            rows=list(book['切片统计'].values);h={v:i for i,v in enumerate(rows[0])};matches=[r for r in rows[1:] if str(r[h['病例ID']]).zfill(3)==case and r[h['组别']]==group]
        finally:book.close()
        if len(matches)!=1:raise ValueError(f'Missing slice table row: {case}')
        r=matches[0];text=r[h['全部有效 index']];zs=[] if text=='无' else [int(x.strip()) for x in str(text).split(',')]
        actual=np.flatnonzero(((masks==1).any(axis=(1,2))&(masks==2).any(axis=(1,2))).all(axis=0)).tolist()
        if zs!=actual or len(raw)!=r[h['时间帧数']] or not zs:raise ValueError(f'Slice table does not match data: {case}')
    lo,hi=np.percentile(raw[0],[0.5,99.5]);norm=np.clip((raw-lo)/(hi-lo+1e-8),0,1).astype(np.float32)
    return {'raw':raw,'norm':norm,'masks':masks,'affine':aff,'spacing':spacing,'zs':zs,'case':case}

def make(dim):
    if dim==3:return make_model(PRETRAINED)
    from model.diffusion_2D.unet import UNet
    from model.diffusion_3D.diffusion import GaussianDiffusion
    net=UNet(in_channel=3,out_channel=1,inner_channel=8,channel_mults=(1,2,4,4),attn_res=(10,),res_blocks=1,image_size=[128,128])
    model=GaussianDiffusion(net,None,loss_type='l2',conditional=True,loss_lambda=20,gamma=1).cuda()
    model.set_new_noise_schedule({'schedule':'linear','n_timestep':2000,'linear_start':1e-6,'linear_end':1e-2},torch.device('cuda:0'))
    return model

def warp2(image,flow,mode='bilinear'):
    _,_,h,w=image.shape;y,x=torch.meshgrid(torch.arange(h,device=image.device),torch.arange(w,device=image.device),indexing='ij')
    grid=torch.stack((2*(x+flow[:,1])/(w-1)-1,2*(y+flow[:,0])/(h-1)-1),-1)
    return F.grid_sample(image,grid,mode=mode,padding_mode='zeros',align_corners=True)

def tensor(a,dim):
    if dim==3:a=a.transpose(2,0,1)
    return torch.from_numpy(np.ascontiguousarray(a)).float().cuda()[None,None]

def score_ncc_2d(warped,fixed,score):
    target=(fixed+1)/2;kernel=torch.ones((1,1,9,9),device=fixed.device,dtype=fixed.dtype)
    conv=lambda x:F.conv2d(x,kernel,padding=4)
    i,j=conv(warped),conv(target);ii,jj,ij=conv(warped*warped),conv(target*target),conv(warped*target)
    cross=ij-i*j/81;vi=ii-i*i/81;vj=jj-j*j/81
    return -(cross.square()*torch.sigmoid(score)/(vi*vj+1e-5)).mean()

def edge_loss(pred,true,spacing,dim):
    smooth=torch.tensor([1.,2.,1.],device=pred.device);deriv=torch.tensor([-1.,0.,1.],device=pred.device)
    vectors=[]
    for axis in range(dim):
        v=[smooth]*dim;v[axis]=deriv
        k=torch.einsum('i,j->ij',*v) if dim==2 else torch.einsum('i,j,k->ijk',*v)
        vectors.append(k/((8 if dim==2 else 32)*spacing[axis]))
    kernel=torch.stack(vectors)[:,None];conv=F.conv2d if dim==2 else F.conv3d
    def edges(x):
        b,c=x.shape[:2];v=conv(x.reshape(b*c,1,*x.shape[2:]),kernel,padding=1)
        return (torch.sqrt(v.square().sum(1)+1e-12)-1e-6).reshape(b,c,*x.shape[2:])
    a,b=edges(pred),edges(true);axes=tuple(range(2,a.ndim));den=(a.square()+b.square()).sum(axes);valid=den>1e-4
    return (1-(2*(a*b).sum(axes)+1e-5)/(den+1e-5))[valid].mean() if valid.any() else pred.sum()*0

def compute(model,data,t,z,dim,weights,training=True):
    pairs=t if isinstance(t,list) else [(t,z)]
    slices=[(slice(None),slice(None),zz) if dim==2 else (...,) for _,zz in pairs]
    fixed=torch.cat([tensor(data['norm'][0][sl],dim) for sl in slices])*2-1
    moving=torch.cat([tensor(data['norm'][tt][sl],dim) for (tt,_),sl in zip(pairs,slices)])*2-1
    fm=torch.cat([tensor(data['masks'][0][sl],dim) for sl in slices]).long()
    mm=torch.cat([tensor(data['masks'][tt][sl],dim) for (tt,_),sl in zip(pairs,slices)]).long()
    tau=torch.randint(0,model.num_timesteps,(len(pairs),),device=fixed.device);noise=torch.randn_like(fixed);noisy=model.q_sample(fixed,tau,noise)
    score,flow=model.denoise_fn(torch.cat((moving,fixed,noisy),1),moving,tau)
    if dim==3:
        from cmr_fsd_common import dice_loss,annotation_edge_loss
        warped=model.stn(moving,flow);ncc=model.loss_ncc(warped,fixed,score);smooth=model.loss_reg(flow);dice=dice_loss(flow,mm,fm)
        # Same Sobel formula as the original, using the actual voxel spacing.
        spacing=(data['spacing'][2],data['spacing'][0],data['spacing'][1]);warp=warp3
    else:
        warped=warp2((moving+1)/2,flow);ncc=score_ncc_2d(warped,fixed,score)
        smooth=sum(torch.diff(flow,dim=k).square().mean() for k in (2,3))/2;spacing=data['spacing'][:2];warp=warp2
    a=F.one_hot(mm[:,0],4).movedim(-1,1).float();b=F.one_hot(fm[:,0],4).movedim(-1,1).float();pred=warp(a,flow)[:,1:];true=b[:,1:]
    if dim==2:
        axes=(2,3);den=pred.sum(axes)+true.sum(axes);valid=den>1e-4;dice=(1-(2*(pred*true).sum(axes)+1e-5)/(den+1e-5))[valid].mean()
    edge=edge_loss(pred,true,spacing,dim);diff=F.mse_loss(score,noise)
    vals={'similarity':ncc,'smoothness':smooth,'diffusion':diff,'dice':dice,'edge':edge}
    return sum(weights[k]*v for k,v in vals.items()),vals

def predict(model,data,dim,dest,gaussian_sigma=2.0,batch_size=1,selected_warped_images=None):
    if not isinstance(batch_size,int) or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(f'Prediction folder not empty: {dest}')
    dest.mkdir(parents=True,exist_ok=True);model.eval();rows=[];raw=data['raw'];masks=data['masks'];zs=data['zs'];aff=data['affine']
    (dest/'config.json').write_text(json.dumps({'saved_mvf':'raw','warped_gaussian_sigma_xy':gaussian_sigma,'gaussian_mode':'reflect','z_smoothing':False,'batch_size':batch_size},indent=2),encoding='utf8')
    with torch.no_grad():
        for t in range(len(raw)):
            originals=[('original_anno',masks[t])]
            if selected_warped_images is None or t==0:originals.append(('original_img',raw[t]))
            for name,a in originals:
                out=np.zeros_like(a);out[:,:,zs]=a[:,:,zs];nib.save(nib.Nifti1Image(out,aff),dest/f'tf_{t}_{name}.nii.gz')
        def run_batch(pairs):
            slices=[(slice(None),slice(None),z) if dim==2 else (...,) for t,z in pairs]
            fixed=torch.cat([tensor(data['norm'][0][sl],dim) for sl in slices])*2-1
            moving=torch.cat([tensor(data['norm'][t][sl],dim) for (t,z),sl in zip(pairs,slices)])*2-1
            if dim==3:_,flow,_,_=model.registration(torch.cat((moving,fixed),1));warp=warp3
            else:
                _,flow=model.denoise_fn(torch.cat((moving,fixed,fixed),1),moving,torch.zeros(len(pairs),device=moving.device,dtype=torch.long));warp=warp2
            arr=flow.cpu().numpy();sigma=(0,gaussian_sigma,gaussian_sigma) if dim==3 else (gaussian_sigma,gaussian_sigma)
            smooth=np.stack([[gaussian_filter(v,sigma=sigma,mode='reflect') for v in sample] for sample in arr])
            warp_flow=torch.from_numpy(np.ascontiguousarray(smooth)).to(flow.device)
            img=torch.cat([tensor(raw[t][sl],dim) for (t,z),sl in zip(pairs,slices)])
            anno=torch.cat([tensor(masks[t][sl],dim) for (t,z),sl in zip(pairs,slices)])
            return arr,warp(img,warp_flow)[:,0].cpu().numpy(),warp(anno,warp_flow,'nearest')[:,0].cpu().numpy().astype(np.uint8)
        def save_frame(t,mvf,wi,wa):
            outputs=[(f'mvf_moving{t}_fixed0',mvf),(f'tf_{t}_warped_to_tf0_anno',wa)]
            if selected_warped_images is None or t in selected_warped_images:outputs.append((f'tf_{t}_warped_to_tf0_img',wi))
            for name,a in outputs:nib.save(nib.Nifti1Image(a,aff),dest/f'{name}.nii.gz')
            row={'tf':t,'valid_slices':len(zs),'mae_raw_before':float(np.abs(raw[t][:,:,zs]-raw[0][:,:,zs]).mean()),'mae_raw_after':float(np.abs(wi[:,:,zs]-raw[0][:,:,zs]).mean())}
            for label in (1,2,3):
                a=wa[:,:,zs]==label;b=masks[0][:,:,zs]==label;den=a.sum()+b.sum();row[f'dice_label_{label}']=float(2*(a&b).sum()/den) if den else None
            rows.append(row)
        if dim==2:
            for t in range(1,len(raw)):
                mvf=np.zeros(raw.shape[1:]+(3,),np.float32);wi=np.zeros_like(raw[t]);wa=np.zeros_like(masks[t])
                for offset in range(0,len(zs),batch_size):
                    pairs=[(t,z) for z in zs[offset:offset+batch_size]];flows,imgs,annos=run_batch(pairs)
                    for i,(_,z) in enumerate(pairs):mvf[:,:,z,:2]=flows[i].transpose(1,2,0);wi[:,:,z]=imgs[i];wa[:,:,z]=annos[i]
                save_frame(t,mvf,wi,wa)
        else:
            for offset in range(1,len(raw),batch_size):
                pairs=[(t,None) for t in range(offset,min(offset+batch_size,len(raw)))];flows,imgs,annos=run_batch(pairs)
                for i,(t,_) in enumerate(pairs):
                    mvf=flows[i].transpose(2,3,1,0)[:,:,:,[1,2,0]];save_frame(t,mvf,imgs[i].transpose(1,2,0),annos[i].transpose(1,2,0))
    with (dest/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    book=openpyxl.Workbook();s=book.active;s.title='Metrics';s.append(list(rows[0]));[s.append(list(x.values())) for x in rows];book.save(dest/'metrics.xlsx')

def save_checkpoint(path,model,optimizer,epoch,config):
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'config':config},path)

def epoch_run(model,cases,dim,weights,optimizer=None,progress=None,batch_size=1):
    if not isinstance(batch_size,int) or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    training=optimizer is not None;model.train(training);cases=list(cases)
    if training:random.shuffle(cases)
    sums={k:0.0 for k in ('total','similarity','smoothness','diffusion','dice','edge')}
    count=0;batch_count=0
    with torch.set_grad_enabled(training):
        for entry in cases:
            data=load(entry,dim) if isinstance(entry,str) else entry
            pairs=[(t,z) for t in range(1,len(data['raw'])) for z in (data['zs'] if dim==2 else [None])]
            if training:random.shuffle(pairs)
            for offset in range(0,len(pairs),batch_size):
                batch=pairs[offset:offset+batch_size];size=len(batch);t,z=batch[-1]
                if training:optimizer.zero_grad(set_to_none=True)
                loss,terms=compute(model,data,batch,None,dim,weights,training)
                if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                if training:
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    if not torch.isfinite(norm):raise ValueError('Non-finite gradient')
                    optimizer.step()
                values={'total':loss.item(),**{k:v.item() for k,v in terms.items()}}
                sums['total']+=values['total']*size;count+=size;batch_count+=1
                for k in terms:sums[k]+=values[k]*size
                if progress is not None:progress(batch_count,data['case'],t,z,{k:v/count for k,v in sums.items()})
    if not count:raise ValueError('No training or validation pairs')
    return {k:v/count for k,v in sums.items()}

def _logrow(sheet,epoch,phase,values,weights):
    sheet.append([epoch,phase,values['total'],*[values[k] for k in weights],*[values[k]*weights[k] for k in weights]])

def format_losses(values):return ', '.join(f'{k}={v:.4f}' for k,v in values.items())

def run_overfit(dim,cases,epochs,patience,lr,save_every,weights,gaussian_sigma=2.0,batch_size=1,prediction_batch_size=1,pretrained_checkpoint=None,selected_warped_images=None):
    if epochs<1 or patience<1 or save_every<1:raise ValueError('Epochs, patience and save interval must be positive')
    for case in cases:
        if case=='015':print('WARNING: case 015 annotation slices 20 and 21 require manual review',flush=True)
        torch.manual_seed(42);random.seed(42);data=load(case,dim);out=RESULTS/f'FSD_{dim}d_overfit'/case
        if out.exists() and any(out.iterdir()):raise FileExistsError(out)
        if pretrained_checkpoint is not None:
            state=torch.load(pretrained_checkpoint,map_location='cpu',weights_only=False)
            if 'config' in state:
                checkpoint_cfg=state['config']
                if checkpoint_cfg.get('dim')!=dim or checkpoint_cfg.get('direction')!='tfx moving, tf0 fixed':raise ValueError('Checkpoint dimension or direction mismatch')
                model_weights=state['model'];description=f'epoch {state["epoch"]}'
            elif dim==3 and Path(pretrained_checkpoint).resolve()==PRETRAINED.resolve():
                model_weights=state;description='original FSD pretrained weights (no direction metadata)'
            else:raise ValueError('Checkpoint has no configuration; only the original FSD pretrained file is supported without metadata')
            model=make_model(None) if dim==3 else make(dim);model.load_state_dict(model_weights,strict=True)
            print(f'{case}: loaded pretrained {pretrained_checkpoint} ({description})',flush=True)
        else:model=make(dim)
        (out/'log').mkdir(parents=True);(out/'model_weights').mkdir();opt=torch.optim.Adam(model.parameters(),lr=lr)
        cfg={'case_id':case,'dim':dim,'direction':'tfx moving, tf0 fixed','weights':weights,'pretrained':str(pretrained_checkpoint) if pretrained_checkpoint is not None else (str(PRETRAINED) if dim==3 else None),'slices':data['zs'],'batch_size':batch_size,'prediction_batch_size':prediction_batch_size,'prediction_gaussian_sigma_xy':gaussian_sigma,'selected_warped_images':selected_warped_images}
        (out/'log'/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
        wb=openpyxl.Workbook();sh=wb.active;sh.append(['epoch','phase','total',*weights,*['weighted_'+k for k in weights]])
        best=float('inf');stale=0
        for ep in range(1,epochs+1):
            v=epoch_run(model,[data],dim,weights,opt,batch_size=batch_size);_logrow(sh,ep,'train',v,weights);wb.save(out/'log'/'train_log.xlsx')
            if ep%save_every==0:save_checkpoint(out/'model_weights'/f'epoch_{ep:03d}.pt',model,opt,ep,cfg)
            if v['total']<best-0.0001:best=v['total'];stale=0
            else:stale+=1
            print(case,'epoch',ep,format_losses(v),'patience',stale,flush=True)
            if stale>=patience:break
        save_checkpoint(out/'model_weights'/'last.pt',model,opt,ep,cfg)
        predict(model,data,dim,out/'predictions',gaussian_sigma,prediction_batch_size,selected_warped_images)

def select_cases(ids,dim):
    found=[]
    for case in ids:
        group=group_for(case);path=DATA/f'SAX_{group}'/case
        if path.is_dir():found.append(case)
        else:print('SKIPPED',case,'no resampled case:',path,flush=True)
    if not found:raise ValueError('No available cases in selected set')
    return found

def run_train(dim,train_ids,val_ids,epochs,validate_every,lr,weights,print_every_batches=None,batch_size=1):
    if set(train_ids)&set(val_ids):raise ValueError('Train and validation cases overlap')
    if epochs<1 or validate_every<1:raise ValueError('Epochs and validation interval must be positive')
    if print_every_batches is not None and print_every_batches<1:raise ValueError('Batch print interval must be positive')
    if not isinstance(batch_size,int) or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    torch.manual_seed(42);random.seed(42);train=select_cases(train_ids,dim);val=select_cases(val_ids,dim)
    out=RESULTS/f'FSD_{dim}d'
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    (out/'log').mkdir(parents=True);(out/'model_weights').mkdir();model=make(dim);opt=torch.optim.Adam(model.parameters(),lr=lr)
    cfg={'dim':dim,'direction':'tfx moving, tf0 fixed','weights':weights,'train':train,'val':val,'skipped_train':[c for c in train_ids if c not in train],'skipped_val':[c for c in val_ids if c not in val],'epochs':epochs,'validate_every':validate_every,'print_every_batches':print_every_batches,'batch_size':batch_size,'learning_rate':lr,'pretrained':str(PRETRAINED) if dim==3 else None}
    (out/'log'/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    wb=openpyxl.Workbook();sh=wb.active;sh.append(['epoch','phase','total',*weights,*['weighted_'+k for k in weights]])
    fields=['epoch','phase','batch','case','tf','slice','total',*weights,*['weighted_'+k for k in weights]]
    with (out/'log'/'batch_log.csv').open('w',newline='',encoding='utf-8') as batch_file:
        writer=csv.DictWriter(batch_file,fieldnames=fields);writer.writeheader();batch_file.flush()
        def progress_for(epoch,phase):
            if print_every_batches is None:return None
            def report(batch,case,t,z,values):
                if batch%print_every_batches:return
                row={'epoch':epoch,'phase':phase,'batch':batch,'case':case,'tf':t,'slice':z,'total':values['total']}
                row.update({k:values[k] for k in weights});row.update({'weighted_'+k:values[k]*weights[k] for k in weights})
                writer.writerow(row);batch_file.flush()
                print(f'Epoch {epoch}/{epochs} | {phase} batch {batch} | through case {case} tf{t} | cumulative mean | total {values["total"]:.4f} | '+', '.join(f'{k} {values[k]:.4f} (weighted {values[k]*weights[k]:.4f})' for k in weights),flush=True)
            return report
        for ep in range(1,epochs+1):
            train_values=epoch_run(model,train,dim,weights,opt,progress_for(ep,'train'),batch_size);_logrow(sh,ep,'train',train_values,weights)
            wb.save(out/'log'/'train_log.xlsx')
            print(f'Epoch {ep}/{epochs} | train summary: {format_losses(train_values)}',flush=True)
            if ep%validate_every==0 or ep==epochs:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(42);val_values=epoch_run(model,val,dim,weights,progress=progress_for(ep,'val'),batch_size=batch_size)
                _logrow(sh,ep,'val',val_values,weights);wb.save(out/'log'/'train_log.xlsx')
                print(f'Epoch {ep}/{epochs} | val summary: {format_losses(val_values)}',flush=True)
                save_checkpoint(out/'model_weights'/f'epoch_{ep:03d}.pt',model,opt,ep,cfg)

def run_predict(dim,checkpoint,cases,gaussian_sigma=2.0,batch_size=1,prediction_folder='predictions'):
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=state['config']
    if cfg.get('dim')!=dim or cfg.get('direction')!='tfx moving, tf0 fixed':raise ValueError('Checkpoint dimension or direction mismatch')
    model=make(dim);model.load_state_dict(state['model'],strict=True)
    for case in select_cases(cases,dim):predict(model,load(case,dim),dim,RESULTS/f'FSD_{dim}d'/prediction_folder/case,gaussian_sigma,batch_size)
