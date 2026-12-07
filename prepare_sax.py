import os,sys,pathlib,json,numpy as np, nibabel as nib, openpyxl
from dipy.align.reslice import reslice
root=pathlib.Path(r'E:\D\Data\CMR_MULTI\CINE_MULTI');out=root/'resampled_data'/'SAX'/'SAX_TR';book=openpyxl.load_workbook(root/'original_data_info.xlsx',read_only=True,data_only=True); rows=[r for r in list(book['Original data'].values)[1:] if r[1]=='TR'][:40];done=[]
for idx,row in enumerate(rows):
 id=str(row[0]).zfill(3);T=int(row[3]);src=root/'SAX'/'SAX_TR'/id;dst=out/id
 try:
  if dst.exists() and any(dst.iterdir()):raise ValueError('destination exists')
  ref=nib.load(src/'tf_0_img.nii.gz');mask=nib.load(src/'tf_0_anno.nii.gz');z=ref.header.get_zooms()[:3];new=(1.25,1.25,5.0);md,aff=reslice(mask.get_fdata(),mask.affine,z,new,order=0,mode='nearest'); coords=np.argwhere(md>0);center=(coords.min(0)+coords.max(0))/2; shape=np.array([128,128,32]);start=np.floor(center-shape/2).astype(int);starts=np.maximum(start,0);ends=np.minimum(start+shape,md.shape);delta=np.maximum(-start,0); target=tuple(slice(int(delta[i]),int(delta[i]+ends[i]-starts[i])) for i in range(3));source=tuple(slice(int(starts[i]),int(ends[i])) for i in range(3));outaff=aff.copy();outaff[:3,3]=aff[:3,3]+aff[:3,:3]@start
  if np.any(coords.min(0)<start) or np.any(coords.max(0)>=start+shape):raise ValueError('tf0 mask outside crop')
  dst.mkdir(parents=True,exist_ok=False)
  for t in range(T):
   for name,order in [('img',1),('anno',0)]:
    nif=nib.load(src/f'tf_{t}_{name}.nii.gz');raw=nif.get_fdata();arr,af=reslice(raw,nif.affine,nif.header.get_zooms()[:3],new,order=order,mode='nearest')
    if not np.allclose(af,aff,atol=1e-4) or arr.shape!=md.shape:raise ValueError('geometry differs')
    if name=='anno':
     cs=np.argwhere(arr>0)
     if len(cs) and (np.any(cs.min(0)<start) or np.any(cs.max(0)>=start+shape)):raise ValueError(f'tf{t} mask outside crop')
    val=np.zeros(shape,dtype=np.float32 if name=='img' else np.uint8);val[target]=arr[source];p=dst/f'tf_{t}_{name}.nii.gz';nib.save(nib.Nifti1Image(val,outaff),p)
   print('case',id,'tf',t,flush=True)
  done.append({'index':idx,'id':id,'status':'done','frames':T,'start':start.tolist()})
 except Exception as ex:done.append({'index':idx,'id':id,'status':'error','error':str(ex)})
 pathlib.Path(r'C:\Users\admin\Documents\ChatGPT\research\work\resample_report.json').write_text(json.dumps(done,indent=2),encoding='utf8');print('CASE',id,done[-1]['status'],flush=True)
