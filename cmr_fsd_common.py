import os,sys,json,pathlib,numpy as np,torch,torch.nn.functional as F
if os.name == 'nt':
 sys.path.insert(0, r'C:\Users\admin\Documents\ChatGPT\research\work\fsd_deps')
import nibabel as nib
import openpyxl
from model.diffusion_3D.unet import UNet,Dense3DSpatialTransformer
from model.diffusion_3D.diffusion import GaussianDiffusion
def drive_path(letter):
 if os.name == 'nt': return pathlib.Path(f'{letter.upper()}:/')
 candidates = (pathlib.Path('/host') / letter, pathlib.Path('/host/mnt') / letter, pathlib.Path('/mnt') / letter)
 for path in candidates:
  if path.is_dir(): return path
 raise FileNotFoundError(f'Cannot locate {letter.upper()} drive; checked: {candidates}')

ROOT=drive_path('e')/'D'/'Data'/'CMR_MULTI'/'CINE_MULTI'; DATA=ROOT/'resampled_data'/'SAX'/'SAX_TR'; RESULTS=drive_path('d')/'projects'/'CMR_4D'/'models'/'FSD'; PRETRAINED=pathlib.Path(__file__).resolve().with_name('FSDiffReg_trained.pth')
def case_id(index):
 w=openpyxl.load_workbook(ROOT/'original_data_info.xlsx',read_only=True,data_only=True);rows=[r for r in list(w['Original data'].values)[1:] if r[1]=='TR'];return str(rows[index][0]).zfill(3)
def make_model(pretrained):
 net=UNet(in_channel=3,out_channel=1,inner_channel=8,channel_mults=(1,2,4,4),attn_res=(10,),res_blocks=1,dropout=0,image_size=[128,128,32]);model=GaussianDiffusion(net,Dense3DSpatialTransformer(),loss_type='l2',conditional=True,loss_lambda=20,gamma=1).cuda();model.set_loss('cuda:0');model.set_new_noise_schedule({'schedule':'linear','n_timestep':2000,'linear_start':1e-6,'linear_end':1e-2},torch.device('cuda:0'))
 if pretrained:
  p=torch.load(str(pretrained),map_location='cuda:0',weights_only=False);p=p.get('model',p);model.load_state_dict(p,strict=True)
 return model
def load_case(id):
 d=DATA/id;paths=sorted(d.glob('tf_*_img.nii.gz'),key=lambda p:int(p.name.split('_')[1]));assert paths and len(paths)>=2
 imgs=[];masks=[];aff=None
 for i,p in enumerate(paths):
  assert int(p.name.split('_')[1])==i
  x=nib.load(p);m=nib.load(d/f'tf_{i}_anno.nii.gz');assert x.shape==(128,128,32) and x.shape==m.shape and np.allclose(x.affine,m.affine)
  if aff is not None:assert np.allclose(x.affine,aff)
  aff=x.affine;imgs.append(x.get_fdata(dtype=np.float32));masks.append(np.asarray(m.dataobj,dtype=np.uint8))
 imgs=np.stack(imgs);masks=np.stack(masks);lo,hi=np.percentile(imgs[0],[0.5,99.5]);imgs=np.clip((imgs-lo)/(hi-lo+1e-8),0,1).astype(np.float32)
 return imgs,masks,aff,{'intensity_low':float(lo),'intensity_high':float(hi)}
def as_tensor(x):return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float().cuda()[None,None]
def warp(input,flow,mode='bilinear'):
 b,c,d,h,w=input.shape; zz,yy,xx=torch.meshgrid(torch.arange(d,device=input.device),torch.arange(h,device=input.device),torch.arange(w,device=input.device),indexing='ij');grid=torch.stack([2*(xx+flow[:,2])/(w-1)-1,2*(yy+flow[:,1])/(h-1)-1,2*(zz+flow[:,0])/(d-1)-1],dim=-1);return F.grid_sample(input,grid,mode=mode,padding_mode='zeros',align_corners=True)
def onehot(m):return F.one_hot(m.long().squeeze(1),num_classes=4).permute(0,4,1,2,3).float()
def dice_loss(flow,moving,fixed):
 pred=warp(onehot(moving),flow);true=onehot(fixed);p=pred[:,1:];q=true[:,1:];den=p.sum((2,3,4))+q.sum((2,3,4));score=(2*(p*q).sum((2,3,4))+1e-5)/(den+1e-5);return (1-score)[den>1e-4].mean()
def verify_warp():
 m=torch.zeros((1,1,8,8,8),device='cuda');m[0,0,3,3,3]=1;f=torch.zeros((1,3,8,8,8),device='cuda');f[:,2]=1;o=warp(m,f,'nearest');assert o[0,0,3,3,2].item()==1 and o.sum().item()==1


def annotation_edge_loss(flow, moving, fixed):
 """Soft Dice of physical-spacing-aware 3D Sobel edges, one foreground class at a time."""
 pred=warp(onehot(moving),flow)[:,1:]; target=onehot(fixed)[:,1:]
 smooth=torch.tensor([1.,2.,1.],device=flow.device,dtype=flow.dtype); deriv=torch.tensor([-1.,0.,1.],device=flow.device,dtype=flow.dtype)
 kernels=[]
 for axis,spacing in enumerate((5.0,1.25,1.25)):
  v=[smooth,smooth,smooth];v[axis]=deriv
  kernels.append(torch.einsum('i,j,k->ijk',*v)/(32.0*spacing))
 kernel=torch.stack(kernels)[:,None]
 def edges(x):
  b,c,d,h,w=x.shape;grad=F.conv3d(x.reshape(b*c,1,d,h,w),kernel,padding=1)
  return (torch.sqrt(grad.square().sum(dim=1)+1e-12)-1e-6).reshape(b,c,d,h,w)
 p=edges(pred);q=edges(target);den=p.sum((2,3,4))+q.sum((2,3,4));valid=den>1e-4
 if not valid.any(): return flow.sum()*0.0
 score=(2*(p*q).sum((2,3,4))+1e-5)/(p.square().sum((2,3,4))+q.square().sum((2,3,4))+1e-5)
 return (1-score)[valid].mean()

