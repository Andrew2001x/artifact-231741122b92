"""Relocatable public entry point. Run from any working directory."""
from pathlib import Path
import argparse, hashlib, json, os, sys, subprocess, shutil, time, re, csv, io
ROOT=Path(__file__).resolve().parent
CORE=ROOT/'code/plain-inference/DDPM'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def job_config(job):
 cfg=json.loads((CORE/job['config']).read_text())
 os.chdir(CORE);sys.path[:0]=[str(CORE),str(CORE/'implement-stage/fssdm_aligned'),str(CORE/'vendor')]
 os.environ['FDM_CONFIG']=str(CORE/job['config'])
 import secure_diff_nas
 secure_diff_nas.__path__.insert(0,str(CORE/'implement-stage/fssdm_aligned/overlay/secure_diff_nas'))
 return cfg
def routes(bb,job):
 import numpy as np
 from secure_diff_nas.fair_ddpm_routes import predictor
 if job['method']=='FSSDM':return predictor(bb,'official')
 from secure_diff_nas.joint_fss_routes import forward_model
 from secure_diff_nas.joint_fss_space import Space,CHOICES
 lines=iter((CORE/job['policy']).read_text().splitlines());assert int(next(lines))==5;rows=[]
 for t in (801,601,401,201,1):
  actual,n=map(int,next(lines).split());assert actual==t;step={}
  for _ in range(n):
   site,a,e,r,g=next(lines).split();step[site]=(a,(e,r),g)
  rows.append(step)
 assert next(lines,None) is None
 space=Space();codes=[np.asarray([[CHOICES[g].index(row[site][g]) for site in sites] for row in rows],np.int32) for g,sites in enumerate(space.sites)]
 space.validate(codes)
 return forward_model(bb,'selected',codes)
def generate(a,job):
 import numpy as np
 cfg=job_config(job)
 import jax,jax.numpy as j
 from secure_diff_nas.model import Backbone,noise
 from secure_diff_nas.all_approx import checkpoint,GRID,PREV
 from secure_diff_nas.joint_fss_train import trajectory
 from secure_diff_nas.datasets import generation_plan
 assert sha(CORE/job['checkpoint'])==job['sha256'],'checkpoint hash differs'
 assert sha(CORE/job['policy'])==job['policy_sha256'],'policy hash differs'
 bb=Backbone(cfg,require_checkpoint=False);w=checkpoint(CORE/job['checkpoint']);predict=routes(bb,job)
 if a.action=='forward-smoke':
  out=np.asarray(jax.jit(predict)(w,noise(a.seed,[0],bb.image_shape),j.array([801]),j.array([0])))
  assert out.shape==(1,*bb.image_shape) and np.isfinite(out).all()
  print(json.dumps(dict(job=a.job,finite=True,shape=list(out.shape),sha256=hashlib.sha256(out.tobytes()).hexdigest(),device=str(jax.devices()))));return
 if a.n%10:raise ValueError('Use a multiple of 10 for balanced class conditions')
 plan=generation_plan(cfg,'test',np.arange(10000,dtype=np.int32),a.n)
 fn=jax.jit(lambda z,y:trajectory(predict,bb)(w,z,y)[:,-1]);values=[]
 for start in range(0,a.n,a.batch):
  ids=plan['generation_ids'][start:start+a.batch];labels=plan['labels'][start:start+a.batch];n=len(ids)
  ids=np.pad(ids,(0,a.batch-n),mode='edge');labels=np.pad(labels,(0,a.batch-n),mode='edge')
  x=np.asarray(fn(noise(a.seed,ids,bb.image_shape),j.asarray(labels)))[:n]
  assert np.isfinite(x).all();values.append(np.clip((x+1)*.5,0,1).astype(np.float32))
  print('generated',start+n,a.n,flush=True)
 out=ROOT/a.output/a.job/f'seed-{a.seed}';out.mkdir(parents=True,exist_ok=True)
 images=np.concatenate(values);images=images[...,0] if job['dataset']=='mnist' else images
 np.savez(out/'images.npz',images=images,**plan,seed=a.seed,timesteps=GRID,previous_timesteps=PREV)
 save(out/'generation.json',dict(job=a.job,n=a.n,seed=a.seed,checkpoint_sha256=job['sha256'],policy_sha256=job['policy_sha256'],images_sha256=sha(out/'images.npz'),training=job['training'],device=str(jax.devices())))
 print(out/'images.npz')
def evaluate(a,job):
 import numpy as np
 cfg=job_config(job)
 import torch
 from secure_diff_nas import metrics
 out=ROOT/a.output/a.job/f'seed-{a.seed}';p=out/'images.npz';pack=np.load(p)
 proof=json.loads((out/'generation.json').read_text());assert sha(p)==proof['images_sha256']
 assert proof['checkpoint_sha256']==job['sha256'] and proof['policy_sha256']==job['policy_sha256']
 cfg['run_dir']='results/fssdm_aligned_v1/'+job['dataset']
 if job['dataset']=='mnist':
  ext=metrics.Extractors(cfg);real,_=metrics.load_dataset(cfg,'test')
  rf,_,_=ext.features(real.astype(np.float32)/255.);gf,pred,_=ext.features(pack['images'])
  result=dict(FID=metrics.frechet(rf,gf),KID=metrics.kid(rf,gf),ACC=float(np.mean(pred==pack['labels']))*100,reference='10000 official MNIST test images, floating images, canonical Inception')
 else:
  from PIL import Image
  from cleanfid import fid,features
  device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  cache=CORE/'cache/inception-2015-12-05.pt';target=Path('/tmp/inception-2015-12-05.pt')
  if not target.exists() or sha(target)!=sha(cache):shutil.copyfile(cache,target)
  png=out/'png';png.mkdir(exist_ok=True)
  for i,x in enumerate(pack['images']):Image.fromarray(np.rint(x*255).clip(0,255).astype(np.uint8)).save(png/f'{i:05d}.png')
  fn=fid.build_feature_extractor('clean',device,use_dataparallel=False)
  gf=fid.get_folder_features(str(png),fn,num_workers=0,batch_size=32,device=device,mode='clean',verbose=False)
  mu,cov=features.get_reference_statistics('cifar10',32,mode='clean',split='train')
  ref=np.load(CORE/'results/cifar10_joint_fss_v1/metric-reference/cifar10-train-clean-features.npy',mmap_mode='r')
  np.random.seed(a.seed);kid=float(fid.kernel_distance(ref,gf))
  cls=metrics.Cifar10Classifier().to(device).eval();cls.load_state_dict(torch.load(CORE/'results/fssdm_aligned_v1/cifar10/classifier.pt',map_location=device))
  pred=[]
  with torch.inference_mode():
   for x in metrics.torch_images(pack['images']).split(128):pred.extend(cls(x.to(device)*2-1).argmax(1).cpu().numpy())
  result=dict(FID=float(fid.frechet_distance(mu,cov,gf.mean(0),np.cov(gf,rowvar=False))),KID=kid,ACC=float(np.mean(np.asarray(pred)==pack['labels']))*100,reference='50000 canonical CIFAR10 train images; Clean-FID, uint8 images')
 save(out/'quality.json',dict(n=len(pack['images']),seed=a.seed,images_sha256=sha(p),**result));print(json.dumps(result))
def build(a,job):
 name='MNIST' if job['dataset']=='mnist' else 'CIFAR10'
 flags=[]
 for var,cm in [('CC','C'),('CXX','CXX')]:
  if os.environ.get(var):flags.append('-DCMAKE_'+cm+'_COMPILER='+os.environ[var])
 subprocess.run(['cmake','-S',str(ROOT/'code/cipher-inference'/name),'-B',str(ROOT/'build'/name),'-DCMAKE_BUILD_TYPE=Release',*flags],check=True)
 subprocess.run(['cmake','--build',str(ROOT/'build'/name),'--target','benchmark-fdm','-j',str(a.jobs)],check=True)
def secure(a,job):
 import numpy as np
 if 'SHARK_PUBLIC_ALPHA' in os.environ:raise RuntimeError('Unset SHARK_PUBLIC_ALPHA: it discloses the MAC key')
 folder=ROOT/a.output/a.job/('micro-'+str(time.time_ns()) if a.action=='secure-smoke' else 'request-'+str(time.time_ns()))
 folder.mkdir(parents=True,exist_ok=False)
 binary=ROOT/'build'/('MNIST' if job['dataset']=='mnist' else 'CIFAR10')/'benchmark-fdm'
 if a.action=='secure-smoke':
  words=np.arange(1,5,dtype=np.int64)*(1<<24);words.astype('<i8').tofile(folder/'input.i64');expected=words
  flags=['--op','calibrate','--variant','product','--h','1','--w','4','--c','1']
 else:
  assert sha(CORE/job['checkpoint'])==job['sha256']
  for p in (ROOT/job['fixture']).iterdir():
   if p.is_file():shutil.copyfile(p,folder/p.name)
  expected=np.fromfile(folder/'expected.i64',dtype='<i8')
  # Pure NumPy export preserves the verified fixed-point tensor layout.
  sys.path.insert(0,str(CORE));from secure_diff_nas.operators import Arithmetic
  enc=Arithmetic(fixed=True).encode;(folder/'weights').mkdir();index=[]
  with np.load(CORE/job['checkpoint']) as pack:
   for i,key in enumerate(sorted(pack.files)):
    x=pack[key];v=enc(x)
    if v.ndim==4:v=v.transpose(3,0,1,2)
    name=f'tensor-{i:03d}.i64';v.astype('<i8').tofile(folder/'weights'/name)
    index.append(' '.join(map(str,(key,name,x.ndim,*x.shape))))
  (folder/'weights/index.txt').write_text('\n'.join(index)+'\n')
  flags=['--matched',('FairDDPM-' if job['dataset']=='mnist' else 'Cifar10-')+job['method']]
 env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OMP_DYNAMIC='FALSE',OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT='0',SHARK_KEYBUF_IO_MB='32')
 handles=[];procs=[]
 def spawn(role):
  f=(folder/['server.log','client.log','dealer.log'][role]).open('w');handles.append(f)
  return subprocess.Popen([str(binary),str(role),*(['127.0.0.1',str(a.port)] if role!=2 else []),*flags],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT)
 try:
  start=time.monotonic();dealer=spawn(2);procs.append(dealer)
  if dealer.wait()!=0:raise RuntimeError('Dealer failed; see dealer.log')
  offline=time.monotonic()-start;logical=sum((folder/n).stat().st_size for n in ['server.dat','client.dat'])
  server=spawn(0);procs.append(server);time.sleep(.3);client=spawn(1);procs.append(client)
  while client.poll() is None:
   if server.poll() is not None and server.returncode!=0:raise RuntimeError('Server failed; see server.log')
   time.sleep(.2)
  if client.returncode!=0 or server.wait(timeout=60)!=0:raise RuntimeError('Online roles failed; inspect logs')
  actual=np.fromfile(folder/'output.i64',dtype='<i8');assert np.array_equal(actual,expected),'Q24 output differs from reference'
  text=(folder/'client.log').read_text();m=re.search(r'FDM_MEASURE (?:request|operator) wall_ms=([\d.]+) key_ms=(\d+) tx=(\d+) rx=(\d+)',text)
  result=dict(status='pass',exact_q24=True,offline_s=offline,logical_key_B=logical,checkpoint_sha256=job['sha256'],policy_sha256=job['policy_sha256'],threads_per_role=a.threads)
  if m:result.update(online_client_excluding_keyread_s=(float(m[1])-int(m[2]))/1000,online_client_tx_rx_B=int(m[3])+int(m[4]))
  header=[s.split('] ',1)[1] for s in text.splitlines() if s.startswith('[FDM_FUNCTION_HEADER]')]
  body=[s.split('] ',1)[1] for s in text.splitlines() if s.startswith('[FDM_FUNCTION] ')]
  if header:(folder/'function-costs.csv').write_text('\n'.join([header[0],*body])+'\n')
  save(folder/'complete.json',result);print(json.dumps(result));print('Retained fresh request directory:',folder)
 finally:
  for p in procs:
   if p.poll() is None:p.terminate()
  for p in procs:
   try:p.wait(timeout=5)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  for f in handles:f.close()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['list','verify','generate','forward-smoke','evaluate','build','secure','secure-smoke'])
 p.add_argument('--job',default='mnist-PrivDM');p.add_argument('--n',type=int,default=10000);p.add_argument('--seed',type=int,default=9341);p.add_argument('--batch',type=int,default=16)
 p.add_argument('--output',default='outputs');p.add_argument('--jobs',type=int,default=8);p.add_argument('--threads',type=int,default=32);p.add_argument('--port',type=int,default=47129)
 a=p.parse_args();jobs=json.loads((ROOT/'models.json').read_text())['jobs'];job=jobs[a.job]
 if a.action=='list':print(json.dumps(jobs,indent=2));return
 if a.action=='verify':
  manifest=json.loads((ROOT/'ASSETS_MANIFEST.json').read_text());bad=[]
  for rel,item in manifest['files'].items():
   path=ROOT/rel
   if not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:bad.append(rel)
  if bad:raise RuntimeError('Missing or changed assets: '+str(bad))
  print('PASS:',len(manifest['files']),'asset hashes');return
 if a.action in ['generate','forward-smoke']:generate(a,job)
 elif a.action=='evaluate':evaluate(a,job)
 elif a.action=='build':build(a,job)
 else:secure(a,job)
if __name__=='__main__':main()
