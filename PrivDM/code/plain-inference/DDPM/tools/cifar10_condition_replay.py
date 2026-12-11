"""Replay stored conditions and test changing only the class label (development only)."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import jax
import jax.numpy as jnp
import numpy as np
from secure_diff_nas.cli import config
from secure_diff_nas.io import read,save,sha
from secure_diff_nas.model import Backbone


def main():
    cfg=config(ROOT/'secure_diff_nas/configs/cifar10_search.yaml');root=Path(cfg['run_dir'])
    folder=root/'teacher/gate-50000';out=folder/'accuracy-audit';out.mkdir(exist_ok=True)
    checkpoint=root/'teacher/ema-50000.npz'
    cfg.update(teacher_checkpoint=str(checkpoint),teacher_step=50000,release_sha256=sha(checkpoint))
    bb=Backbone(cfg);pack=np.load(folder/'images.npz');alpha=jnp.asarray(bb.alpha)
    times=pack['timesteps'];previous=pack['previous_timesteps']
    np.testing.assert_array_equal(times,np.asarray(cfg['teacher_timesteps']))
    np.testing.assert_array_equal(previous,np.r_[times[1:],0])
    @jax.jit
    def sample(w,x,labels):
        def step(current,tp):
            t,p=tp
            eps=bb.teacher.apply({'params':w},current,jnp.full(labels.shape,t,jnp.int32),labels)
            clean=jnp.clip((current-jnp.sqrt(1-alpha[t])*eps)/jnp.sqrt(alpha[t]),-1.,1.)
            return jnp.sqrt(alpha[p])*clean+jnp.sqrt(1-alpha[p])*eps,None
        value,_=jax.lax.scan(step,x,(jnp.asarray(times),jnp.asarray(previous)))
        return jnp.clip((value+1)*.5,0,1)
    def initial(ids):
        key=jax.random.PRNGKey(int(pack['seed']))
        return jax.vmap(lambda i:jax.random.normal(jax.random.fold_in(key,i),(32,32,3)))(jnp.asarray(ids,jnp.uint32))
    values=[]
    for start in (0,8):
        images=sample(bb.weights,initial(pack['generation_ids'][start:start+8]),jnp.asarray(pack['labels'][start:start+8]))
        values.append(np.asarray(images))
    values=np.concatenate(values);error=np.abs(values-pack['images'][:16])
    if not np.allclose(values,pack['images'][:16],atol=2e-5,rtol=1e-5):
        raise ValueError('stored generation does not replay from its declared labels/noise/checkpoint')
    changed=np.asarray(sample(bb.weights,initial(pack['generation_ids'][:8]),jnp.asarray((pack['labels'][:8]+1)%10)))
    effect=np.abs(changed-values[:8]).mean((1,2,3))
    if not np.all(effect>1e-3):raise ValueError('changing the condition did not alter one or more generated images')
    np.savez_compressed(out/'condition-replay.npz',replayed_images=values,changed_label_images=changed,
                        generation_ids=pack['generation_ids'][:16],labels=pack['labels'][:16])
    result=dict(status='pass',scope='16-image provenance replay and 8 fixed-noise changed-label checks, not a quality score',
         checkpoint_sha256=sha(checkpoint),images_sha256=sha(folder/'images.npz'),
         replayed_images=16,replay_max_pixel_error=float(error.max()),replay_mean_pixel_error=float(error.mean()),
         changed_condition_images=8,changed_condition_pixel_mae=effect.tolist(),official_test_accessed=False)
    save(out/'condition-replay.json',result);print(result,flush=True)


if __name__=='__main__':main()
