"""Teacher trajectories for disjoint architecture-update (pilot) inputs."""
import numpy as np
import jax.numpy as jnp
from .all_approx import PREV, cfg_data, trajectory, indices, write_npz
from .model import Backbone, schedule, noise
from .io import save, sha
from .site_space import OUT


def main():
    cfg=cfg_data(); bb=Backbone(cfg)
    ids,labels=indices(cfg,"pilot")
    times,prev=schedule(50)
    order=[list(prev).index(t) for t in PREV]
    f=trajectory(bb.teacher,bb.alpha,times,prev,True)
    states=[]
    for off in range(0,len(ids),32):
        ii=ids[off:off+32]; start=noise(343,ii)
        final,path=f(bb.weights,start,jnp.asarray(labels[off:off+32],jnp.int32))
        np.testing.assert_array_equal(np.asarray(final),np.asarray(path[-1]))
        states.append(np.asarray(jnp.concatenate((start[None],path[jnp.asarray(order)]))).swapaxes(0,1))
    states=np.concatenate(states)
    with np.load("results/all_approx/controls/native50/pilot.npz") as ref:
        assert np.array_equal(ids,ref["reference_indices"]) and np.array_equal(labels,ref["labels"])
        assert np.array_equal(times,ref["timesteps"]) and int(ref["seed"])==343
        delta=np.abs(np.clip((states[:,-1,:,:,0]+1)*.5,0,1)-ref["images"])
        stats=dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),p99=float(np.quantile(delta,.99)))
        save(OUT/"teacher-replay.json",stats)
        if not np.isfinite(states).all() or stats['mean_abs']>0.0003:
            raise ValueError(f"Same-input historical teacher replay differs: {stats}")
    path=OUT/"arch-teacher.npz"
    tmp=OUT/"arch-teacher.building.npz"
    write_npz(tmp,states=states,ids=ids,labels=labels)
    tmp.replace(path)
    save(OUT/"arch-teacher.json",dict(n=len(ids),file_sha256=sha(path),seed=343,steps=50))
    print("Architecture-update targets ready",len(ids),flush=True)


if __name__=="__main__":
    main()
