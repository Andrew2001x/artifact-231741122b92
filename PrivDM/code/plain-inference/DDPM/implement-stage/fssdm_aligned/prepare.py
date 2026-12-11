"""Prepare isolated baseline runs; never alter the active campaign's bound sources."""
from pathlib import Path
import hashlib
import json
import shutil
import yaml

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'implement-stage/fssdm_aligned'
BASE=ROOT/'results/fssdm_aligned_v1'


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def immutable(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=text:raise ValueError('changed prepared artifact: '+str(path))
    path.write_text(text)


def main():
    source=(ROOT/'secure_diff_nas/fair_ddpm_routes.py').read_text()
    old='''        super().__init__({}, {})
        self.act,self.softmax=official_functions()'''
    new='''        super().__init__({}, {},dynamic=True)
        from aligned_fssdm_ops import silu,softmax
        self.act,self.softmax=silu,softmax

    def norm_gain(self,module,variance):
        from aligned_fssdm_ops import norm_gain
        return norm_gain(variance,module.epsilon)'''
    if source.count(old)!=1:raise ValueError('upstream Official implementation changed')
    immutable(SRC/'overlay/secure_diff_nas/fair_ddpm_routes.py',source.replace(old,new))
    for dataset in ('mnist','cifar10'):
        out=BASE/dataset;out.mkdir(parents=True,exist_ok=True)
        if dataset=='cifar10':
            parent=ROOT/'results/cifar10_joint_fss_v1'
            cfg=yaml.safe_load((parent/'deployment-runtime.yaml').read_text())
            route=parent/'route-check.json';classifier=parent/'classifier.pt'
            cfg.update(formal_retrain_updates=20000,formal_retrain_phases=dict(transition=6000,image=7500,terminal=6500))
        else:
            parent=ROOT/'results'
            cfg=yaml.safe_load((ROOT/'secure_diff_nas/configs/mnist_search.yaml').read_text())
            common=BASE/'shared/mnist'
            cfg.update(dataset='mnist',train_size=60000,test_size=10000,
                       teacher_checkpoint='assets/teacher.msgpack',
                       common_start_checkpoint=str(common/'weights.npz'),
                       split_indices='results/split_indices.npz',
                       teacher_cache_path='results/all_approx/teacher50-states.npz',
                       base_artifact_dir='results',operator_coefficients='results/operator_coefficients.json',
                       profile_manifest='results/profile.json',candidate_space_manifest=str(common/'space.json'),
                       formal_retrain_updates=7100,formal_retrain_phases=dict(transition=3000,image=3500,terminal=600))
            route=common/'route-check.json';classifier=parent/'classifier.pt'
        cfg.update(run_dir=str(out),joint_run_dir=str(out),final_n=50000 if dataset=='cifar10' else 10000,
                   final_seeds=[9341],formal_training_seeds=[3342],q24_reference_evaluation=False,
                   fssdm_route_version='native-aligned-corrected-scale-v1',
                   fssdm_route_overlay=str(SRC/'overlay/secure_diff_nas/fair_ddpm_routes.py'))
        immutable(out/'config.yaml',yaml.safe_dump(cfg,sort_keys=False))
        if not (out/'route-check.json').exists():shutil.copy2(route,out/'route-check.json')
        if digest(route)!=digest(out/'route-check.json'):raise ValueError('route calibration differs')
        if not (out/'classifier.pt').exists():(out/'classifier.pt').symlink_to(classifier.resolve())
        files=[SRC/'runner.py',SRC/'aligned_fssdm_ops.py',SRC/'prepare.py',
               SRC/'overlay/secure_diff_nas/fair_ddpm_routes.py',out/'config.yaml',out/'route-check.json']
        core=json.loads((ROOT/'implement-stage/cifar10-code-manifest.json').read_text())
        for name,sha in core.items():
            if digest(ROOT/name)!=sha:raise ValueError('active campaign source changed: '+name)
        files += [ROOT/name for name in core]
        files += [ROOT/cfg[k] for k in ('common_start_checkpoint','split_indices','profile_manifest','operator_coefficients')]
        cache=ROOT/cfg['teacher_cache_path'];files.append(cache.with_suffix('.json'))
        protocol=dict(dataset=dataset,training_seed=3342,updates=cfg['formal_retrain_updates'],
                      phases=cfg['formal_retrain_phases'],final_n=cfg['final_n'],sampling_seed=9341,
                      label='FSSDM-aligned-v1; old results preserved',
                      preflight_experiment='omitted_by_user',teacher_or_student_training='reuse existing frozen assets',
                      bulk_q24_evaluation=False,secure_request_full_q24_comparison='required',
                      secure_norm_scale='corrected dynamic range scale for both datasets',
                      source_and_inputs={str(p.resolve()):digest(p) for p in files})
        immutable(out/'protocol.json',json.dumps(protocol,indent=2)+'\n')
        print(dataset,out,'prepared',flush=True)


if __name__=='__main__':main()
