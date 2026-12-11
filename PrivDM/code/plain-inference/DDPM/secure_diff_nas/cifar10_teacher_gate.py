"""Pre-registered teacher quality gate; only train/pilot data are accessed."""
import argparse
from pathlib import Path
import numpy as np
from .cli import config
from .io import read,save,sha


def validate_labels(labels,count):
    labels=np.asarray(labels)
    if labels.shape!=(count,) or labels.dtype.kind not in 'iu' or np.any((labels<0)|(labels>=10)):
        raise ValueError('teacher labels must be a one-dimensional integer class vector')
    if count%10 or not np.array_equal(np.bincount(labels,minlength=10),np.full(10,count//10)):
        raise ValueError('teacher evaluation requires balanced class conditions')
    return labels


def teacher_policy(cfg):
    return dict(version='fixed-teacher-checkpoint-v1',
                updates=int(cfg.get('teacher_freeze_step',cfg['teacher_step'])),
                max_fid=float(cfg.get('teacher_fid_max',25.)),
                min_accuracy=float(cfg.get('teacher_accuracy_min',.60)),auto_extend=False)


def teacher_passes(cfg,step,fid,accuracy):
    policy=teacher_policy(cfg)
    return (step==policy['updates'] and np.isfinite([fid,accuracy]).all()
            and fid<=policy['max_fid'] and accuracy>=policy['min_accuracy'])


def freeze_teacher(cfg,step):
    root=Path(cfg['run_dir']);policy=teacher_policy(cfg)
    if step!=policy['updates']:raise ValueError('only the configured fixed teacher checkpoint can be frozen')
    checkpoint=root/'teacher'/f'ema-{step}.npz';folder=checkpoint.parent/f'gate-{step}'
    meta=read(checkpoint.with_suffix('.json'));quality=read(folder/'quality.json')
    digest=sha(checkpoint)
    if meta['updates']!=step or meta['checkpoint_sha256']!=digest or quality['checkpoint_sha256']!=digest:
        raise ValueError('teacher checkpoint/quality binding mismatch')
    if quality['step']!=step or quality['images_sha256']!=sha(folder/'images.npz'):
        raise ValueError('teacher quality refers to another generation archive')
    classifier_digest=sha(root/'classifier.pt')
    if quality['classifier_sha256']!=classifier_digest or read(root/'classifier.json')['sha256']!=classifier_digest:
        raise ValueError('teacher accuracy classifier binding mismatch')
    with np.load(folder/'images.npz') as pack:
        if 'checkpoint_sha256' not in pack.files or str(pack['checkpoint_sha256'])!=digest:
            raise ValueError('fixed teacher requires a checkpoint-bound generation archive')
        images=pack['images']
        if images.shape!=(10000,32,32,3) or not np.isfinite(images).all() or images.min()<0 or images.max()>1:
            raise ValueError('fixed teacher generation archive violates the RGB image contract')
        labels=validate_labels(pack['labels'],10000)
        if len(np.unique(pack['generation_ids']))!=10000:raise ValueError('teacher generation IDs repeat')
        np.testing.assert_array_equal(pack['timesteps'],cfg['teacher_timesteps'])
        np.testing.assert_array_equal(pack['previous_timesteps'],np.r_[cfg['teacher_timesteps'][1:],0])
    predictions_path=folder/'classification-predictions.npz'
    if quality['classification_predictions_sha256']!=sha(predictions_path):raise ValueError('teacher predictions changed')
    with np.load(predictions_path) as pack:
        np.testing.assert_array_equal(pack['labels'],labels)
        predictions=pack['predictions']
        if predictions.shape!=labels.shape:raise ValueError('teacher prediction shape mismatch')
        correct=int(np.sum(predictions==labels))
    if quality['evaluated_images']!=10000 or quality['class_correct']!=correct or quality['class_accuracy']!=correct/10000:
        raise ValueError('teacher accuracy numerator/denominator mismatch')
    passed=bool(teacher_passes(cfg,step,quality['clean_fid_10k'],quality['class_accuracy']))
    acceptance=dict(passed=passed,policy=policy,checkpoint_sha256=digest,
                    quality_sha256=sha(folder/'quality.json'),official_test_used=False)
    save(folder/'acceptance.json',acceptance)
    if not passed:raise RuntimeError('fixed 90k teacher did not meet the unchanged quality thresholds; automatic training extension is disabled')
    entry=dict(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=digest,updates=step,
               quality=str((folder/'quality.json').resolve()),quality_sha256=sha(folder/'quality.json'),
               acceptance_sha256=sha(folder/'acceptance.json'),acceptance_policy=policy)
    destination=root/'teacher/teacher_t0.json'
    if destination.exists() and read(destination)!=entry:raise ValueError('frozen common teacher cannot change')
    save(destination,entry);print('fixed teacher frozen',entry,flush=True)
    return entry


def sample(cfg,step,student=False):
    import yaml
    from .model import Backbone
    from .all_approx import generate
    path=(Path(cfg['run_dir'])/'student-s0/weights.npz' if student else
          Path(cfg['run_dir'])/'teacher'/f'ema-{step}.npz')
    if not path.exists(): raise FileNotFoundError(path)
    cfg=dict(cfg,teacher_checkpoint=str(path),release_sha256=sha(path),teacher_step=step)
    bb=Backbone(cfg)
    folder=path.parent/f'gate-{step}';folder.mkdir(exist_ok=True)
    dest=folder/'images.npz'
    if not dest.exists():
        ids=np.arange(10000,dtype=np.uint32)+100_000_000
        labels=(np.arange(10000)%10).astype(np.int32)
        generate(bb.teacher,bb.weights,bb.alpha,ids,labels,7341,dest,steps=5 if student else 50,batch=8,
                 image_shape=bb.image_shape,reference_indices=np.empty(0,np.int32),checkpoint_sha256=sha(path))
    with np.load(dest) as pack:
        if 'checkpoint_sha256' not in pack.files:
            raise ValueError('legacy teacher archive lacks checkpoint binding; retain it and regenerate into a fresh evaluation directory')
        if str(pack['checkpoint_sha256'])!=sha(path):raise ValueError('teacher archive belongs to another checkpoint')
    return dest


def continue_student(cfg,step):
    """Record the user's measurement-only S0 policy without rewriting old metrics."""
    root=Path(cfg['run_dir']);folder=root/'student-s0';checkpoint=folder/'weights.npz'
    complete=read(folder/'complete.json');quality_path=folder/f'gate-{step}'/'quality.json'
    quality=read(quality_path);digest=sha(checkpoint)
    teacher=read(root/'teacher/teacher_t0.json')
    if complete['updates']!=step or quality['step']!=step:
        raise ValueError('student update count differs from the requested checkpoint')
    if complete['checkpoint_sha256']!=digest or quality['checkpoint_sha256']!=digest:
        raise ValueError('student checkpoint/quality binding mismatch')
    if complete['teacher_sha256']!=teacher['checkpoint_sha256']:
        raise ValueError('student belongs to another frozen teacher')
    values=[quality['clean_fid_10k'],quality['class_accuracy']]
    if not np.isfinite(values).all() or values[0]<0 or not 0<=values[1]<=1:
        raise ValueError('student quality measurements must be finite and valid')
    gate=quality_path.parent
    if quality['images_sha256']!=sha(gate/'images.npz'):
        raise ValueError('student generation archive changed')
    if quality['classification_predictions_sha256']!=sha(gate/'classification-predictions.npz'):
        raise ValueError('student classification predictions changed')
    if quality['classifier_sha256']!=sha(root/'classifier.pt'):
        raise ValueError('student evaluation classifier changed')
    with np.load(gate/'images.npz') as pack:
        if str(pack['checkpoint_sha256'])!=digest:
            raise ValueError('student generation archive belongs to another checkpoint')
        validate_labels(pack['labels'],10000)
        if pack['images'].shape!=(10000,32,32,3) or not np.isfinite(pack['images']).all():
            raise ValueError('student generation archive violates the RGB image contract')
        np.testing.assert_array_equal(pack['timesteps'],cfg['student_timesteps'])
    decision=dict(policy='student-quality-measurement-only-v1',
        authorization='explicit user instruction on 2026-12-02: remove the S0 quality threshold and continue',
        quality_thresholds_enforced=False,continuation_allowed=True,
        checkpoint_sha256=digest,quality_sha256=sha(quality_path),
        historical_quality_passed=quality.get('passed'),
        clean_fid_10k=float(values[0]),class_accuracy=float(values[1]),
        official_test_accessed=False)
    save(folder/'continuation.json',decision)
    print('student quality recorded; threshold does not block continuation',decision,flush=True)
    return decision


def score(cfg,step,student=False):
    import torch
    from PIL import Image
    from cleanfid import fid
    from .metrics import Cifar10Classifier,torch_images
    folder=Path(cfg['run_dir'])/('student-s0' if student else 'teacher')/f'gate-{step}'
    pack=np.load(folder/'images.npz')
    image_dir=folder/'png';image_dir.mkdir(exist_ok=True)
    images=pack['images']
    if images.shape!=(10000,32,32,3) or not np.isfinite(images).all(): raise ValueError('teacher gate image contract')
    labels=validate_labels(pack['labels'],len(images))
    if images.min()<0 or images.max()>1:raise ValueError('teacher image range must be [0,1]')
    checkpoint_path=folder.parent/('weights.npz' if student else f'ema-{step}.npz')
    if 'checkpoint_sha256' in pack.files and str(pack['checkpoint_sha256'])!=sha(checkpoint_path):
        raise ValueError('teacher archive checkpoint changed')
    if 'checkpoint_sha256' not in pack.files and (student or step>=teacher_policy(cfg)['updates']):
        raise ValueError('formal teacher/student gates require checkpoint-bound generation archives')
    for i,image in enumerate(images):
        png_path=image_dir/f'{i:05d}.png'
        if not png_path.exists(): Image.fromarray(np.rint(image*255).clip(0,255).astype(np.uint8)).save(png_path)
    value=float(fid.compute_fid(str(image_dir),dataset_name='cifar10',dataset_res=32,dataset_split='train',mode='clean',batch_size=64,num_workers=0))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classifier=Cifar10Classifier().to(device).eval()
    classifier_path=Path(cfg['run_dir'])/'classifier.pt';classifier_digest=sha(classifier_path)
    if read(classifier_path.with_suffix('.json'))['sha256']!=classifier_digest:
        raise ValueError('evaluation classifier differs from its frozen training metadata')
    classifier.load_state_dict(torch.load(classifier_path,map_location=device))
    guesses=[]
    with torch.no_grad():
        for x in torch_images(images).split(128): guesses.append(classifier(x.to(device)*2-1).argmax(1).cpu().numpy())
    predictions=np.concatenate(guesses)
    if predictions.shape!=labels.shape:raise ValueError('classifier prediction/label shape mismatch')
    correct=int(np.sum(predictions==labels));accuracy=correct/len(labels)
    np.savez_compressed(folder/'classification-predictions.npz',labels=labels,predictions=predictions,
                        generation_ids=pack['generation_ids'],classifier_sha256=classifier_digest)
    passed=bool(teacher_passes(cfg,step,value,accuracy))
    trend=None
    if student:
        passed=None
    result=dict(step=step,clean_fid_10k=value,class_accuracy=accuracy,
                class_correct=correct,evaluated_images=len(labels),classifier_sha256=classifier_digest,
                accuracy_definition='classifier prediction matches the supplied generation condition',
                generation_checkpoint_bound='checkpoint_sha256' in pack.files,
                acceptance_policy=teacher_policy(cfg) if not student else 'student_quality_measurement_only',
                classification_predictions_sha256=sha(folder/'classification-predictions.npz'),
                passed=passed,official_test_accessed=False,
                checkpoint_sha256=sha(checkpoint_path),images_sha256=sha(folder/'images.npz'),trend=trend)
    save(folder/'quality.json',result)
    print(result,flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['sample','score','freeze','continue-student'])
    p.add_argument('--step',type=int,required=True)
    p.add_argument('--student',action='store_true')
    p.add_argument('--config',type=Path,default=Path('secure_diff_nas/configs/cifar10_search.yaml'))
    a=p.parse_args();cfg=config(a.config)
    if a.action=='continue-student':
        if not a.student:raise ValueError('continue-student requires --student')
        continue_student(cfg,a.step)
    elif a.action=='freeze':
        if a.student:raise ValueError('freeze selects the common teacher, not a student')
        freeze_teacher(cfg,a.step)
    else:(sample if a.action=='sample' else score)(cfg,a.step,a.student)


if __name__=='__main__':main()
