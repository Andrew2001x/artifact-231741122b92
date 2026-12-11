"""Exercise upgraded scoring in an isolated directory, preserving original evidence."""
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from secure_diff_nas.cli import config
from secure_diff_nas.io import read,sha
from secure_diff_nas.cifar10_teacher_gate import score


def main():
    cfg=config(ROOT/'secure_diff_nas/configs/cifar10_search.yaml');root=Path(cfg['run_dir']).resolve()
    original=root/'teacher/gate-50000';out=original/'accuracy-audit'
    prior=read(original/'quality.json');prior_sha=sha(original/'quality.json')
    with tempfile.TemporaryDirectory(prefix='isolated-score-',dir=out) as temporary:
        base=Path(temporary);folder=base/'teacher/gate-50000';folder.mkdir(parents=True)
        for name in ('classifier.pt','classifier.json'):(base/name).symlink_to(root/name)
        (base/'teacher/ema-50000.npz').symlink_to(root/'teacher/ema-50000.npz')
        (folder/'images.npz').symlink_to(original/'images.npz')
        (folder/'png').symlink_to(original/'png',target_is_directory=True)
        result=score(dict(cfg,run_dir=str(base)),50000)
        assert result['class_accuracy']==prior['class_accuracy']==.8229
        assert result['class_correct']==8229 and result['evaluated_images']==10000
        assert result['classifier_sha256']==sha(root/'classifier.pt')
        assert result['checkpoint_sha256']==sha(root/'teacher/ema-50000.npz')
        assert result['generation_checkpoint_bound'] is False
        assert abs(result['clean_fid_10k']-prior['clean_fid_10k'])<1e-5
        shutil.copyfile(folder/'quality.json',out/'guarded-score.json')
        shutil.copyfile(folder/'classification-predictions.npz',out/'guarded-score-predictions.npz')
    assert sha(original/'quality.json')==prior_sha
    print('isolated upgraded scoring passed; original quality record unchanged',flush=True)


if __name__=='__main__':main()
