"""Recompute conditional accuracy with a separately mapped torchvision classifier."""
import argparse
import json
import os
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torchvision.models import resnet18
from secure_diff_nas.cli import config
from secure_diff_nas.io import read,save,sha
from secure_diff_nas.metrics import Cifar10Classifier


def torchvision_model(state):
    model=resnet18(weights=None,num_classes=10)
    model.conv1=torch.nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
    model.maxpool=torch.nn.Identity()
    mapped={}
    for key,value in state.items():
        if key.startswith('stem.0.'):dest='conv1.'+key[len('stem.0.'):]
        elif key.startswith('stem.1.'):dest='bn1.'+key[len('stem.1.'):]
        elif key.startswith('head.'):dest='fc.'+key[len('head.'):]
        elif key.startswith('blocks.'):
            _,index,kind,slot,*tail=key.split('.')
            member={'body':{'0':'conv1','1':'bn1','3':'conv2','4':'bn2'},
                    'skip':{'0':'downsample.0','1':'downsample.1'}}[kind][slot]
            dest=f'layer{int(index)//2+1}.{int(index)%2}.{member}.'+'.'.join(tail)
        else:raise ValueError(key)
        if dest in mapped:raise ValueError('state mapping collision')
        mapped[dest]=value
    model.load_state_dict(mapped,strict=True)
    return model


@torch.inference_mode()
def classify(model,images,device,batch=128):
    outputs=[]
    for off in range(0,len(images),batch):
        value=model(images[off:off+batch].to(device))
        if not torch.isfinite(value).all():raise ValueError('nonfinite classifier logits')
        outputs.append(value.cpu().numpy())
    return np.concatenate(outputs)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('secure_diff_nas/configs/cifar10_search.yaml'))
    p.add_argument('--step',type=int,default=50000);a=p.parse_args();cfg=config(a.config)
    root=Path(cfg['run_dir']);folder=root/'teacher'/f'gate-{a.step}';out=folder/'accuracy-audit';out.mkdir(exist_ok=True)
    archive=folder/'images.npz';quality=read(folder/'quality.json');meta=read(root/'classifier.json')
    if quality['images_sha256']!=sha(archive) or meta['sha256']!=sha(root/'classifier.pt'):
        raise ValueError('image/classifier provenance hash mismatch')
    pack=np.load(archive);images=pack['images'];labels=pack['labels'];ids=pack['generation_ids']
    assert images.shape==(10000,32,32,3) and labels.shape==(10000,) and images.dtype==np.float32
    assert np.isfinite(images).all() and images.min()>=0 and images.max()<=1
    assert len(np.unique(ids))==10000 and np.array_equal(labels,np.arange(10000)%10)
    assert np.array_equal(np.bincount(labels,minlength=10),np.full(10,1000))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    state=torch.load(root/'classifier.pt',map_location='cpu')
    original=Cifar10Classifier().eval().to(device);original.load_state_dict(state,strict=True)
    independent=torchvision_model(state).eval().to(device)
    # Build NCHW directly rather than calling the production tensor helper.
    tensor=torch.from_numpy(np.ascontiguousarray(images.transpose(0,3,1,2))).float()*2-1
    logits=classify(original,tensor,device);prediction=logits.argmax(1)
    check=classify(independent,tensor,device);prediction_alt=check.argmax(1)
    np.testing.assert_array_equal(prediction,prediction_alt)
    np.testing.assert_allclose(logits,check,rtol=5e-4,atol=5e-5)
    np.testing.assert_array_equal(classify(original,tensor[:512],device,batch=37).argmax(1),prediction[:512])
    correct=int(np.sum(prediction==labels));accuracy=correct/len(labels)
    if abs(accuracy-quality['class_accuracy'])>1e-12:raise ValueError('stored accuracy is not reproducible')
    print('generated',correct,'/',len(labels),accuracy,flush=True)
    quantized=np.rint(images*255).clip(0,255).astype(np.uint8)
    qt=torch.from_numpy(np.ascontiguousarray(quantized.transpose(0,3,1,2))).float()/255*2-1
    prediction_png=classify(independent,qt,device).argmax(1)
    rng=np.random.default_rng(736391);shuffled_labels=rng.permutation(labels)
    matrix=np.zeros((10,10),np.int64);np.add.at(matrix,(labels,prediction),1)
    assert matrix.sum()==10000 and np.array_equal(matrix.sum(1),np.full(10,1000))
    # Decode raw CIFAR batches independently in native CHW order.
    data_root=Path(cfg['dataset_root']);raw=[];raw_labels=[]
    for index in range(1,6):
        with (data_root/f'data_batch_{index}').open('rb') as handle:batch=pickle.load(handle,encoding='bytes')
        raw.append(np.asarray(batch[b'data'],np.uint8));raw_labels.extend(batch[b'labels'])
    raw=np.concatenate(raw).reshape(-1,3,32,32);raw_labels=np.asarray(raw_labels,np.int64)
    with np.load(root/'classifier_indices.npz') as part:
        train=part['train'];pilot=part['holdout']
    with np.load(cfg['split_indices']) as part:
        expected_train=part['classifier_train'];expected_pilot=part['pilot'];calibration=part['calibration']
    np.testing.assert_array_equal(np.sort(train),np.sort(expected_train));np.testing.assert_array_equal(pilot,expected_pilot)
    assert not np.intersect1d(train,pilot).size and not np.intersect1d(train,calibration).size
    assert not np.intersect1d(pilot,calibration).size
    real_metrics={}
    for name,index in [('pilot_selected_holdout',pilot),('calibration_not_used_for_classifier_selection',calibration)]:
        value=torch.from_numpy(raw[index].copy()).float()/255*2-1
        pred=classify(independent,value,device).argmax(1)
        real_metrics[name]=dict(n=len(index),correct=int(np.sum(pred==raw_labels[index])),accuracy=float(np.mean(pred==raw_labels[index])))
        print(name,real_metrics[name],flush=True)
    selected=[row['holdout_acc'] for row in meta['epochs'] if row['epoch']==meta['selected_epoch']][0]
    assert abs(real_metrics['pilot_selected_holdout']['accuracy']-selected)<1e-7
    np.savez_compressed(out/'predictions.npz',generation_ids=ids,labels=labels,prediction=prediction,
                        independent_prediction=prediction_alt,png_prediction=prediction_png,
                        shuffled_labels=shuffled_labels,logits=logits,confusion_counts=matrix)
    with (data_root/'batches.meta').open('rb') as handle:class_names=pickle.load(handle,encoding='bytes')[b'label_names']
    result=dict(status='pass',evaluation_type='classifier-based conditional-consistency proxy',
        definition='fraction of generated images whose predicted class matches the supplied generation condition',
        n=10000,correct=correct,accuracy=accuracy,stored_accuracy=quality['class_accuracy'],
        independent_torchvision_accuracy=float(np.mean(prediction_alt==labels)),
        max_logit_difference=float(np.abs(logits-check).max()),batch_size_prediction_mismatches=0,
        shuffled_label_accuracy=float(np.mean(prediction==shuffled_labels)),constant_class_baseline=.1,
        png_quantized_accuracy=float(np.mean(prediction_png==labels)),
        png_prediction_changes=int(np.sum(prediction_png!=prediction)),
        class_names=[name.decode() if isinstance(name,bytes) else name for name in class_names],
        class_counts=np.bincount(labels,minlength=10).tolist(),per_class_correct=matrix.diagonal().tolist(),
        per_class_accuracy=(matrix.diagonal()/matrix.sum(1)).tolist(),confusion_counts=matrix.tolist(),
        real_data_classifier_metrics=real_metrics,training_images=len(train),selection_images=len(pilot),
        official_test_accessed=False,images_sha256=sha(archive),classifier_sha256=sha(root/'classifier.pt'),
        predictions_sha256=sha(out/'predictions.npz'))
    save(out/'recompute.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
