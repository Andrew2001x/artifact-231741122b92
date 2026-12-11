"""Clean-FID/KID and independent conditional accuracy for generated RGB archives."""
from pathlib import Path
import numpy as np
from .io import save,sha


def score_archive(cfg,source,split):
    import torch
    from PIL import Image
    from cleanfid import fid
    from .metrics import Cifar10Classifier,torch_images,verify_test_access
    verify_test_access(cfg,split)
    if split=='test':
        from .cifar10_frozen import validate_manifest
        validate_manifest((Path(cfg['run_dir'])/'frozen_manifest.json').resolve())
    source=Path(source);pack=np.load(source)
    images=pack['images'];labels=pack['labels'];ids=pack['generation_ids']
    expected=int(cfg['final_n'] if split=='test' else cfg['selection_holdout'])
    if images.shape!=(expected,32,32,3) or not np.isfinite(images).all() or len(np.unique(ids))!=expected:
        raise ValueError('incomplete or repeated CIFAR generation archive')
    png=source.with_suffix('');png=png.with_name(png.name+'-png');png.mkdir(exist_ok=True)
    for index,image in enumerate(images):
        path=png/f'{index:05d}.png'
        if not path.exists():Image.fromarray(np.rint(image*255).clip(0,255).astype(np.uint8)).save(path)
    options=dict(dataset_name='cifar10',dataset_res=32,dataset_split='train',mode='clean',
                 batch_size=64,num_workers=0,num_gen=expected)
    np.random.seed(int(pack['seed']))
    value=float(fid.compute_fid(str(png),**options))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from .cifar10_metric_reference import prepare
    reference,reference_record=prepare(cfg)
    np.random.seed(int(pack['seed']))
    feature_model=fid.build_feature_extractor('clean',device)
    generated_features=fid.get_folder_features(str(png),feature_model,num_workers=0,
                            batch_size=64,device=device,mode='clean',verbose=True,
                            description='KID generated images: ')
    # Same estimator, argument order, RNG seed and subset defaults as compute_kid.
    kval=float(fid.kernel_distance(reference,generated_features))
    classifier=Cifar10Classifier().to(device).eval()
    classifier_path=Path(cfg['run_dir'])/'classifier.pt'
    classifier.load_state_dict(torch.load(classifier_path,map_location=device))
    predicted=[]
    with torch.no_grad():
        for x in torch_images(images).split(128):predicted.append(classifier(x.to(device)*2-1).argmax(1).cpu().numpy())
    result=dict(n=expected,fid_std=value,kid=kval,class_acc=float(np.mean(np.concatenate(predicted)==labels)),
                metric='Clean-FID/KID cifar10/train/clean',image_quantization='round_uint8',
                classifier_sha256=sha(classifier_path),images_sha256=sha(source),seed=int(pack['seed']),
                kid_reference_sha256=reference_record['features_sha256'],
                kid_reference_origin=reference_record['origin'])
    save(source.with_suffix('.metrics.json'),result)
    return result
