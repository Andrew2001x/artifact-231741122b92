"""Read-only progress observer; reports observed artifacts without advancing gates."""
import argparse
from pathlib import Path
import shutil
import subprocess
import time
from .io import read,save


def status(root):
    root=Path(root)
    stages=[('pipeline/campaign-complete.json','completed'),('test-ready.json','m6_final_evaluation'),
            ('selection.json','m6_paired_retraining'),('budget.json','m5_search_and_candidate_validation'),
            ('student-s0/continuation.json','m3_m4_operator_validation_and_costs'),
            ('student-s0/complete.json','m2_student_quality_evaluation'),
            ('teacher/teacher_t0.json','m2_student_distillation'),
            ('teacher/stopped.json','m1_fixed_90000_teacher_quality_evaluation'),('teacher/status.json','m1_teacher'),
            ('secure/backend-manifest.json','m1_teacher_queued'),
            ('secure/capacity-v5-5/complete.json','m0_capacity_gate_validation')]
    stage=next((label for path,label in stages if (root/path).exists()),'m0_authenticated_five_step_capacity')
    result=dict(status='complete' if stage=='completed' else 'running',stage=stage,
         updated=time.strftime('%FT%T%z'),tmux_session='fdm-cifar10-v1',
         final_results_exist=(root/'report.json').exists(),
         hardened_single_step_pass=(root/'secure/capacity-v5-1/complete.json').exists(),
         hardened_five_step_pass=(root/'secure/capacity-v5-5/complete.json').exists())
    for name in ('teacher','student-s0'):
        path=root/name/'status.json'
        if path.exists():result[name]=read(path)
    queue=root/'pipeline/campaign-status.json'
    if queue.exists():
        result['queue']=read(queue)
        result['queue']['stale']=time.time()-queue.stat().st_mtime>120
    acceptance=root/'teacher/gate-90000/acceptance.json'
    if acceptance.exists():result['teacher_acceptance']=read(acceptance)
    quality=root/'student-s0/gate-50000/quality.json'
    if quality.exists():result['student_quality']=read(quality)
    continuation=root/'student-s0/continuation.json'
    if continuation.exists():result['student_continuation']=read(continuation)
    processes=subprocess.check_output(['ps','-eo','pid,etime,args'],text=True)
    result['processes']=[line.strip() for line in processes.splitlines() if any(name in line for name in
        ('python tools/cipher/cifar10_capacity.py','/capacity-v5-5/benchmark-fdm','tools/cifar10_teacher_continue.sh',
         'tools/cifar10_campaign_resume.sh','-m secure_diff_nas.cifar10_search',
         '-m secure_diff_nas.cifar10_train','-m secure_diff_nas.cifar10_student',
         '-m secure_diff_nas.cifar10_teacher_gate','tools/cipher/cifar10_operator_gate.py',
         'tools/cipher/cifar10_request.py','tools/cipher/build_cifar10.sh',
         'cipher-cifar10-candidates/benchmark-fdm',
         '-m secure_diff_nas.cifar10_campaign','-m secure_diff_nas.joint_fss_train'))]
    if stage!='completed' and not result['processes']:result['status']='idle'
    result['storage_free_GiB']={str(path):round(shutil.disk_usage(path).free/2**30,2) for path in (root,Path('/tmp'),Path('/dev/shm'))}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('results/cifar10_joint_fss_v1'))
    p.add_argument('--watch',action='store_true');a=p.parse_args();previous=None
    while True:
        value=status(a.root);save(a.root/'pipeline/status.json',value)
        if value['stage']!=previous:print(value['updated'],value['stage'],flush=True);previous=value['stage']
        if not a.watch or value['status']=='complete':break
        time.sleep(30)
