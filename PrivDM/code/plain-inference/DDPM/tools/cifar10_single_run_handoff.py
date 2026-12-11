"""Retire the old repeated-request controller after its first validated request."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--controller-pgid',type=int,required=True)
    parser.add_argument('--request-pid',type=int,required=True)
    parser.add_argument('--first-work',type=Path,required=True)
    args=parser.parse_args()
    root=Path('.');out=root/'results/cifar10_joint_fss_v1'
    status=out/'pipeline/single-run-handoff.json'
    def record(**values):
        values.update(updated=time.strftime('%FT%T%z'))
        temp=status.with_suffix('.tmp');temp.write_text(json.dumps(values,indent=2)+'\n');temp.replace(status)
    def identity():
        path=Path(f'/proc/{args.request_pid}/cmdline')
        if not path.exists():return False
        command=path.read_bytes().replace(b'\0',b' ').decode()
        if 'tools/cipher/cifar10_request.py' not in command or 'cost-anchor-fssdm.json' not in command:
            raise RuntimeError('request PID identity changed')
        if os.getpgid(args.request_pid)!=args.controller_pgid:
            raise RuntimeError('request process group changed')
        return True
    record(status='waiting_for_first_validated_request',first_work=str(args.first_work),
           reason='user removed repeated stability measurements; current request is preserved')
    while not (args.first_work/'cost.json').exists():
        if not identity():break
        time.sleep(.25)
    if (args.first_work/'cost.json').exists():
        cost=json.loads((args.first_work/'cost.json').read_text())
        assert cost['rep']==0 and cost['request']['q24_full_output_equal'] is True
        if identity():
            # Stop the driver before it can start another expensive request.
            os.kill(args.request_pid,signal.SIGSTOP)
            os.killpg(args.controller_pgid,signal.SIGTERM)
            try:os.kill(args.request_pid,signal.SIGCONT)
            except ProcessLookupError:pass
        record(status='first_request_preserved_old_controller_retired',first_work=str(args.first_work))
    else:
        record(status='old_controller_exited_recovery_required',first_work=str(args.first_work))
    tmux=str(root/'bin/tmux');pane='fdm-cifar10-v1:7.1'
    for _ in range(40):
        dead=subprocess.check_output([tmux,'display-message','-p','-t',pane,'#{pane_dead}'],text=True).strip()
        if dead=='1':break
        time.sleep(.25)
    if dead!='1':raise RuntimeError('old continuation pane did not exit; no duplicate controller launched')
    subprocess.run([tmux,'respawn-pane','-t',pane,'bash '+str(root/'tools/cifar10_teacher_continue.sh')],check=True)
    record(status='single_run_pipeline_resumed',first_work=str(args.first_work))


if __name__=='__main__':main()
