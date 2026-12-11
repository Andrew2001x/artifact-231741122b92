"""Public experiment entry points. Run compute jobs inside a server tmux pane."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import yaml


def config(path):
    data=yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in data: return {**config(path.parent/data.pop("extends")),**data}
    return data


def main():
    commands=("operators","profile","search-global","search-layer","search-architecture","evaluate","report","export")
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=commands)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args();cfg=config(a.config);root=Path(cfg["run_dir"])
    stage={"operators":"P2","search-global":"P3","search-layer":"P4","search-architecture":"P5","evaluate":"P6"}.get(a.action)
    if a.dry_run:
        print(json.dumps({"action":a.action,"stage":stage,"budget":{k:cfg[k] for k in ("smoke","pilot","validation","global_budget","layer_budget","architecture_budget","final_n","final_seeds")},
                          "checkpoint_sha256":cfg["release_sha256"],"assets":cfg["asset_dir"],"config":str(a.config),
                          "frozen_manifest":cfg.get("frozen_manifest"),"tmux":bool(os.environ.get("TMUX"))},indent=2));return
    from .io import read
    if a.action=="evaluate":
        manifest=cfg.get("frozen_manifest")
        if not manifest or Path(manifest).resolve()!=(root/"frozen_manifest.json").resolve() or read(manifest)["kind"]!="validation_frozen_before_test":
            raise ValueError("evaluate requires an explicit frozen manifest in the supplied configuration")
    marker=root/str(stage)/"stage_status.json"
    stage_done=stage and marker.exists() and read(marker)["status"] in ("complete","no_feasible_candidate")
    needs_freeze=a.action=="search-architecture" and stage_done and not (root/"frozen_manifest.json").exists()
    if a.resume and stage_done and not needs_freeze:
        print(marker);return
    if a.action not in ("report","export") and not os.environ.get("TMUX"):
        tmux=str(Path("bin/tmux").resolve()) if Path("bin/tmux").exists() else shutil.which("tmux")
        if not tmux: raise RuntimeError("remote tmux executable required")
        name="fdm-"+a.action
        if subprocess.run([tmux,"has-session","-t","="+name],capture_output=True).returncode==0:
            print("active tmux session",name);return
        cmd=shlex.join([sys.executable,"-m","secure_diff_nas.cli",*sys.argv[1:]])
        subprocess.run([tmux,"new-session","-d","-s",name,"-c",str(Path.cwd()),cmd],check=True)
        print("started tmux session",name);return
    if a.action in ("operators","profile"):
        from . import p2
        (p2.run if a.action=="operators" else p2.profile)(cfg)
    elif a.action in ("report","export"):
        from . import report
        print((report.render if a.action=="report" else report.export)(cfg))
    else:
        files={"search-global":["global_tmux","pilot_metrics","global_validation"],"search-layer":["layer_tmux"],
               "search-architecture":["architecture_tmux","freeze_tmux"],"evaluate":["final_tmux"]}[a.action]
        if needs_freeze and a.resume: files=["freeze_tmux"]
        env={**os.environ,"FDM_CONFIG":str(a.config.resolve()),"FDM_RUN_DIR":str(root.resolve())}
        for name in files: subprocess.run(["bash",f"tools/{name}.sh"],check=True,env=env)


if __name__=="__main__": main()
