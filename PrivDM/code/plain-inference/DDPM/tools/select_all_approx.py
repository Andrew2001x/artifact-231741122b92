"""Time the validation-best checkpoint of each eligible graph and seal the winner."""
import os
from pathlib import Path
import subprocess
import sys
import time

from secure_diff_nas.all_approx import MODELS, ROOT, group_path
from secure_diff_nas.io import read, save


def main():
    if not os.environ.get("TMUX"):
        raise RuntimeError("start inside the experiment tmux session")
    base = read(ROOT / "controls/native5/validation.metrics.json")
    image_models = {"shallow", "slim", "tiny", "pow_pruned"}
    qualified = []
    measured = []
    for name in MODELS:
        stages = ["u3000"]
        if name in image_models:
            stages.extend(f"image3000-{i}" for i in (500, 1500, 3500))
        else:
            stages += ["u400", "u1200"]
        options = []
        for stage in stages:
            run = group_path(name, 2342) / stage
            marker = run / "validation.metrics.json"
            while not marker.exists():
                time.sleep(5)
            m = read(marker)
            good = (m["n"] == base["n"] == 2000 and m["fid_std"] < base["fid_std"]
                    and m["kid"] < base["kid"] and m["class_acc"] > base["class_acc"])
            measured.append(dict(trial=str(run), eligible=good, **m))
            if good:
                options.append((m["fid_std"], stage, run))
        if options:
            qualified.append((name, min(options)[2]))
    if not qualified:
        raise RuntimeError("no validation-qualified model")
    speed = ROOT / "final_validation_speed.json"
    save(ROOT / "selection_trials.json", measured)
    if (ROOT / "frozen.json").exists():
        return
    subprocess.run([sys.executable, "-m", "secure_diff_nas.all_approx_speed", str(speed),
                    "native5", *[f"{name}={p/'checkpoint.npz'}" for name,p in qualified]], check=True)
    subprocess.run([sys.executable, "tools/cipher/freeze_all_approx.py", "--speed-file",
                    str(speed), *[str(p) for _,p in qualified]], check=True)


if __name__ == "__main__":
    main()
