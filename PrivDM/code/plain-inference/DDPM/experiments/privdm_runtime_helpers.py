"""Small shared IO helpers for the PrivDM-only migration."""
from pathlib import Path
import datetime
import hashlib
import json

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'secure_diff_nas').is_dir())
WORK=ROOT/'results/plaintext_extended_after_secure_20261208'
SEED=9341

def now():return datetime.datetime.now().astimezone().isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
