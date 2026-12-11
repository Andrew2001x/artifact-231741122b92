"""Build the local anonymous experiment and manuscript source archives."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED


ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/"paper"
DATA=ROOT/"results"


def pack(dest,entries):
    tmp=dest.with_suffix(".building.zip")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
        for path,rel in sorted(entries,key=lambda x:x[1]):
            compression=ZIP_STORED if path.suffix in (".npz",".png",".pdf",".pt") else ZIP_DEFLATED
            z.write(path,arcname=rel,compress_type=compression)
    with ZipFile(tmp) as z:
        if z.testzip() is not None: raise OSError(dest.name+" failed CRC verification")
        assert len(z.namelist())==len(set(z.namelist()))
        assert all(not s.startswith(("/","\\")) and ".." not in Path(s).parts for s in z.namelist())
    tmp.replace(dest)


def main():
    content=[PAPER/"main.tex",PAPER/"references.bib",PAPER/"build.ps1",*sorted((PAPER/"sections").glob("*.tex")),
             *sorted((PAPER/"generated").glob("*.tex")),*sorted((PAPER/"figures").glob("*.pdf"))]
    assert (PAPER/"main.pdf").is_file() and (DATA/"verification.json").is_file()
    pack(PAPER/"manuscript-source.zip",[(p,p.relative_to(PAPER).as_posix()) for p in content])
    included=[ROOT/"operator_design_audit.md",ROOT/"references"/"fssdm_paper.json",DATA/"classifier.pt",
              DATA/"classifier_indices.npz",DATA/"split_indices.npz",DATA/"calibration_activations.npz",
              DATA/"architecture"/"A32d2_decoder"/"adapted.npz",DATA/"arch_ablation"/"architecture_static"/"adapted.npz"]
    included.extend(p for p in (ROOT/"secure_diff_nas").rglob("*") if p.is_file() and p.suffix in (".py",".yaml",".json"))
    included.extend(p for p in (ROOT/"tools").iterdir() if p.suffix in (".py",".sh") and p.name!="package_submission.py")
    included.extend(p for p in DATA.rglob("*") if p.is_file() and p.suffix in (".csv",".json",".jsonl",".md")
                    and not {"logs","feature_cache","metrics_check"}.intersection(p.relative_to(DATA).parts))
    included.extend((DATA/"final").glob("*/seed*.npz"))
    included.extend((DATA/"final"/"paired").glob("*.npy"))
    included.extend(p for p in (DATA/"figures").iterdir() if p.suffix in (".png",".pdf",".npz"))
    included.extend((DATA/"global").glob("G*/pilot_grid.png"))
    files=[(p,p.relative_to(ROOT).as_posix()) for p in set(included)]
    files.append((ROOT/"ARTIFACT_README.md","README.md"))
    pack(PAPER/"anonymous-artifact.zip",files)
    stamp=[]
    for p in (PAPER/"main.pdf",PAPER/"manuscript-source.zip",PAPER/"anonymous-artifact.zip"):
        h=sha256()
        with p.open("rb") as f:
            for block in iter(lambda:f.read(1<<20),b""): h.update(block)
        stamp.append(f"{h.hexdigest()}  {p.name}")
        print(p.name,p.stat().st_size)
    (PAPER/"checksums.sha256").write_text("\n".join(stamp)+"\n",encoding="ascii")


if __name__=="__main__": main()
