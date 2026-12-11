"""Inspect or extract named FSSDM release files using validated HTTP byte ranges."""

import argparse
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import time
from zipfile import ZipFile

import requests


RELEASE = ("https://drive.usercontent.google.com/download?"
           "id=1PFJBhIlKh2EQb0FMAr7cdNrpkTd5g0bH&export=download&confirm=t")


class ReleaseReader(io.RawIOBase):
    def __init__(self):
        self.session = requests.Session()
        self.offset = 0
        _, self.size = self.fetch(0, 0)

    def fetch(self, start, stop):
        for attempt in range(3):
            try:
                r = self.session.get(RELEASE + f"&range_tag={start}-{stop}",
                                     headers={"Range": f"bytes={start}-{stop}"},
                                     stream=True, timeout=(15, 100))
                with r:
                    r.raise_for_status()
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if r.status_code != 206 or not match:
                        raise OSError("server did not honor a partial-file request")
                    first, last, size = map(int, match.groups())
                    if (first, last) != (start, stop):
                        raise OSError(f"unexpected range {first}-{last}, requested {start}-{stop}")
                    data = r.content
                    if len(data) != stop - start + 1:
                        raise OSError("incomplete range")
                    return data, size
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        new = [0, self.offset, self.size][whence] + offset
        if new < 0:
            raise OSError("seek before beginning")
        self.offset = new
        return new

    def read(self, n=-1):
        start = self.offset
        end = self.size if n < 0 else min(self.size, start + n)
        if end <= start:
            return b""
        data, _ = self.fetch(start, end - 1)
        self.offset = end
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default=".", help="case-insensitive member name regex")
    parser.add_argument("--extract", type=Path, help="copy matched members, preserving directories")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    regex = re.compile(args.match, re.I)
    with ZipFile(ReleaseReader()) as archive:
        members = [i for i in archive.infolist() if not i.is_dir() and regex.search(i.filename)]
        print(f"{len(members)} matching members of {len(archive.infolist())}", flush=True)
        for item in members[:args.limit]:
            print(f"{item.file_size:12}  {item.filename}", flush=True)
            if args.extract is None:
                continue
            name = PurePosixPath(item.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in str(name) or ":" in str(name):
                raise ValueError(item.filename)
            dest = args.extract.joinpath(*name.parts)
            dest.parent.mkdir(exist_ok=True, parents=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with archive.open(item) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=8 << 20)
            os.replace(tmp, dest)


if __name__ == "__main__":
    main()
