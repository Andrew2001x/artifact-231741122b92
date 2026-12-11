"""Download and verify the official CIFAR-10 Python archive."""

import argparse
import hashlib
from pathlib import Path
import tarfile

import requests


URLS = (
    "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
)
MD5 = "c58f30108f718f92721af3b95e74349a"


def digest(path):
    value = hashlib.md5()  # Published checksum for the official archive.
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()
    args.asset_dir.mkdir(parents=True, exist_ok=True)
    archive = args.asset_dir / "cifar-10-python.tar.gz"
    root = args.asset_dir / "cifar-10-batches-py"
    if not archive.is_file() or digest(archive) != MD5:
        temporary = archive.with_suffix(archive.suffix + ".partial")
        errors = []
        for url in URLS:
            try:
                with requests.get(url, stream=True, timeout=(15, 180)) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as target:
                        for block in response.iter_content(1 << 20):
                            target.write(block)
                if digest(temporary) == MD5:
                    break
                errors.append(f"{url}: checksum mismatch")
            except requests.RequestException as error:
                errors.append(f"{url}: {error}")
        else:
            raise RuntimeError("no verified CIFAR-10 mirror succeeded: " + " | ".join(errors))
        if digest(temporary) != MD5:
            raise ValueError("official CIFAR-10 archive checksum mismatch")
        temporary.replace(archive)
    if not root.is_dir():
        with tarfile.open(archive, "r:gz") as package:
            members = package.getmembers()
            if any(Path(item.name).is_absolute() or ".." in Path(item.name).parts for item in members):
                raise ValueError("unsafe path in CIFAR-10 archive")
            package.extractall(args.asset_dir, filter="data")
    required = [root / f"data_batch_{index}" for index in range(1, 6)] + [root / "test_batch"]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("CIFAR-10 extraction is incomplete")
    print(root)


if __name__ == "__main__":
    main()
