# CIFAR10 authenticated inference

Build from this directory, following the upstream project convention:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target benchmark-fdm -j 8
```

Alternatively, use the repository-root `run.py build` and `run.py secure` commands
in the main README. The root runner expects its binaries in `PrivDM/build/CIFAR10`;
the independent-directory build above is for manual role invocation.
DEALER=2, SERVER=0, CLIENT=1. Always generate new preprocessing for a new request.
