# Shared secure-inference implementation

Both MNIST and CIFAR10 CMake targets use this directory directly.

- `SHARK/include/`: authenticated protocol declarations and tensor types.
- `SHARK/src/`: secure arithmetic, comparisons, convolution, matrix multiplication,
  input/output, preprocessing, integrity checking and communication.
- `SHARK/ext/cryptoTools/`: AES, PRNG, hashing and GSL dependencies.
- `SHARK/benchmarks/`: shared benchmark headers and original dependency examples.
- `tools/`: fixed-point reference, weight export, storage helpers and counters.

The dataset-specific full U-Net, candidate circuits, five-step sampler and
per-function profiler remain in `../MNIST/src` and `../CIFAR10/src`.
From the repository root use `python run.py build --job mnist-PrivDM` or
`python run.py build --job cifar10-R02`.


No external source checkout is needed for these shared components. Both build
targets still require a system C++20 compiler, CMake, Eigen3 and OpenMP.
