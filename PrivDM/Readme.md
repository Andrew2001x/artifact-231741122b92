# PrivDM

This directory contains the secure inference and plaintext experiment code for PrivDM, a resource-constrained architecture search scheme for privacy-preserving diffusion inference. Experiments cover class-conditional image generation on MNIST and CIFAR-10, comparing PrivDM with the FSSDM baseline.

The code is split into two parts:

- `code/cipher-inference/`: C++ authenticated two-party FSS inference, shared protocols, nonlinear circuits, and profiling tools.
- `code/plain-inference/`: Python model training, approximation libraries, architecture search, plaintext generation, and metric evaluation.

## Directory Structure

```text
PrivDM/
├── Readme.md
├── run.py
├── requirements-train.txt
├── requirements-cpu.txt
├── requirements-metrics.txt
└── code/
    ├── cipher-inference/
    │   ├── MNIST/
    │   │   ├── CMakeLists.txt
    │   │   └── src/
    │   ├── CIFAR10/
    │   │   ├── CMakeLists.txt
    │   │   └── src/
    │   └── common/
    │       ├── SHARK/          
    │       └── tools/          
    └── plain-inference/
        └── DDPM/
            ├── secure_diff_nas/ 
            ├── experiments/   
            ├── implement-stage/fssdm_aligned/
            ├── release-configs/
            ├── policies/
            ├── results/        
            ├── tools/
            ├── upstream/
            ├── vendor/cleanfid/
            └── assets/
```

## Setup

Use Linux x86-64 and Python 3.10. GPU training and sampling use JAX/Flax, while metric evaluation uses a separate PyTorch environment. Secure inference runs on the CPU and requires a C++20 compiler, CMake, Eigen3, and OpenMP.

Run the following commands from the `PrivDM/` root directory:

```bash
sudo apt-get install build-essential cmake libeigen3-dev

python3.10 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-train.txt

python3.10 -m venv .venv-metrics
.venv-metrics/bin/python -m pip install -r requirements-metrics.txt
```

For CPU-only sampling, install `requirements-cpu.txt` instead of `requirements-train.txt` in the training environment.



## Secure Inference

Both dataset projects use the shared implementation in `code/cipher-inference/common/SHARK/` and the headers in `common/tools/`. Build from either dataset project root:

```bash
cmake -DCMAKE_BUILD_TYPE=Release -S . -B build/
cmake --build build/ --config Release --target benchmark-fdm -j 8
```

The root `run.py` interface uses `build/MNIST/` and `build/CIFAR10/` as its build directories. Use `run.py build` for the root-level examples below. Run **DEALER first** to generate fresh offline preprocessing material, then run **SERVER and CLIENT** together. Their role identifiers are DEALER `2`, SERVER `0`, and CLIENT `1`. `run.py secure` executes this sequence automatically.

### cipher-inference/MNIST

Run from the repository root:

```bash
CC=/usr/bin/gcc CXX=/usr/bin/g++ .venv-train/bin/python run.py build --job mnist-PrivDM --jobs 8

.venv-train/bin/python run.py secure-smoke --job mnist-PrivDM --threads 2

.venv-train/bin/python run.py secure --job mnist-FSSDM --threads 32
.venv-train/bin/python run.py secure --job mnist-PrivDM --threads 32
```

MNIST uses a U-Net with a base-channel width of 32 and 100 nonlinear operator positions per denoising timestep. Its `src/` directory contains full-network execution, nonlinear circuits, coefficient tables, and profiling code.

### cipher-inference/CIFAR10

Run CIFAR-10 secure inference similarly:

```bash
CC=/usr/bin/gcc CXX=/usr/bin/g++ .venv-train/bin/python run.py build --job cifar10-R02 --jobs 8
.venv-train/bin/python run.py secure-smoke --job cifar10-R02 --threads 2

.venv-train/bin/python run.py secure --job cifar10-FSSDM --threads 32
.venv-train/bin/python run.py secure --job cifar10-R02 --threads 32
```

CIFAR-10 uses a base-channel width of 128 and 125 nonlinear operator positions per denoising timestep.



### cipher-inference/common

- `SHARK/include/` and `SHARK/src/`: authenticated protocols, secure arithmetic, comparisons, matrix operations, convolution, input/output, and communication.
- `SHARK/ext/cryptoTools/`: AES, pseudorandom generation, hashing, and supporting headers.
- `tools/fixed.py` and `matched_reference.py`: fixed-point reference computations.
- `tools/export_weights.py`: fixed-point tensor export utilities.
- `tools/key_storage.py` and `paired_storage.py`: key-stream storage and lossless compression utilities.
- `tools/measure.hpp`: measurement support.


## Plaintext Inference and Architecture Search

### plain-inference/DDPM

This directory contains the shared Python implementation for both datasets:

- `secure_diff_nas/model.py`: checkpoint-compatible U-Net and nonlinear operator routing.
- `secure_diff_nas/operators.py`: nonlinear approximation implementations.
- `secure_diff_nas/joint_fss_space.py`: joint location-timestep choices and resource-constrained projection.
- `secure_diff_nas/joint_fss_routes.py`: differentiable operator mixtures and discrete routing.
- `secure_diff_nas/joint_fss_train.py`: joint search and model training with fixed approximation policies.
- `secure_diff_nas/cifar10_search.py`: CIFAR-10 architecture search.
- `secure_diff_nas/cifar10_train.py` and `cifar10_student.py`: teacher training and student preparation.
- `secure_diff_nas/metrics.py` and `cifar10_metrics.py`: image-quality metrics and conditional classifiers.
- `implement-stage/fssdm_aligned/aligned_fssdm_ops.py`: aligned FSSDM approximation functions.
- `experiments/`: trajectory- or gradient-guided local circuit optimization and adaptation training.
- `policies/` and `release-configs/`: frozen deployment policies and dataset configurations.

The candidate library contains five activation approximations, fourteen attention normalization approximations, and three GroupNorm approximations.

### Plaintext Image Generation

Use the same generation seed and sample count for both methods:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-train/bin/python run.py generate --job mnist-FSSDM --n 10000 --seed 9341
CUDA_VISIBLE_DEVICES=0 .venv-train/bin/python run.py generate --job mnist-PrivDM --n 10000 --seed 9341

CUDA_VISIBLE_DEVICES=0 .venv-train/bin/python run.py generate --job cifar10-FSSDM --n 10000 --seed 9341
CUDA_VISIBLE_DEVICES=0 .venv-train/bin/python run.py generate --job cifar10-R02 --n 10000 --seed 9341
```


### Metric Evaluation

```bash
.venv-metrics/bin/python run.py evaluate --job mnist-FSSDM --seed 9341
.venv-metrics/bin/python run.py evaluate --job mnist-PrivDM --seed 9341
.venv-metrics/bin/python run.py evaluate --job cifar10-FSSDM --seed 9341
.venv-metrics/bin/python run.py evaluate --job cifar10-R02 --seed 9341
```

These commands compute FID, KID, and conditional classification accuracy. MNIST uses all 10,000 official test images as the real reference, while CIFAR-10 uses the canonical 50,000 training images as the real reference for Clean-FID/KID.


## Data & Model

Datasets, frozen diffusion checkpoints, available teacher models and caches, classifiers, Inception weights, reference statistics, and secure-request test inputs are packaged separately on Google Drive: `https://drive.google.com/file/d/15YFaywCcwo8sQzVoBKuHr4L-fR7JjiJP/view?usp=sharing`.



## Used Open Source Projects

This repository builds upon the following open-source projects:

- [FSSDM](https://github.com/Andrew2001x/FSSDM)
- [SHARK](https://github.com/kanav99/shark)
- [CipherDM](https://github.com/Zhaoxinxinzi/CipherDM)
- [Clean-FID](https://github.com/GaParmar/clean-fid)
- [JAX](https://github.com/jax-ml/jax)
- [Flax](https://github.com/google/flax)
- [Optax](https://github.com/google-deepmind/optax)
- [PyTorch](https://github.com/pytorch/pytorch)

