# RL-AMR
```bash
conda activate pinn
python -m train.train --config train/training.yaml

python -m evaluation.evaluate bumps
python -m evaluation.plot data/static_bump/degree.npz

python -m evaluation.evaluate advection
python -m evaluation.plot data/advection_IPN/degree.npz

python -m evaluation.evaluate transfer
python -m evaluation.plot data/static_bump/transfer.npz

python -m evaluation.plot data/advection_IPN/history.csv
python -m evaluation.evaluate bumps --config /path/to/evaluation.yaml
```
## Mesh smoothing/optimization

Both `smooth()` and the Kratos `MoveMesh` plugin call `MeshOperations` in
`Mesh_smoothing/Optimization/smoothing.py`. Bind a mesh once, then apply
smoothing whenever its coordinates change.

```python
from smoothing import MeshOperations

ops = MeshOperations(method="prcg", scheme="gauss_seidel")
ops.bind(triangles, fixed)
stats = ops.apply(coordinates)
```

Add `Mesh_smoothing/Optimization` to the Python import path for this example.
Use contiguous FP64 coordinates of shape `[N, 3]` and zero-based triangle indices.
Call `bind` again when connectivity or fixed nodes change. The selected solver
and any loaded model remain available across remeshing.

The shared operations select candidates, call Mesquite (`prcg`, `smart_laplacian`)
or LibTorch (`dual_mlp` with `weights_path`), check for new inversions and commit
accepted positions. Each backend controls its own iteration and local acceptance rules.

### Build the native smoothing libraries (Linux or WSL)

Activate the FSI environment below first. CMake uses its PyTorch installation for LibTorch.

```bash
(
  set -e
  : "${MESQUITE_SRC:?Set MESQUITE_SRC to the unpacked Mesquite 2.3.0 directory}"
  mkdir -p build/mesquite-2.3.0
  cd build/mesquite-2.3.0
  CONFIG_SHELL=/bin/bash SHELL=/bin/bash bash "$MESQUITE_SRC/configure" \
    --prefix="$HOME/.local/mesquite/2.3.0" --without-cppunit \
    CC=gcc CXX=g++ CXXFLAGS='-O2 -std=c++98 -fPIC'
  make SHELL=/bin/bash -j4
  make SHELL=/bin/bash install
) &&
cmake -S Mesh_smoothing/Optimization -B build/native -DPython3_EXECUTABLE="$(command -v python)" &&
cmake --build build/native -j4
```

### Python environment for the FSI workflow

```bash
conda create -n fsi python=3.12.0
conda activate fsi

python -m pip install torch==2.14.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install numpy==2.5.3


python -m pip install --only-binary=:all: \
  KratosMultiphysics==10.4.4 \
  KratosFluidDynamicsApplication==10.4.4 \
  KratosStructuralMechanicsApplication==10.4.4 \
  KratosFSIApplication==10.4.4 \
  KratosMeshMovingApplication==10.4.4 \
  KratosConstitutiveLawsApplication==10.4.4 \
  KratosMappingApplication==10.4.4 \
  KratosLinearSolversApplication==10.4.4 \
  gmsh

```