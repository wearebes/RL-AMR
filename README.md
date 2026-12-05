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
1. Create the Python environment:
  
```bash
conda create -n fsi python=3.12.0
conda activate fsi
```

2.for NN and Kratos-FSI2, mesquite environment packages

```bash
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

# the mesquite-2.3.0 build, first cd the main mesquite then build 
cd /mnt/e/Research/RL-AMR/mesquite 
mkdir -p build-linux 
cd build-linux 

CONFIG_SHELL=/bin/bash SHELL=/bin/bash \
bash ../mesquite-2.3.0/configure \
  --prefix="$HOME/.local/mesquite/2.3.0" \
  --without-cppunit \
  CC=gcc CXX=g++ CXXFLAGS='-O2 -std=c++98 -fPIC' &&

make SHELL=/bin/bash -j4 
make SHELL=/bin/bash install
```

# Build the shared native smoothing libraries on the target Linux machine, from the repository root:

```bash
cmake -S Smoothing/optimization -B Smoothing/optimization/build-mesquite \
  -DMESQUITE_ROOT="$HOME/.local/mesquite/2.3.0"
cmake --build Smoothing/optimization/build-mesquite -j4
```

3. Run any benchmark directly with standard Kratos `MainKratos.py`, or run the full comparison suites (`similarity`, `laplacian`, `laplacian_smart`, `laplacian_prcg`, `laplacian_vasonet`):

```bash
# Single case (inside any case directory: FSI2, falling_disc, or DKT)
cd Smoothing/FSI2 && python MainKratos.py

# Full Turek-Hron FSI2 suite (20 s each, single-thread default)
bash Smoothing/FSI2/run_suite.sh
sbatch Smoothing/FSI2/run_suite.sh
# Optional: custom environment, thread count, duration, and output directory
CONDA_ENV=fsi OMP_NUM_THREADS=1 bash Smoothing/FSI2/run_suite.sh 0.05 Smoothing/data/new_smoke
```

### Falling disc and DKT benchmarks

Both benchmarks read pre-generated static `.mdpa` meshes (`mesh1`, `mesh2`, `mesh3`) and material properties from `FluidMaterials.json` and `StructuralMaterials.json` via standard `ProjectParameters.json` + `MainKratos.py`.

| $\rho_s/\rho_f$ | DKT `SETTINGS` | Falling disc `SETTINGS` |
| --- | --- | --- |
| 1.25 | `rho1250` (Setting 2) | `rho1250_nu01` (Case A) |
| 1.50 | `rho1500` (Setting 1) | `rho1500_nu001` (Case B) |

| `MESHES` | $h_{\min}$ (m) | $h_{\max}$ (m) |
| --- | ---: | ---: |
| `mesh1` | 5.208 × 10⁻⁵ | 5.00 × 10⁻⁴ |
| `mesh2` | 3.906 × 10⁻⁵ | 3.75 × 10⁻⁴ |
| `mesh3` | 2.604 × 10⁻⁵ | 2.50 × 10⁻⁴ |

```bash
PYTHON=python bash Smoothing/falling_disc/run_suite.sh
PYTHON=python bash Smoothing/DKT/run_suite.sh
```
