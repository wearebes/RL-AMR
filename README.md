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

3. Run the four formal FSI2 cases (20 s each, single-thread default), from the repository root:

```bash
bash job.sh
sbatch job.sh
# Optional: different environment, thread count, duration and output directory.
CONDA_ENV=pinn OMP_NUM_THREADS=1 bash job.sh 0.05 Smoothing/data/new_smoke
```

### DKT and falling disc benchmarks

Both benchmarks use a fluid density of 1000 kg/m³ and support two solid-to-fluid density ratios.

| $\rho_s/\rho_f$ | DKT `--setting` | Falling disc `--setting` |
| --- | --- | --- |
| 1.25 | `rho1250` (Setting 2) | `rho1250_nu01` (Case A) |
| 1.50 | `rho1500` (Setting 1) | `rho1500_nu001` (Case B) |

| `--mesh` | $h_{\min}$ (m) | $h_{\max}$ (m) |
| --- | ---: | ---: |
| `mesh1` | 5.208 × 10⁻⁵ | 5.00 × 10⁻⁴ |
| `mesh2` | 3.906 × 10⁻⁵ | 3.75 × 10⁻⁴ |
| `mesh3` | 2.604 × 10⁻⁵ | 2.50 × 10⁻⁴ |

Each suite runs 24 cases by default (two physical settings, three meshes, and four mesh-motion and smoothing configurations). Set `PYTHON` to the interpreter for the installed solver environment when running outside the default environment.

```bash
PYTHON=python bash Smoothing/DKT/run_dkt_suite.sh
PYTHON=python bash Smoothing/case2-falling_disc/run_falling_disc_suite.sh
```
