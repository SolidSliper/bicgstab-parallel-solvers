# BiCGSTAB Parallel Solvers

> The same dense geodetic boundary-value system solved three times — serial, OpenMP, MPI — to see where the speedup actually comes from.

![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![OpenMP](https://img.shields.io/badge/OpenMP-shared%20memory-blue)
![MPI](https://img.shields.io/badge/MPI-distributed-orange)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)

## About

Three implementations of **BiCGSTAB** (biconjugate gradient stabilized) applied to the same problem: a geodetic boundary-value problem discretised by collocation. Grid points in geodetic coordinates `(B, L, H)` are read from a data file, mapped to Cartesian collocation points on a sphere of radius `R + H` with source points on an inner sphere `R − D`, and the double-layer potential kernel

```
A[i][j] = -(1 / 4*pi*r^3) * (x_i - s_j) . n_i
```

fills a dense `N x N` system. BiCGSTAB solves `A*alpha = b` for the surface density, and a second pass applies the single-layer kernel `1 / 4*pi*r` to recover the potential `u`.

The physics is course material. What the repo is actually about is that the *same* Krylov method has three completely different parallelization stories:

- **Serial** is the reference. Assembly and every BLAS-1 kernel is a straight loop.
- **OpenMP** parallelizes matrix assembly, the dense matrix-vector product, the vector updates and the dot-product reductions inside one shared address space.
- **MPI** splits the matrix by row blocks across ranks. Every `A*v` needs an `Allgatherv` to rebuild the full vector, and every inner product needs an `Allreduce`. The communication pattern is dictated by the algorithm, not by the data layout.

BiCGSTAB makes that cost visible: two matrix-vector products and four dot products per iteration means four global reductions per iteration that cannot be hidden.

## Problem setup

| Parameter | Serial | OpenMP | MPI |
| --- | --- | --- | --- |
| `N` (unknowns) | 902 | up to 160 002 | 902 |
| `R` | 6 371 000 m | 6 378 000 m | 6 378 000 m |
| `D` (source depth) | 500 000 | 50 000 | 500 000 |
| `TOL` | 1e-7 | 1e-7 | 1e-7 |
| `MAX_ITER` | 2000 | 2000 | 1000 |

All three report iteration count, the full residual history and wall-clock time — `std::chrono` for serial and OpenMP, `MPI_Wtime` for MPI — and write the solution vector to `solution_x.dat`, so runs are directly comparable.

## Key features

- **BiCGSTAB from scratch** — no PETSc, no Eigen, no BLAS. The kernels (`dot`, `norm`, `axpy`, `copyVec`, `matVec`) are hand-written so the parallel versions can swap them out one at a time and nothing else changes.
- **Three variants, one algorithm** — the iteration body is line-for-line comparable across the three sources, which is the whole point.
- **Row-block MPI decomposition** — `MPI_Allgatherv` for the distributed matvec, `MPI_Allreduce(MPI_SUM)` for the inner products, `MPI_Bcast` for the assembled geometry, `MPI_Gatherv` to collect the solution on rank 0.
- **OpenMP** — `parallel for reduction(+:sum)` on dot products, `schedule(static)` over independent matrix rows for assembly and matvec.
- **Residual history** recorded per iteration into an array, not just printed, so convergence can be plotted afterwards.
- **Two-kernel formulation** — double-layer kernel to solve, single-layer kernel to evaluate the potential.

## Project structure

```
serial/src/source.cpp    # Reference BiCGSTAB, single-threaded
openmp/src/source.cpp    # Same solver, OpenMP assembly + matvec + reductions
mpi/src/source.cpp       # Row-distributed solver, Allgatherv + Allreduce
CMakeLists.txt           # Three targets: bicgstab_serial, bicgstab_openmp, bicgstab_mpi
```

Each variant expects the geodetic input file in its working directory.

## Tech stack

- **C++17**, MSVC or GCC
- **OpenMP** — `parallel for`, `reduction`, `schedule(static)`
- **MPI** — `Allgatherv`, `Allreduce`, `Bcast`, `Gatherv`, `Wtime`
- Custom implementation of:
  * dense system assembly from the double-layer potential kernel
  * BiCGSTAB iteration (unpreconditioned)
  * BLAS-1 primitives in serial, OpenMP and MPI-collective form
  * single-layer post-solve evaluation of the potential

## Building and running

```bash
cmake -B build -S .
cmake --build build --config Release

./build/bicgstab_serial
OMP_NUM_THREADS=8 ./build/bicgstab_openmp
mpiexec -n 4 ./build/bicgstab_mpi
```

Required: CMake 3.16+, a C++17 compiler with OpenMP, and an MPI implementation — MS-MPI on Windows, OpenMPI or MPICH elsewhere.

## Roadmap

- [x] Serial BiCGSTAB with residual history and timing
- [x] OpenMP assembly, matvec and reduction parallelization
- [x] MPI row-block decomposition with collective matvec and dot products
- [ ] **Strong and weak scaling study** — timings across 1…N ranks and threads, plotted, with the Amdahl ceiling marked
- [ ] **Breakdown detection** — BiCGSTAB stalls when `rho` or `t.t` collapses; right now that returns silent garbage instead of an error
- [ ] **Jacobi / ILU preconditioning** — cut the iteration count before optimizing per-iteration cost any further
- [ ] **Matrix-free kernel evaluation** — the `N^2` dense storage is the real limit on grid refinement, not the solve time
- [ ] **Hybrid MPI + OpenMP** build — one rank per socket, threads within
- [ ] Non-blocking `Iallreduce` to overlap inner products with the next matvec
- [ ] Unify the three variants behind one input parser instead of three compile-time `N` values

## Acknowledgments

Built for *Parallel Programming* (Paralelné programovanie), Faculty of Civil Engineering, STU Bratislava, 2026. The geodetic boundary-value formulation and input data come from the course material.

## License

To be decided. For now the code is here for review.
