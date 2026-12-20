# Matrix multiplication: OpenMP vs CUDA

[Wersja polska](README.pl.md)

The same problem (C = A·B, `float`, `A[i] = i % 100`, `B[i] = (2i) % 100`) implemented several ways:
on the CPU with OpenMP, on the GPU with CUDA, and on the GPU through OpenMP offloading (`target`).

| File | What it computes | Where |
|---|---|---|
| `matmul_omp.cpp` | OpenMP: `naive` (i-j-k), `ikj`, `tiled` (64×64 tiles) | CPU |
| `matmul_cuda.cu` | CUDA: shared-memory kernel (16×16 tiles) + naive kernel | GPU |
| `matmul_omp_target.cpp` | OpenMP `target teams distribute parallel for` | GPU |
| `run_all.sh` | builds everything, measures N = 256…4096, writes `wyniki.csv` | – |
| `scripts/plot_results.py` | draws the charts below from the CSV | – |

Every program verifies its result (64 random elements against a `double` reference)
and prints a `CSV,...` line that the script collects.

## Results

Laptop: Intel Core i7-12650H (16 threads) + NVIDIA GeForce RTX 4050 Laptop GPU, Ubuntu on WSL.
Raw data: [`results/wyniki_rtx4050_i7-12650h.csv`](results/wyniki_rtx4050_i7-12650h.csv).

![GFLOPS vs matrix size](results/gflops_vs_n.png)

![OpenMP scaling](results/omp_scaling.png)

| Variant | N = 1024 | N = 2048 | N = 4096 |
|---|---:|---:|---:|
| `omp_naive`, 16 threads | 499 ms (4.3 GFLOPS) | – | – |
| `omp_ikj`, 8 threads | 26.7 ms (80 GFLOPS) | 267 ms (64 GFLOPS) | 3128 ms (44 GFLOPS) |
| `omp_tiled`, 16 threads | 36.1 ms (59 GFLOPS) | 233 ms (74 GFLOPS) | 1726 ms (80 GFLOPS) |
| `cuda_naive` | 6.53 ms (329 GFLOPS) | 43.4 ms (396 GFLOPS) | 340 ms (404 GFLOPS) |
| `cuda_shared` | 3.51 ms (611 GFLOPS) | 18.7 ms (920 GFLOPS) | 193 ms (712 GFLOPS) |
| `omp_target` | 5.79 ms (371 GFLOPS) | 39.4 ms (436 GFLOPS) | 629 ms (218 GFLOPS) |

GPU times are kernel only. Data transfer for N = 4096: H2D ≈ 28 ms, D2H ≈ 7.5 ms.

Key observations:

- just swapping the loop order (i-j-k → i-k-j) gives ~30× on the CPU – memory access pattern is what matters,
- for large matrices tiling beats `ikj` because the working set stays in cache,
- shared memory in CUDA gives ~2× over the naive kernel,
- OpenMP `target` without hand tuning is on par with the naive CUDA kernel, and clearly slower at N = 4096,
- for small N (256) copying data to the GPU takes longer than the computation itself.

## Requirements

- `g++` with OpenMP (`libgomp`)
- CUDA Toolkit (`nvcc`) and an NVIDIA GPU
- optional: `clang++` with NVPTX offloading (clang-21 from apt.llvm.org) or `nvc++` from the NVIDIA HPC SDK
- optional: Python 3 + matplotlib for the charts

WSL (Ubuntu on Windows):

```bash
sudo apt update
sudo apt install nvidia-cuda-toolkit
sudo apt install clang-21 libomp-21-dev liboffload-21 liboffload-21-dev   # OpenMP offload only
```

Do not install an NVIDIA driver inside WSL – the Windows driver is used.

## Build and run

```bash
# OpenMP CPU
g++ -O3 -march=native -fopenmp matmul_omp.cpp -o matmul_omp
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores ./matmul_omp 1024

# CUDA (sm_80 = A100, sm_89 = RTX 40xx)
nvcc -O3 -arch=sm_89 matmul_cuda.cu -o matmul_cuda
./matmul_cuda 1024

# OpenMP offload to the GPU
clang++-21 -O3 -fopenmp --offload-arch=sm_89 matmul_omp_target.cpp -o matmul_omp_target
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH     # WSL only
OMP_TARGET_OFFLOAD=MANDATORY ./matmul_omp_target 1024
```

Full benchmark:

```bash
bash run_all.sh
SIZES="512 1024 2048" THREADS="1 4 8 16" bash run_all.sh
ARCH=sm_80 bash run_all.sh       # by default the architecture is detected with nvidia-smi
python3 scripts/plot_results.py wyniki.csv results/
```

`wyniki.csv` columns: `wariant, urzadzenie, N, watki_lub_blok, czas_ms, GFLOPS, h2d_ms, d2h_ms, status`
(variant, device, N, threads or block size, time, GFLOPS, host→device ms, device→host ms, status).
GFLOPS = 2N³ / time. For CUDA, kernel time and data transfers are measured separately.

## Programming models side by side

| Concept | OpenMP (CPU) | OpenMP target (GPU) | CUDA |
|---|---|---|---|
| header | `<omp.h>` | `<omp.h>` | `<cuda_runtime.h>` |
| compiler | `g++ -fopenmp` | `clang++ -fopenmp --offload-arch=sm_XX` | `nvcc` |
| parallel loop | `#pragma omp parallel for` | `#pragma omp target teams distribute parallel for` | `kernel<<<grid, block>>>()` |
| thread id | loop splits indices itself | loop indices | `blockIdx * blockDim + threadIdx` |
| thread group | thread team | `teams` (≈ block) | block (`dim3`) |
| device allocation | – | `target enter data map(alloc:)` | `cudaMalloc` |
| host → device | – | `map(to: A[0:n])` | `cudaMemcpy(..., HostToDevice)` |
| block-local memory | CPU cache (loop tiling) | no direct control | `__shared__` |
| barrier | `#pragma omp barrier` | `#pragma omp barrier` (within a team) | `__syncthreads()` |
| synchronisation | end of `parallel` region | end of `target` region | `cudaDeviceSynchronize()` |
| timing | `omp_get_wtime()` | `omp_get_wtime()` | `cudaEvent*` |
| free | – | `target exit data map(release:)` | `cudaFree` |

## Problems I ran into

**OpenMP**
- without `-fopenmp` the code compiles but pragmas are ignored and everything runs on one thread (the program prints the thread count),
- MSVC only supports OpenMP 2.0 by default – no `collapse` or `simd`, `/openmp:llvm` is needed,
- the first run is slower (thread pool creation, page faults), hence a warm-up run,
- on a laptop with P/E cores timings jump around – `OMP_PROC_BIND=close OMP_PLACES=cores` helps,
- `clock()` sums the time of all threads; use `omp_get_wtime()` for wall time.

**OpenMP offload**
- without offload support the code silently runs on the CPU – the program checks `omp_is_initial_device()`,
  and with `OMP_TARGET_OFFLOAD=MANDATORY` it fails instead of producing misleading numbers,
- `no library 'libomptarget-nvptx-sm_89.bc' found` – Ubuntu's clang-19 ships without the device runtime; clang-21 from apt.llvm.org works,
- on WSL `libcuda.so` lives in `/usr/lib/wsl/lib` and has to be added to `LD_LIBRARY_PATH`,
- without `target enter data` every call copies the whole matrices.

**CUDA**
- the lecture example calls `cudaFree(d_A[0])`, which dereferences a device pointer on the host (segfault) – I keep the data pointer separately,
- the tiled kernel has no bounds checks, so N must be a multiple of `TILE_WIDTH` (the program checks this),
- copying row by row (N × `cudaMemcpy`) is slow – the data is contiguous, so a single copy is enough,
- without error checking a kernel built for the wrong `-arch` "runs" and returns zeros – hence the `CUDA_CHECK` macro,
- `no kernel image is available for execution on the device` means wrong `-arch` (A100 → `sm_80`, RTX 4050 → `sm_89`).

## License

MIT – see [LICENSE](LICENSE).
