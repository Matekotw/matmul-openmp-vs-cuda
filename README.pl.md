# Mnożenie macierzy: OpenMP vs CUDA

[English version](README.md)

Porównanie tego samego problemu (C = A·B, `float`, `A[i] = i % 100`, `B[i] = (2i) % 100`) w kilku wersjach:
na CPU z OpenMP, na GPU w CUDA i na GPU przez OpenMP offload (`target`).

| Plik | Co liczy | Gdzie |
|---|---|---|
| `matmul_omp.cpp` | OpenMP: `naive` (i-j-k), `ikj`, `tiled` (kafelki 64×64) | CPU |
| `matmul_cuda.cu` | CUDA: kernel z shared memory (kafelki 16×16) + kernel naiwny | GPU |
| `matmul_omp_target.cpp` | OpenMP `target teams distribute parallel for` | GPU |
| `run_all.sh` | kompiluje wszystko, mierzy dla N = 256…4096, zapisuje `wyniki.csv` | – |

Każdy program sprawdza wynik (64 losowe elementy porównane z referencją liczoną w `double`)
i wypisuje linię `CSV,...`, którą zbiera skrypt.

## Wymagania

- `g++` z OpenMP (`libgomp`)
- CUDA Toolkit (`nvcc`) i karta NVIDIA
- opcjonalnie: `clang++` z offloadem na NVPTX (clang-21 z apt.llvm.org) albo `nvc++` z NVIDIA HPC SDK

WSL (Ubuntu na Windowsie):

```bash
sudo apt update
sudo apt install nvidia-cuda-toolkit
sudo apt install clang-21 libomp-21-dev liboffload-21 liboffload-21-dev   # tylko dla OpenMP offload
```

W WSL nie instaluje się sterownika NVIDIA w Linuksie – używany jest sterownik z Windowsa.

## Kompilacja i uruchomienie

```bash
# OpenMP CPU
g++ -O3 -march=native -fopenmp matmul_omp.cpp -o matmul_omp
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores ./matmul_omp 1024

# CUDA (sm_80 = A100, sm_89 = RTX 40xx)
nvcc -O3 -arch=sm_89 matmul_cuda.cu -o matmul_cuda
./matmul_cuda 1024

# OpenMP offload na GPU
clang++-21 -O3 -fopenmp --offload-arch=sm_89 matmul_omp_target.cpp -o matmul_omp_target
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH     # tylko WSL
OMP_TARGET_OFFLOAD=MANDATORY ./matmul_omp_target 1024
```

Pełny pomiar:

```bash
bash run_all.sh
SIZES="512 1024 2048" THREADS="1 4 8 16" bash run_all.sh
ARCH=sm_80 bash run_all.sh       # domyślnie architektura jest wykrywana przez nvidia-smi
```

Kolumny w `wyniki.csv`: `wariant, urzadzenie, N, watki_lub_blok, czas_ms, GFLOPS, h2d_ms, d2h_ms, status`.
GFLOPS = 2N³ / czas. W CUDA czas kernela i kopiowanie (H2D/D2H) są mierzone osobno.

## Wyniki

Laptop: Intel Core i7-12650H (16 wątków) + NVIDIA GeForce RTX 4050 Laptop GPU, Ubuntu w WSL.
Pełne dane: [`results/wyniki_rtx4050_i7-12650h.csv`](results/wyniki_rtx4050_i7-12650h.csv).

![GFLOPS w funkcji N](results/gflops_vs_n.png)

![Skalowanie OpenMP](results/omp_scaling.png)

Wykresy generuje `python3 scripts/plot_results.py` (wymaga matplotlib).

| Wariant | N = 1024 | N = 2048 | N = 4096 |
|---|---:|---:|---:|
| `omp_naive`, 16 wątków | 499 ms (4.3 GFLOPS) | – | – |
| `omp_ikj`, 8 wątków | 26.7 ms (80 GFLOPS) | 267 ms (64 GFLOPS) | 3128 ms (44 GFLOPS) |
| `omp_tiled`, 16 wątków | 36.1 ms (59 GFLOPS) | 233 ms (74 GFLOPS) | 1726 ms (80 GFLOPS) |
| `cuda_naive` | 6.53 ms (329 GFLOPS) | 43.4 ms (396 GFLOPS) | 340 ms (404 GFLOPS) |
| `cuda_shared` | 3.51 ms (611 GFLOPS) | 18.7 ms (920 GFLOPS) | 193 ms (712 GFLOPS) |
| `omp_target` | 5.79 ms (371 GFLOPS) | 39.4 ms (436 GFLOPS) | 629 ms (218 GFLOPS) |

Czasy GPU to sam kernel. Kopiowanie danych dla N = 4096: H2D ≈ 28 ms, D2H ≈ 7.5 ms.

Najważniejsze obserwacje:

- sama zmiana kolejności pętli (i-j-k → i-k-j) daje na CPU ok. 30× przyspieszenia – liczy się dostęp do pamięci,
- przy dużych macierzach blokowanie (`tiled`) wygrywa z `ikj`, bo dane mieszczą się w cache,
- shared memory w CUDA daje ok. 2× względem kernela naiwnego,
- OpenMP `target` bez ręcznej optymalizacji jest na poziomie naiwnego kernela CUDA, a dla N = 4096 wyraźnie wolniejszy,
- dla małych N (256) czas kopiowania na GPU jest większy niż sam rachunek.

## Porównanie modeli programowania

| Pojęcie | OpenMP (CPU) | OpenMP target (GPU) | CUDA |
|---|---|---|---|
| nagłówek | `<omp.h>` | `<omp.h>` | `<cuda_runtime.h>` |
| kompilator | `g++ -fopenmp` | `clang++ -fopenmp --offload-arch=sm_XX` | `nvcc` |
| równoległa pętla | `#pragma omp parallel for` | `#pragma omp target teams distribute parallel for` | `kernel<<<grid, block>>>()` |
| id wątku | pętla sama dzieli indeksy | indeksy pętli | `blockIdx * blockDim + threadIdx` |
| grupa wątków | zespół wątków | `teams` (≈ blok) | blok (`dim3`) |
| alokacja na urządzeniu | – | `target enter data map(alloc:)` | `cudaMalloc` |
| host → urządzenie | – | `map(to: A[0:n])` | `cudaMemcpy(..., HostToDevice)` |
| pamięć lokalna bloku | cache CPU (blokowanie pętli) | brak bezpośredniej kontroli | `__shared__` |
| bariera | `#pragma omp barrier` | `#pragma omp barrier` (w teamie) | `__syncthreads()` |
| synchronizacja | koniec regionu `parallel` | koniec regionu `target` | `cudaDeviceSynchronize()` |
| pomiar czasu | `omp_get_wtime()` | `omp_get_wtime()` | `cudaEvent*` |
| zwolnienie | – | `target exit data map(release:)` | `cudaFree` |

## Problemy, na które trafiłem

**OpenMP**
- bez `-fopenmp` kod się kompiluje, ale pragmy są ignorowane i wszystko leci na 1 wątku (program wypisuje liczbę wątków),
- MSVC ma domyślnie tylko OpenMP 2.0 – brak `collapse` i `simd`, trzeba użyć `/openmp:llvm`,
- pierwszy pomiar jest zawyżony (tworzenie puli wątków, page faults), dlatego jest przebieg rozgrzewkowy,
- na laptopie z rdzeniami P/E czasy skaczą – pomaga `OMP_PROC_BIND=close OMP_PLACES=cores`,
- `clock()` sumuje czas wszystkich wątków, do pomiaru trzeba `omp_get_wtime()`.

**OpenMP offload**
- bez wsparcia offloadu kod po cichu liczy się na CPU – program sprawdza `omp_is_initial_device()`,
  a z `OMP_TARGET_OFFLOAD=MANDATORY` kończy się błędem zamiast fałszywych wyników,
- `no library 'libomptarget-nvptx-sm_89.bc' found` – clang-19 z repozytorium Ubuntu nie ma runtime'u urządzenia, pomógł clang-21 z apt.llvm.org,
- w WSL `libcuda.so` leży w `/usr/lib/wsl/lib`, trzeba go dodać do `LD_LIBRARY_PATH`,
- bez `target enter data` każde wywołanie kopiuje całe macierze.

**CUDA**
- w przykładzie z wykładu `cudaFree(d_A[0])` dereferencjonuje na hoście wskaźnik do pamięci GPU (segfault) – wskaźnik na dane trzymam osobno,
- kernel z kafelkami nie sprawdza granic, więc N musi być wielokrotnością `TILE_WIDTH` (program to sprawdza),
- kopiowanie wiersz po wierszu (N × `cudaMemcpy`) jest wolne – dane są ciągłe, więc wystarcza jedno kopiowanie,
- bez sprawdzania błędów kernel z złym `-arch` "działa" i zwraca zera – stąd makro `CUDA_CHECK`,
- `no kernel image is available for execution on the device` = złe `-arch` (A100 → `sm_80`, RTX 4050 → `sm_89`).

## Licencja

MIT – szczegóły w pliku [LICENSE](LICENSE).
