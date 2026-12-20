#!/usr/bin/env bash
# Kompiluje wszystkie wersje, uruchamia pomiary i zapisuje wyniki do wyniki.csv
# Użycie:  bash run_all.sh            (rozmiary domyślne)
#          SIZES="512 1024" bash run_all.sh
#          ARCH=sm_80 bash run_all.sh  (A100; domyślnie wykrywane automatycznie)
set -u
cd "$(dirname "$0")"

SIZES=${SIZES:-"256 512 1024 2048 4096"}
THREADS=${THREADS:-"1 2 4 $(nproc)"}
if [ -z "${CLANG:-}" ]; then
    # clang-21 z apt.llvm.org ma offload na NVIDIA; clang-19 z Ubuntu go nie ma
    if command -v clang++-21 >/dev/null; then CLANG=clang++-21; else CLANG=clang++-19; fi
fi
# WSL: libcuda.so leży w /usr/lib/wsl/lib, a libomptarget szuka właśnie tej nazwy
[ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}

# architektura GPU, np. sm_89 dla RTX 4050, sm_80 dla A100
if [ -z "${ARCH:-}" ] && command -v nvidia-smi >/dev/null; then
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
    ARCH="sm_${CC}"
fi
ARCH=${ARCH:-sm_80}
echo "== Architektura GPU: $ARCH"

OUT=wyniki.csv
echo "wariant,urzadzenie,N,watki_lub_blok,czas_ms,GFLOPS,h2d_ms,d2h_ms,status" > "$OUT"

# ---------- kompilacja ----------
echo "== Kompilacja OpenMP (CPU)"
g++ -O3 -march=native -fopenmp matmul_omp.cpp -o matmul_omp || { echo "!! brak g++/libgomp"; exit 1; }

HAVE_CUDA=0
if command -v nvcc >/dev/null; then
    echo "== Kompilacja CUDA (nvcc)"
    nvcc -O3 -arch="$ARCH" matmul_cuda.cu -o matmul_cuda && HAVE_CUDA=1
else
    echo "!! nvcc nie znaleziony – pomijam CUDA (sprawdz PATH: /usr/local/cuda/bin)"
fi

HAVE_TARGET=0
if command -v "$CLANG" >/dev/null; then
    echo "== Kompilacja OpenMP offload ($CLANG)"
    "$CLANG" -O3 -fopenmp --offload-arch="$ARCH" matmul_omp_target.cpp -o matmul_omp_target && HAVE_TARGET=1
elif command -v nvc++ >/dev/null; then
    echo "== Kompilacja OpenMP offload (nvc++)"
    nvc++ -O3 -mp=gpu -gpu=cc${ARCH#sm_} matmul_omp_target.cpp -o matmul_omp_target && HAVE_TARGET=1
else
    echo "!! brak clang++-19 i nvc++ – pomijam OpenMP offload"
fi

# ---------- pomiary ----------
for N in $SIZES; do
    for T in $THREADS; do
        echo "== OpenMP CPU  N=$N  watki=$T"
        OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores ./matmul_omp "$N" 3 | tee /dev/stderr | grep '^CSV' | cut -d, -f2- >> "$OUT"
    done
    if [ $HAVE_CUDA = 1 ]; then
        echo "== CUDA  N=$N"
        ./matmul_cuda "$N" 5 | tee /dev/stderr | grep '^CSV' | cut -d, -f2- >> "$OUT"
    fi
    if [ $HAVE_TARGET = 1 ]; then
        echo "== OpenMP target  N=$N"
        OMP_TARGET_OFFLOAD=MANDATORY ./matmul_omp_target "$N" 5 | tee /dev/stderr | grep '^CSV' | cut -d, -f2- >> "$OUT"
    fi
done

echo
echo "== Gotowe. Wyniki w $OUT:"
column -s, -t "$OUT" 2>/dev/null || cat "$OUT"
