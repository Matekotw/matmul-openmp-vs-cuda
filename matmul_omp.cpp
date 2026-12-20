// Mnożenie macierzy na CPU – OpenMP (te same dane co w wersji CUDA)
// Kompilacja:  g++ -O3 -march=native -fopenmp matmul_omp.cpp -o matmul_omp
//              (MSVC: cl /O2 /openmp:llvm matmul_omp.cpp  – zwykłe /openmp to OpenMP 2.0, bez collapse)
// Uruchomienie: OMP_NUM_THREADS=8 ./matmul_omp [N=1024] [powtórzenia=3]
//
// Warianty:
//  omp_naive – i-j-k, odpowiednik kernela naiwnego (tylko dla N <= 1024, bo bardzo wolny)
//  omp_ikj   – zamieniona kolejność pętli (dostęp do B wierszami → cache)
//  omp_tiled – blokowanie (kafelki 64x64), odpowiednik shared memory z CUDA

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <omp.h>

#define TILE 64

static void mm_naive(const float* A, const float* B, float* C, int n) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float v = 0.0f;
            for (int k = 0; k < n; ++k) v += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = v;
        }
}

static void mm_ikj(const float* A, const float* B, float* C, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        float* c = C + (size_t)i * n;
        for (int j = 0; j < n; ++j) c[j] = 0.0f;
        for (int k = 0; k < n; ++k) {
            float a = A[(size_t)i * n + k];
            const float* b = B + (size_t)k * n;
            #pragma omp simd
            for (int j = 0; j < n; ++j) c[j] += a * b[j];
        }
    }
}

static void mm_tiled(const float* A, const float* B, float* C, int n) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < n; ii += TILE)
        for (int jj = 0; jj < n; jj += TILE) {
            int iend = ii + TILE < n ? ii + TILE : n;
            int jend = jj + TILE < n ? jj + TILE : n;
            for (int i = ii; i < iend; ++i)
                for (int j = jj; j < jend; ++j) C[(size_t)i * n + j] = 0.0f;
            for (int kk = 0; kk < n; kk += TILE) {
                int kend = kk + TILE < n ? kk + TILE : n;
                for (int i = ii; i < iend; ++i) {
                    float* c = C + (size_t)i * n;
                    for (int k = kk; k < kend; ++k) {
                        float a = A[(size_t)i * n + k];
                        const float* b = B + (size_t)k * n;
                        #pragma omp simd
                        for (int j = jj; j < jend; ++j) c[j] += a * b[j];
                    }
                }
            }
        }
}

static bool verify(const float* A, const float* B, const float* C, int n) {
    srand(12345);
    for (int s = 0; s < 64; ++s) {
        int i = rand() % n, j = rand() % n;
        double ref = 0.0;
        for (int k = 0; k < n; ++k) ref += (double)A[(size_t)i * n + k] * B[(size_t)k * n + j];
        double got = C[(size_t)i * n + j];
        if (std::fabs(got - ref) > 1e-3 * std::fabs(ref) + 1e-3) {
            std::fprintf(stderr, "BLAD C[%d][%d] = %f, oczekiwano %f\n", i, j, got, ref);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    int N    = argc > 1 ? std::atoi(argv[1]) : 1024;
    int reps = argc > 2 ? std::atoi(argv[2]) : 3;
    int threads = omp_get_max_threads();
    std::printf("OpenMP: %d watkow, N=%d\n", threads, N);

    std::vector<float> A((size_t)N * N), B((size_t)N * N), C((size_t)N * N);
    for (size_t i = 0; i < (size_t)N * N; ++i) {
        A[i] = static_cast<float>(i % 100);
        B[i] = static_cast<float>((i * 2) % 100);
    }

    struct { const char* name; void (*fn)(const float*, const float*, float*, int); int maxN; } variants[] = {
        {"omp_naive", mm_naive, 1024}, {"omp_ikj", mm_ikj, 1 << 30}, {"omp_tiled", mm_tiled, 1 << 30}};
    double flops = 2.0 * N * (double)N * N;

    for (auto& v : variants) {
        if (N > v.maxN) continue;
        v.fn(A.data(), B.data(), C.data(), N);  // rozgrzewka (wątki, page faults)
        double t0 = omp_get_wtime();
        for (int r = 0; r < reps; ++r) v.fn(A.data(), B.data(), C.data(), N);
        double ms = (omp_get_wtime() - t0) * 1e3 / reps;
        bool ok = verify(A.data(), B.data(), C.data(), N);
        // CSV: wariant,urzadzenie,N,watki,czas_ms,GFLOPS,h2d_ms,d2h_ms,status
        std::printf("CSV,%s,CPU,%d,%d,%.4f,%.2f,0,0,%s\n", v.name, N, threads, ms,
                    flops / (ms * 1e6), ok ? "OK" : "BLAD");
    }
    std::printf("C[0][0..4]: %g %g %g %g %g\n", C[0], C[1], C[2], C[3], C[4]);
    return 0;
}
