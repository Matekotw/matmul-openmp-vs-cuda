// Mnożenie macierzy na GPU – OpenMP offload (target), te same dane co w CUDA
// Kompilacja (clang-19, ta sama instalacja LLVM co dla AdaptiveCpp/SYCL):
//   clang++-19 -O3 -fopenmp --offload-arch=sm_80 matmul_omp_target.cpp -o matmul_omp_target   (A100)
//   clang++-19 -O3 -fopenmp --offload-arch=sm_89 matmul_omp_target.cpp -o matmul_omp_target   (RTX 40xx)
//   nvc++ -O3 -mp=gpu -gpu=cc80 matmul_omp_target.cpp -o matmul_omp_target                    (NVIDIA HPC SDK)
// Uruchomienie (MANDATORY = błąd zamiast cichego liczenia na CPU):
//   OMP_TARGET_OFFLOAD=MANDATORY ./matmul_omp_target [N=1024] [powtórzenia=5]

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <omp.h>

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

// Dane są już na GPU (target enter data), więc map(...) tylko znajduje je w tabeli
// obecności – nic nie jest kopiowane przy każdym wywołaniu.
static void mm_target(const float* A, const float* B, float* C, int N) {
    size_t NN = (size_t)N * N;
    // odpowiednik siatki bloków × wątków: teams = bloki, parallel for = wątki
    #pragma omp target teams distribute parallel for collapse(2) thread_limit(256) \
            map(to: A[0:NN], B[0:NN]) map(from: C[0:NN])
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float v = 0.0f;
            for (int k = 0; k < N; ++k) v += A[(size_t)i * N + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = v;
        }
}

int main(int argc, char** argv) {
    int N    = argc > 1 ? std::atoi(argv[1]) : 1024;
    int reps = argc > 2 ? std::atoi(argv[2]) : 5;
    size_t NN = (size_t)N * N;

    int ndev = omp_get_num_devices();
    std::printf("OpenMP offload: urzadzen GPU = %d\n", ndev);

    std::vector<float> hA(NN), hB(NN), hC(NN, 0.0f);
    for (size_t i = 0; i < NN; ++i) {
        hA[i] = static_cast<float>(i % 100);
        hB[i] = static_cast<float>((i * 2) % 100);
    }
    float* A = hA.data();
    float* B = hB.data();
    float* C = hC.data();

    // Czy kod naprawdę wykonuje się na GPU? (najczęstszy "cichy" problem)
    int on_host = 1;
    #pragma omp target map(from: on_host)
    { on_host = omp_is_initial_device(); }
    std::printf("Region target wykonany na: %s\n", on_host ? "CPU (fallback!)" : "GPU");

    // --- H2D: odpowiednik cudaMalloc + cudaMemcpy ---
    double t0 = omp_get_wtime();
    #pragma omp target enter data map(to: A[0:NN], B[0:NN]) map(alloc: C[0:NN])
    double h2d_ms = (omp_get_wtime() - t0) * 1e3;

    mm_target(A, B, C, N);  // rozgrzewka (ładowanie obrazu kernela na GPU)
    t0 = omp_get_wtime();
    for (int r = 0; r < reps; ++r) mm_target(A, B, C, N);
    double kernel_ms = (omp_get_wtime() - t0) * 1e3 / reps;

    // --- D2H ---
    t0 = omp_get_wtime();
    #pragma omp target exit data map(from: C[0:NN]) map(release: A[0:NN], B[0:NN])
    double d2h_ms = (omp_get_wtime() - t0) * 1e3;

    bool ok = verify(A, B, C, N);
    double flops = 2.0 * N * (double)N * N;
    std::printf("CSV,omp_target,%s,%d,256,%.4f,%.2f,%.4f,%.4f,%s\n", on_host ? "CPU-fallback" : "GPU",
                N, kernel_ms, flops / (kernel_ms * 1e6), h2d_ms, d2h_ms, ok ? "OK" : "BLAD");
    std::printf("C[0][0..4]: %g %g %g %g %g\n", C[0], C[1], C[2], C[3], C[4]);
    return 0;
}
