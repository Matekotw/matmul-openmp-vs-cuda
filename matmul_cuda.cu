// Mnożenie macierzy na GPU – CUDA (na bazie wykładu 13: float** + shared memory)
// Kompilacja:  nvcc -O3 -arch=native matmul_cuda.cu -o matmul_cuda
//              (A100: -arch=sm_80, RTX 4050: -arch=sm_89)
// Uruchomienie: ./matmul_cuda [N=1024] [powtórzenia=5]
//
// Różnice względem slajdów (poprawki, kernel bez zmian):
//  * N podawane z linii poleceń (musi być wielokrotnością TILE_WIDTH),
//  * pomiar czasu cudaEvent (kopiowanie H2D, kernel, kopiowanie D2H osobno),
//  * dodatkowo kernel "naiwny" (bez shared memory) – do porównania,
//  * cudaFree(d_A[0]) ze slajdu 18 jest błędem: d_A to wskaźnik do pamięci GPU,
//    host nie może go dereferencjonować -> trzymamy osobno wskaźnik na dane,
//  * sprawdzanie błędów CUDA (CUDA_CHECK) i weryfikacja wyniku z CPU.

#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define TILE_WIDTH 16

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(err__));                            \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// ---------- kernel z wykładu (shared memory, kafelki) ----------
__global__ void matrixMulShared(float** A, float** B, float** C, int n) {
    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    __shared__ float tile_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float tile_B[TILE_WIDTH][TILE_WIDTH];

    float value = 0.0f;

    for (int t = 0; t < n / TILE_WIDTH; ++t) {
        tile_A[threadIdx.y][threadIdx.x] = A[row][t * TILE_WIDTH + threadIdx.x];
        tile_B[threadIdx.y][threadIdx.x] = B[t * TILE_WIDTH + threadIdx.y][col];
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k)
            value += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];

        __syncthreads();
    }
    C[row][col] = value;
}

// ---------- kernel naiwny (tylko pamięć globalna) – punkt odniesienia ----------
__global__ void matrixMulNaive(float** A, float** B, float** C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float value = 0.0f;
        for (int k = 0; k < n; ++k)
            value += A[row][k] * B[k][col];
        C[row][col] = value;
    }
}

// Alokacja float** na GPU (slajd 10). Zwraca też wskaźnik na ciągłe dane,
// żeby później dało się je zwolnić i skopiować jednym cudaMemcpy.
void allocateDevice2D(float*** d_rows_out, float** d_data_out, const float* h_data, int n) {
    float* d_data;
    float** d_rows;
    float** h_rows = new float*[n];

    CUDA_CHECK(cudaMalloc(&d_data, (size_t)n * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rows, n * sizeof(float*)));

    for (int i = 0; i < n; ++i) h_rows[i] = d_data + (size_t)i * n;

    if (h_data)
        CUDA_CHECK(cudaMemcpy(d_data, h_data, (size_t)n * n * sizeof(float), cudaMemcpyHostToDevice));
    else
        CUDA_CHECK(cudaMemset(d_data, 0, (size_t)n * n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_rows, h_rows, n * sizeof(float*), cudaMemcpyHostToDevice));

    *d_rows_out = d_rows;
    *d_data_out = d_data;
    delete[] h_rows;
}

// Weryfikacja: 64 losowe elementy liczone na CPU w double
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
    int reps = argc > 2 ? std::atoi(argv[2]) : 5;
    if (N <= 0 || N % TILE_WIDTH != 0) {
        std::fprintf(stderr, "N musi byc dodatnia wielokrotnoscia TILE_WIDTH=%d\n", TILE_WIDTH);
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    size_t bytes = (size_t)N * N * sizeof(float);
    float* h_A = new float[(size_t)N * N];
    float* h_B = new float[(size_t)N * N];
    float* h_C = new float[(size_t)N * N];
    for (size_t i = 0; i < (size_t)N * N; ++i) {
        h_A[i] = static_cast<float>(i % 100);
        h_B[i] = static_cast<float>((i * 2) % 100);
        h_C[i] = 0.0f;
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaFree(0));  // inicjalizacja kontekstu poza pomiarem

    // --- H2D ---
    float **d_A, **d_B, **d_C;
    float *d_A_data, *d_B_data, *d_C_data;
    CUDA_CHECK(cudaEventRecord(e0));
    allocateDevice2D(&d_A, &d_A_data, h_A, N);
    allocateDevice2D(&d_B, &d_B_data, h_B, N);
    allocateDevice2D(&d_C, &d_C_data, nullptr, N);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float h2d_ms;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, e0, e1));

    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 dimGrid(N / TILE_WIDTH, N / TILE_WIDTH);
    double flops = 2.0 * N * (double)N * N;

    struct { const char* name; bool shared; } variants[] = {
        {"cuda_naive", false}, {"cuda_shared", true}};

    for (auto& v : variants) {
        // rozgrzewka
        if (v.shared) matrixMulShared<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
        else          matrixMulNaive <<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) {
            if (v.shared) matrixMulShared<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
            else          matrixMulNaive <<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
        }
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaGetLastError());
        float total_ms;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, e0, e1));
        double kernel_ms = total_ms / reps;

        // --- D2H (jeden memcpy – dane są ciągłe; slajd 12 robi N osobnych kopii) ---
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(h_C, d_C_data, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float d2h_ms;
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, e0, e1));

        bool ok = verify(h_A, h_B, h_C, N);
        std::printf("CSV,%s,%s,%d,%d,%.4f,%.2f,%.4f,%.4f,%s\n",
                    v.name, prop.name, N, TILE_WIDTH * TILE_WIDTH, kernel_ms,
                    flops / (kernel_ms * 1e6), h2d_ms, d2h_ms, ok ? "OK" : "BLAD");
        CUDA_CHECK(cudaMemset(d_C_data, 0, bytes));
    }

    std::cout << "C[0:4][0:4] (ostatni wariant):" << std::endl;
    for (int i = 0; i < 5 && i < N; ++i) {
        for (int j = 0; j < 5 && j < N; ++j) std::cout << h_C[(size_t)i * N + j] << "\t";
        std::cout << "\n";
    }

    CUDA_CHECK(cudaFree(d_A_data)); CUDA_CHECK(cudaFree(d_B_data)); CUDA_CHECK(cudaFree(d_C_data));
    CUDA_CHECK(cudaFree(d_A));      CUDA_CHECK(cudaFree(d_B));      CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    delete[] h_A; delete[] h_B; delete[] h_C;
    return 0;
}
