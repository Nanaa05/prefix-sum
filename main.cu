#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>

#define THREADS_PER_BLOCK 256

// ============================================================================
// 3.3 Pembangkitan Dataset Sintetik
// ============================================================================
void generate_dataset(float* arr, int n) {
    // Menggunakan seed tetap agar eksperimen dapat direproduksi
    srand(42); 
    for (int i = 0; i < n; i++) {
        // Menghasilkan angka float acak antara 0.0 dan 1.0
        arr[i] = (float)rand() / (float)RAND_MAX; 
    }
}

// ============================================================================
// 3.1 Implementasi Reduksi Serial (CPU)
// ============================================================================
float cpu_reduction(const float* input, int n) {
    // Menggunakan double sebagai akumulator sementara di CPU untuk 
    // mengurangi hilangnya presisi numerik (catastrophic cancellation) pada dataset raksasa.
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += (double)input[i];
    }
    return (float)sum;
}

// ============================================================================
// 3.2 Implementasi Reduksi Paralel (GPU/CUDA)
// ============================================================================
// Kernel menangani 2 elemen per thread sesuai petunjuk spesifikasi:
// "ketika n bukan kelipatan dari (BLOCK_SIZE * 2)"
__global__ void reduce_kernel(float *input, float *output, int n) {
    extern __shared__ float sdata[];
    
    unsigned int tid = threadIdx.x;
    // Indeks global memproses 2 blok sekaligus
    unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    // Load elemen ke shared memory dan tangani boundary condition (isi 0 jika di luar n)
    float mySum = 0.0f;
    if (i < n) {
        mySum = input[i];
    }
    if (i + blockDim.x < n) {
        mySum += input[i + blockDim.x];
    }
    sdata[tid] = mySum;
    __syncthreads();

    // Reduksi menggunakan shared memory (Tree Reduction)
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Setiap block menghasilkan satu nilai parsial
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

// Fungsi pembantu untuk statistik standar deviasi
double calc_stddev(const std::vector<float>& times, float mean) {
    double sum_sq_diff = 0.0;
    for (float t : times) {
        sum_sq_diff += (t - mean) * (t - mean);
    }
    return sqrt(sum_sq_diff / times.size());
}

// ============================================================================
// 4 & 5. Skenario Benchmark dan Pengukuran Waktu
// ============================================================================
void run_benchmark(int n) {
    // Alokasi memori Host
    size_t size = n * sizeof(float);
    float *h_input = (float*)malloc(size);
    generate_dataset(h_input, n);

    // Menghitung jumlah blocks (tiap block memproses THREADS_PER_BLOCK * 2 elemen)
    int blocks = (n + (THREADS_PER_BLOCK * 2) - 1) / (THREADS_PER_BLOCK * 2);
    size_t out_size = blocks * sizeof(float);
    float *h_output = (float*)malloc(out_size);

    // Alokasi memori Device
    float *d_input, *d_output;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, out_size);

    // Variabel metrik untuk 5 iterasi
    std::vector<float> cpu_times(5), gpu_h2d(5), gpu_kernel(5), gpu_d2h(5), gpu_total(5);
    float cpu_sum_val = 0.0f, gpu_sum_val = 0.0f;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Loop eksperimen (1 Warmup + 5 Pengukuran)
    for (int iter = -1; iter < 5; iter++) {
        
        // --- A. PENGUKURAN CPU ---
        auto cpu_start = std::chrono::high_resolution_clock::now();
        cpu_sum_val = cpu_reduction(h_input, n);
        auto cpu_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float, std::milli> cpu_duration = cpu_end - cpu_start;
        
        if (iter >= 0) cpu_times[iter] = cpu_duration.count();

        // --- B. PENGUKURAN GPU ---
        float time_h2d = 0, time_kernel = 0, time_d2h = 0;

        // 1. Memcpy H2D
        cudaEventRecord(start);
        cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        if (iter >= 0) { cudaEventElapsedTime(&time_h2d, start, stop); gpu_h2d[iter] = time_h2d; }

        // 2. Eksekusi Kernel
        cudaEventRecord(start);
        int shared_mem = THREADS_PER_BLOCK * sizeof(float);
        reduce_kernel<<<blocks, THREADS_PER_BLOCK, shared_mem>>>(d_input, d_output, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        if (iter >= 0) { cudaEventElapsedTime(&time_kernel, start, stop); gpu_kernel[iter] = time_kernel; }

        // 3. Memcpy D2H
        cudaEventRecord(start);
        cudaMemcpy(h_output, d_output, out_size, cudaMemcpyDeviceToHost);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        if (iter >= 0) { cudaEventElapsedTime(&time_d2h, start, stop); gpu_d2h[iter] = time_d2h; }

        // Penjumlahan akhir blok parsial dilakukan di CPU (Metode yang dipilih)
        // Alasan: Untuk N=100.000.000, jumlah blok hanya sekitar ~195K. Loop CPU untuk 
        // 195K elemen sangat cepat dan menghindari overhead peluncuran rekursif kernel.
        gpu_sum_val = 0.0f;
        for (int i = 0; i < blocks; i++) {
            gpu_sum_val += h_output[i];
        }

        if (iter >= 0) gpu_total[iter] = time_h2d + time_kernel + time_d2h;
    }

    // --- C. KALKULASI RATA-RATA DAN VERIFIKASI ---
    float avg_cpu = 0, avg_h2d = 0, avg_kernel = 0, avg_d2h = 0, avg_gpu_total = 0;
    for (int i = 0; i < 5; i++) {
        avg_cpu += cpu_times[i];
        avg_h2d += gpu_h2d[i];
        avg_kernel += gpu_kernel[i];
        avg_d2h += gpu_d2h[i];
        avg_gpu_total += gpu_total[i];
    }
    avg_cpu /= 5.0f; avg_h2d /= 5.0f; avg_kernel /= 5.0f; avg_d2h /= 5.0f; avg_gpu_total /= 5.0f;

    // Verifikasi Toleransi Error (1e-3)
    float error = fabs(cpu_sum_val - gpu_sum_val) / fabs(cpu_sum_val);
    std::string status = (error < 1e-3) ? "PASS" : "FAIL";

    // Format Print Output
    std::cout << std::left << std::setw(12) << n 
              << std::setw(12) << std::fixed << std::setprecision(3) << avg_cpu 
              << std::setw(12) << avg_kernel 
              << std::setw(12) << avg_gpu_total 
              << std::setw(12) << (avg_cpu / avg_gpu_total) 
              << std::setw(10) << status 
              << "(Err: " << std::scientific << std::setprecision(2) << error << ")\n";

    // Print breakdown memori opsional untuk laporan
    // std::cout << "  Breakdown GPU -> H2D: " << std::fixed << std::setprecision(3) << avg_h2d 
    //          << "ms, D2H: " << avg_d2h << "ms\n";

    // Bersihkan memori
    free(h_input);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    // Skenario 4 ukuran N sesuai deskripsi tugas
    int sizes[] = {1000, 100000, 1000000, 100000000};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    std::cout << "========================================================================\n";
    std::cout << "Benchmark Reduksi Paralel CUDA (Rata-rata 5 iterasi)\n";
    std::cout << "========================================================================\n";
    std::cout << std::left 
              << std::setw(12) << "Ukuran (N)" 
              << std::setw(12) << "T_Serial(ms)" 
              << std::setw(12) << "T_Kernel(ms)" 
              << std::setw(12) << "T_TotalGPU" 
              << std::setw(12) << "Speedup" 
              << std::setw(10) << "Verifikasi\n";
    std::cout << "------------------------------------------------------------------------\n";

    for (int i = 0; i < num_sizes; i++) {
        run_benchmark(sizes[i]);
    }
    
    std::cout << "========================================================================\n";

    return 0;
}