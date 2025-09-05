#include <stdio.h>
#include <cuda_runtime.h>


// GPU kernel, device memory
__global__ void vectorAdd(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}


int main() {
    const int N = 1024;
    const int size = N * sizeof(float);

    //host vectors
    float *h_a, *h_b, *h_c;
    //device vectors
    float *d_a, *d_b, *d_c;

    //alloc host memory
    h_a = (float*)malloc(size);
    h_b = (float*)malloc(size);
    h_c = (float*)malloc(size);

    // init input vectors
    for (int i = 0; i < N; i++) {
        h_a[i] = i;
        h_b[i] = i*2;
    }

    //alloc device memory
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);


    // kernel init with 32 blocks (32 threads in each block, meaning 1024 threads total)
    vectorAdd<<<32, 32>>>(d_a, d_b, d_c, N);

    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);


    printf("First 10 entries\n");
    for (int i = 0; i < 10; i++) {
        printf("%.2f + %.2f = %.2f\n", h_a[i], h_b[i], h_c[i]);
    }

    cudaFree(d_a); 
    cudaFree(d_b); 
    cudaFree(d_c);
    
    free(h_a);
    free(h_b);
    free(h_c);


    return 0;

    


}