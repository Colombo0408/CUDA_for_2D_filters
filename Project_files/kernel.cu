/* ============================================================================
 * kernel.cu -- GPU-accelerated image filtering with CUDA
 *
 * Author : Fabio Colombo, Computer Engineering, University of Pavia
 * Course : Advanced Computer Architectures (A.Y. 2025/2026)
 *
 * Recap: 2D convolution filters (Gaussian blur, Laplacian, Sobel) applied to
 * 8-bit grayscale binary PGM (P5) images, implemented in four ways and
 * compared against each other:
 *   1) applyFilterCPU               -> sequential CPU reference
 *   2) applyFilterGPU_naive         -> one thread per pixel, global memory only
 *   3) applyFilterGPU_shared        -> shared-memory tiling with halo
 *   4) applyFilterGPU_core/_border  -> region-segmented (core + border split,
 *                                      idea from M. S. Chauhan, BEING 2018)
 * Each run times every version, reports its speed-up over the CPU, and checks
 * correctness pixel by pixel (maxdiff against the CPU output).
 *
 * Usage: <exe> input.pgm <gaussian|laplacian|sobel> out_cpu.pgm out_naive.pgm out_shared.pgm out_seg.pgm
 * ============================================================================ */

/* ============================================================================
 * Filter types (selected at runtime):
 *   gaussian   -> classic blur, mask size = 2*RADIUS+1 (RADIUS is compile-time,
 *                 default 2; -DRADIUS=N to change it)
 *   laplacian  -> fixed 3x3 edge-detection kernel (4-connected), output is
 *                 |sum| clamped to [0,255]
 *   sobel      -> fixed 3x3 gradient kernels Gx/Gy, output is the gradient
 *                 magnitude sqrt(Gx^2+Gy^2) clamped to [0,255]
 * laplacian and sobel always use an effective radius of 1 (their kernels are
 * fixed 3x3), independently of the compile-time RADIUS used for gaussian --
 * no recompilation needed to switch between filters.
 * ============================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <chrono>
#include <cuda_runtime.h>

 /* checks the return code of every CUDA call */
#define CHECK(call)                                                          \
{                                                                            \
    const cudaError_t error = call;                                         \
    if (error != cudaSuccess) {                                             \
        fprintf(stderr, "Error: %s:%d, code: %d, reason: %s\n",             \
                __FILE__, __LINE__, error, cudaGetErrorString(error));      \
        exit(1);                                                            \
    }                                                                       \
}

#define DIVUP(a, b) (((a) + (b) - 1) / (b)) /*division rounded by excess between two integers*/

/*code to compute time taken by each execution over CPU or GPU by the selected filter*/
using TimePoint = std::chrono::time_point<std::chrono::high_resolution_clock>;

void compute_elapsed_time(TimePoint start_time, double& elapsed_duration) {
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end_time - start_time;

    elapsed_duration = duration.count();
}

/* ---- PGM (P5, binary, 8-bit grayscale) I/O ---- */
typedef struct {
    int width, height, maxval;
    unsigned char* data;
} Image;

Image* readPGM(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", filename); exit(1); }

    char magic[3] = { 0 };
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) {
        fprintf(stderr, "Unsupported format (binary PGM P5 required)\n");
        exit(1);
    }

    Image* img = (Image*)malloc(sizeof(Image));

    int c = fgetc(f);
    while (c == '#') { while (fgetc(f) != '\n'); c = fgetc(f); } /* skip comments */
    ungetc(c, f);

    if (fscanf(f, "%d %d %d", &img->width, &img->height, &img->maxval) != 3) {
        fprintf(stderr, "Cannot read PGM header\n");
        exit(1);
    }
    fgetc(f); /* single whitespace char after maxval */

    int npixel = img->width * img->height;
    img->data = (unsigned char*)malloc(npixel * sizeof(unsigned char));
    if (fread(img->data, sizeof(unsigned char), npixel, f) != (size_t)npixel) {
        fprintf(stderr, "Truncated PGM data in %s\n", filename);
        exit(1);
    }
    fclose(f);
    return img;
}

void writePGM(const char* filename, unsigned char* data, int width, int height, int maxval) {
    FILE* f = fopen(filename, "wb");
    if (!f) { fprintf(stderr, "Cannot write %s\n", filename); exit(1); }
    fprintf(f, "P5\n%d %d\n%d\n", width, height, maxval);
    fwrite(data, sizeof(unsigned char), width * height, f);
    fclose(f);
}

/* ---- filter selection ---- */
enum FilterType { FILTER_GAUSSIAN = 0, FILTER_LAPLACIAN = 1, FILTER_SOBEL = 2 };

static bool ciEquals(const char* a, const char* b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++; b++;
    }
    return *a == *b;
}

FilterType parseFilterType(const char* s) {
    if (ciEquals(s, "gaussian"))  return FILTER_GAUSSIAN;
    if (ciEquals(s, "laplacian")) return FILTER_LAPLACIAN;
    if (ciEquals(s, "sobel"))     return FILTER_SOBEL;
    fprintf(stderr, "Filtro sconosciuto: '%s'. Valori validi: gaussian, laplacian, sobel\n", s);
    exit(1);
}

const char* filterName(FilterType f) {
    switch (f) {
    case FILTER_GAUSSIAN:  return "gaussian";
    case FILTER_LAPLACIAN: return "laplacian";
    case FILTER_SOBEL:     return "sobel";
    }
    return "?";
}

/* ---- mask buffers: size fixed by RADIUS (upper bound), values built at
   runtime. d_mask2 is only meaningful for "sobel" (its Gy kernel); it is
   zero-filled and unused by the other filters. ---- */
#ifndef RADIUS
#define RADIUS 2
#endif
#define MASK_WIDTH (2*RADIUS+1)

__constant__ float d_mask[MASK_WIDTH * MASK_WIDTH];
__constant__ float d_mask2[MASK_WIDTH * MASK_WIDTH];

void generateGaussianMask(float* mask, int radius) {
    int width = 2 * radius + 1;
    float sigma = 0.3f * ((width - 1) * 0.5f - 1) + 0.8f; /* bigger mask -> wider blur */
    float sum = 0.0f;
    for (int j = -radius; j <= radius; j++) {
        for (int i = -radius; i <= radius; i++) {
            float value = expf(-(float)(i * i + j * j) / (2.0f * sigma * sigma));
            mask[(j + radius) * width + (i + radius)] = value;
            sum += value;
        }
    }
    for (int k = 0; k < width * width; k++) mask[k] /= sum;
}

/* 4-connected Laplacian, radius fixed at 1 (3x3):
 *   0  1  0
 *   1 -4  1
 *   0  1  0
 * Coefficients sum to 0 by construction -- no normalization here, unlike
 * the Gaussian (this is an edge-detector, not an averaging filter). */
void generateLaplacianMask(float* mask) {
    static const float k[9] = {
        0,  1, 0,
        1, -4, 1,
        0,  1, 0
    };
    memcpy(mask, k, sizeof(k));
}

/* Sobel gradient kernels, radius fixed at 1 (3x3):
 *   Gx = [-1 0 1; -2 0 2; -1 0 1]     Gy = [-1 -2 -1; 0 0 0; 1 2 1]
 * Combined later as magnitude = sqrt(Gx^2 + Gy^2). Also unnormalized. */
void generateSobelMasks(float* maskX, float* maskY) {
    static const float kx[9] = {
        -1, 0, 1,
        -2, 0, 2,
        -1, 0, 1
    };
    static const float ky[9] = {
        -1, -2, -1,
         0,  0,  0,
         1,  2,  1
    };
    memcpy(maskX, kx, sizeof(kx));
    memcpy(maskY, ky, sizeof(ky));
}

/* Turns the two raw convolution sums into the final pixel value, according
 * to the filter type. Same function on host and device, so CPU and GPU
 * results are directly comparable (maxAbsDiff below relies on this).
 *   gaussian  -> sum only, clamped              (mask already normalized)
 *   laplacian -> |sum|, clamped                 (sum2 unused)
 *   sobel     -> sqrt(sum^2 + sum2^2), clamped   (sum=Gx response, sum2=Gy) */
__host__ __device__ __forceinline__
unsigned char combineAndClamp(float sum, float sum2, int filterType) {
    float v;
    if (filterType == FILTER_SOBEL)      v = sqrtf(sum * sum + sum2 * sum2);
    else if (filterType == FILTER_LAPLACIAN) v = fabsf(sum);
    else                                  v = sum;
    if (v < 0.0f)   v = 0.0f;
    if (v > 255.0f) v = 255.0f;
    return (unsigned char)v;
}

/* ============================================================
 * 1) CPU reference. Border policy: replicate (clamp to the edge).
 * ============================================================ */
void applyFilterCPU(unsigned char* in, unsigned char* out, int width, int height,
    const float* mask, const float* mask2, int radius, int filterType) {
    int maskWidth = 2 * radius + 1;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float sum = 0.0f, sum2 = 0.0f;
            for (int j = -radius; j <= radius; j++) {
                for (int i = -radius; i <= radius; i++) {
                    int xx = x + i, yy = y + j;
                    if (xx < 0) xx = 0;
                    if (xx >= width) xx = width - 1;
                    if (yy < 0) yy = 0;
                    if (yy >= height) yy = height - 1;
                    unsigned char pixel = in[yy * width + xx];
                    int idx = (j + radius) * maskWidth + (i + radius);
                    sum += mask[idx] * pixel;
                    if (filterType == FILTER_SOBEL) sum2 += mask2[idx] * pixel;
                }
            }
            out[y * width + x] = combineAndClamp(sum, sum2, filterType);
        }
    }
}

/* ============================================================
 * 2) GPU naive: one thread per pixel, clamp each neighbor to
 *    the image bounds (replicate border, same as the CPU version).
 * ============================================================ */
__global__ void applyFilterGPU_naive(unsigned char* in, unsigned char* out,
    int width, int height, int radius, int filterType) {
    int ix = blockDim.x * blockIdx.x + threadIdx.x;
    int iy = blockDim.y * blockIdx.y + threadIdx.y;
    if (ix >= width || iy >= height) return; /* to handle excessive number of threads generated with DIVUP*/

    int maskWidth = 2 * radius + 1;
    float sum = 0.0f, sum2 = 0.0f;
    for (int j = -radius; j <= radius; j++) {
        for (int i = -radius; i <= radius; i++) {
            int xx = min(max(ix + i, 0), width - 1);
            int yy = min(max(iy + j, 0), height - 1);
            unsigned char pixel = in[yy * width + xx];
            int idx = (j + radius) * maskWidth + (i + radius);
            sum += d_mask[idx] * pixel;
            if (filterType == FILTER_SOBEL) sum2 += d_mask2[idx] * pixel;
        }
    }
    out[iy * width + ix] = combineAndClamp(sum, sum2, filterType);
}

/* ============================================================
 * 3) GPU shared memory: each block loads its tile plus a halo of
 *    `radius` pixels into shared memory once, then every thread
 *    reads its neighborhood from there instead of global memory.
 * ============================================================ */
#define TILE_DIM 16
__global__ void applyFilterGPU_shared(unsigned char* in, unsigned char* out,
    int width, int height, int radius, int filterType) {
    /* sized for the largest possible radius (compile-time RADIUS); when the
       runtime radius is smaller (laplacian/sobel, radius=1) only the inner
       part of the tile is touched -- always safe since radius <= RADIUS. */
    __shared__ unsigned char tile[TILE_DIM + 2 * RADIUS][TILE_DIM + 2 * RADIUS];

    int bx = blockIdx.x, by = blockIdx.y;
    int ix = blockDim.x * bx + threadIdx.x;
    int iy = blockDim.y * by + threadIdx.y;

    for (int dy = threadIdx.y; dy < TILE_DIM + 2 * radius; dy += blockDim.y) {
        for (int dx = threadIdx.x; dx < TILE_DIM + 2 * radius; dx += blockDim.x) {
            int srcX = min(max(bx * TILE_DIM + dx - radius, 0), width - 1);
            int srcY = min(max(by * TILE_DIM + dy - radius, 0), height - 1);
            tile[dy][dx] = in[srcY * width + srcX];
        }
    }
    __syncthreads(); /* wait until the whole tile + halo is loaded */

    if (ix < width && iy < height) {
        int maskWidth = 2 * radius + 1;
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = -radius; j <= radius; j++) {
            for (int i = -radius; i <= radius; i++) {
                int idx = (j + radius) * maskWidth + (i + radius);
                unsigned char pixel = tile[threadIdx.y + radius + j][threadIdx.x + radius + i];
                sum += d_mask[idx] * pixel;
                if (filterType == FILTER_SOBEL) sum2 += d_mask2[idx] * pixel;
            }
        }
        out[iy * width + ix] = combineAndClamp(sum, sum2, filterType);
    }
}

/* ============================================================
 * 4) Region-segmented: the "core" (every neighbor guaranteed in
 *    bounds) needs no clamping at all; only the four thin border
 *    strips do. Same math and same border policy as the naive
 *    kernel, so the result is identical -- only the per-pixel
 *    clamp cost changes.
 * ============================================================ */
__global__ void applyFilterGPU_core(unsigned char* in, unsigned char* out,
    int width, int height, int radius, int filterType) {
    int ix = radius + blockDim.x * blockIdx.x + threadIdx.x;
    int iy = radius + blockDim.y * blockIdx.y + threadIdx.y;
    if (ix >= width - radius || iy >= height - radius) return; /* to handle excessive number of threads generated with DIVUP*/

    int maskWidth = 2 * radius + 1;
    float sum = 0.0f, sum2 = 0.0f;
    for (int j = -radius; j <= radius; j++) {
        for (int i = -radius; i <= radius; i++) {
            int idx = (j + radius) * maskWidth + (i + radius);
            unsigned char pixel = in[(iy + j) * width + (ix + i)];
            sum += d_mask[idx] * pixel;
            if (filterType == FILTER_SOBEL) sum2 += d_mask2[idx] * pixel;
        }
    }
    out[iy * width + ix] = combineAndClamp(sum, sum2, filterType);
}

/* same as applyFilterGPU_naive, restricted to a sub-rectangle */
__global__ void applyFilterGPU_border(unsigned char* in, unsigned char* out,
    int width, int height, int radius, int filterType,
    int baseX, int baseY, int regionW, int regionH) {
    int lx = blockDim.x * blockIdx.x + threadIdx.x;
    int ly = blockDim.y * blockIdx.y + threadIdx.y;
    if (lx >= regionW || ly >= regionH) return;

    int ix = baseX + lx, iy = baseY + ly;
    int maskWidth = 2 * radius + 1;
    float sum = 0.0f, sum2 = 0.0f;
    for (int j = -radius; j <= radius; j++) {
        for (int i = -radius; i <= radius; i++) {
            int xx = min(max(ix + i, 0), width - 1);
            int yy = min(max(iy + j, 0), height - 1);
            int idx = (j + radius) * maskWidth + (i + radius);
            unsigned char pixel = in[yy * width + xx];
            sum += d_mask[idx] * pixel;
            if (filterType == FILTER_SOBEL) sum2 += d_mask2[idx] * pixel;
        }
    }
    out[iy * width + ix] = combineAndClamp(sum, sum2, filterType);
}

/* launches the core kernel plus one kernel per border strip
   (top, bottom, left, right) so together they cover the image once */
void runRegionSegmented(unsigned char* d_in, unsigned char* d_out,
    int width, int height, int radius, int filterType, dim3 threads) {
    if (width <= 2 * radius || height <= 2 * radius) { /* block to handle small images, even smaller than the mask itself*/
        dim3 blocks(DIVUP(width, threads.x), DIVUP(height, threads.y));
        applyFilterGPU_border << <blocks, threads >> > (d_in, d_out, width, height, radius, filterType,
            0, 0, width, height);
        return;
    }

    dim3 blocksCore(DIVUP(width - 2 * radius, threads.x), DIVUP(height - 2 * radius, threads.y));
    applyFilterGPU_core << <blocksCore, threads >> > (d_in, d_out, width, height, radius, filterType);

    dim3 blocksTop(DIVUP(width, threads.x), DIVUP(radius, threads.y));
    applyFilterGPU_border << <blocksTop, threads >> > (d_in, d_out, width, height, radius, filterType,
        0, 0, width, radius);

    dim3 blocksBottom(DIVUP(width, threads.x), DIVUP(radius, threads.y));
    applyFilterGPU_border << <blocksBottom, threads >> > (d_in, d_out, width, height, radius, filterType,
        0, height - radius, width, radius);

    dim3 blocksLeft(DIVUP(radius, threads.x), DIVUP(height - 2 * radius, threads.y));
    applyFilterGPU_border << <blocksLeft, threads >> > (d_in, d_out, width, height, radius, filterType,
        0, radius, radius, height - 2 * radius);

    dim3 blocksRight(DIVUP(radius, threads.x), DIVUP(height - 2 * radius, threads.y));
    applyFilterGPU_border << <blocksRight, threads >> > (d_in, d_out, width, height, radius, filterType,
        width - radius, radius, radius, height - 2 * radius);
}

/* largest |a[k]-b[k]| over all pixels, used for every correctness check below */
int maxAbsDiff(unsigned char* a, unsigned char* b, int n) {
    int m = 0;
    for (int k = 0; k < n; k++) {
        int diff = abs((int)a[k] - (int)b[k]);
        if (diff > m) m = diff;
    }
    return m;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        printf("Usage: %s input.pgm <gaussian|laplacian|sobel> out_cpu.pgm out_naive.pgm out_shared.pgm out_seg.pgm\n", argv[0]);
        return 1;
    }

    FilterType filterType = parseFilterType(argv[2]);
    /* gaussian uses the compile-time RADIUS; laplacian/sobel are fixed 3x3 kernels, effective radius = 1.
       This is always <= RADIUS (default 2), so the shared-memory tile
       (sized off RADIUS) is never overrun. */
    int radius = (filterType == FILTER_GAUSSIAN) ? RADIUS : 1;

    Image* img = readPGM(argv[1]);
    int width = img->width, height = img->height;
    int npixel = width * height;
    size_t nbytes = npixel * sizeof(unsigned char);

    printf("Image %dx%d, filter=%s, radius=%d (mask %dx%d)\n",
        width, height, filterName(filterType), radius, 2 * radius + 1, 2 * radius + 1);

    float mask[MASK_WIDTH * MASK_WIDTH] = { 0 };
    float mask2[MASK_WIDTH * MASK_WIDTH] = { 0 };
    switch (filterType) {
    case FILTER_GAUSSIAN:  generateGaussianMask(mask, radius); break;
    case FILTER_LAPLACIAN: generateLaplacianMask(mask); break;
    case FILTER_SOBEL:     generateSobelMasks(mask, mask2); break;
    }

    unsigned char* out_cpu = (unsigned char*)malloc(nbytes);
    unsigned char* out_naive = (unsigned char*)malloc(nbytes);
    unsigned char* out_shared = (unsigned char*)malloc(nbytes);
    unsigned char* out_seg = (unsigned char*)malloc(nbytes);

    // Time variables
    TimePoint start_time;
    double elapsed_time_gpu = 0;
    double elapsed_time_cpu = 0;
    start_time = std::chrono::high_resolution_clock::now();
    applyFilterCPU(img->data, out_cpu, width, height, mask, mask2, radius, filterType);
    compute_elapsed_time(start_time, elapsed_time_cpu);
    printf("CPU:                     %f s\n", elapsed_time_cpu);

    unsigned char* d_in, * d_out;
    CHECK(cudaMalloc((void**)&d_in, nbytes));
    CHECK(cudaMalloc((void**)&d_out, nbytes));
    CHECK(cudaMemcpy(d_in, img->data, nbytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(d_mask, mask, sizeof(mask)));
    CHECK(cudaMemcpyToSymbol(d_mask2, mask2, sizeof(mask2)));

    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks(DIVUP(width, threads.x), DIVUP(height, threads.y));

    start_time = std::chrono::high_resolution_clock::now();
    applyFilterGPU_naive << <blocks, threads >> > (d_in, d_out, width, height, radius, filterType);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    compute_elapsed_time(start_time, elapsed_time_gpu);
    CHECK(cudaMemcpy(out_naive, d_out, nbytes, cudaMemcpyDeviceToHost));
    printf("GPU naive:               %f s  (%.2fx, maxdiff=%d)\n",
        elapsed_time_gpu, elapsed_time_cpu / elapsed_time_gpu, maxAbsDiff(out_cpu, out_naive, npixel));

    start_time = std::chrono::high_resolution_clock::now();
    applyFilterGPU_shared << <blocks, threads >> > (d_in, d_out, width, height, radius, filterType);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    compute_elapsed_time(start_time, elapsed_time_gpu);
    CHECK(cudaMemcpy(out_shared, d_out, nbytes, cudaMemcpyDeviceToHost));
    printf("GPU shared:              %f s  (%.2fx, maxdiff=%d)\n",
        elapsed_time_gpu, elapsed_time_cpu / elapsed_time_gpu, maxAbsDiff(out_cpu, out_shared, npixel));

    start_time = std::chrono::high_resolution_clock::now();
    runRegionSegmented(d_in, d_out, width, height, radius, filterType, threads);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    compute_elapsed_time(start_time, elapsed_time_gpu);
    CHECK(cudaMemcpy(out_seg, d_out, nbytes, cudaMemcpyDeviceToHost));
    printf("GPU region-segmented:    %f s  (%.2fx, maxdiff=%d)\n",
        elapsed_time_gpu, elapsed_time_cpu / elapsed_time_gpu, maxAbsDiff(out_cpu, out_seg, npixel));

    /* naive and region-segmented run on the same device with the same math,
       so this one should be exactly 0 (the maxdiffs above can be 0-1 just
       from ordinary CPU/GPU floating-point rounding) */
    printf("GPU naive vs GPU segmented: maxdiff=%d\n", maxAbsDiff(out_naive, out_seg, npixel));

    writePGM(argv[3], out_cpu, width, height, img->maxval);
    writePGM(argv[4], out_naive, width, height, img->maxval);
    writePGM(argv[5], out_shared, width, height, img->maxval);
    writePGM(argv[6], out_seg, width, height, img->maxval);

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    free(out_cpu); free(out_naive); free(out_shared); free(out_seg);
    free(img->data); free(img);
    return 0;
}
