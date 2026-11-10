# CUDA_for_2D_filters
Project of Advanced Computer Architecture
# GPU-Accelerated Image Filtering with CUDA

A CUDA implementation of 2D convolution-based image filtering (Gaussian blur, Laplacian edge detection, Sobel edge detection), comparing a sequential CPU baseline against three GPU execution strategies: naive, shared-memory tiled, and region-segmented (core/border split).

Project for the *Advanced Computer Architectures* course, Computer Engineering, University of Pavia (A.Y. 2025/2026).

## Overview

Every output pixel is computed as a weighted sum over a `(2r+1) x (2r+1)` neighborhood:

```
out(x, y) = sum_{i=-r}^{r} sum_{j=-r}^{r} w(i, j) * in(x+i, y+j)
```

Three filters share this formula through a single kernel architecture (`combineAndClamp`, marked `__host__ __device__` so CPU and GPU perform identical arithmetic):

- **Gaussian blur** — mask built at runtime, size `2*RADIUS+1` (`RADIUS` is a compile-time constant, default 2, overridable with `-DRADIUS=N`), normalized to sum to 1.
- **Laplacian** — fixed, unnormalized `3x3` mask, radius always 1. Output is `|sum|`.
- **Sobel** — two fixed `3x3` gradient masks `Gx`/`Gy`, radius always 1. Output is the gradient magnitude `sqrt(Gx^2 + Gy^2)`.

and four execution strategies, selected at compile time by which kernel is launched:

| Strategy | Kernel(s) | Idea |
|---|---|---|
| CPU baseline | `applyFilterCPU` | Sequential triple-nested loop; correctness reference and speed-up baseline |
| GPU naive | `applyFilterGPU_naive` | One thread per pixel, re-reads every neighbor from global memory |
| GPU shared-memory | `applyFilterGPU_shared` | Each block loads its tile + halo of `radius` pixels into shared memory once, reused by every thread in the block |
| GPU region-segmented | `applyFilterGPU_core` / `applyFilterGPU_border` | Core pixels (window fully inside the image) skip the per-tap bounds check that border pixels still need (Chauhan, BEING 2018) |

Border handling (CPU and all three GPU variants): replicate / clamp-to-edge.

## Requirements

- CUDA Toolkit (developed/tested against CUDA 11.2) and an NVIDIA GPU (benchmarks in the report were collected on a GeForce GTX 1050).
- A C++ compiler with CUDA support (`nvcc`); on Windows, Visual Studio works too (`png_pgm_convert.cpp` builds as a separate, CPU-only console project with `cl`).
- No external runtime dependencies for image conversion: `png_pgm_convert.cpp` only needs the three header-only `stb_*.h` files alongside it at build time.

## Building and running

### Compile

```bash
nvcc -O3 kernel.cu -o image_filter
```

To test a different Gaussian radius without touching the source:

```bash
nvcc -O3 -DRADIUS=20 kernel.cu -o image_filter_r20
```

### Run

```
./image_filter input.pgm <gaussian|laplacian|sobel> out_cpu.pgm out_naive.pgm out_shared.pgm out_seg.pgm
```

`kernel.cu` only reads/writes binary PGM (P5). To work directly with PNG/JPEG photos, build the converter once:

```bash
cl /O2 png_pgm_convert.cpp /Fe:png_pgm_convert.exe   # Visual Studio, or an equivalent g++/clang++ build
```

and use it to go PNG -> PGM before filtering, and PGM -> PNG after:

```
png_pgm_convert.exe to_pgm input.png input.pgm [width height]
png_pgm_convert.exe to_png out_naive.pgm out_naive.png
```

### Windows helper scripts

Both scripts drive `image_filter.exe` and `png_pgm_convert.exe` together so the PNG round-trip never has to be done by hand:

- **`run_filter.bat image.png [gaussian|laplacian|sobel] [width height]`** — converts one image, runs all four implementations with the chosen filter (default: gaussian), converts the four outputs back to PNG, and opens them.
- **`run_benchmark_suite.bat image.png`** — runs the full 9-configuration suite (3 filters x {native, 1024x1024, 2048x2048} resolutions), 10 repetitions each, and logs every run to `benchmark_log_<image>.txt` for later mean/standard-deviation analysis.

## Correctness

After computing the CPU reference and each GPU output, every pixel is compared (`maxAbsDiff`). Across all filters, resolutions, and repeated runs, the maximum observed CPU-vs-GPU difference was never greater than 1 gray level out of 255 (exactly 0 for Laplacian and Sobel), consistent with floating-point rounding in the Gaussian's 25-term sum. Naive and region-segmented outputs are bit-for-bit identical (`maxdiff=0`), as expected since they perform the same arithmetic.

## Results (summary)

Measured on an NVIDIA GeForce GTX 1050, Gaussian at radius `r=2` (`5x5` mask, comparable workload to the fixed `3x3` Laplacian/Sobel masks):

| Filter | Resolution | CPU (ms) | GPU naive (ms) | GPU shared (ms) | GPU region-seg. (ms) |
|---|---|---|---|---|---|
| Gaussian | 1024x1024 | 65.90 | 0.649 | 0.577 | 0.646 |
| Laplacian | 1024x1024 | 23.46 | 0.330 | 0.321 | 0.326 |
| Sobel | 1024x1024 | 25.09 | 0.365 | 0.358 | 0.362 |
| Gaussian | 2048x2048 | 263.25 | 2.393 | 2.212 | 2.201 |
| Laplacian | 2048x2048 | 95.20 | 1.199 | 1.207 | 1.129 |
| Sobel | 2048x2048 | 103.15 | 1.311 | 1.335 | 1.250 |

Shared memory is consistently the fastest GPU variant and its advantage over naive *grows* with the mask radius (hardware-counter profiling attributes this to memory traffic, not occupancy — all three GPU kernels reach 92-96% occupancy). Region-segmented never outperforms naive at the radii tested: its branch-elimination benefit is cancelled out by the overhead of launching four extra border kernels, which profiling shows running at as low as 15% warp execution efficiency. Sweeping the Gaussian radius from 2 to 20 shows speed-up peaking around `r=6` (~164x) rather than growing indefinitely.

Full methodology, edge-case testing, `nvprof` hardware-counter analysis, and discussion are in [`ACA_report.pdf`](ACA_report.pdf).

## Author

Fabio Colombo — Computer Engineering, University of Pavia.

## AI usage declaration

As this project represents a first practical exposure to GPU parallel programming and CUDA architecture, generative AI tools were consulted as an educational guide: to clarify theoretical concepts, and to assist in writing LaTeX/plotting code for the report and presentation figures, and this README. No narrative text was copied or automatically generated for the technical report; all explanations, architectural analyses, and the entire codebase were authored, debugged, and benchmarked directly by the author.
