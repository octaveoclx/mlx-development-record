# MLX OpenCL Backend – Progress & Features

This document summarizes the current state of the MLX and PyTorch OpenCL backend, highlighting key features, implemented primitives, and the overall progress. The backend aims to provide a complete, high‑performance OpenCL implementation of MLX’s core operations as well as PyTorch full compatibility, with a focus on portability, distributed training and top hardware performance.
---
26/12/2026

GEMM

<img width="2244" height="1452" alt="clcutlass_gemm_i7_1165g7_all" src="https://github.com/user-attachments/assets/a237833c-55ab-41c9-bc85-46352361513f" />

Better than Jensen's？

<img width="3256" height="1320" alt="clcutlass_gemm_rtx4070_panels" src="https://github.com/user-attachments/assets/58a8a12c-abd0-420a-bc3b-0fdb32b1065d" />


23/12/2026


https://github.com/user-attachments/assets/d80b4333-659e-40ee-a7ad-8252a44d3153



21/12/2026

Bring OpenCL back to Blender Cycles 5.x and perform better than original.

Don't blame the team for dropping out OpenCL, because it is really not easy to do so.

<img width="1726" height="1140" alt="截图 2026-12-21 22-34-23" src="https://github.com/user-attachments/assets/85a992c1-2cdd-4b3d-b644-755a6bf5b881" />


	# 1. 启用零拷贝显存直连 Vulkan 硬件光追 + 零依赖 FP16 神经降噪
	export LD_LIBRARY_PATH=/home/jc/prismcl/build:/home/jc/cycles_deps/lib:$LD_LIBRARY_PATH
	export CYCLES_PRISMCL_RT_MODE=vk_hwrt          # 可选: vk_hwrt | cwbvh8 | bvh2
	export CYCLES_PRISMCL_GSPLAT_CRISP=1           # 可选: 启用 NuRec 无光晕 3DGS 锐利模式
	
	/home/jc/blender-prismcl-build/bin/cycles \
	  --background --device OPENCL --denoise prismcl_neural \
	  --samples 32 --width 1280 --height 720 \
	  --output render.png scene.xml
  

---

## I. Overall Positioning & Capabilities

- **Specification Compliance**: Implements **OpenCL 3.0 / 3.1.2 `FULL_PROFILE` + SPIR-V 1.0–1.6**, and goes significantly beyond traditional vendor OpenCL 1.2/3.0 drivers in AI tensor cores, low-bit quantization (`FP8`/`FP4`/`BF16`), Command Buffers, USM, GPU indirect dispatch, hardware ray tracing, and heterogeneous NPU/ANE execution (for example, official NVIDIA and macOS OpenCL drivers remain stuck at OpenCL 1.2—without SPIR-V, Sub-groups, USM, or Tensor Cores).
- **Verified Real-World Ecosystem Coverage**: Runs unmodified **Intel oneAPI DPC++ SYCL (`spir64`)**, **OpenVINO (`intel_gpu` plugin)**, **oneDNN**, **CLBlast**, **VkFFT**, **clcutlass**, **AnyMAGMA**, **AnySparse**, **AnyArray**, **MLX-XCL**, **Torch-XCL**, and **Triton-XCL** across all four major vendors (**NVIDIA / AMD / Intel / Apple**).
- **Tiered Compilation & Native Execution**: PrismCL maps directly to native **CUDA / HIP / Level Zero / Vulkan BDA** instruction streams. On Vulkan BDA, standard SPIR-V takes the **Tier-1 direct binary lowering** path (**13×–88×** faster cold compilation than GLSL; `256³` SYCL GEMM on AMD RADV reaches **0.073 ms**), while complex OpenCL C falls back cleanly to **Tier-2 GLSL** lowering.

---

## II. Core OpenCL Feature Support Matrix (`1.2 → 2.0 → 3.0 → 3.1.2`)

| Spec Generation | Core Features / Feature Macros | Support Status (PrismCL / PolyCL / MoltenCL) | Priority | Typical Use Cases |
| :--- | :--- | :--- | :---: | :--- |
| **OpenCL 1.2 Core** | Full OpenCL C 1.2, 1D/2D/3D NDRange, Buffer/SubBuffer/Rect copies, Events/Callbacks/Out-of-Order queues, multi-device contexts, program binary caching & compile/link | **Full support** (including `clCreateProgramWithBinary` round-trip and cross-queue event synchronization) | ★★★★★ | General-purpose GPU scientific computing, classic OpenCL software (CLBlast, Hashcat, FFmpeg, cryptography, physics simulation) |
| **OpenCL 1.2 Images** | `__opencl_c_images`, `__opencl_c_read_write_images`, `__opencl_c_3d_image_writes`, 1D/2D/3D/Array images & samplers (incl. BGRA/sRGBA/FP16) | **Full support** (hardware GPU texture/surface paths; NPU devices report unsupported per spec) | ★★★★☆ | Image processing, medical CT/MRI reconstruction, computer vision (OpenCV / SIFT / optical flow), video filtering |
| **OpenCL 2.0/3.0 Memory & Atomics** | SVM (Coarse/Fine-Grain Buffer + Atomics), `__opencl_c_generic_address_space`, `__opencl_c_atomic_order_acq_rel` / `seq_cst`, `__opencl_c_atomic_scope_device` / `all_devices` | **Full support** (MoltenCL leverages Apple unified memory for zero-copy SVM/USM) | ★★★★★ | Modern C++/SYCL pointer-based data structures, lock-free queues/histograms, sparse matrix construction, distributed one-sided RMA (`clCCL` / `Iris-XCL`) |
| **OpenCL 2.0/3.0 Parallel Primitives** | Non-Uniform Work-Groups (non-divisible global sizes), `__opencl_c_work_group_collective_functions` (work-group reduce/scan/broadcast), program-scope global variables | **Full support** | ★★★★★ | Deep learning operators (LayerNorm / Softmax / TopK), parallel sorting & prefix sums, padding-free kernel dispatch |
| **OpenCL 2.0/3.0 Device-Side Enqueue** | `__opencl_c_device_enqueue` (Device-Side Enqueue, inline blocks, recursive child kernels, device queues) | Supported in **PrismCL / MoltenCL** (disableable via env var; unsupported devices report unsupported per spec) | ★★☆☆☆ | Recursive divide-and-conquer (GPU Quicksort), adaptive mesh/octree refinement (largely superseded in industry by Indirect Dispatch + Persistent Kernels) |
| **OpenCL 2.1/3.1 SPIR-V** | Mandatory SPIR-V 1.0–1.6 ingestion (`clCreateProgramWithIL`, `clSetProgramSpecializationConstant`, structured CFG) | **Full support** (native ingestion on PrismCL Level Zero, Tier-1 direct binary lowering on Vulkan BDA, structured translation on CUDA/HIP/MoltenCL) | ★★★★★ | SYCL / oneAPI DPC++, Rust-GPU, Triton/MLIR backends, unified cross-language binary distribution |
| **OpenCL 3.1.2 Extended Capabilities** | 64-bit grids exceeding 4B threads (`> 2^32` work-items), OpenCL C 3.0 feature queries, OpenCL MPS multi-process sharing daemon (`prismcl_mpsd`) | Native support in **PrismCL** | ★★★★☆ | Large-scale multi-process inference serving, ultra-large-scale scientific mesh simulations |
| **Explicitly Unimplemented Features** | Pipes (`CL_DEVICE_PIPE_SUPPORT = FALSE`), Sub-Device hardware partitioning (`PARTITION = 0`), Sub-group Independent Forward Progress (`IFP = FALSE`) | Explicitly reported as unsupported per spec | ★★☆☆☆ | Only relied upon by a handful of FPGA streaming pipelines or CPU core-pinning workloads |

---

## III. Detailed Breakdown of Supported OpenCL Extensions

### A. Platform Discovery, SPIR-V Ecosystem & Compilation Tuning

| Extension | Description | Priority | Typical Use Cases | Driver Coverage |
| :--- | :--- | :---: | :--- | :--- |
| `cl_khr_icd` | Khronos ICD loader protocol enabling multi-vendor OpenCL drivers to coexist on the same system | ★★★★★ | All Linux/Windows OpenCL runtime distributions | PrismCL / PolyCL / MoltenCL |
| `cl_khr_extended_versioning` | Standardized semantic version queries via `cl_name_version` (platforms, devices, extensions, OpenCL C features) | ★★★★☆ | Capability probing in modern OpenCL 3.0+ frameworks (SYCL, OpenVINO, `clinfo`) | All |
| `cl_khr_il_program` | Creates programs directly from SPIR-V intermediate representation binaries (core in OpenCL 2.1+) | ★★★★★ | Intel oneAPI SYCL, MLIR, Clang/LLVM ahead-of-time compiled kernels | All |
| `cl_khr_spirv_queries` | Mandatory in OpenCL 3.1; queries supported SPIR-V extended instruction sets, SPIR-V extensions, and capabilities | ★★★★★ | SYCL / DPC++, runtime SPIR-V feature negotiation (e.g., FP16/BF16/AtomicF32/Subgroups) | All |
| `cl_khr_expect_assume` | Passes branch probability and value-range assumptions to the compiler (`__builtin_expect` / `assume`) | ★★★☆☆ | LLVM-optimized SPIR-V from SYCL (DPC++ frequently emits `AssumeTrueKHR`) | PrismCL |
| `cl_khr_suggested_local_work_size` | Queries the driver for an optimal local work-group size based on kernel register/SLM occupancy | ★★★★☆ | General auto-tuning frameworks, default SYCL `nd_range` scheduling | All |
| `cl_khr_device_uuid` / `cl_khr_pci_bus_info` | Exposes the GPU's 16-byte hardware UUID and PCIe topology (`Domain`/`Bus`/`Device`) | ★★★★☆ | Topology-aware multi-GPU communication (`clCCL`), cross-API physical device matching with Vulkan/CUDA | PrismCL (both) / PolyCL & MoltenCL (UUID) |

---

### B. Memory Model, Low-Latency Graph Execution & GPU Autonomous Dispatch

| Extension | Description | Priority | Typical Use Cases | Driver Coverage |
| :--- | :--- | :---: | :--- | :--- |
| `cl_intel_unified_shared_memory` (USM) | Unified Host / Device / Shared pointer allocations (`clDeviceMemAllocINTEL`, etc.) with pointer arithmetic and pointers inside structs | ★★★★★ | SYCL USM, OpenVINO, PyTorch/MLX tensor memory pools, `clCCL` symmetric-heap RMA (one of the most critical modern OpenCL extensions) | All (unified implementation across NVIDIA/AMD/Intel/Apple) |
| `cl_khr_command_buffer` + `cl_khr_command_buffer_mutable_dispatch` | Records and replays full GPU command graphs (mapped to hardware CUDA Graphs / HIP Graphs / Vulkan Secondary CmdBufs / Metal ICBs), supporting in-place argument/grid updates without re-recording | ★★★★★ | Token-by-token LLM decoding (eliminating CPU launch overhead for small kernels), iterative PDE/linear solvers, static deep learning graphs | All |
| `cl_khr_byte_addressable_store` | Enables direct byte/half-word (`char` / `short`, 8/16-bit) writes from kernels | ★★★★★ | Quantized weight packing, LZ4/Bitshuffle decompression, string/cryptographic workloads, essential for virtually all modern kernels | All |
| `cl_mcl_gpu_address` / `cl_polycl_gpu_address` | Queries the 64-bit device virtual address (GPU VA / BDA) of a `cl_mem` object | ★★★★☆ | Bindless pointer arrays, custom fused Triton/MLX kernels, GPU-side linked lists & BVH trees | All |
| `cl_mcl_indirect_dispatch` / `cl_polycl_indirect_dispatch` | Allows GPU kernels to write dispatch dimensions and trigger `clEnqueueNDRangeKernelIndirect` with zero CPU synchronization | ★★★★☆ | Dynamic MoE routing, sparse non-zero stream compaction (`find`/SpGEMM), ray-tracing secondary bounces, particle simulations | All |
| `cl_prism_peer_to_peer` | Cross-GPU P2P capability probing, enablement, and direct device-to-device copies (NVLink / PCIe P2P / XGMI) | ★★★★☆ | Multi-GPU distributed training/inference, tensor-parallel collectives (`clCCL`) | PrismCL |

---

### C. Sub-groups (Warp / Wavefront), Atomics & Bit Operations

| Extension | Description | Priority | Typical Use Cases | Driver Coverage |
| :--- | :--- | :---: | :--- | :--- |
| `cl_khr_subgroups` + `cl_khr_subgroup_extended_types` | Hardware Warp/Wavefront/SIMDgroup collectives (reduce, scan, broadcast) with 8/16/64-bit and vector type support | ★★★★★ | FlashAttention, GEMM, Softmax, LayerNorm, prefix sums, sparse SpMV — cornerstone of modern high-performance GPU kernels | All |
| `cl_khr_subgroup_shuffle` / `shuffle_relative` / `rotate` | Direct register-to-register data exchange between lanes within a sub-group (bypassing SLM) | ★★★★★ | Register-level butterfly reductions, sliding-window convolutions, matrix transposes, bitonic sort | All |
| `cl_khr_subgroup_ballot` / `non_uniform_vote` / `non_uniform_arithmetic` / `clustered_reduce` | Sub-group voting (`any`/`all`), ballot bitmasks, divergence-safe non-uniform reductions, and clustered reductions (e.g., 4/8/16-lane clusters) | ★★★★★ | Sparse CSR-Vector SpMV, stream compaction, graph algorithms (BFS/PageRank), ray-tracing ray sorting | All |
| `cl_khr_extended_bit_ops` | Hardware bitfield extract/insert (`bitfield_extract`/`insert`) and bit reversal (`bit_reverse`) | ★★★☆☆ | FFT bit-reversal, Bitshuffle-LZ4 decompression, hashing/compression codecs, quantized unpacking (`INT4`/`FP4`) | All |
| `cl_khr_global/local_int32_base/extended_atomics` + `cl_khr_int64_base/extended_atomics` | 32-bit and 64-bit integer atomic add/sub, CAS, bitwise, and min/max operations in global & local memory | ★★★★★ | Histograms, sparse matrix assembly, graph traversal, parallel work queues, lock-free hash tables | All |
| `cl_ext_float_atomics` | FP32 / FP64 floating-point atomic add and min/max (`atomic_fetch_add` / `min` / `max`) in global & local memory | ★★★★★ | Deep learning backward gradient accumulation, `scatter_add`, SYCL `atomic_ref<float>`, FEM assembly, particle-in-cell (SPH/PIC) interpolation | All *(Note: Intel Gen12 Vulkan ANV lacks hardware `VK_EXT_shader_atomic_float`; supported via Level Zero)* |

---

### D. Floating-Point Precision, Low-Bit Quantization & Matrix / Tensor Cores

| Extension | Description | Priority | Typical Use Cases | Driver Coverage |
| :--- | :--- | :---: | :--- | :--- |
| `cl_khr_fp16` | IEEE-754 half-precision (`half`) storage and arithmetic | ★★★★★ | Deep learning training/inference, HDR imaging, mixed-precision iterative scientific solvers | All |
| `cl_khr_fp64` | IEEE-754 double-precision (`double`) arithmetic | ★★★★★ | Scientific computing & engineering simulation (AnyMAGMA, FEM/CFD, molecular dynamics, quantitative finance, Octave/MATLAB `double`) | All *(GPUs without native FP64 such as Intel Xe / Apple GPU automatically provide software/emulated DF64 support)* |
| `cl_intel_bfloat16_conversions` / `cl_apple_bfloat16` | Brain Float 16 (`bfloat16`) conversions and primitives | ★★★★★ | LLM training & inference (standard weight/activation format for Llama, Qwen, DeepSeek) | All |
| `cl_khr_integer_dot_product` | Hardware 4×8-bit integer dot-product instructions (`DP4A` / `sdot` / `udot`) | ★★★★★ | INT8/INT4 quantized inference (OpenVINO, `llama.cpp`, ONNX Runtime), computer vision descriptor matching | All |
| `cl_polycl_fp8` / `cl_polycl_fp4` | OCP FP8 (`E4M3` / `E5M2`) and FP4 (`MXFP4` / `E2M1`) low-bit floating-point types and conversions | ★★★★☆ | Next-generation low-bit LLM inference & quantized GEMM (DeepSeek-V3 FP8, Blackwell FP4) | All |
| `cl_polycl_coop_matrix` (incl. `_i8` / `_i4` / `_fp8` / `_fp4`) & `cl_apple_simdgroup_matrix*` | Unified cross-vendor cooperative matrix / tensor core abstraction (lowered to NVIDIA Tensor Core WMMA/MMA, AMD WMMA/MFMA, Vulkan `VK_KHR_cooperative_matrix`, Intel XMX, and Apple `simdgroup_matrix`) | ★★★★★ | High-performance GEMM (`clcutlass`), FlashAttention, Conv2D/Transformer inference acceleration (the primary determinant of peak AI throughput) | All *(automatically exposes FP16/BF16/INT8/INT4/FP8/FP4 per hardware; older GPUs without matrix cores fall back cleanly to emulation tagged `_emulated`)* |

---

### E. Intel Ecosystem Dialect Compatibility Extensions (Enabling OpenVINO / oneDNN / SYCL)

| Extension | Description | Priority | Typical Use Cases | Driver Coverage |
| :--- | :--- | :---: | :--- | :--- |
| `cl_intel_subgroups` + `_short` / `_char` / `_long` | Intel sub-group shuffles and cross-lane block I/O (`intel_sub_group_block_read`/`write*`) | ★★★★★ | OpenVINO `intel_gpu` plugin, oneDNN, and a wide body of Intel open-source OpenCL kernels | All *(full semantically equivalent software emulation on non-Intel GPUs)* |
| `cl_intel_required_subgroup_size` | Allows kernels to specify a required sub-group width via attribute (e.g., `intel_reqd_sub_group_size(16)`) | ★★★★☆ | OpenVINO, Intel SYCL-tuned kernels, reductions/GEMMs hardcoded to specific warp/wavefront widths | All |
| `cl_intel_subgroup_local_block_io` / `cl_intel_subgroup_2d_block_io` | Local memory and 2D matrix block-level cooperative load/store primitives | ★★★★☆ | OpenVINO convolutions/GEMM, Xe2/XMX-style tiled matrix loads | All *(2D block I/O enabled on CUDA/HIP/PolyCL/MoltenCL)* |
| `cl_intel_subgroup_matrix_multiply_accumulate` | Intel DPAS / XMX sub-group matrix multiply-accumulate primitives (cross-vendor mapped to Tensor Core / WMMA / `simdgroup_matrix`) | ★★★★☆ | Running OpenVINO `intel_gpu` unmodified directly on NVIDIA / AMD / Apple GPUs | PrismCL (CUDA/HIP/Intel XMX), PolyCL, MoltenCL |
| `cl_intel_device_attribute_query` | Queries Intel GPU device ID, IP version, and Slice/Subslice/EU topology (`CL_DEVICE_ID_INTEL`, etc.) | ★★★☆☆ | Intel SYCL (`ext_intel_device_id`) and OpenVINO hardware generation detection | PrismCL (native on Intel Level Zero + Intel Vulkan BDA; virtualized Xe2 topology on CUDA/HIP with `PRISMCL_OPENVINO_XMX=1`) |

---

### F. Image Extensions, Hardware Ray Tracing & Heterogeneous NPU/ANE

| Extension | Description | Priority | Typical Use Cases | Driver Coverage |
| :--- | :--- | :---: | :--- | :--- |
| `cl_khr_image2d_from_buffer` | Creates zero-copy 2D Image views directly over standard 1D `cl_mem` buffers | ★★★★☆ | Texture-cache reuse for deep learning feature maps, zero-copy video frame filtering, OpenCV | All |
| `cl_khr_3d_image_writes` | Allows kernels to write directly to 3D volumetric textures (`write_imagef`) | ★★★☆☆ | 3D medical volume rendering, 3D CT reconstruction, fluid/volumetric fog simulation | All |
| `cl_mlx_ray_query` / `cl_mcl_ray_query` / `cl_polycl_ray_query` | Builds/updates BLAS/TLAS acceleration structures and executes hardware inline ray queries (`Closest` / `Occluded` / `All-Hits`) directly inside OpenCL kernels | ★★★☆☆ | Real-time ray tracing, physics collision detection, acoustic/EM ray tracing, NeRF/3DGS volume rendering | PrismCL / PolyCL (Vulkan RT pipeline) / MoltenCL (Metal Raytracing) |
| `cl_mlx_npu_accelerator` / `cl_polycl_npu_accelerator` / `cl_mcl_ane_accelerator` | Exposes Intel NPU / Apple ANE as a same-context heterogeneous `CL_DEVICE_TYPE_ACCELERATOR`, with zero-copy GPU↔NPU pipelining and built-in W4A16/SwiGLU linear kernels | ★★★☆☆ | Hybrid on-device LLM inference (offloading Prefill/Linear layers to NPU/ANE while keeping Attention on GPU) | PrismCL / PolyCL / MoltenCL |

Dec. 13 2026

Runtime tests passed 88 repos.

Wave 1 (9)：gpu-rodinia、OpenCL-Benchmark、mixbench、LuxMark (+ luxmark_bin)、aes-gcm、fahbench (+ fahbench_bin)、Hetero-Mark、gpu-cpu_stuff、wfvopencl-benchmarks

Wave 2 (12)：andreypudov_opencl-benchmarks、PSycloneBench、aes-openssl-opencl、opencl-stream、gpu-benchmark、openclopenbenchmark、clmempatterns、BFS_OpenCL、neon-benchmarks、kaijinthink_OpenCL-Benchmarks、clBool、swaptions

Wave 3 (18)：wincle_ocl、OpenDwarfs2025、clperf、langthom_pp、Mila、abhinav_gpgpu、cl_rul、MLauper_GPGPU、ompeak、Fast_Spatial_Convolution、octave_OpenCLBench、ChimbaBenchCL、ultrasound_hpc、Conways_GoL、nbody_hpc、hashcat_bench、minipeak、clflops

Wave 4 (20)：MicrobenchmarkCL、generic_opencl_sdk、GPUMemBench、BitonicSortOpenCL、MicroGPUBench、OCL_MultiDev_BW_Py、alarmclock_OCLBench、sheralskumar_gpubench、opencl_d2d_copy、gpu_perf_lab、Masa165_OCL、opencl_sobel_video、octave_parcomp_lab、C_HW_Perf_Analyzer、davesohamm_GPUBench、opti_perf、VS2019_SpMVM、cakesort、ziizouz_MPP_OCL、gavngao_hpc

Wave 5 (29)：parallel_pattern_search、OCL_MultiDev_BW_Analyzer、image_segmentation、OCL_Image_Processing、gpu_video_pipeline、HPC_Vision、prabhu_ParComp、ct_recon_gpu、Parallel_Hash_Join、cpu_gpu_parbench、ApexCore、Ising_2D_Sim、MatMul_Profiler、HamiltonianCL、pc_bench_app、genesis_2_5、texdiv、rjsingh_Benchmarks、So_cean_Mandelbrot、cppa_cl_benchmarks、opencl_mm、AutoCorrelationBench、Kristian_OCL_bench、cakemark（NPB3.3-OCL）、clbench、amd_gpu_bench、HeteroBench、gpu_pres_samples、sha256_bench


### Geekbench 7.1.0 GPU Benchmark — AMD Instinct MI50 (`gfx906`, 60 CUs, 16 GB HBM2)

> **11/11 Sub-Tests Passed Across All Backends.** Running standard OpenCL C kernels translated to Vulkan BDA, **`PrismCL (Universal Vulkan BDA)`** surpasses both AMD's official `ROCm OpenCL` driver (`+2.94%`) and `PolyCL` (`+3.53%`), reaching **96.2%** of native Vulkan (`RADV VEGA20`) performance on AMD Instinct MI50 (Ubuntu 26.04 LTS, Linux 7.0.0, Ryzen 7 5700G).

| Rank | Backend / API | Geekbench 7 GPU Score | vs. Official ROCm OpenCL | vs. Native Vulkan | Verified Result |
|---:|---|---:|---:|---:|---|
| 1 | **Native Vulkan (`RADV VEGA20`)** | **`104,749`** | `1.070x` (+7.03%) | `1.000x` | https://browser.geekbench.com/v7/gpu/495412 |
| **2** | **`PrismCL` (Universal Vulkan BDA, OpenCL 3.1.2)** | **`100,746`** | **`1.029x` (+2.94%)** | **`0.962x`** | https://browser.geekbench.com/v7/gpu/497060 |
| 3 | **Official AMD ROCm OpenCL (`amdocl64`)** | **`97,867`** | `1.000x` (baseline) | `0.934x` | https://browser.geekbench.com/v7/gpu/495385 |
| 4 | **`PolyCL` (OpenCL 3.1.2)** | **`97,308`** | `0.994x` (-0.57%) | `0.929x` | https://browser.geekbench.com/v7/gpu/495393 |
| 5 | **`PrismCL` (AMD HIP/ROCm Native, OpenCL 3.1.2)** *(pre-dispatch-opt)* | **`92,687`** | `0.947x` (-5.29%) | `0.885x` | https://browser.geekbench.com/v7/gpu/495631 |


Dec. 9 2026

### ARM64 Mobile Deployment Comparison (`mlx-xcl` vs. `torch-xcl`)

Measured on Android 14 ARM64 (`Mali-G615 MC5 r1p3`, OpenCL 3.1.2 via PolyCL):

| Metric (ARM64 Android) | `mlx-xcl` | `torch-xcl` | Comparison |
|---|---:|---:|---|
| **First-Party C++/OpenCL Codebase** | Full framework: 824 files / **308K LOC** *(OpenCL backend: 145K LOC)* | Backend extension only: 51 files / **43.5K LOC** | `torch-xcl` extension is **7× smaller** in source |
| **Own Compiled Binaries (`.so`)** | `libmlx.so` **34 MB** *(~26 MB stripped)* + `core.so` 1.8 MB + `libclmagma.so` 3.8 MB + `libclccl.so` 624 KB + `clcutlass/kernels` 1.2 MB | `torch_xcl/_C.so` **8.0 MB** + `clcutlass/kernels` 1.2 MB *(optional: `libclmagma.so` 3.8 MB, `libclccl.so` 624 KB)* | Extension binary alone is smaller for `torch-xcl` |
| **Total Deployable Runtime Footprint** | **~41 MB** *(~33 MB stripped; ~25 MB pure C++ without Python/AnyMagma/clccl; trimmable to **10–15 MB**)* | **~340 MB** *(requires upstream `torch/` **330 MB**, incl. `libtorch_cpu.so` **119 MB** + `libtorch_python.so` **22 MB**; pure C++ LibTorch still **120+ MB**)* | **`mlx-xcl` is 8–10× smaller** |
| **Cold Start (`import` + First Op)** | **`555.7 ms`** | `3,986.5 ms` | **`mlx-xcl` is 7.2× faster** |
| **Idle Peak Memory (RSS)** | **`224.3 MB`** *(even lower in pure C++ without Python)* | `583.1 MB` *(before loading any model weights)* | **`mlx-xcl` uses 2.6× less RAM** |
| **Native C++ Embedding & Cross-Compilation** | **Excellent** — self-contained C++ API, zero heavy runtime dependencies; drops straight into Android NDK / embedded Linux firmware | **Heavier** — tightly coupled to upstream PyTorch/LibTorch ABI; complex cross-compilation and exposed to upstream mobile runtime quirks | **`mlx-xcl` strongly preferred for embedded/mobile apps** |

Dec. 2 2026

IPhone
	
	Launched application with com.***CL bundle identifier.
	Waiting for the application to terminate…
	====================================================================
	
	  ***CL on iOS Real Hardware — Device & Silicon Probe
	
	====================================================================
	
	  Host OS          : Version 27.2.1 (Build 24B156)
	
	  CPU Logical Cores: 6  |  Physical RAM: 5.56 GiB
	
	  MTLDevice        : Apple A14 GPU
	
	  Metal Families   : Apple7=YES Apple8=NO Apple9=NO Metal3=YES Raytracing=YES
	
	  CL Platform      : ***CL (Native Metal Compute & Subgroup Matrix)
	
	  CL Version       : OpenCL 3.1.2 ***CL 1.2 (Direct Metal)
	
	  CL Devices Found : 2
	
	    [0] Apple A14 GPU | CUs=4 | MaxWG=1024 | Local=32 KiB | Global=4.00 GiB
	
	        Driver : ***CL 1.2 (Metal 3/4, OpenCL 3.1.2)
	
	        Exts   : cl_khr_extended_versioning cl_khr_il_program cl_khr_byte_addressable_store cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics cl_khr_int64_base_atomics cl_khr_int64_extended_atomics cl_khr_fp16 cl_khr_fp64 cl_ext_float_atomics cl_intel_bfloat16_conversions cl_khr_integer_dot_product cl_khr_extended_bit_ops cl_khr_suggeste

Dec. 1 2026

	# [Apple M2 Max] 直接执行 clinfo -l / clinfo:
	Platform #0: ***CL (Native Metal Compute & Subgroup Matrix)
	 +-- Device #0: Apple M2 Max                            [Device Type: GPU, 38 CUs]
	 `-- Device #1: Apple Neural Engine (h14g, 16-Core)     [Device Type: Accelerator, 16 CUs]
	  Built-in kernels: ane_matmul_f16;ane_bmm_f16;ane_add_f16;ane_mul_f16;ane_relu_f16;ane_gelu_f16;ane_silu_f16;ane_softmax_f16;ane_rmsnorm_f16
	
	# [天玑 8300 平板] 直接执行 clinfo -l / clinfo:
	Platform #0: PolyCL (ARM Platform)
	 +-- Device #0: Mali-G615 MC5 r1p3                      [Device Type: GPU, 5 CUs]
	 `-- Device #1: MediaTek APU (mtk-neuron_shim v7.2.4, Hardware NPU + ARM64 NEON Neural) [Device Type: Accelerator, 8 CUs]
	  Driver Version  : 3.1.2-nnapi-7.2.4
	  Built-in kernels: ane_matmul_f16;ane_bmm_f16;ane_add_f16;ane_mul_f16;ane_relu_f16;ane_gelu_f16;ane_silu_f16;ane_softmax_f16;ane_rmsnorm_f16

	[Test 1] Device #0 (GPU)         : Mali-G615 MC5 r1p3 (5 CUs)
	[Test 1] Device #1 (ACCELERATOR) : MediaTek APU (mtk-neuron_shim v7.2.4, Hardware NPU + ARM64 NEON Neural) (8 CUs)
	[Test 2] Zero-Copy AlignedPtr=0xb400007c74fa3000, GPU_VA=0x5fffe72000, HostPtr(GPU==NPU)=0xb400007c74fa3000 PASS
	[Test 3] Async Zero-Copy Pipeline (GPU pre -> NPU MatMul -> NPU SiLU -> GPU post): max_err=0.00011 PASS
	[Test 4] NPU Softmax + Plain clCreateBuffer Fallback: row0_sum=0.99996 PASS
	[Test 5] Custom .onnx via clCreateProgramWithBinary (Add+Relu): y[0]=2.25, y[1]=0.00 PASS
	--------------------------------------------------------------------------
	  [Test 6] Heterogeneous GPU + PolyCL NPU Co-Execution Benchmark (FP16)
	--------------------------------------------------------------------------
	  Solo GPU (1024^3 Tiled GEMM)                :   32.97 GFLOPS (65.130 ms/op)
	  Solo NPU (Cache-Resident Linear 1024x512)   :   88.17 GFLOPS (12.178 ms/op, 含 OpenCL map/transpose)
	  Concurrent GPU + NPU Co-Execution           :   64.14 GFLOPS (1.95x vs Solo GPU)
	--------------------------------------------------------------------------
	[Test 7] NPU Fused RMSNorm (`ane_rmsnorm_f16`): max_err=0.00048 PASS
	[Test 8] NPU Quantized Linear (APU 780 HW): W8A16 max_err=0.00002, W4A16 max_err=0.00015 PASS
	[Test 9] NPU Fused W4A16 SwiGLU MLP (APU 780 6-Op Fused Graph): got=124.6875, ref=124.5866, rel_err=0.00081 PASS
	
	[ALL PASS] PolyCL GPU <-> NPU Zero-Copy Interop Suite succeeded (0 errors)!
	ALL POLYCL TESTS PASSED (failures=0)!   # 14/14 OpenCL 3.1.2 + Vulkan RayQuery + FP8
	
	| Platform / Runtime | Workload | CPU / OpenCL 1.2 Fallback Latency | OpenCL 3.0 / 3.1.2 + Command Buffer Latency | Speedup |
	| :--- | :--- | :---: | :---: | :---: |
	| **RTX 4070 Laptop (`PolyCL 3.1.2`)** | CSR SpMV (`16k`, avg\_nnz ≈ 28) | `1.726 ms` (OpenCL 1.2 Tier) | **`0.769 ms`** (Subgroup) | **2.24x** |
	| **RTX 4070 Laptop (`PolyCL 3.1.2`)** | AMGCL 3D Poisson Solve (`13.8k` DOFs) | `4.916 ms` (CPU `builtin`) | **`1.303–1.356 ms`** (`recorded=yes`) | **3.77x** |
	| **RTX 4070 Laptop (`PolyCL 3.1.2`)** | BSR-3x3 3D Elasticity AMG-PCG (`6k` DOFs) | `17.622 ms` (OpenCL 1.2 Tier) | **`9.080 ms`** (`cmdbuf=True`) | **1.94x** |
	| **Intel Iris Xe (`PolyCL 3.1.2`)** | AMGCL 3D Poisson Solve (`13.8k` DOFs) | `142.69 ms` (CPU) / `30.57 ms` (OpenCL 1.2) | **`20.304 ms`** (`recorded=yes`) | **7.03x** (vs. CPU) / **1.51x** (vs. 1.2) |
	| **Intel Iris Xe (`PolyCL 3.1.2`)** | AMGCL Single V-Cycle (`13.8k` DOFs) | `28.836 ms` (CPU) / `2.530 ms` (OpenCL 1.2) | **`1.808 ms`** (`recorded=yes`) | **15.95x** (vs. CPU) / **1.40x** (vs. 1.2) |
	| **Intel UHD (`OpenCL 3.0 NEO`)** | BSR-3x3 3D Elasticity AMG-PCG (`6k` DOFs) | `33.547 ms` (OpenCL 1.2 Tier) | **`14.644 ms`** (OpenCL 3.0 Tier) | **2.29x** |

King's Landing

	(base) a1@a1 ~ % clinfo
	Number of platforms                               2
	  Platform Name                                   ToBeNamedCL (Native Metal Compute & Subgroup Matrix)
	  Platform Vendor                                 ToBeNamedCL / Apple Metal
	  Platform Version                                OpenCL 3.1.2 ToBeNamedCL 1.2 (Direct Metal)
	  Platform Profile                                FULL_PROFILE
	  Platform Extensions                             cl_khr_icd cl_khr_extended_versioning cl_khr_il_program cl_khr_fp16 cl_khr_fp64 cl_ext_float_atomics cl_intel_bfloat16_conversions cl_khr_integer_dot_product cl_khr_extended_bit_ops cl_khr_suggested_local_work_size cl_khr_device_uuid cl_khr_spirv_queries cl_khr_command_buffer cl_khr_command_buffer_mutable_dispatch cl_khr_subgroups cl_khr_subgroup_extended_types cl_khr_subgroup_non_uniform_vote cl_khr_subgroup_ballot cl_khr_subgroup_non_uniform_arithmetic cl_khr_subgroup_shuffle cl_khr_subgroup_shuffle_relative cl_khr_subgroup_clustered_reduce cl_khr_subgroup_rotate cl_apple_simdgroup_matrix cl_ToBeNamed_coop_matrix cl_ToBeNamed_fp8 cl_intel_unified_shared_memory cl_ToBeNamed_gpu_address cl_ToBeNamed_gpu_address cl_ToBeNamed_indirect_dispatch cl_ToBeNamed_indirect_dispatch cl_apple_bfloat16 cl_mlx_ray_query cl_ToBeNamed_ray_query cl_ToBeNamed_ray_query
	  Platform Extensions with Version                cl_khr_icd                                                       0x400000 (1.0.0)
	                                                  cl_khr_extended_versioning                                       0x400000 (1.0.0)
	                                                  cl_khr_il_program                                                0x400000 (1.0.0)
	                                                  cl_khr_fp16                                                      0x400000 (1.0.0)
	                                                  cl_khr_fp64                                                      0x400000 (1.0.0)
	                                                  cl_ext_float_atomics                                             0x400000 (1.0.0)
	                                                  cl_intel_bfloat16_conversions                                    0x400000 (1.0.0)
	                                                  cl_khr_integer_dot_product                                       0x400000 (1.0.0)
	                                                  cl_khr_extended_bit_ops                                          0x400000 (1.0.0)
	                                                  cl_khr_suggested_local_work_size                                 0x400000 (1.0.0)
	                                                  cl_khr_device_uuid                                               0x400000 (1.0.0)
	                                                  cl_khr_spirv_queries                                             0x400000 (1.0.0)
	                                                  cl_khr_command_buffer                                              0x9005 (0.9.5)
	                                                  cl_khr_command_buffer_mutable_dispatch                             0x9005 (0.9.5)
	                                                  cl_khr_subgroups                                                 0x400000 (1.0.0)
	                                                  cl_khr_subgroup_extended_types                                   0x400000 (1.0.0)
	                                                  cl_khr_subgroup_non_uniform_vote                                 0x400000 (1.0.0)
	                                                  cl_khr_subgroup_ballot                                           0x400000 (1.0.0)
	                                                  cl_khr_subgroup_non_uniform_arithmetic                           0x400000 (1.0.0)
	                                                  cl_khr_subgroup_shuffle                                          0x400000 (1.0.0)
	                                                  cl_khr_subgroup_shuffle_relative                                 0x400000 (1.0.0)
	                                                  cl_khr_subgroup_clustered_reduce                                 0x400000 (1.0.0)
	                                                  cl_khr_subgroup_rotate                                           0x400000 (1.0.0)
	                                                  cl_apple_simdgroup_matrix                                        0x400000 (1.0.0)
	                                                  cl_ToBeNamed_coop_matrix                                         0x400000 (1.0.0)
	                                                  cl_ToBeNamed_fp8                                                 0x400000 (1.0.0)
	                                                  cl_intel_unified_shared_memory                                   0x400000 (1.0.0)
	                                                  cl_ToBeNamed_gpu_address                                         0x400000 (1.0.0)
	                                                  cl_ToBeNamed_gpu_address                                         0x400000 (1.0.0)
	                                                  cl_ToBeNamed_indirect_dispatch                                   0x400000 (1.0.0)
	                                                  cl_ToBeNamed_indirect_dispatch                                   0x400000 (1.0.0)
	                                                  cl_apple_bfloat16                                                0x400000 (1.0.0)
	                                                  cl_mlx_ray_query                                                 0x400000 (1.0.0)
	                                                  cl_ToBeNamed_ray_query                                           0x400000 (1.0.0)
	                                                  cl_ToBeNamed_ray_query                                           0x400000 (1.0.0)
	  Platform Numeric Version                        0xc01002 (3.1.2)
	  Platform Extensions function suffix             ToBeNamed
	  Platform Host timer resolution                  1ns
	
	  Platform Name                                   Apple
	  Platform Vendor                                 Apple
	  Platform Version                                OpenCL 1.2 (Aug  8 2026 15:27:26)
	  Platform Profile                                FULL_PROFILE
	  Platform Extensions                             cl_APPLE_SetMemObjectDestructor cl_APPLE_ContextLoggingFunctions cl_APPLE_clut cl_APPLE_query_kernel_names cl_APPLE_gl_sharing cl_khr_gl_event cl_khr_icd
	  Platform Extensions function suffix             oiw
	
	  Platform Name                                   ToBeNamedCL (Native Metal Compute & Subgroup Matrix)
	Number of devices                                 1
	  Device ID (this run)                            0x105b00798
	  Device Name                                     Apple M2 Max
	  Device Vendor                                   Apple
	  Device Vendor ID                                0x1027f00
	  Device Version                                  OpenCL 3.1.2 ToBeNamedCL
	  Device UUID                                     af5fc790-ecd9-516d-a77b-ae9c8ee62d05
	  Driver UUID                                     ed904faf-f9a5-52ba-8d22-dd8e8396707f
	  Valid Device LUID                               No
	  Device LUID                                     0000-000000000000
	  Device Node Mask                                0
	  Device Numeric Version                          0xc01002 (3.1.2)
	  Driver Version                                  ToBeNamedCL 1.2 (Metal 3/4, OpenCL 3.1.2)
	  Device OpenCL C Version                         OpenCL C 3.0 ToBeNamedCL
	  Device OpenCL C Numeric Version                 0xc00000 (3.0.0)
	  Device OpenCL C all versions                    OpenCL C                                                         0x400000 (1.0.0)
	                                                  OpenCL C                                                         0x401000 (1.1.0)
	                                                  OpenCL C                   

Nov. 27 2026

Better RT for advert.

<img width="1920" height="1080" alt="v22_preview_final_pip_1080p" src="https://github.com/user-attachments/assets/224e1452-eb1a-453a-bcf1-46da54fb199c" />


Nov. 26 2026

If you know this, you know what I am talking about.

<img width="384" height="384" alt="assembly_line_pick_place" src="https://github.com/user-attachments/assets/8b649cac-e152-4f63-950a-7b20721b82b6" />


Nov. 7 2026

H-JEPA L3

<img width="3240" height="936" alt="hjepa_run_visualization l3" src="https://github.com/user-attachments/assets/4de952c2-38fd-4ae0-ae73-6d853dcaf55b" />


Nov. 7 2026

World Model? HJEPA

<img width="2358" height="1470" alt="hjepa_run_visualization" src="https://github.com/user-attachments/assets/35fade4e-b291-4b76-99fe-1395a701ffa8" />


Nov. 6 2026

Eco Systems

### Core & Integration Layer (6)

- **MLX-OpenCL** — Core OpenCL backend runtime port for Apple's MLX array framework, enabling high-performance heterogeneous tensor computing across Intel, AMD, and diverse OpenCL accelerators.
- **mlx-lm OpenCL** — Large Language Model (LLM) inference, parameter-efficient fine-tuning (LoRA/QLoRA), and 4-bit/8-bit weight quantization optimized for the MLX-OpenCL backend.
- **mlx-comms** — Wireless communications and PHY-layer signal processing library providing GPU-accelerated 5G NR LDPC channel decoders (layered Min-Sum, BG1/BG2) with MLX tensor interop.
- **oMLX OpenCL** — High-throughput LLM serving engine featuring continuous batching, tiered KV-caching, and OpenAI-compatible API serving on MLX-OpenCL.
- **OpenCV MLX/OpenCL Bridge** — Zero-copy interoperability layer connecting OpenCV OpenCL `UMat`/`cl_mem` buffers with MLX arrays for unified computer vision pipelines.
- **AV1 OpenCL/MLX Interop** — OpenCL-accelerated AV1 video decoding, reconstruction, and direct tensor ingestion pipeline for MLX.

---

### AI, Vision, Audio & Applications Layer (19)

- **Faiss-MLX** — Dense vector similarity search, k-means clustering, and vector indexing library (Flat, IVF, PQ) adapted for GPU acceleration on MLX.
- **FastSelect** — Accelerated feature selection library for high-dimensional tabular datasets, leveraging MLX tensor operations for fast ranking and subset evaluation.
- **IsaacLab-MLX/OpenCL** — Robot simulation, reinforcement learning, and policy training environment (based on the NVIDIA Isaac Lab architecture) ported to the MLX-OpenCL foundation.
- **MLX-DLSS** — Neural rendering, super-resolution, and temporal frame-generation inference pipeline implemented natively on MLX/OpenCL.
- **OpenDDE-MLX** — All-atom biomolecular co-folding and structure prediction model rewritten in MLX, operating without PyTorch or CUDA dependencies.
- **SPLADE-MLX** — Sparse lexical and expansion models (SPLADE) for high-precision neural text and visual information retrieval natively on MLX.
- **gsplat-mlx** — Differentiable 3D Gaussian Splatting rasterization, scene reconstruction, and training pipeline accelerated on MLX/OpenCL.
- **MFLUX** — FLUX diffusion models (text-to-image generation) ported to MLX, supporting multi-resolution image synthesis and LoRA adapters.
- **mlx-audio** — Audio deep learning and processing toolkit featuring speech recognition (Whisper), audio generation, vocoders, and feature extraction.
- **mlx-boosting** — Gradient Boosted Decision Trees (GBDT) and decision forest training and inference algorithms accelerated on MLX.
- **mlx-cv** — Computer vision toolkit providing modern vision backbones (ResNet, ViT, ConvNeXt), detection heads, and augmentations for MLX.
- **mlx-drive** — Autonomous driving perception and end-to-end trajectory planning framework (SparseDriveV2 architecture) with multi-camera spatial-temporal fusion.
- **mlx-h3** — Pure MLX implementation of the MiniMax-H3 foundation models for generative text-to-video and text-to-audio inference.
- **mlx-spatial** — 3D spatial intelligence library for novel view synthesis, point cloud processing, surface reconstruction, and image-to-3D pipelines.
- **mlx-tune** — Unified model fine-tuning and parameter-efficient adaptation framework (PEFT, LoRA, QLoRA) with automated hyperparameter optimization.
- **mlx-vis** — High-performance dimensionality reduction and data visualization suite (UMAP, t-SNE, PaCMAP) accelerated by MLX.
- **mlx-vla OpenCL** — Vision-Language-Action (VLA) foundation models for robotic manipulation (e.g., OpenVLA) running on the MLX-OpenCL runtime.
- **Project Sycamore** — Biomimetic wildfire drone-swarm simulation and multi-agent dynamics framework built on MLX.
- **YOLO-MLX** — Real-time object detection, instance segmentation, and pose estimation framework (YOLO architecture) natively implemented on MLX.

---

### Scientific Computing, Graphs, Optimization & Physics Layer (12)

- **mlx-clODE** — High-throughput GPU Ordinary Differential Equation (ODE) ensemble solvers and neural ODE integration for MLX-OpenCL.
- **mlx-clOpt** — GPU-accelerated mathematical optimization framework supporting linear programming (LP), mixed-integer programming (MIP), and nonlinear optimization.
- **mlx-geometry** — Differentiable computational geometry, polygon mesh processing, and differential geometry operators for geometric deep learning on MLX.
- **mlx-graph-analytics** — Large-scale classical graph algorithm engine implementing PageRank, shortest paths, centrality metrics, and community detection on MLX-OpenCL.
- **mlx-graphs** — Graph Neural Network (GNN) library providing graph convolutions, message passing layers, and graph pooling primitives (PyG equivalent) for MLX.
- **mlx-lattice** — Submanifold sparse convolution and sparse voxel/point-cloud processing library for 3D perception and fluid dynamics simulations.
- **mlx-learn** — Classical machine learning algorithms (clustering, linear models, dimensionality reduction) with a scikit-learn compatible API powered by MLX.
- **mlx-nufft** — Non-Uniform Fast Fourier Transform (NUFFT) library for medical imaging (MRI reconstruction), astronomical signal processing, and non-Cartesian gridding.
- **mlx-sci** — SciPy-compatible scientific computing suite implementing numerical linear algebra, special functions, and multidimensional interpolation on MLX-OpenCL.
- **mlx-signal** — GPU-accelerated digital signal processing (DSP) library featuring filter design, wavelet transforms, STFT, and spectral analysis.
- **mlx-sparse OpenCL** — High-performance sparse matrix linear algebra (CSR, COO, SpMV, SpMM) and iterative sparse linear solvers for MLX-OpenCL.
- **MuJoCo-MLX/OpenCL** — Physics engine and robotic articulated rigid-body dynamics simulator (MJX port) accelerated with MLX on OpenCL and Metal devices.


Oct. 30 2026

MLX-Audio？

“Hello from OpenCL. ”

[opencl_kokoro_test.wav](https://github.com/user-attachments/files/34174608/opencl_kokoro_test.wav)


Oct. 21 2026

G1

<img width="640" height="480" alt="demo_unitree_g1_opencl" src="https://github.com/user-attachments/assets/086ad7a0-265a-4a36-a815-bdd40315e905" />


Oct. 17 2026
Sensors

<img width="640" height="480" alt="demo_tactile_shadow_hand" src="https://github.com/user-attachments/assets/460c40e1-b9c5-4131-adef-c44795f83d50" />


Oct. 16 2026
Grabbing something

<img width="640" height="480" alt="demo_shadow_hand_cloth_drape" src="https://github.com/user-attachments/assets/2f2d618b-fb2a-43a1-a50f-ee02fd2a54e4" />


Oct. 15 2026

geometry? Why not!

<img width="960" height="480" alt="compare_concave_mesh_multiview" src="https://github.com/user-attachments/assets/e110c330-fad0-4c17-a6d3-654708ec3ae2" />
<img width="700" height="600" alt="demo_cloth_drape_simulation" src="https://github.com/user-attachments/assets/f2846193-8ca1-4b0c-bed2-b6da094f9902" />


mlx-signal? Yes!

pytest -v
======================= 670 passed, 21 skipped in 25.09s =======================

## Performance on OpenCL GPU (mlx-opencl)

Benchmarks measured on **Linux x86_64** with **Intel(R) OpenCL Graphics**, `mlx 0.32.4.dev20261013+a32b0b9`, `scipy 1.18.1`, and float32 inputs.
- **e2e**: NumPy array in and out (drop-in replacement)
- **device**: MLX array in and out (zero-copy GPU pipeline)
- Every output passed the SciPy correctness gate before timing; medians of 5 runs after 2 warmups.

| function | shape | scipy | mlx-signal (e2e) | mlx-signal (device) | speedup (e2e / device) |
|---|---|---:|---:|---:|---:|
| upfirdn (complex IQ) | 16ch × 2^20 c64, down=10, 201 taps | 1293.74 ms | 104.06 ms | 86.47 ms | **12.4x / 15.0x** |
| upfirdn | 64ch × 2^18, up=2 down=3, 255 taps | 1583.98 ms | 152.96 ms | 151.14 ms | **10.4x / 10.5x** |
| stft | 4ch × 2^18, nperseg=1024 | 42.77 ms | 8.32 ms | 7.27 ms | **5.1x / 5.9x** |
| csd | 8ch × 2^18, nperseg=1024 | 179.55 ms | 51.62 ms | 48.49 ms | **3.5x / 3.7x** |
| welch | 64ch × 2^18, nperseg=1024 | 900.75 ms | 262.31 ms | 252.30 ms | **3.4x / 3.6x** |
| sosfiltfilt (IIR) | 64ch × 2^18, butter-8 | 432.69 ms | 174.90 ms | 124.64 ms | **2.5x / 3.5x** |
| sosfilt (IIR, 1ch scan) | 1ch × 2^22, butter-8 | 36.78 ms | 13.56 ms | 11.16 ms | **2.7x / 3.3x** |
| lfilter (IIR, 1ch scan) | 1ch × 2^22, butter-4 tf | 25.83 ms | 11.49 ms | 7.95 ms | **2.2x / 3.2x** |
| coherence | 8ch × 2^18, nperseg=1024 | 416.00 ms | 129.71 ms | 135.88 ms | **3.2x / 3.1x** |
| resample_poly | 4ch, 48k->44.1k (147/160) | 18.62 ms | 7.33 ms | 6.27 ms | **2.5x / 3.0x** |
| filtfilt (FIR) | 8ch × 2^18, 257 taps | 173.05 ms | 63.32 ms | 60.19 ms | **2.7x / 2.9x** |
| filtfilt (IIR) | 64ch × 2^18, butter-4 tf | 343.36 ms | 172.63 ms | 116.40 ms | **2.0x / 2.9x** |
| lfilter (FIR) | 8ch × 2^18, 257 taps | 71.66 ms | 30.76 ms | 28.74 ms | **2.3x / 2.5x** |
| fftconvolve | 2^19 × 1025 | 25.55 ms | 10.93 ms | 10.44 ms | **2.3x / 2.4x** |
| peak_prominences | 2^20, 0.3M peaks | 38.56 ms | 22.09 ms | — | **1.7x** |
| correlate (batched) | 64ch × 2^18, 4096 taps | 350.48 ms | 318.37 ms | 259.91 ms | **1.1x / 1.3x** |
| lfilter (IIR) | 64ch × 2^18, butter-4 tf | 140.64 ms | 167.71 ms | 126.01 ms | **0.8x / 1.1x** |
| correlate (auto) | 2^18 autocorrelation | 14.60 ms | 14.15 ms | 13.33 ms | **1.0x / 1.1x** |
| find_peaks | 2^20, prominence=1 | 55.26 ms | 56.89 ms | — | **1.0x** |
| sosfilt (IIR) | 64ch × 2^18, butter-8 | 190.10 ms | 203.47 ms | 133.81 ms | **0.9x / 1.4x** |
| spectrogram | 4ch × 2^18 | 16.03 ms | 20.49 ms | 17.01 ms | **0.8x / 0.9x** |
| fftconvolve (pair) | 2^18 × 2^18 | 14.98 ms | 21.17 ms | 21.28 ms | 0.7x / 0.7x |
| resample (FFT) | 2^20 -> 2^18 | 12.66 ms | 20.35 ms | 18.76 ms | 0.6x / 0.7x |
| hilbert | 2^20 | 30.23 ms | 47.05 ms | 48.14 ms | 0.6x / 0.6x |
| istft | 4ch × 2^18, nperseg=1024 | 18.40 ms | 36.87 ms | 33.22 ms | 0.5x / 0.6x |

Oct. 14 2026
Running Mujoco? Yes!

<img width="400" height="300" alt="barkour_trot_long" src="https://github.com/user-attachments/assets/c5a99236-78bb-45d9-a338-daf13ecdac11" />
<img width="400" height="300" alt="barkour_long_walk" src="https://github.com/user-attachments/assets/df749481-4fc9-40c0-8898-cdb379b20735" />



Oct.10.2026
Running omlx on opencl backend? Yes!

<img width="2988" height="1982" alt="截图 2026-10-10 21-59-37" src="https://github.com/user-attachments/assets/20923634-0542-4480-92d8-0e1bcf11d27d" />



Sept. 21 2026 

	(base) jc@U1:~/Documents/mlx-opencl9415/mlx-opencl$ for i in 1 2 3 4 5; do
	  mlx_lm.generate \
	    --model "$MODEL" \
	    --prompt "Explain parallel computing in GPUs." \
	    --max-tokens 128 |
	    grep -E 'Prompt:|Generation:|Peak memory:'
	done
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	Prompt: 26 tokens, 108.015 tokens-per-sec
	Generation: 91 tokens, 64.734 tokens-per-sec
	Peak memory: 0.373 GB
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	Prompt: 26 tokens, 101.287 tokens-per-sec
	Generation: 91 tokens, 65.078 tokens-per-sec
	Peak memory: 0.373 GB
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	Prompt: 26 tokens, 104.231 tokens-per-sec
	Generation: 91 tokens, 63.489 tokens-per-sec
	Peak memory: 0.373 GB
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	Prompt: 26 tokens, 103.221 tokens-per-sec
	Generation: 91 tokens, 64.193 tokens-per-sec
	Peak memory: 0.373 GB
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	Prompt: 26 tokens, 104.241 tokens-per-sec
	Generation: 91 tokens, 63.400 tokens-per-sec
	Peak memory: 0.373 GB


Sept. 15 midnight 2026 Many marker fixes and fused-kernel improvements

	IMPORTANT: keep laptop plugged in and use the same power mode.
	A=Phase9A Python raw custom-kernel; B=Phase9B backend primitive.
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	==========
	GPU（图形处理器）是一种用于计算和图形处理的计算设备，它由许多微处理器（也称为GPU核心）组成，这些微处理器被设计成能够处理图形和图像处理任务。GPU的工作原理包括以下几方面：
	
	1. **图形处理**：GPU可以处理图形和图像处理任务，包括但不限于渲染、图像处理、图像生成等。GPU可以处理大量的数据，从而在处理复杂图形和图像时具有优势。
	
	2. **并行计算**：GPU可以并行处理大量的数据，从而在处理大规模数据集时具有优势。GPU可以并行处理大量的数据，
	==========
	Prompt: 38 tokens, 118.601 tokens-per-sec
	Generation: 128 tokens, 58.797 tokens-per-sec
	Peak memory: 0.373 GB
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	==========
	GPU（图形处理器）是一种用于计算和图形处理的计算设备，它由许多微处理器（也称为GPU核心）组成，这些微处理器被设计成能够处理图形和图像处理任务。GPU的工作原理包括以下几方面：
	
	1. **图形处理**：GPU可以处理图形和图像处理任务，包括但不限于渲染、图像处理、图像生成等。GPU可以处理大量的数据，从而在处理复杂图形和图像时具有优势。
	
	2. **并行计算**：GPU可以并行处理大量的数据，从而在处理大规模数据集时具有优势。GPU可以并行处理大量的数据，
	==========
	Prompt: 38 tokens, 120.044 tokens-per-sec
	Generation: 128 tokens, 60.682 tokens-per-sec
	Peak memory: 0.373 GB


Sept. 15 2026
    
	C++: 100% tests passed out of 275
	
	MODEL="/models/Qwen--Qwen2-0.5B-Instruct-MLX/snapshots/master"

	export MLX_OPENCL_NATIVE_HALF=0
	export MLX_OPENCL_Q4_GEMV=1
	unset MLX_OPENCL_Q4_GEMV_DEBUG
	
	mlx_lm.generate \
	  --model "$MODEL" \
	  --prompt "你好，请详细介绍一下GPU的工作原理、并行计算架构以及它与CPU的主要区别。" \
	  --max-tokens 128
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	==========
	GPU（图形处理器）是一种用于计算和图形处理的计算设备，它由许多微处理器（也称为GPU核心）组成，这些微处理器被设计成能够处理图形和图像处理任务。GPU的工作原理包括以下几方面：
	
	1. **图形处理**：GPU可以处理图形和图像处理任务，包括但不限于渲染、图像处理、图像生成等。GPU可以处理大量的数据，从而在处理复杂图形和图像时具有优势。
	
	2. **并行计算**：GPU可以并行处理大量的数据，从而在处理大规模数据集时具有优势。GPU可以并行处理大量的数据，
	==========
	Prompt: 38 tokens, 77.963 tokens-per-sec
	Generation: 128 tokens, 14.661 tokens-per-sec
	Peak memory: 0.284 GB



Sept. 8 2026 Enhanced timing when falling back to CPU for Linear Algebra Computation when CLMAGMA_PATH is not set for GPU computing.

Sept. 7 2026 All Python test cases are OK with many bug fixes.

Sept. 1 2026 Add more test cases and new improvement regardless of the precision difference errors.
Python test cases are still going on with many bug fixes.

	(base) jc@U1:~/Documents/mlx-opencl82815/mlx-opencl/build$ make test
	Running tests...
	Test project /home/jc/Documents/mlx-opencl82815/mlx-opencl/build
	        Start   1: test simple allocations
	  1/273 Test   #1: test simple allocations .............................................   Passed    0.11 sec
	        Start   2: test large allocations
	  2/273 Test   #2: test large allocations ..............................................   Passed    0.20 sec
	        Start   3: test cached allocation keeps capacity
	  3/273 Test   #3: test cached allocation keeps capacity ...............................   Passed    0.07 sec
	        Start   4: test clear cache synchronizes cpu streams
	  4/273 Test   #4: test clear cache synchronizes cpu streams ...........................   Passed    0.07 sec
	        Start   5: test arg reduce small
	  5/273 Test   #5: test arg reduce small ...............................................   Passed    0.06 sec
	        Start   6: test arg reduce against cpu
	  6/273 Test   #6: test arg reduce against cpu .........................................   Passed    0.05 sec
	        Start   7: test arg reduce bool
	  7/273 Test   #7: test arg reduce bool ................................................   Passed    0.04 sec
	        Start   8: test arg reduce edge cases
	  8/273 Test   #8: test arg reduce edge cases ..........................................   Passed    0.09 sec
	        Start   9: test arg reduce irregular strides
	  9/273 Test   #9: test arg reduce irregular strides ...................................   Passed    0.08 sec
	        Start  10: test array basics
	 10/273 Test  #10: test array basics ...................................................   Passed    0.10 sec
	        Start  11: test array types
	 11/273 Test  #11: test array types ....................................................   Passed    0.10 sec
	        Start  12: test array metadata
	 12/273 Test  #12: test array metadata .................................................   Passed    0.11 sec
	        Start  13: test array iteration
	 13/273 Test  #13: test array iteration ................................................   Passed    0.11 sec
	        Start  14: test array shared buffer
	 14/273 Test  #14: test array shared buffer ............................................   Passed    0.09 sec
	        Start  15: test make empty array
	 15/273 Test  #15: test make empty array ...............................................   Passed    0.07 sec
	        Start  16: test make array from user buffer
	 16/273 Test  #16: test make array from user buffer ....................................   Passed    0.11 sec
	        Start  17: test negative indexing for shape/strides
	 17/273 Test  #17: test negative indexing for shape/strides ............................   Passed    0.07 sec
	        Start  18: test siblings circular references without eval
	 18/273 Test  #18: test siblings circular references without eval ......................   Passed    0.06 sec
	        Start  19: test stop gradient
	 19/273 Test  #19: test stop gradient ..................................................   Passed    0.09 sec
	        Start  20: test jvp
	 20/273 Test  #20: test jvp ............................................................   Passed    0.11 sec
	        Start  21: test vjp
	 21/273 Test  #21: test vjp ............................................................   Passed    0.11 sec
	        Start  22: test grad
	 22/273 Test  #22: test grad ...........................................................   Passed    0.12 sec
	        Start  23: test transform container reuse does not accumulate stale wrappers
	 23/273 Test  #23: test transform container reuse does not accumulate stale wrappers ...   Passed    0.09 sec
	        Start  24: test creation grads
	 24/273 Test  #24: test creation grads .................................................   Passed    0.11 sec
	        Start  25: test op vjps
	 25/273 Test  #25: test op vjps ........................................................   Passed    0.19 sec
	        Start  26: test gather and take grads
	 26/273 Test  #26: test gather and take grads ..........................................   Passed    0.10 sec
	        Start  27: test slice grads
	 27/273 Test  #27: test slice grads ....................................................   Passed    0.12 sec
	        Start  28: test slice update jvp with one tangent
	 28/273 Test  #28: test slice update jvp with one tangent ..............................   Passed    0.09 sec
	        Start  29: test min and max vjp
	 29/273 Test  #29: test min and max vjp ................................................   Passed    0.08 sec
	        Start  30: test reshape and transpose grads
	 30/273 Test  #30: test reshape and transpose grads ....................................   Passed    0.08 sec
	        Start  31: test copy grads
	 31/273 Test  #31: test copy grads .....................................................   Passed    0.08 sec
	        Start  32: test matmul vjp
	 32/273 Test  #32: test matmul vjp .....................................................   Passed    0.11 sec
	        Start  33: test concatenate grads
	 33/273 Test  #33: test concatenate grads ..............................................   Passed    0.11 sec
	        Start  34: test split grads
	 34/273 Test  #34: test split grads ....................................................   Passed    0.11 sec
	        Start  35: test comparison grads
	 35/273 Test  #35: test comparison grads ...............................................   Passed    0.11 sec
	        Start  36: test as_strided grads
	 36/273 Test  #36: test as_strided grads ...............................................   Passed    0.11 sec
	        Start  37: test jvp from vjp
	 37/273 Test  #37: test jvp from vjp ...................................................   Passed    0.24 sec
	        Start  38: test complex gradients
	 38/273 Test  #38: test complex gradients ..............................................   Passed    0.08 sec
	        Start  39: test scan grads
	 39/273 Test  #39: test scan grads .....................................................   Passed    0.22 sec
	        Start  40: test update state
	 40/273 Test  #40: test update state ...................................................   Passed    0.11 sec
	        Start  41: test grad types
	 41/273 Test  #41: test grad types .....................................................   Passed    0.04 sec
	        Start  42: test grad dynamic slices
	 42/273 Test  #42: test grad dynamic slices ............................................   Passed    0.09 sec
	        Start  43: test masked_scatter autograd
	 43/273 Test  #43: test masked_scatter autograd ........................................   Passed    0.07 sec
	        Start  44: test matmul
	 44/273 Test  #44: test matmul .........................................................   Passed    0.15 sec
	        Start  45: test simple compile
	 45/273 Test  #45: test simple compile .................................................   Passed    0.11 sec
	        Start  46: test compile with grad
	 46/273 Test  #46: test compile with grad ..............................................   Passed    0.12 sec
	        Start  47: test compile inputs with primitive
	 47/273 Test  #47: test compile inputs with primitive ..................................   Passed    0.13 sec
	        Start  48: test compile with created array
	 48/273 Test  #48: test compile with created array .....................................   Passed    0.09 sec
	        Start  49: test nested compile
	 49/273 Test  #49: test nested compile .................................................   Passed    0.10 sec
	        Start  50: test enable and disable compile
	 50/273 Test  #50: test enable and disable compile .....................................   Passed    0.07 sec
	        Start  51: test compile with non-finite constants
	 51/273 Test  #51: test compile with non-finite constants ..............................   Passed    0.05 sec
	        Start  52: test simplify scalars
	 52/273 Test  #52: test simplify scalars ...............................................   Passed    0.07 sec
	        Start  53: test simplify
	 53/273 Test  #53: test simplify .......................................................   Passed    0.07 sec
	        Start  54: test simplify noops
	 54/273 Test  #54: test simplify noops .................................................   Passed    0.07 sec
	        Start  55: test no simplify
	 55/273 Test  #55: test no simplify ....................................................   Passed    0.07 sec
	        Start  56: test simplify multi output
	 56/273 Test  #56: test simplify multi output ..........................................   Passed    0.10 sec
	        Start  57: test compile unary fused
	 57/273 Test  #57: test compile unary fused ............................................   Passed    0.11 sec
	        Start  58: test compile binary fused
	 58/273 Test  #58: test compile binary fused ...........................................   Passed    0.08 sec
	        Start  59: test compile gelu
	 59/273 Test  #59: test compile gelu ...................................................   Passed    0.08 sec
	        Start  60: test compile tape with outside parents
	 60/273 Test  #60: test compile tape with outside parents ..............................   Passed    0.11 sec
	        Start  61: test compile across streams
	 61/273 Test  #61: test compile across streams .........................................   Passed    0.07 sec
	        Start  62: test compile internal output
	 62/273 Test  #62: test compile internal output ........................................   Passed    0.11 sec
	        Start  63: test compile deep graph
	 63/273 Test  #63: test compile deep graph .............................................   Passed    0.11 sec
	        Start  64: test compile repeat input
	 64/273 Test  #64: test compile repeat input ...........................................   Passed    0.12 sec
	        Start  65: test compile compiled function
	 65/273 Test  #65: test compile compiled function ......................................   Passed    0.07 sec
	        Start  66: test transform compiled function
	 66/273 Test  #66: test transform compiled function ....................................   Passed    0.07 sec
	        Start  67: test fusion kernel reuse
	 67/273 Test  #67: test fusion kernel reuse ............................................   Passed    0.10 sec
	        Start  68: test fusion types
	 68/273 Test  #68: test fusion types ...................................................   Passed    0.09 sec
	        Start  69: test shapeless compile
	 69/273 Test  #69: test shapeless compile ..............................................   Passed    0.11 sec
	        Start  70: test compile strides
	 70/273 Test  #70: test compile strides ................................................   Passed    0.09 sec
	        Start  71: test compile change streams
	 71/273 Test  #71: test compile change streams .........................................   Passed    0.07 sec
	        Start  72: test compile lambda
	 72/273 Test  #72: test compile lambda .................................................   Passed    0.10 sec
	        Start  73: test compile with no-ops
	 73/273 Test  #73: test compile with no-ops ............................................   Passed    0.06 sec
	        Start  74: test compile random bits
	 74/273 Test  #74: test compile random bits ............................................   Passed    0.07 sec
	        Start  75: test compile throwing first trace does not poison cache
	 75/273 Test  #75: test compile throwing first trace does not poison cache .............   Passed    0.08 sec
	        Start  76: test arange
	 76/273 Test  #76: test arange .........................................................   Passed    0.10 sec
	        Start  77: test astype
	 77/273 Test  #77: test astype .........................................................   Passed    0.08 sec
	        Start  78: test full
	 78/273 Test  #78: test full ...........................................................   Passed    0.13 sec
	        Start  79: test simple custom vjp
	 79/273 Test  #79: test simple custom vjp ..............................................   Passed    0.07 sec
	        Start  80: test checkpointing
	 80/273 Test  #80: test checkpointing ..................................................   Passed    0.11 sec
	        Start  81: test device and stream ordering
	 81/273 Test  #81: test device and stream ordering .....................................   Passed    0.06 sec
	        Start  82: test device placement
	 82/273 Test  #82: test device placement ...............................................   Passed    0.04 sec
	        Start  83: test einsum path
	 83/273 Test  #83: test einsum path ....................................................   Passed    0.05 sec
	        Start  84: test einsum
	 84/273 Test  #84: test einsum .........................................................   Passed    0.13 sec
	        Start  85: test eval
	 85/273 Test  #85: test eval ...........................................................   Passed    0.11 sec
	        Start  86: test eval multiple
	 86/273 Test  #86: test eval multiple ..................................................   Passed    0.11 sec
	        Start  87: test eval with tracer when not tracing
	 87/273 Test  #87: test eval with tracer when not tracing ..............................   Passed    0.08 sec
	        Start  88: test eval graph retention when not tracing
	 88/273 Test  #88: test eval graph retention when not tracing ..........................   Passed    0.07 sec
	        Start  89: test export basic functions
	 89/273 Test  #89: test export basic functions .........................................   Passed    0.08 sec
	        Start  90: test export function with no inputs
	 90/273 Test  #90: test export function with no inputs .................................   Passed    0.11 sec
	        Start  91: test export multi output primitives
	 91/273 Test  #91: test export multi output primitives .................................   Passed    0.11 sec
	        Start  92: test export primitives with state
	 92/273 Test  #92: test export primitives with state ...................................   Passed    0.09 sec
	        Start  93: test export functions with kwargs
	 93/273 Test  #93: test export functions with kwargs ...................................   Passed    0.10 sec
	        Start  94: test export function with variable inputs
	 94/273 Test  #94: test export function with variable inputs ...........................   Passed    0.09 sec
	        Start  95: test export function on different stream
	 95/273 Test  #95: test export function on different stream ............................   Passed    0.05 sec
	        Start  96: test export import with metadata
	 96/273 Test  #96: test export import with metadata ....................................   Passed    0.09 sec
	        Start  97: test fft basics
	 97/273 Test  #97: test fft basics .....................................................   Passed    0.14 sec
	        Start  98: test real ffts
	 98/273 Test  #98: test real ffts ......................................................   Passed    0.07 sec
	        Start  99: test fftn
	 99/273 Test  #99: test fftn ...........................................................   Passed    0.14 sec
	        Start 100: test fft with provided shape
	100/273 Test #100: test fft with provided shape ........................................   Passed    0.09 sec
	        Start 101: test fft vmap
	101/273 Test #101: test fft vmap .......................................................   Passed    0.10 sec
	        Start 102: test fft grads
	102/273 Test #102: test fft grads ......................................................   Passed    0.12 sec
	        Start 103: test fftshift and ifftshift
	103/273 Test #103: test fftshift and ifftshift .........................................   Passed    0.10 sec
	        Start 104: test stft and istft
	104/273 Test #104: test stft and istft .................................................   Passed    0.14 sec
	        Start 105: test gpu arange
	105/273 Test #105: test gpu arange .....................................................   Passed    0.06 sec
	        Start 106: test gpu full
	106/273 Test #106: test gpu full .......................................................   Passed    0.11 sec
	        Start 107: test gpu astype
	107/273 Test #107: test gpu astype .....................................................   Passed    0.11 sec
	        Start 108: test gpu reshape
	108/273 Test #108: test gpu reshape ....................................................   Passed    0.09 sec
	        Start 109: test gpu reduce
	109/273 Test #109: test gpu reduce .....................................................   Passed    0.10 sec
	        Start 110: test gpu reduce with axes
	110/273 Test #110: test gpu reduce with axes ...........................................   Passed    0.11 sec
	        Start 111: test gpu binary ops
	111/273 Test #111: test gpu binary ops .................................................   Passed    0.10 sec
	        Start 112: test gpu unary ops
	112/273 Test #112: test gpu unary ops ..................................................   Passed    0.11 sec
	        Start 113: test gpu random
	113/273 Test #113: test gpu random .....................................................   Passed    0.07 sec
	        Start 114: test gpu matmul
	114/273 Test #114: test gpu matmul .....................................................   Passed    0.13 sec
	        Start 115: test gpu validation
	115/273 Test #115: test gpu validation .................................................   Passed    0.08 sec
	        Start 116: test dynamic slice update waits for its start
	116/273 Test #116: test dynamic slice update waits for its start .......................   Passed    0.57 sec
	        Start 117: test gpu int32 shape overflow errors
	117/273 Test #117: test gpu int32 shape overflow errors ................................   Passed    0.07 sec
	        Start 118: test memory info
	118/273 Test #118: test memory info ....................................................   Passed    0.10 sec
	        Start 119: test scatter_prod with NaN does not hang
	119/273 Test #119: test scatter_prod with NaN does not hang ............................   Passed    0.10 sec
	        Start 120: test gpu depthwise conv2d non-mod-8 spatial
	120/273 Test #120: test gpu depthwise conv2d non-mod-8 spatial .........................   Passed    0.29 sec
	        Start 121: test layer norm vjp bias grad race
	121/273 Test #121: test layer norm vjp bias grad race ..................................   Passed    4.88 sec
	        Start 122: [mlx.core.linalg.norm] no ord
	122/273 Test #122: [mlx.core.linalg.norm] no ord .......................................   Passed    0.13 sec
	        Start 123: [mlx.core.linalg.norm] double ord
	123/273 Test #123: [mlx.core.linalg.norm] double ord ...................................   Passed    0.27 sec
	        Start 124: [mlx.core.linalg.norm] string ord
	124/273 Test #124: [mlx.core.linalg.norm] string ord ...................................   Passed    0.16 sec
	        Start 125: test QR factorization
	125/273 Test #125: test QR factorization ...............................................   Passed    0.14 sec
	        Start 126: test SVD factorization
	126/273 Test #126: test SVD factorization ..............................................   Passed    0.15 sec
	        Start 127: test matrix inversion
	127/273 Test #127: test matrix inversion ...............................................   Passed    0.16 sec
	        Start 128: test matrix cholesky
	128/273 Test #128: test matrix cholesky ................................................   Passed    0.15 sec
	        Start 129: test matrix pseudo-inverse
	129/273 Test #129: test matrix pseudo-inverse ..........................................   Passed    0.20 sec
	        Start 130: test cross product
	130/273 Test #130: test cross product ..................................................   Passed    0.12 sec
	        Start 131: test matrix eigh
	131/273 Test #131: test matrix eigh ....................................................   Passed    0.13 sec
	        Start 132: test lu
	132/273 Test #132: test lu .............................................................   Passed    0.15 sec
	        Start 133: test solve
	133/273 Test #133: test solve ..........................................................***Failed    0.22 sec
	        Start 134: test solve_triangluar
	134/273 Test #134: test solve_triangluar ...............................................   Passed    0.13 sec
	        Start 135: test det
	135/273 Test #135: test det ............................................................   Passed    0.11 sec
	        Start 136: test slogdet
	136/273 Test #136: test slogdet ........................................................   Passed    0.12 sec
	        Start 137: test save_safetensors
	137/273 Test #137: test save_safetensors ...............................................   Passed    0.11 sec
	        Start 138: test safetensors file boundary validation
	138/273 Test #138: test safetensors file boundary validation ...........................   Passed    0.07 sec
	        Start 139: test gguf
	139/273 Test #139: test gguf ...........................................................   Passed    0.11 sec
	        Start 140: test gguf tensor data offset validation
	140/273 Test #140: test gguf tensor data offset validation .............................   Passed    0.08 sec
	        Start 141: test gguf metadata value validation
	141/273 Test #141: test gguf metadata value validation .................................   Passed    0.06 sec
	        Start 142: test gguf metadata
	142/273 Test #142: test gguf metadata ..................................................   Passed    0.11 sec
	        Start 143: test single array serialization
	143/273 Test #143: test single array serialization .....................................   Passed    0.13 sec
	        Start 144: test copy
	144/273 Test #144: test copy ...........................................................   Passed    0.09 sec
	        Start 145: test reshape
	145/273 Test #145: test reshape ........................................................   Passed    0.11 sec
	        Start 146: test flatten
	146/273 Test #146: test flatten ........................................................   Passed    0.06 sec
	        Start 147: test unflatten
	147/273 Test #147: test unflatten ......................................................   Passed    0.07 sec
	        Start 148: test squeeze and expand
	148/273 Test #148: test squeeze and expand .............................................   Passed    0.07 sec
	        Start 149: test slice
	149/273 Test #149: test slice ..........................................................   Passed    0.12 sec
	        Start 150: test slice update
	150/273 Test #150: test slice update ...................................................   Passed    0.11 sec
	        Start 151: test slice update add
	151/273 Test #151: test slice update add ...............................................   Passed    0.13 sec
	        Start 152: test dynamic slice
	152/273 Test #152: test dynamic slice ..................................................   Passed    0.09 sec
	        Start 153: test dynamic slice update
	153/273 Test #153: test dynamic slice update ...........................................   Passed    0.06 sec
	        Start 154: test split
	154/273 Test #154: test split ..........................................................   Passed    0.08 sec
	        Start 155: test flip
	155/273 Test #155: test flip ...........................................................   Passed    0.11 sec
	        Start 156: test unstack
	156/273 Test #156: test unstack ........................................................   Passed    0.12 sec
	        Start 157: test swap and move axes
	157/273 Test #157: test swap and move axes .............................................   Passed    0.08 sec
	        Start 158: test transpose
	158/273 Test #158: test transpose ......................................................   Passed    0.08 sec
	        Start 159: test comparison ops
	159/273 Test #159: test comparison ops .................................................   Passed    0.12 sec
	        Start 160: test is nan
	160/273 Test #160: test is nan .........................................................   Passed    0.08 sec
	        Start 161: test is inf
	161/273 Test #161: test is inf .........................................................   Passed    0.09 sec
	        Start 162: test all close
	162/273 Test #162: test all close ......................................................   Passed    0.08 sec
	        Start 163: test is close
	163/273 Test #163: test is close .......................................................   Passed    0.10 sec
	        Start 164: test reduction ops
	164/273 Test #164: test reduction ops ..................................................   Passed    0.38 sec
	        Start 165: test irregular binary ops
	165/273 Test #165: test irregular binary ops ...........................................   Passed    0.11 sec
	        Start 166: test arithmetic unary ops
	166/273 Test #166: test arithmetic unary ops ...........................................   Passed    0.25 sec
	        Start 167: test error functions
	167/273 Test #167: test error functions ................................................   Passed    0.08 sec
	        Start 168: test arithmetic binary ops
	168/273 Test #168: test arithmetic binary ops ..........................................   Passed    0.11 sec
	        Start 169: test broadcast
	169/273 Test #169: test broadcast ......................................................   Passed    0.08 sec
	        Start 170: test gather
	170/273 Test #170: test gather .........................................................   Passed    0.11 sec
	        Start 171: test take
	171/273 Test #171: test take ...........................................................   Passed    0.12 sec
	        Start 172: test gather contiguity
	172/273 Test #172: test gather contiguity ..............................................   Passed    0.09 sec
	        Start 173: test take along axis
	173/273 Test #173: test take along axis ................................................   Passed    0.08 sec
	        Start 174: test put along axis
	174/273 Test #174: test put along axis .................................................   Passed    0.10 sec
	        Start 175: test scatter
	175/273 Test #175: test scatter ........................................................   Passed    0.17 sec
	        Start 176: test masked_scatter
	176/273 Test #176: test masked_scatter .................................................   Passed    0.11 sec
	        Start 177: test is positive infinity
	177/273 Test #177: test is positive infinity ...........................................   Passed    0.11 sec
	        Start 178: test is negative infinity
	178/273 Test #178: test is negative infinity ...........................................   Passed    0.07 sec
	        Start 179: test scatter types
	179/273 Test #179: test scatter types ..................................................   Passed    0.15 sec
	        Start 180: test complex ops
	180/273 Test #180: test complex ops ....................................................   Passed    0.12 sec
	        Start 181: test as_strided op
	181/273 Test #181: test as_strided op ..................................................   Passed    0.08 sec
	        Start 182: test scan op
	182/273 Test #182: test scan op ........................................................   Passed    0.12 sec
	        Start 183: test pad
	183/273 Test #183: test pad ............................................................   Passed    0.12 sec
	        Start 184: test power
	184/273 Test #184: test power ..........................................................   Passed    0.11 sec
	        Start 185: test where
	185/273 Test #185: test where ..........................................................   Passed    0.12 sec
	        Start 186: test stack
	186/273 Test #186: test stack ..........................................................   Passed    0.07 sec
	        Start 187: test full_like
	187/273 Test #187: test full_like ......................................................   Passed    0.08 sec
	        Start 188: test eye
	188/273 Test #188: test eye ............................................................   Passed    0.11 sec
	        Start 189: test tri
	189/273 Test #189: test tri ............................................................   Passed    0.09 sec
	        Start 190: test tril
	190/273 Test #190: test tril ...........................................................   Passed    0.07 sec
	        Start 191: test triu
	191/273 Test #191: test triu ...........................................................   Passed    0.10 sec
	        Start 192: test identity
	192/273 Test #192: test identity .......................................................   Passed    0.11 sec
	        Start 193: test eye with positive k offset
	193/273 Test #193: test eye with positive k offset .....................................   Passed    0.07 sec
	        Start 194: test eye with negative k offset
	194/273 Test #194: test eye with negative k offset .....................................   Passed    0.07 sec
	        Start 195: test basic clipping
	195/273 Test #195: test basic clipping .................................................   Passed    0.11 sec
	        Start 196: test clipping with only min
	196/273 Test #196: test clipping with only min .........................................   Passed    0.10 sec
	        Start 197: test clipping with only max
	197/273 Test #197: test clipping with only max .........................................   Passed    0.10 sec
	        Start 198: test linspace
	198/273 Test #198: test linspace .......................................................   Passed    0.13 sec
	        Start 199: test quantize dequantize
	199/273 Test #199: test quantize dequantize ............................................   Passed    0.25 sec
	        Start 200: test repeat
	200/273 Test #200: test repeat .........................................................   Passed    0.11 sec
	        Start 201: tile
	201/273 Test #201: tile ................................................................   Passed    0.10 sec
	        Start 202: tensordot
	202/273 Test #202: tensordot ...........................................................   Passed    0.11 sec
	        Start 203: outer
	203/273 Test #203: outer ...............................................................   Passed    0.11 sec
	        Start 204: inner
	204/273 Test #204: inner ...............................................................   Passed    0.10 sec
	        Start 205: test divmod
	205/273 Test #205: test divmod .........................................................   Passed    0.12 sec
	        Start 206: test diagonal
	206/273 Test #206: test diagonal .......................................................   Passed    0.12 sec
	        Start 207: test diag
	207/273 Test #207: test diag ...........................................................   Passed    0.10 sec
	        Start 208: test issubdtype
	208/273 Test #208: test issubdtype .....................................................   Passed    0.07 sec
	        Start 209: test atleast_1d
	209/273 Test #209: test atleast_1d .....................................................   Passed    0.07 sec
	        Start 210: test atleast_1d vector
	210/273 Test #210: test atleast_1d vector ..............................................   Passed    0.07 sec
	        Start 211: test atleast_2d
	211/273 Test #211: test atleast_2d .....................................................   Passed    0.04 sec
	        Start 212: test atleast_2d vector
	212/273 Test #212: test atleast_2d vector ..............................................   Passed    0.05 sec
	        Start 213: test atleast_3d
	213/273 Test #213: test atleast_3d .....................................................   Passed    0.06 sec
	        Start 214: test atleast_3d vector
	214/273 Test #214: test atleast_3d vector ..............................................   Passed    0.07 sec
	        Start 215: test topk
	215/273 Test #215: test topk ...........................................................   Passed    0.09 sec
	        Start 216: test meshgrid
	216/273 Test #216: test meshgrid .......................................................   Passed    0.11 sec
	        Start 217: test conv1d
	217/273 Test #217: test conv1d .........................................................***Failed    0.13 sec
	        Start 218: test conv2d
	218/273 Test #218: test conv2d .........................................................   Passed    0.13 sec
	        Start 219: test trace
	219/273 Test #219: test trace ..........................................................   Passed    0.10 sec
	        Start 220: test view
	220/273 Test #220: test view ...........................................................   Passed    0.09 sec
	        Start 221: test roll
	221/273 Test #221: test roll ...........................................................   Passed    0.11 sec
	        Start 222: test contiguous
	222/273 Test #222: test contiguous .....................................................   Passed    0.09 sec
	        Start 223: test bitwise shift operations
	223/273 Test #223: test bitwise shift operations .......................................   Passed    0.18 sec
	        Start 224: test conv_transpose1d with output_padding
	224/273 Test #224: test conv_transpose1d with output_padding ...........................   Passed    0.07 sec
	        Start 225: test conv_transpose2d with output_padding
	225/273 Test #225: test conv_transpose2d with output_padding ...........................   Passed    0.07 sec
	        Start 226: test conv_transpose3d with output_padding
	226/273 Test #226: test conv_transpose3d with output_padding ...........................   Passed    0.07 sec
	        Start 227: test conv shape overflow
	227/273 Test #227: test conv shape overflow ............................................   Passed    0.05 sec
	        Start 228: test pad shape overflow
	228/273 Test #228: test pad shape overflow .............................................   Passed    0.07 sec
	        Start 229: test fp8 conversion
	229/273 Test #229: test fp8 conversion .................................................   Passed    0.11 sec
	        Start 230: test max min with nan
	230/273 Test #230: test max min with nan ...............................................   Passed    0.07 sec
	        Start 231: roll and tile shape overflow
	231/273 Test #231: roll and tile shape overflow ........................................   Passed    0.10 sec
	        Start 232: test random key
	232/273 Test #232: test random key .....................................................   Passed    0.09 sec
	        Start 233: test global rng
	233/273 Test #233: test global rng .....................................................   Passed    0.06 sec
	        Start 234: test random split
	234/273 Test #234: test random split ...................................................   Passed    0.09 sec
	        Start 235: test random bits
	235/273 Test #235: test random bits ....................................................   Passed    0.12 sec
	        Start 236: test random uniform
	236/273 Test #236: test random uniform .................................................   Passed    0.15 sec
	        Start 237: test random normal
	237/273 Test #237: test random normal ..................................................   Passed    0.13 sec
	        Start 238: test random multivariate_normal
	238/273 Test #238: test random multivariate_normal .....................................   Passed    0.10 sec
	        Start 239: test random randint
	239/273 Test #239: test random randint .................................................   Passed    0.18 sec
	        Start 240: test random bernoulli
	240/273 Test #240: test random bernoulli ...............................................   Passed    0.09 sec
	        Start 241: Test truncated normal
	241/273 Test #241: Test truncated normal ...............................................   Passed    0.12 sec
	        Start 242: test categorical
	242/273 Test #242: test categorical ....................................................   Passed    0.19 sec
	        Start 243: test laplace
	243/273 Test #243: test laplace ........................................................   Passed    0.29 sec
	        Start 244: test stream management
	244/273 Test #244: test stream management ..............................................   Passed    0.08 sec
	        Start 245: test default stream in threads
	245/273 Test #245: test default stream in threads ......................................   Passed    0.07 sec
	        Start 246: test access stream in other thread
	246/273 Test #246: test access stream in other thread ..................................   Passed    0.08 sec
	        Start 247: test new stream in threads
	247/273 Test #247: test new stream in threads ..........................................   Passed    0.05 sec
	        Start 248: test thread unsafe stream
	248/273 Test #248: test thread unsafe stream ...........................................   Passed    0.06 sec
	        Start 249: test thread local stream
	249/273 Test #249: test thread local stream ............................................   Passed    0.10 sec
	        Start 250: test get streams
	250/273 Test #250: test get streams ....................................................   Passed    0.08 sec
	        Start 251: test asynchronous launch
	251/273 Test #251: test asynchronous launch ............................................   Passed    0.08 sec
	        Start 252: test stream placement
	252/273 Test #252: test stream placement ...............................................   Passed    0.07 sec
	        Start 253: test scheduler races
	253/273 Test #253: test scheduler races ................................................   Passed    1.05 sec
	        Start 254: test type promotion
	254/273 Test #254: test type promotion .................................................   Passed    0.04 sec
	        Start 255: test normalize axis
	255/273 Test #255: test normalize axis .................................................   Passed    0.08 sec
	        Start 256: test finfo
	256/273 Test #256: test finfo ..........................................................   Passed    0.08 sec
	        Start 257: test iinfo
	257/273 Test #257: test iinfo ..........................................................   Passed    0.08 sec
	        Start 258: test simple vmap
	258/273 Test #258: test simple vmap ....................................................   Passed    0.16 sec
	        Start 259: test vmap with eval
	259/273 Test #259: test vmap with eval .................................................   Passed    0.11 sec
	        Start 260: test vmap comparison ops
	260/273 Test #260: test vmap comparison ops ............................................   Passed    0.11 sec
	        Start 261: test vmap creation ops
	261/273 Test #261: test vmap creation ops ..............................................   Passed    0.12 sec
	        Start 262: test vmap slice
	262/273 Test #262: test vmap slice .....................................................   Passed    0.08 sec
	        Start 263: test vmap concatenate
	263/273 Test #263: test vmap concatenate ...............................................   Passed    0.07 sec
	        Start 264: test vmap gather
	264/273 Test #264: test vmap gather ....................................................   Passed    0.05 sec
	        Start 265: test vmap take_along_axis with unmapped input and mapped index
	265/273 Test #265: test vmap take_along_axis with unmapped input and mapped index ......   Passed    0.05 sec
	        Start 266: test vmap scatter
	266/273 Test #266: test vmap scatter ...................................................   Passed    0.12 sec
	        Start 267: test vmap SVD
	267/273 Test #267: test vmap SVD .......................................................   Passed    0.09 sec
	        Start 268: test vmap dynamic slices
	268/273 Test #268: test vmap dynamic slices ............................................   Passed    0.12 sec
	        Start 269: test vmap floor_divide integer
	269/273 Test #269: test vmap floor_divide integer ......................................   Passed    0.08 sec
	        Start 270: test vulkan complex scalar view multiply regression
	270/273 Test #270: test vulkan complex scalar view multiply regression .................   Passed    0.06 sec
	        Start 271: test vulkan complex abs general layout regression
	271/273 Test #271: test vulkan complex abs general layout regression ...................   Passed    0.05 sec
	        Start 272: tests
	272/273 Test #272: tests ...............................................................***Failed   11.58 sec
	        Start 273: teardown
	273/273 Test #273: teardown ............................................................   Passed    1.11 sec
	
	99% tests passed, 3 tests failed out of 273
	
	Total Test time (real) =  46.89 sec
	
	The following tests FAILED:
		133 - test solve (Failed)
		217 - test conv1d (Failed)
		272 - tests (Failed)
	Errors while running CTest
	Output from these tests are in: /home/jc/Documents/mlx-opencl82815/mlx-opencl/build/Testing/Temporary/LastTest.log
	Use "--rerun-failed --output-on-failure" to re-run the failed cases verbosely.



28 July 2026

(base) jc@U1:~/Downloads/vdss/mlx-opencwl/mlx-opencl726/mlx-opencl/build/tests$ make test -j16

Running tests...

	        Start   1: test simple allocations
	  1/267 Test   #1: test simple allocations .............................................   Passed    0.09 sec
	        Start   2: test large allocations
	  2/267 Test   #2: test large allocations ..............................................   Passed    0.32 sec
	        Start   3: test cached allocation keeps capacity
	  3/267 Test   #3: test cached allocation keeps capacity ...............................   Passed    0.12 sec
	        Start   4: test clear cache synchronizes cpu streams
	  4/267 Test   #4: test clear cache synchronizes cpu streams ...........................   Passed    0.13 sec
	        Start   5: test arg reduce small
	  5/267 Test   #5: test arg reduce small ...............................................   Passed    0.13 sec
	        Start   6: test arg reduce against cpu
	  6/267 Test   #6: test arg reduce against cpu .........................................   Passed    0.12 sec
	        Start   7: test arg reduce bool
	  7/267 Test   #7: test arg reduce bool ................................................   Passed    0.12 sec
	        Start   8: test arg reduce edge cases
	  8/267 Test   #8: test arg reduce edge cases ..........................................   Passed    0.13 sec
	        Start   9: test arg reduce irregular strides
	  9/267 Test   #9: test arg reduce irregular strides ...................................   Passed    0.12 sec
	        Start  10: test array basics
	 10/267 Test  #10: test array basics ...................................................   Passed    0.13 sec
	        Start  11: test array types
	 11/267 Test  #11: test array types ....................................................   Passed    0.13 sec
	        Start  12: test array metadata
	 12/267 Test  #12: test array metadata .................................................   Passed    0.09 sec
	        Start  13: test array iteration
	 13/267 Test  #13: test array iteration ................................................   Passed    0.13 sec
	        Start  14: test array shared buffer
	 14/267 Test  #14: test array shared buffer ............................................   Passed    0.12 sec
	        Start  15: test make empty array
	 15/267 Test  #15: test make empty array ...............................................   Passed    0.12 sec
	        Start  16: test make array from user buffer
	 16/267 Test  #16: test make array from user buffer ....................................   Passed    0.13 sec
	        Start  17: test negative indexing for shape/strides
	 17/267 Test  #17: test negative indexing for shape/strides ............................   Passed    0.07 sec
	        Start  18: test siblings circular references without eval
	 18/267 Test  #18: test siblings circular references without eval ......................   Passed    0.07 sec
	        Start  19: test stop gradient
	 19/267 Test  #19: test stop gradient ..................................................   Passed    0.18 sec
	        Start  20: test jvp
	 20/267 Test  #20: test jvp ............................................................   Passed    0.15 sec
	        Start  21: test vjp
	 21/267 Test  #21: test vjp ............................................................   Passed    0.16 sec
	        Start  22: test grad
	 22/267 Test  #22: test grad ...........................................................   Passed    0.15 sec
	        Start  23: test transform container reuse does not accumulate stale wrappers
	 23/267 Test  #23: test transform container reuse does not accumulate stale wrappers ...   Passed    0.15 sec
	        Start  24: test creation grads
	 24/267 Test  #24: test creation grads .................................................   Passed    0.16 sec
	        Start  25: test op vjps
	 25/267 Test  #25: test op vjps ........................................................   Passed    5.07 sec
	        Start  26: test gather and take grads
	 26/267 Test  #26: test gather and take grads ..........................................   Passed    2.69 sec
	        Start  27: test slice grads
	 27/267 Test  #27: test slice grads ....................................................   Passed    1.00 sec
	        Start  28: test min and max vjp
	 28/267 Test  #28: test min and max vjp ................................................   Passed    0.16 sec
	        Start  29: test reshape and transpose grads
	 29/267 Test  #29: test reshape and transpose grads ....................................   Passed    0.15 sec
	        Start  30: test copy grads
	 30/267 Test  #30: test copy grads .....................................................   Passed    0.13 sec
	        Start  31: test matmul vjp
	 31/267 Test  #31: test matmul vjp .....................................................   Passed    0.18 sec
	        Start  32: test concatenate grads
	 32/267 Test  #32: test concatenate grads ..............................................   Passed    0.14 sec
	        Start  33: test split grads
	 33/267 Test  #33: test split grads ....................................................   Passed    0.13 sec
	        Start  34: test comparison grads
	 34/267 Test  #34: test comparison grads ...............................................   Passed    0.15 sec
	        Start  35: test as_strided grads
	 35/267 Test  #35: test as_strided grads ...............................................   Passed    0.21 sec
	        Start  36: test jvp from vjp
	 36/267 Test  #36: test jvp from vjp ...................................................   Passed    5.35 sec
	        Start  37: test complex gradients
	 37/267 Test  #37: test complex gradients ..............................................   Passed    0.99 sec
	        Start  38: test scan grads
	 38/267 Test  #38: test scan grads .....................................................   Passed    0.28 sec
	        Start  39: test update state
	 39/267 Test  #39: test update state ...................................................   Passed    0.14 sec
	        Start  40: test grad types
	 40/267 Test  #40: test grad types .....................................................   Passed    0.07 sec
	        Start  41: test grad dynamic slices
	 41/267 Test  #41: test grad dynamic slices ............................................   Passed    0.18 sec
	        Start  42: test masked_scatter autograd
	 42/267 Test  #42: test masked_scatter autograd ........................................   Passed    0.15 sec
	        Start  43: test matmul
	 43/267 Test  #43: test matmul .........................................................   Passed    0.34 sec
	        Start  44: test simple compile
	 44/267 Test  #44: test simple compile .................................................   Passed    0.19 sec
	        Start  45: test compile with grad
	 45/267 Test  #45: test compile with grad ..............................................   Passed    0.20 sec
	        Start  46: test compile inputs with primitive
	 46/267 Test  #46: test compile inputs with primitive ..................................   Passed    2.00 sec
	        Start  47: test compile with created array
	 47/267 Test  #47: test compile with created array .....................................   Passed    0.14 sec
	        Start  48: test nested compile
	 48/267 Test  #48: test nested compile .................................................   Passed    0.12 sec
	        Start  49: test enable and disable compile
	 49/267 Test  #49: test enable and disable compile .....................................   Passed    0.09 sec
	        Start  50: test compile with non-finite constants
	 50/267 Test  #50: test compile with non-finite constants ..............................   Passed    0.13 sec
	        Start  51: test simplify scalars
	 51/267 Test  #51: test simplify scalars ...............................................   Passed    0.10 sec
	        Start  52: test simplify
	 52/267 Test  #52: test simplify .......................................................   Passed    0.07 sec
	        Start  53: test simplify noops
	 53/267 Test  #53: test simplify noops .................................................   Passed    0.12 sec
	        Start  54: test no simplify
	 54/267 Test  #54: test no simplify ....................................................   Passed    0.13 sec
	        Start  55: test simplify multi output
	 55/267 Test  #55: test simplify multi output ..........................................   Passed    0.14 sec
	        Start  56: test compile unary fused
	 56/267 Test  #56: test compile unary fused ............................................   Passed    0.15 sec
	        Start  57: test compile binary fused
	 57/267 Test  #57: test compile binary fused ...........................................   Passed    0.15 sec
	        Start  58: test compile gelu
	 58/267 Test  #58: test compile gelu ...................................................   Passed    0.20 sec
	        Start  59: test compile tape with outside parents
	 59/267 Test  #59: test compile tape with outside parents ..............................   Passed    0.20 sec
	        Start  60: test compile across streams
	 60/267 Test  #60: test compile across streams .........................................   Passed    0.13 sec
	        Start  61: test compile internal output
	 61/267 Test  #61: test compile internal output ........................................   Passed    0.12 sec
	        Start  62: test compile deep graph
	 62/267 Test  #62: test compile deep graph .............................................   Passed    0.17 sec
	        Start  63: test compile repeat input
	 63/267 Test  #63: test compile repeat input ...........................................   Passed    0.16 sec
	        Start  64: test compile compiled function
	 64/267 Test  #64: test compile compiled function ......................................   Passed    0.13 sec
	        Start  65: test transform compiled function
	 65/267 Test  #65: test transform compiled function ....................................   Passed    0.12 sec
	        Start  66: test fusion kernel reuse
	 66/267 Test  #66: test fusion kernel reuse ............................................   Passed    0.16 sec
	        Start  67: test fusion types
	 67/267 Test  #67: test fusion types ...................................................   Passed    0.14 sec
	        Start  68: test shapeless compile
	 68/267 Test  #68: test shapeless compile ..............................................   Passed    0.10 sec
	        Start  69: test compile strides
	 69/267 Test  #69: test compile strides ................................................   Passed    0.14 sec
	        Start  70: test compile change streams
	 70/267 Test  #70: test compile change streams .........................................   Passed    0.13 sec
	        Start  71: test compile lambda
	 71/267 Test  #71: test compile lambda .................................................   Passed    0.13 sec
	        Start  72: test compile with no-ops
	 72/267 Test  #72: test compile with no-ops ............................................   Passed    0.11 sec
	        Start  73: test compile random bits
	 73/267 Test  #73: test compile random bits ............................................   Passed    0.16 sec
	        Start  74: test compile throwing first trace does not poison cache
	 74/267 Test  #74: test compile throwing first trace does not poison cache .............   Passed    0.12 sec
	        Start  75: test arange
	 75/267 Test  #75: test arange .........................................................   Passed    0.13 sec
	        Start  76: test astype
	 76/267 Test  #76: test astype .........................................................   Passed    0.13 sec
	        Start  77: test full
	 77/267 Test  #77: test full ...........................................................   Passed    0.15 sec
	        Start  78: test simple custom vjp
	 78/267 Test  #78: test simple custom vjp ..............................................   Passed    0.13 sec
	        Start  79: test checkpointing
	 79/267 Test  #79: test checkpointing ..................................................   Passed    0.59 sec
	        Start  80: test device placement
	 80/267 Test  #80: test device placement ...............................................   Passed    0.12 sec
	        Start  81: test einsum path
	 81/267 Test  #81: test einsum path ....................................................   Passed    0.08 sec
	        Start  82: test einsum
	 82/267 Test  #82: test einsum .........................................................   Passed    0.21 sec
	        Start  83: test eval
	 83/267 Test  #83: test eval ...........................................................   Passed    0.14 sec
	        Start  84: test eval multiple
	 84/267 Test  #84: test eval multiple ..................................................   Passed    0.17 sec
	        Start  85: test eval with tracer when not tracing
	 85/267 Test  #85: test eval with tracer when not tracing ..............................   Passed    0.14 sec
	        Start  86: test eval graph retention when not tracing
	 86/267 Test  #86: test eval graph retention when not tracing ..........................   Passed    0.13 sec
	        Start  87: test export basic functions
	 87/267 Test  #87: test export basic functions .........................................   Passed    0.15 sec
	        Start  88: test export function with no inputs
	 88/267 Test  #88: test export function with no inputs .................................   Passed    0.11 sec
	        Start  89: test export multi output primitives
	 89/267 Test  #89: test export multi output primitives .................................   Passed    0.16 sec
	        Start  90: test export primitives with state
	 90/267 Test  #90: test export primitives with state ...................................   Passed    0.13 sec
	        Start  91: test export functions with kwargs
	 91/267 Test  #91: test export functions with kwargs ...................................   Passed    0.13 sec
	        Start  92: test export function with variable inputs
	 92/267 Test  #92: test export function with variable inputs ...........................   Passed    0.16 sec
	        Start  93: test export function on different stream
	 93/267 Test  #93: test export function on different stream ............................   Passed    0.12 sec
	        Start  94: test fft basics
	 94/267 Test  #94: test fft basics .....................................................   Passed    0.21 sec
	        Start  95: test real ffts
	 95/267 Test  #95: test real ffts ......................................................   Passed    0.14 sec
	        Start  96: test fftn
	 96/267 Test  #96: test fftn ...........................................................   Passed    0.18 sec
	        Start  97: test fft with provided shape
	 97/267 Test  #97: test fft with provided shape ........................................   Passed    0.13 sec
	        Start  98: test fft vmap
	 98/267 Test  #98: test fft vmap .......................................................   Passed    0.15 sec
	        Start  99: test fft grads
	 99/267 Test  #99: test fft grads ......................................................   Passed    0.20 sec
	        Start 100: test fftshift and ifftshift
	100/267 Test #100: test fftshift and ifftshift .........................................   Passed    0.15 sec
	        Start 101: test gpu arange
	101/267 Test #101: test gpu arange .....................................................   Passed    0.12 sec
	        Start 102: test gpu full
	102/267 Test #102: test gpu full .......................................................   Passed    0.15 sec
	        Start 103: test gpu astype
	103/267 Test #103: test gpu astype .....................................................   Passed    0.14 sec
	        Start 104: test gpu reshape
	104/267 Test #104: test gpu reshape ....................................................   Passed    0.14 sec
	        Start 105: test gpu reduce
	105/267 Test #105: test gpu reduce .....................................................   Passed    0.15 sec
	        Start 106: test gpu reduce with axes
	106/267 Test #106: test gpu reduce with axes ...........................................   Passed    0.14 sec
	        Start 107: test gpu binary ops
	107/267 Test #107: test gpu binary ops .................................................   Passed    0.18 sec
	        Start 108: test gpu unary ops
	108/267 Test #108: test gpu unary ops ..................................................   Passed    0.13 sec
	        Start 109: test gpu random
	109/267 Test #109: test gpu random .....................................................   Passed    0.13 sec
	        Start 110: test gpu matmul
	110/267 Test #110: test gpu matmul .....................................................   Passed    0.14 sec
	        Start 111: test gpu validation
	111/267 Test #111: test gpu validation .................................................   Passed    0.13 sec
	        Start 112: test gpu int32 shape overflow errors
	112/267 Test #112: test gpu int32 shape overflow errors ................................   Passed    0.07 sec
	        Start 113: test memory info
	113/267 Test #113: test memory info ....................................................   Passed    0.10 sec
	        Start 114: test scatter_prod with NaN does not hang
	114/267 Test #114: test scatter_prod with NaN does not hang ............................   Passed    0.10 sec
	        Start 115: test gpu depthwise conv2d non-mod-8 spatial
	115/267 Test #115: test gpu depthwise conv2d non-mod-8 spatial .........................   Passed    0.26 sec
	        Start 116: test layer norm vjp bias grad race
	116/267 Test #116: test layer norm vjp bias grad race ..................................   Passed    3.95 sec
	        Start 117: test fast rms norm gpu
	117/267 Test #117: test fast rms norm gpu ..............................................   Passed    0.60 sec
	        Start 118: test fast rope gpu
	118/267 Test #118: test fast rope gpu ..................................................   Passed    0.34 sec
	        Start 119: test fast sdpa gpu
	119/267 Test #119: test fast sdpa gpu ..................................................   Passed    0.78 sec
	        Start 120: [mlx.core.linalg.norm] no ord
	120/267 Test #120: [mlx.core.linalg.norm] no ord .......................................   Passed    0.38 sec
	        Start 121: [mlx.core.linalg.norm] double ord
	121/267 Test #121: [mlx.core.linalg.norm] double ord ...................................   Passed    0.73 sec
	        Start 122: [mlx.core.linalg.norm] string ord
	122/267 Test #122: [mlx.core.linalg.norm] string ord ...................................   Passed    1.90 sec
	        Start 123: test QR factorization
	123/267 Test #123: test QR factorization ...............................................   Passed    0.12 sec
	        Start 124: test SVD factorization
	124/267 Test #124: test SVD factorization ..............................................   Passed    0.80 sec
	        Start 125: test matrix inversion
	125/267 Test #125: test matrix inversion ...............................................   Passed    0.36 sec
	        Start 126: test matrix cholesky
	126/267 Test #126: test matrix cholesky ................................................   Passed    0.33 sec
	        Start 127: test matrix pseudo-inverse
	127/267 Test #127: test matrix pseudo-inverse ..........................................   Passed    0.61 sec
	        Start 128: test cross product
	128/267 Test #128: test cross product ..................................................   Passed    0.15 sec
	        Start 129: test matrix eigh
	129/267 Test #129: test matrix eigh ....................................................   Passed    0.15 sec
	        Start 130: test lu
	130/267 Test #130: test lu .............................................................   Passed    0.80 sec
	        Start 131: test solve
	131/267 Test #131: test solve ..........................................................   Passed    0.16 sec
	        Start 132: test solve_triangluar
	132/267 Test #132: test solve_triangluar ...............................................   Passed    0.08 sec
	        Start 133: test det
	133/267 Test #133: test det ............................................................   Passed    0.11 sec
	        Start 134: test slogdet
	134/267 Test #134: test slogdet ........................................................   Passed    0.07 sec
	        Start 135: test save_safetensors
	135/267 Test #135: test save_safetensors ...............................................   Passed    0.12 sec
	        Start 136: test safetensors file boundary validation
	136/267 Test #136: test safetensors file boundary validation ...........................   Passed    0.09 sec
	        Start 137: test gguf
	137/267 Test #137: test gguf ...........................................................   Passed    0.15 sec
	        Start 138: test gguf metadata
	138/267 Test #138: test gguf metadata ..................................................   Passed    0.10 sec
	        Start 139: test single array serialization
	139/267 Test #139: test single array serialization .....................................   Passed    0.77 sec
	        Start 140: test copy
	140/267 Test #140: test copy ...........................................................   Passed    0.06 sec
	        Start 141: test reshape
	141/267 Test #141: test reshape ........................................................   Passed    0.09 sec
	        Start 142: test flatten
	142/267 Test #142: test flatten ........................................................   Passed    0.08 sec
	        Start 143: test unflatten
	143/267 Test #143: test unflatten ......................................................   Passed    0.08 sec
	        Start 144: test squeeze and expand
	144/267 Test #144: test squeeze and expand .............................................   Passed    0.10 sec
	        Start 145: test slice
	145/267 Test #145: test slice ..........................................................   Passed    0.10 sec
	        Start 146: test slice update
	146/267 Test #146: test slice update ...................................................   Passed    0.11 sec
	        Start 147: test slice update add
	147/267 Test #147: test slice update add ...............................................   Passed    0.11 sec
	        Start 148: test dynamic slice
	148/267 Test #148: test dynamic slice ..................................................   Passed    0.12 sec
	        Start 149: test dynamic slice update
	149/267 Test #149: test dynamic slice update ...........................................   Passed    0.09 sec
	        Start 150: test split
	150/267 Test #150: test split ..........................................................   Passed    0.12 sec
	        Start 151: test flip
	151/267 Test #151: test flip ...........................................................   Passed    0.12 sec
	        Start 152: test unstack
	152/267 Test #152: test unstack ........................................................   Passed    0.12 sec
	        Start 153: test swap and move axes
	153/267 Test #153: test swap and move axes .............................................   Passed    0.07 sec
	        Start 154: test transpose
	154/267 Test #154: test transpose ......................................................   Passed    0.11 sec
	        Start 155: test comparison ops
	155/267 Test #155: test comparison ops .................................................   Passed    0.11 sec
	        Start 156: test is nan
	156/267 Test #156: test is nan .........................................................   Passed    0.09 sec
	        Start 157: test is inf
	157/267 Test #157: test is inf .........................................................   Passed    0.13 sec
	        Start 158: test all close
	158/267 Test #158: test all close ......................................................   Passed    0.15 sec
	        Start 159: test is close
	159/267 Test #159: test is close .......................................................   Passed    0.11 sec
	        Start 160: test reduction ops
	160/267 Test #160: test reduction ops ..................................................   Passed    1.34 sec
	        Start 161: test irregular binary ops
	161/267 Test #161: test irregular binary ops ...........................................   Passed    0.12 sec
	        Start 162: test arithmetic unary ops
	162/267 Test #162: test arithmetic unary ops ...........................................   Passed    0.70 sec
	        Start 163: test error functions
	163/267 Test #163: test error functions ................................................   Passed    0.13 sec
	        Start 164: test arithmetic binary ops
	164/267 Test #164: test arithmetic binary ops ..........................................   Passed    0.39 sec
	        Start 165: test broadcast
	165/267 Test #165: test broadcast ......................................................   Passed    0.08 sec
	        Start 166: test gather
	166/267 Test #166: test gather .........................................................   Passed    0.73 sec
	        Start 167: test take
	167/267 Test #167: test take ...........................................................   Passed    3.29 sec
	        Start 168: test gather contiguity
	168/267 Test #168: test gather contiguity ..............................................   Passed    0.11 sec
	        Start 169: test take along axis
	169/267 Test #169: test take along axis ................................................   Passed    2.37 sec
	        Start 170: test put along axis
	170/267 Test #170: test put along axis .................................................   Passed    0.11 sec
	        Start 171: test scatter
	171/267 Test #171: test scatter ........................................................   Passed    0.45 sec
	        Start 172: test masked_scatter
	172/267 Test #172: test masked_scatter .................................................   Passed    0.06 sec
	        Start 173: test is positive infinity
	173/267 Test #173: test is positive infinity ...........................................   Passed    0.12 sec
	        Start 174: test is negative infinity
	174/267 Test #174: test is negative infinity ...........................................   Passed    0.12 sec
	        Start 175: test scatter types
	175/267 Test #175: test scatter types ..................................................   Passed    0.18 sec
	        Start 176: test complex ops
	176/267 Test #176: test complex ops ....................................................   Passed    0.40 sec
	        Start 177: test as_strided op
	177/267 Test #177: test as_strided op ..................................................   Passed    0.11 sec
	        Start 178: test scan op
	178/267 Test #178: test scan op ........................................................   Passed    0.08 sec
	        Start 179: test pad
	179/267 Test #179: test pad ............................................................   Passed    0.09 sec
	        Start 180: test power
	180/267 Test #180: test power ..........................................................   Passed    0.80 sec
	        Start 181: test where
	181/267 Test #181: test where ..........................................................   Passed    0.13 sec
	        Start 182: test stack
	182/267 Test #182: test stack ..........................................................   Passed    0.07 sec
	        Start 183: test full_like
	183/267 Test #183: test full_like ......................................................   Passed    0.07 sec
	        Start 184: test eye
	184/267 Test #184: test eye ............................................................   Passed    0.09 sec
	        Start 185: test tri
	185/267 Test #185: test tri ............................................................   Passed    0.09 sec
	        Start 186: test tril
	186/267 Test #186: test tril ...........................................................   Passed    0.11 sec
	        Start 187: test triu
	187/267 Test #187: test triu ...........................................................   Passed    0.10 sec
	        Start 188: test identity
	188/267 Test #188: test identity .......................................................   Passed    0.11 sec
	        Start 189: test eye with positive k offset
	189/267 Test #189: test eye with positive k offset .....................................   Passed    0.07 sec
	        Start 190: test eye with negative k offset
	190/267 Test #190: test eye with negative k offset .....................................   Passed    0.11 sec
	        Start 191: test basic clipping
	191/267 Test #191: test basic clipping .................................................   Passed    0.36 sec
	        Start 192: test clipping with only min
	192/267 Test #192: test clipping with only min .........................................   Passed    0.08 sec
	        Start 193: test clipping with only max
	193/267 Test #193: test clipping with only max .........................................   Passed    0.35 sec
	        Start 194: test linspace
	194/267 Test #194: test linspace .......................................................   Passed    0.12 sec
	        Start 195: test quantize dequantize
	195/267 Test #195: test quantize dequantize ............................................   Passed    0.12 sec
	        Start 196: test repeat
	196/267 Test #196: test repeat .........................................................   Passed    0.06 sec
	        Start 197: tile
	197/267 Test #197: tile ................................................................   Passed    0.12 sec
	        Start 198: tensordot
	198/267 Test #198: tensordot ...........................................................   Passed    0.14 sec
	        Start 199: outer
	199/267 Test #199: outer ...............................................................   Passed    0.08 sec
	        Start 200: inner
	200/267 Test #200: inner ...............................................................   Passed    0.14 sec
	        Start 201: test divmod
	201/267 Test #201: test divmod .........................................................   Passed    0.08 sec
	        Start 202: test diagonal
	202/267 Test #202: test diagonal .......................................................   Passed    0.15 sec
	        Start 203: test diag
	203/267 Test #203: test diag ...........................................................   Passed    0.13 sec
	        Start 204: test issubdtype
	204/267 Test #204: test issubdtype .....................................................   Passed    0.08 sec
	        Start 205: test atleast_1d
	205/267 Test #205: test atleast_1d .....................................................   Passed    0.07 sec
	        Start 206: test atleast_1d vector
	206/267 Test #206: test atleast_1d vector ..............................................   Passed    0.11 sec
	        Start 207: test atleast_2d
	207/267 Test #207: test atleast_2d .....................................................   Passed    0.10 sec
	        Start 208: test atleast_2d vector
	208/267 Test #208: test atleast_2d vector ..............................................   Passed    0.07 sec
	        Start 209: test atleast_3d
	209/267 Test #209: test atleast_3d .....................................................   Passed    0.07 sec
	        Start 210: test atleast_3d vector
	210/267 Test #210: test atleast_3d vector ..............................................   Passed    0.06 sec
	        Start 211: test topk
	211/267 Test #211: test topk ...........................................................   Passed    0.11 sec
	        Start 212: test meshgrid
	212/267 Test #212: test meshgrid .......................................................   Passed    0.08 sec
	        Start 213: test conv1d
	213/267 Test #213: test conv1d .........................................................   Passed    0.09 sec
	        Start 214: test conv2d
	214/267 Test #214: test conv2d .........................................................   Passed    0.15 sec
	        Start 215: test trace
	215/267 Test #215: test trace ..........................................................   Passed    0.14 sec
	        Start 216: test view
	216/267 Test #216: test view ...........................................................   Passed    0.11 sec
	        Start 217: test roll
	217/267 Test #217: test roll ...........................................................   Passed    0.10 sec
	        Start 218: test contiguous
	218/267 Test #218: test contiguous .....................................................   Passed    0.11 sec
	        Start 219: test bitwise shift operations
	219/267 Test #219: test bitwise shift operations .......................................   Passed    0.17 sec
	        Start 220: test conv_transpose1d with output_padding
	220/267 Test #220: test conv_transpose1d with output_padding ...........................   Passed    0.09 sec
	        Start 221: test conv_transpose2d with output_padding
	221/267 Test #221: test conv_transpose2d with output_padding ...........................   Passed    0.08 sec
	        Start 222: test conv_transpose3d with output_padding
	222/267 Test #222: test conv_transpose3d with output_padding ...........................   Passed    0.11 sec
	        Start 223: test fp8 conversion
	223/267 Test #223: test fp8 conversion .................................................   Passed    0.12 sec
	        Start 224: test max min with nan
	224/267 Test #224: test max min with nan ...............................................   Passed    0.10 sec
	        Start 225: roll and tile shape overflow
	225/267 Test #225: roll and tile shape overflow ........................................   Passed    0.10 sec
	        Start 226: test random key
	226/267 Test #226: test random key .....................................................   Passed    0.12 sec
	        Start 227: test global rng
	227/267 Test #227: test global rng .....................................................   Passed    0.07 sec
	        Start 228: test random split
	228/267 Test #228: test random split ...................................................   Passed    0.10 sec
	        Start 229: test random bits
	229/267 Test #229: test random bits ....................................................   Passed    1.09 sec
	        Start 230: test random uniform
	230/267 Test #230: test random uniform .................................................   Passed    1.05 sec
	        Start 231: test random normal
	231/267 Test #231: test random normal ..................................................   Passed    0.82 sec
	        Start 232: test random multivariate_normal
	232/267 Test #232: test random multivariate_normal .....................................   Passed    0.07 sec
	        Start 233: test random randint
	233/267 Test #233: test random randint .................................................   Passed    0.72 sec
	        Start 234: test random bernoulli
	234/267 Test #234: test random bernoulli ...............................................   Passed    0.10 sec
	        Start 235: Test truncated normal
	235/267 Test #235: Test truncated normal ...............................................   Passed    0.55 sec
	        Start 236: test categorical
	236/267 Test #236: test categorical ....................................................   Passed    1.01 sec
	        Start 237: test laplace
	237/267 Test #237: test laplace ........................................................   Passed    1.17 sec
	        Start 238: test stream management
	238/267 Test #238: test stream management ..............................................   Passed    0.08 sec
	        Start 239: test default stream in threads
	239/267 Test #239: test default stream in threads ......................................   Passed    0.05 sec
	        Start 240: test access stream in other thread
	240/267 Test #240: test access stream in other thread ..................................   Passed    0.06 sec
	        Start 241: test new stream in threads
	241/267 Test #241: test new stream in threads ..........................................   Passed    0.08 sec
	        Start 242: test thread unsafe stream
	242/267 Test #242: test thread unsafe stream ...........................................   Passed    0.10 sec
	        Start 243: test thread local stream
	243/267 Test #243: test thread local stream ............................................   Passed    0.09 sec
	        Start 244: test get streams
	244/267 Test #244: test get streams ....................................................   Passed    0.05 sec
	        Start 245: test asynchronous launch
	245/267 Test #245: test asynchronous launch ............................................   Passed    0.10 sec
	        Start 246: test stream placement
	246/267 Test #246: test stream placement ...............................................   Passed    0.06 sec
	        Start 247: test scheduler races
	247/267 Test #247: test scheduler races ................................................   Passed    0.77 sec
	        Start 248: test type promotion
	248/267 Test #248: test type promotion .................................................   Passed    0.07 sec
	        Start 249: test normalize axis
	249/267 Test #249: test normalize axis .................................................   Passed    0.09 sec
	        Start 250: test finfo
	250/267 Test #250: test finfo ..........................................................   Passed    0.08 sec
	        Start 251: test iinfo
	251/267 Test #251: test iinfo ..........................................................   Passed    0.08 sec
	        Start 252: test simple vmap
	252/267 Test #252: test simple vmap ....................................................   Passed    0.18 sec
	        Start 253: test vmap with eval
	253/267 Test #253: test vmap with eval .................................................   Passed    0.10 sec
	        Start 254: test vmap comparison ops
	254/267 Test #254: test vmap comparison ops ............................................   Passed    0.09 sec
	        Start 255: test vmap creation ops
	255/267 Test #255: test vmap creation ops ..............................................   Passed    0.13 sec
	        Start 256: test vmap slice
	256/267 Test #256: test vmap slice .....................................................   Passed    0.12 sec
	        Start 257: test vmap concatenate
	257/267 Test #257: test vmap concatenate ...............................................   Passed    0.12 sec
	        Start 258: test vmap gather
	258/267 Test #258: test vmap gather ....................................................   Passed    0.06 sec
	        Start 259: test vmap take_along_axis with unmapped input and mapped index
	259/267 Test #259: test vmap take_along_axis with unmapped input and mapped index ......   Passed    0.08 sec
	        Start 260: test vmap scatter
	260/267 Test #260: test vmap scatter ...................................................   Passed    0.10 sec
	        Start 261: test vmap SVD
	261/267 Test #261: test vmap SVD .......................................................   Passed    0.09 sec
	        Start 262: test vmap dynamic slices
	262/267 Test #262: test vmap dynamic slices ............................................   Passed    0.12 sec
	        Start 263: test vmap floor_divide integer
	263/267 Test #263: test vmap floor_divide integer ......................................   Passed    0.14 sec
	        Start 264: test vulkan complex scalar view multiply regression
	264/267 Test #264: test vulkan complex scalar view multiply regression .................   Passed    0.06 sec
	        Start 265: test vulkan complex abs general layout regression
	265/267 Test #265: test vulkan complex abs general layout regression ...................   Passed    0.09 sec
	        Start 266: tests
	266/267 Test #266: tests ...............................................................   Passed   38.80 sec
	        Start 267: teardown
	267/267 Test #267: teardown ............................................................   Passed    1.09 sec
	
	100% tests passed, 0 tests failed out of 267
	
	Total Test time (real) = 115.97 sec



---
2026.7.28

Align to MLX 0.3.20 release, with extra test cases on deep-wise conv and layer normalization.

Next: need to add C++ test cases for FAST primitives.  

	(base) jc@U1:~/Downloads/vdss/mlx-opencwl/mlx-opencl726/mlx-opencl/build/tests$ make tests -j16
	[  0%] Built target cpu_compiled_preamble
	[  0%] Built target mlx_version
	[  1%] Built target gguflib
	[ 57%] Built target opencl_kernels
	[ 57%] Building CXX object CMakeFiles/mlx.dir/mlx/backend/opencl/opencl_convolution.cpp.o
	[ 57%] Linking CXX static library libmlx.a
	[ 92%] Built target mlx
	[ 92%] Linking CXX executable tests
	[OpenCL] Double precision support: NO (fallback to float)
	[OpenCL] Half mode: PROMOTED (float compute, export MLX_OPENCL_NATIVE_HALF=0) on Intel(R) OpenCL Graphics
	[100%] Built target tests
	(base) jc@U1:~/Downloads/vdss/mlx-opencwl/mlx-opencl726/mlx-opencl/build/tests$ make test -j16
	Running tests...
	Test project /home/jc/Downloads/vdss/mlx-opencwl/mlx-opencl726/mlx-opencl/build/tests
	Connected to MAKE jobserver
	        Start   1: test simple allocations
	  1/264 Test   #1: test simple allocations .............................................   Passed    0.06 sec
	        Start   2: test large allocations
	  2/264 Test   #2: test large allocations ..............................................   Passed    0.18 sec
	        Start   3: test cached allocation keeps capacity
	  3/264 Test   #3: test cached allocation keeps capacity ...............................   Passed    0.07 sec
	        Start   4: test clear cache synchronizes cpu streams
	  4/264 Test   #4: test clear cache synchronizes cpu streams ...........................   Passed    0.08 sec
	        Start   5: test arg reduce small
	  5/264 Test   #5: test arg reduce small ...............................................   Passed    0.06 sec
	        Start   6: test arg reduce against cpu
	  6/264 Test   #6: test arg reduce against cpu .........................................   Passed    0.06 sec
	        Start   7: test arg reduce bool
	  7/264 Test   #7: test arg reduce bool ................................................   Passed    0.06 sec
	        Start   8: test arg reduce edge cases
	  8/264 Test   #8: test arg reduce edge cases ..........................................   Passed    0.09 sec
	        Start   9: test arg reduce irregular strides
	  9/264 Test   #9: test arg reduce irregular strides ...................................   Passed    0.06 sec
	        Start  10: test array basics
	 10/264 Test  #10: test array basics ...................................................   Passed    0.10 sec
	        Start  11: test array types
	 11/264 Test  #11: test array types ....................................................   Passed    0.11 sec
	        Start  12: test array metadata
	 12/264 Test  #12: test array metadata .................................................   Passed    0.11 sec
	        Start  13: test array iteration
	 13/264 Test  #13: test array iteration ................................................   Passed    0.07 sec
	        Start  14: test array shared buffer
	 14/264 Test  #14: test array shared buffer ............................................   Passed    0.07 sec
	        Start  15: test make empty array
	 15/264 Test  #15: test make empty array ...............................................   Passed    0.06 sec
	        Start  16: test make array from user buffer
	 16/264 Test  #16: test make array from user buffer ....................................   Passed    0.10 sec
	        Start  17: test negative indexing for shape/strides
	 17/264 Test  #17: test negative indexing for shape/strides ............................   Passed    0.08 sec
	        Start  18: test siblings circular references without eval
	 18/264 Test  #18: test siblings circular references without eval ......................   Passed    0.07 sec
	        Start  19: test stop gradient
	 19/264 Test  #19: test stop gradient ..................................................   Passed    0.12 sec
	        Start  20: test jvp
	 20/264 Test  #20: test jvp ............................................................   Passed    0.07 sec
	        Start  21: test vjp
	 21/264 Test  #21: test vjp ............................................................   Passed    0.08 sec
	        Start  22: test grad
	 22/264 Test  #22: test grad ...........................................................   Passed    0.12 sec
	        Start  23: test transform container reuse does not accumulate stale wrappers
	 23/264 Test  #23: test transform container reuse does not accumulate stale wrappers ...   Passed    0.09 sec
	        Start  24: test creation grads
	 24/264 Test  #24: test creation grads .................................................   Passed    0.11 sec
	        Start  25: test op vjps
	 25/264 Test  #25: test op vjps ........................................................   Passed    2.09 sec
	        Start  26: test gather and take grads
	 26/264 Test  #26: test gather and take grads ..........................................   Passed    1.25 sec
	        Start  27: test slice grads
	 27/264 Test  #27: test slice grads ....................................................   Passed    0.49 sec
	        Start  28: test min and max vjp
	 28/264 Test  #28: test min and max vjp ................................................   Passed    0.11 sec
	        Start  29: test reshape and transpose grads
	 29/264 Test  #29: test reshape and transpose grads ....................................   Passed    0.10 sec
	        Start  30: test copy grads
	 30/264 Test  #30: test copy grads .....................................................   Passed    0.11 sec
	        Start  31: test matmul vjp
	 31/264 Test  #31: test matmul vjp .....................................................   Passed    0.13 sec
	        Start  32: test concatenate grads
	 32/264 Test  #32: test concatenate grads ..............................................   Passed    0.11 sec
	        Start  33: test split grads
	 33/264 Test  #33: test split grads ....................................................   Passed    0.11 sec
	        Start  34: test comparison grads
	 34/264 Test  #34: test comparison grads ...............................................   Passed    0.14 sec
	        Start  35: test as_strided grads
	 35/264 Test  #35: test as_strided grads ...............................................   Passed    0.14 sec
	        Start  36: test jvp from vjp
	 36/264 Test  #36: test jvp from vjp ...................................................   Passed    2.20 sec
	        Start  37: test complex gradients
	 37/264 Test  #37: test complex gradients ..............................................   Passed    0.44 sec
	        Start  38: test scan grads
	 38/264 Test  #38: test scan grads .....................................................   Passed    0.19 sec
	        Start  39: test update state
	 39/264 Test  #39: test update state ...................................................   Passed    0.07 sec
	        Start  40: test grad types
	 40/264 Test  #40: test grad types .....................................................   Passed    0.06 sec
	        Start  41: test grad dynamic slices
	 41/264 Test  #41: test grad dynamic slices ............................................   Passed    0.12 sec
	        Start  42: test masked_scatter autograd
	 42/264 Test  #42: test masked_scatter autograd ........................................   Passed    0.11 sec
	        Start  43: test matmul
	 43/264 Test  #43: test matmul .........................................................   Passed    0.16 sec
	        Start  44: test simple compile
	 44/264 Test  #44: test simple compile .................................................   Passed    0.12 sec
	        Start  45: test compile with grad
	 45/264 Test  #45: test compile with grad ..............................................   Passed    0.11 sec
	        Start  46: test compile inputs with primitive
	 46/264 Test  #46: test compile inputs with primitive ..................................   Passed    0.80 sec
	        Start  47: test compile with created array
	 47/264 Test  #47: test compile with created array .....................................   Passed    0.07 sec
	        Start  48: test nested compile
	 48/264 Test  #48: test nested compile .................................................   Passed    0.09 sec
	        Start  49: test enable and disable compile
	 49/264 Test  #49: test enable and disable compile .....................................   Passed    0.05 sec
	        Start  50: test compile with non-finite constants
	 50/264 Test  #50: test compile with non-finite constants ..............................   Passed    0.09 sec
	        Start  51: test simplify scalars
	 51/264 Test  #51: test simplify scalars ...............................................   Passed    0.06 sec
	        Start  52: test simplify
	 52/264 Test  #52: test simplify .......................................................   Passed    0.07 sec
	        Start  53: test simplify noops
	 53/264 Test  #53: test simplify noops .................................................   Passed    0.07 sec
	        Start  54: test no simplify
	 54/264 Test  #54: test no simplify ....................................................   Passed    0.08 sec
	        Start  55: test simplify multi output
	 55/264 Test  #55: test simplify multi output ..........................................   Passed    0.10 sec
	        Start  56: test compile unary fused
	 56/264 Test  #56: test compile unary fused ............................................   Passed    0.11 sec
	        Start  57: test compile binary fused
	 57/264 Test  #57: test compile binary fused ...........................................   Passed    0.07 sec
	        Start  58: test compile gelu
	 58/264 Test  #58: test compile gelu ...................................................   Passed    0.12 sec
	        Start  59: test compile tape with outside parents
	 59/264 Test  #59: test compile tape with outside parents ..............................   Passed    0.12 sec
	        Start  60: test compile across streams
	 60/264 Test  #60: test compile across streams .........................................   Passed    0.07 sec
	        Start  61: test compile internal output
	 61/264 Test  #61: test compile internal output ........................................   Passed    0.10 sec
	        Start  62: test compile deep graph
	 62/264 Test  #62: test compile deep graph .............................................   Passed    0.13 sec
	        Start  63: test compile repeat input
	 63/264 Test  #63: test compile repeat input ...........................................   Passed    0.08 sec
	        Start  64: test compile compiled function
	 64/264 Test  #64: test compile compiled function ......................................   Passed    0.05 sec
	        Start  65: test transform compiled function
	 65/264 Test  #65: test transform compiled function ....................................   Passed    0.09 sec
	        Start  66: test fusion kernel reuse
	 66/264 Test  #66: test fusion kernel reuse ............................................   Passed    0.11 sec
	        Start  67: test fusion types
	 67/264 Test  #67: test fusion types ...................................................   Passed    0.08 sec
	        Start  68: test shapeless compile
	 68/264 Test  #68: test shapeless compile ..............................................   Passed    0.09 sec
	        Start  69: test compile strides
	 69/264 Test  #69: test compile strides ................................................   Passed    0.09 sec
	        Start  70: test compile change streams
	 70/264 Test  #70: test compile change streams .........................................   Passed    0.08 sec
	        Start  71: test compile lambda
	 71/264 Test  #71: test compile lambda .................................................   Passed    0.08 sec
	        Start  72: test compile with no-ops
	 72/264 Test  #72: test compile with no-ops ............................................   Passed    0.06 sec
	        Start  73: test compile random bits
	 73/264 Test  #73: test compile random bits ............................................   Passed    0.09 sec
	        Start  74: test compile throwing first trace does not poison cache
	 74/264 Test  #74: test compile throwing first trace does not poison cache .............   Passed    0.09 sec
	        Start  75: test arange
	 75/264 Test  #75: test arange .........................................................   Passed    0.10 sec
	        Start  76: test astype
	 76/264 Test  #76: test astype .........................................................   Passed    0.08 sec
	        Start  77: test full
	 77/264 Test  #77: test full ...........................................................   Passed    0.12 sec
	        Start  78: test simple custom vjp
	 78/264 Test  #78: test simple custom vjp ..............................................   Passed    0.09 sec
	        Start  79: test checkpointing
	 79/264 Test  #79: test checkpointing ..................................................   Passed    0.28 sec
	        Start  80: test device placement
	 80/264 Test  #80: test device placement ...............................................   Passed    0.07 sec
	        Start  81: test einsum path
	 81/264 Test  #81: test einsum path ....................................................   Passed    0.08 sec
	        Start  82: test einsum
	 82/264 Test  #82: test einsum .........................................................   Passed    0.15 sec
	        Start  83: test eval
	 83/264 Test  #83: test eval ...........................................................   Passed    0.08 sec
	        Start  84: test eval multiple
	 84/264 Test  #84: test eval multiple ..................................................   Passed    0.11 sec
	        Start  85: test eval with tracer when not tracing
	 85/264 Test  #85: test eval with tracer when not tracing ..............................   Passed    0.08 sec
	        Start  86: test eval graph retention when not tracing
	 86/264 Test  #86: test eval graph retention when not tracing ..........................   Passed    0.08 sec
	        Start  87: test export basic functions
	 87/264 Test  #87: test export basic functions .........................................   Passed    0.12 sec
	        Start  88: test export function with no inputs
	 88/264 Test  #88: test export function with no inputs .................................   Passed    0.10 sec
	        Start  89: test export multi output primitives
	 89/264 Test  #89: test export multi output primitives .................................   Passed    0.09 sec
	        Start  90: test export primitives with state
	 90/264 Test  #90: test export primitives with state ...................................   Passed    0.11 sec
	        Start  91: test export functions with kwargs
	 91/264 Test  #91: test export functions with kwargs ...................................   Passed    0.07 sec
	        Start  92: test export function with variable inputs
	 92/264 Test  #92: test export function with variable inputs ...........................   Passed    0.09 sec
	        Start  93: test export function on different stream
	 93/264 Test  #93: test export function on different stream ............................   Passed    0.08 sec
	        Start  94: test fft basics
	 94/264 Test  #94: test fft basics .....................................................   Passed    1.56 sec
	        Start  95: test real ffts
	 95/264 Test  #95: test real ffts ......................................................   Passed    0.28 sec
	        Start  96: test fftn
	 96/264 Test  #96: test fftn ...........................................................   Passed    0.82 sec
	        Start  97: test fft with provided shape
	 97/264 Test  #97: test fft with provided shape ........................................   Passed    0.07 sec
	        Start  98: test fft vmap
	 98/264 Test  #98: test fft vmap .......................................................   Passed    0.80 sec
	        Start  99: test fft grads
	 99/264 Test  #99: test fft grads ......................................................   Passed    1.14 sec
	        Start 100: test fftshift and ifftshift
	100/264 Test #100: test fftshift and ifftshift .........................................   Passed    0.10 sec
	        Start 101: test gpu arange
	101/264 Test #101: test gpu arange .....................................................   Passed    0.13 sec
	        Start 102: test gpu full
	102/264 Test #102: test gpu full .......................................................   Passed    0.09 sec
	        Start 103: test gpu astype
	103/264 Test #103: test gpu astype .....................................................   Passed    0.09 sec
	        Start 104: test gpu reshape
	104/264 Test #104: test gpu reshape ....................................................   Passed    0.08 sec
	        Start 105: test gpu reduce
	105/264 Test #105: test gpu reduce .....................................................   Passed    0.12 sec
	        Start 106: test gpu reduce with axes
	106/264 Test #106: test gpu reduce with axes ...........................................   Passed    0.10 sec
	        Start 107: test gpu binary ops
	107/264 Test #107: test gpu binary ops .................................................   Passed    0.12 sec
	        Start 108: test gpu unary ops
	108/264 Test #108: test gpu unary ops ..................................................   Passed    0.13 sec
	        Start 109: test gpu random
	109/264 Test #109: test gpu random .....................................................   Passed    0.06 sec
	        Start 110: test gpu matmul
	110/264 Test #110: test gpu matmul .....................................................   Passed    0.10 sec
	        Start 111: test gpu validation
	111/264 Test #111: test gpu validation .................................................   Passed    0.08 sec
	        Start 112: test gpu int32 shape overflow errors
	112/264 Test #112: test gpu int32 shape overflow errors ................................   Passed    0.06 sec
	        Start 113: test memory info
	113/264 Test #113: test memory info ....................................................   Passed    0.07 sec
	        Start 114: test scatter_prod with NaN does not hang
	114/264 Test #114: test scatter_prod with NaN does not hang ............................   Passed    0.07 sec
	        Start 115: test gpu depthwise conv2d non-mod-8 spatial
	115/264 Test #115: test gpu depthwise conv2d non-mod-8 spatial .........................   Passed    0.22 sec
	        Start 116: test layer norm vjp bias grad race
	116/264 Test #116: test layer norm vjp bias grad race ..................................   Passed    4.40 sec
	        Start 117: [mlx.core.linalg.norm] no ord
	117/264 Test #117: [mlx.core.linalg.norm] no ord .......................................   Passed    0.34 sec
	        Start 118: [mlx.core.linalg.norm] double ord
	118/264 Test #118: [mlx.core.linalg.norm] double ord ...................................   Passed    0.65 sec
	        Start 119: [mlx.core.linalg.norm] string ord
	119/264 Test #119: [mlx.core.linalg.norm] string ord ...................................   Passed    1.56 sec
	        Start 120: test QR factorization
	120/264 Test #120: test QR factorization ...............................................   Passed    0.13 sec
	        Start 121: test SVD factorization
	121/264 Test #121: test SVD factorization ..............................................   Passed    0.70 sec
	        Start 122: test matrix inversion
	122/264 Test #122: test matrix inversion ...............................................   Passed    0.36 sec
	        Start 123: test matrix cholesky
	123/264 Test #123: test matrix cholesky ................................................   Passed    0.30 sec
	        Start 124: test matrix pseudo-inverse
	124/264 Test #124: test matrix pseudo-inverse ..........................................   Passed    0.58 sec
	        Start 125: test cross product
	125/264 Test #125: test cross product ..................................................   Passed    0.13 sec
	        Start 126: test matrix eigh
	126/264 Test #126: test matrix eigh ....................................................   Passed    0.15 sec
	        Start 127: test lu
	127/264 Test #127: test lu .............................................................   Passed    0.65 sec
	        Start 128: test solve
	128/264 Test #128: test solve ..........................................................   Passed    0.14 sec
	        Start 129: test solve_triangluar
	129/264 Test #129: test solve_triangluar ...............................................   Passed    0.08 sec
	        Start 130: test det
	130/264 Test #130: test det ............................................................   Passed    0.07 sec
	        Start 131: test slogdet
	131/264 Test #131: test slogdet ........................................................   Passed    0.08 sec
	        Start 132: test save_safetensors
	132/264 Test #132: test save_safetensors ...............................................   Passed    0.07 sec
	        Start 133: test safetensors file boundary validation
	133/264 Test #133: test safetensors file boundary validation ...........................   Passed    0.05 sec
	        Start 134: test gguf
	134/264 Test #134: test gguf ...........................................................   Passed    0.13 sec
	        Start 135: test gguf metadata
	135/264 Test #135: test gguf metadata ..................................................   Passed    0.10 sec
	        Start 136: test single array serialization
	136/264 Test #136: test single array serialization .....................................   Passed    0.77 sec
	        Start 137: test copy
	137/264 Test #137: test copy ...........................................................   Passed    0.09 sec
	        Start 138: test reshape
	138/264 Test #138: test reshape ........................................................   Passed    0.08 sec
	        Start 139: test flatten
	139/264 Test #139: test flatten ........................................................   Passed    0.06 sec
	        Start 140: test unflatten
	140/264 Test #140: test unflatten ......................................................   Passed    0.06 sec
	        Start 141: test squeeze and expand
	141/264 Test #141: test squeeze and expand .............................................   Passed    0.06 sec
	        Start 142: test slice
	142/264 Test #142: test slice ..........................................................   Passed    0.06 sec
	        Start 143: test slice update
	143/264 Test #143: test slice update ...................................................   Passed    0.05 sec
	        Start 144: test slice update add
	144/264 Test #144: test slice update add ...............................................   Passed    0.12 sec
	        Start 145: test dynamic slice
	145/264 Test #145: test dynamic slice ..................................................   Passed    0.08 sec
	        Start 146: test dynamic slice update
	146/264 Test #146: test dynamic slice update ...........................................   Passed    0.09 sec
	        Start 147: test split
	147/264 Test #147: test split ..........................................................   Passed    0.10 sec
	        Start 148: test flip
	148/264 Test #148: test flip ...........................................................   Passed    0.07 sec
	        Start 149: test unstack
	149/264 Test #149: test unstack ........................................................   Passed    0.11 sec
	        Start 150: test swap and move axes
	150/264 Test #150: test swap and move axes .............................................   Passed    0.07 sec
	        Start 151: test transpose
	151/264 Test #151: test transpose ......................................................   Passed    0.11 sec
	        Start 152: test comparison ops
	152/264 Test #152: test comparison ops .................................................   Passed    0.16 sec
	        Start 153: test is nan
	153/264 Test #153: test is nan .........................................................   Passed    0.10 sec
	        Start 154: test is inf
	154/264 Test #154: test is inf .........................................................   Passed    0.13 sec
	        Start 155: test all close
	155/264 Test #155: test all close ......................................................   Passed    0.13 sec
	        Start 156: test is close
	156/264 Test #156: test is close .......................................................   Passed    0.15 sec
	        Start 157: test reduction ops
	157/264 Test #157: test reduction ops ..................................................   Passed    1.06 sec
	        Start 158: test irregular binary ops
	158/264 Test #158: test irregular binary ops ...........................................   Passed    0.09 sec
	        Start 159: test arithmetic unary ops
	159/264 Test #159: test arithmetic unary ops ...........................................   Passed    0.54 sec
	        Start 160: test error functions
	160/264 Test #160: test error functions ................................................   Passed    0.09 sec
	        Start 161: test arithmetic binary ops
	161/264 Test #161: test arithmetic binary ops ..........................................   Passed    0.30 sec
	        Start 162: test broadcast
	162/264 Test #162: test broadcast ......................................................   Passed    0.06 sec
	        Start 163: test gather
	163/264 Test #163: test gather .........................................................   Passed    0.60 sec
	        Start 164: test take
	164/264 Test #164: test take ...........................................................   Passed    2.46 sec
	        Start 165: test gather contiguity
	165/264 Test #165: test gather contiguity ..............................................   Passed    0.07 sec
	        Start 166: test take along axis
	166/264 Test #166: test take along axis ................................................   Passed    1.82 sec
	        Start 167: test put along axis
	167/264 Test #167: test put along axis .................................................   Passed    0.11 sec
	        Start 168: test scatter
	168/264 Test #168: test scatter ........................................................   Passed    0.30 sec
	        Start 169: test masked_scatter
	169/264 Test #169: test masked_scatter .................................................   Passed    0.09 sec
	        Start 170: test is positive infinity
	170/264 Test #170: test is positive infinity ...........................................   Passed    0.11 sec
	        Start 171: test is negative infinity
	171/264 Test #171: test is negative infinity ...........................................   Passed    0.10 sec
	        Start 172: test scatter types
	172/264 Test #172: test scatter types ..................................................   Passed    0.15 sec
	        Start 173: test complex ops
	173/264 Test #173: test complex ops ....................................................   Passed    1.21 sec
	        Start 174: test as_strided op
	174/264 Test #174: test as_strided op ..................................................   Passed    0.09 sec
	        Start 175: test scan op
	175/264 Test #175: test scan op ........................................................   Passed    0.08 sec
	        Start 176: test pad
	176/264 Test #176: test pad ............................................................   Passed    0.08 sec
	        Start 177: test power
	177/264 Test #177: test power ..........................................................   Passed    0.56 sec
	        Start 178: test where
	178/264 Test #178: test where ..........................................................   Passed    0.12 sec
	        Start 179: test stack
	179/264 Test #179: test stack ..........................................................   Passed    0.05 sec
	        Start 180: test full_like
	180/264 Test #180: test full_like ......................................................   Passed    0.10 sec
	        Start 181: test eye
	181/264 Test #181: test eye ............................................................   Passed    0.10 sec
	        Start 182: test tri
	182/264 Test #182: test tri ............................................................   Passed    0.09 sec
	        Start 183: test tril
	183/264 Test #183: test tril ...........................................................   Passed    0.07 sec
	        Start 184: test triu
	184/264 Test #184: test triu ...........................................................   Passed    0.07 sec
	        Start 185: test identity
	185/264 Test #185: test identity .......................................................   Passed    0.09 sec
	        Start 186: test eye with positive k offset
	186/264 Test #186: test eye with positive k offset .....................................   Passed    0.06 sec
	        Start 187: test eye with negative k offset
	187/264 Test #187: test eye with negative k offset .....................................   Passed    0.07 sec
	        Start 188: test basic clipping
	188/264 Test #188: test basic clipping .................................................   Passed    0.27 sec
	        Start 189: test clipping with only min
	189/264 Test #189: test clipping with only min .........................................   Passed    0.07 sec
	        Start 190: test clipping with only max
	190/264 Test #190: test clipping with only max .........................................   Passed    0.26 sec
	        Start 191: test linspace
	191/264 Test #191: test linspace .......................................................   Passed    0.11 sec
	        Start 192: test quantize dequantize
	192/264 Test #192: test quantize dequantize ............................................   Passed    0.09 sec
	        Start 193: test repeat
	193/264 Test #193: test repeat .........................................................   Passed    0.10 sec
	        Start 194: tile
	194/264 Test #194: tile ................................................................   Passed    0.07 sec
	        Start 195: tensordot
	195/264 Test #195: tensordot ...........................................................   Passed    0.12 sec
	        Start 196: outer
	196/264 Test #196: outer ...............................................................   Passed    0.07 sec
	        Start 197: inner
	197/264 Test #197: inner ...............................................................   Passed    0.12 sec
	        Start 198: test divmod
	198/264 Test #198: test divmod .........................................................   Passed    0.08 sec
	        Start 199: test diagonal
	199/264 Test #199: test diagonal .......................................................   Passed    0.12 sec
	        Start 200: test diag
	200/264 Test #200: test diag ...........................................................   Passed    0.11 sec
	        Start 201: test issubdtype
	201/264 Test #201: test issubdtype .....................................................   Passed    0.07 sec
	        Start 202: test atleast_1d
	202/264 Test #202: test atleast_1d .....................................................   Passed    0.06 sec
	        Start 203: test atleast_1d vector
	203/264 Test #203: test atleast_1d vector ..............................................   Passed    0.06 sec
	        Start 204: test atleast_2d
	204/264 Test #204: test atleast_2d .....................................................   Passed    0.07 sec
	        Start 205: test atleast_2d vector
	205/264 Test #205: test atleast_2d vector ..............................................   Passed    0.06 sec
	        Start 206: test atleast_3d
	206/264 Test #206: test atleast_3d .....................................................   Passed    0.03 sec
	        Start 207: test atleast_3d vector
	207/264 Test #207: test atleast_3d vector ..............................................   Passed    0.05 sec
	        Start 208: test topk
	208/264 Test #208: test topk ...........................................................   Passed    0.05 sec
	        Start 209: test meshgrid
	209/264 Test #209: test meshgrid .......................................................   Passed    0.09 sec
	        Start 210: test conv1d
	210/264 Test #210: test conv1d .........................................................   Passed    0.12 sec
	        Start 211: test conv2d
	211/264 Test #211: test conv2d .........................................................   Passed    0.34 sec
	        Start 212: test trace
	212/264 Test #212: test trace ..........................................................   Passed    0.12 sec
	        Start 213: test view
	213/264 Test #213: test view ...........................................................   Passed    0.08 sec
	        Start 214: test roll
	214/264 Test #214: test roll ...........................................................   Passed    0.09 sec
	        Start 215: test contiguous
	215/264 Test #215: test contiguous .....................................................   Passed    0.07 sec
	        Start 216: test bitwise shift operations
	216/264 Test #216: test bitwise shift operations .......................................   Passed    0.14 sec
	        Start 217: test conv_transpose1d with output_padding
	217/264 Test #217: test conv_transpose1d with output_padding ...........................   Passed    0.06 sec
	        Start 218: test conv_transpose2d with output_padding
	218/264 Test #218: test conv_transpose2d with output_padding ...........................   Passed    0.07 sec
	        Start 219: test conv_transpose3d with output_padding
	219/264 Test #219: test conv_transpose3d with output_padding ...........................   Passed    0.07 sec
	        Start 220: test fp8 conversion
	220/264 Test #220: test fp8 conversion .................................................   Passed    0.06 sec
	        Start 221: test max min with nan
	221/264 Test #221: test max min with nan ...............................................   Passed    0.11 sec
	        Start 222: roll and tile shape overflow
	222/264 Test #222: roll and tile shape overflow ........................................   Passed    0.08 sec
	        Start 223: test random key
	223/264 Test #223: test random key .....................................................   Passed    0.11 sec
	        Start 224: test global rng
	224/264 Test #224: test global rng .....................................................   Passed    0.08 sec
	        Start 225: test random split
	225/264 Test #225: test random split ...................................................   Passed    0.08 sec
	        Start 226: test random bits
	226/264 Test #226: test random bits ....................................................   Passed    0.72 sec
	        Start 227: test random uniform
	227/264 Test #227: test random uniform .................................................   Passed    0.76 sec
	        Start 228: test random normal
	228/264 Test #228: test random normal ..................................................   Passed    0.59 sec
	        Start 229: test random multivariate_normal
	229/264 Test #229: test random multivariate_normal .....................................   Passed    0.06 sec
	        Start 230: test random randint
	230/264 Test #230: test random randint .................................................   Passed    0.56 sec
	        Start 231: test random bernoulli
	231/264 Test #231: test random bernoulli ...............................................   Passed    0.09 sec
	        Start 232: Test truncated normal
	232/264 Test #232: Test truncated normal ...............................................   Passed    0.45 sec
	        Start 233: test categorical
	233/264 Test #233: test categorical ....................................................   Passed    0.73 sec
	        Start 234: test laplace
	234/264 Test #234: test laplace ........................................................   Passed    0.86 sec
	        Start 235: test stream management
	235/264 Test #235: test stream management ..............................................   Passed    0.05 sec
	        Start 236: test default stream in threads
	236/264 Test #236: test default stream in threads ......................................   Passed    0.03 sec
	        Start 237: test access stream in other thread
	237/264 Test #237: test access stream in other thread ..................................   Passed    0.06 sec
	        Start 238: test new stream in threads
	238/264 Test #238: test new stream in threads ..........................................   Passed    0.07 sec
	        Start 239: test thread unsafe stream
	239/264 Test #239: test thread unsafe stream ...........................................   Passed    0.08 sec
	        Start 240: test thread local stream
	240/264 Test #240: test thread local stream ............................................   Passed    0.06 sec
	        Start 241: test get streams
	241/264 Test #241: test get streams ....................................................   Passed    0.03 sec
	        Start 242: test asynchronous launch
	242/264 Test #242: test asynchronous launch ............................................   Passed    0.06 sec
	        Start 243: test stream placement
	243/264 Test #243: test stream placement ...............................................   Passed    0.07 sec
	        Start 244: test scheduler races
	244/264 Test #244: test scheduler races ................................................   Passed    0.83 sec
	        Start 245: test type promotion
	245/264 Test #245: test type promotion .................................................   Passed    0.06 sec
	        Start 246: test normalize axis
	246/264 Test #246: test normalize axis .................................................   Passed    0.06 sec
	        Start 247: test finfo
	247/264 Test #247: test finfo ..........................................................   Passed    0.06 sec
	        Start 248: test iinfo
	248/264 Test #248: test iinfo ..........................................................   Passed    0.06 sec
	        Start 249: test simple vmap
	249/264 Test #249: test simple vmap ....................................................   Passed    0.14 sec
	        Start 250: test vmap with eval
	250/264 Test #250: test vmap with eval .................................................   Passed    0.09 sec
	        Start 251: test vmap comparison ops
	251/264 Test #251: test vmap comparison ops ............................................   Passed    0.06 sec
	        Start 252: test vmap creation ops
	252/264 Test #252: test vmap creation ops ..............................................   Passed    0.07 sec
	        Start 253: test vmap slice
	253/264 Test #253: test vmap slice .....................................................   Passed    0.08 sec
	        Start 254: test vmap concatenate
	254/264 Test #254: test vmap concatenate ...............................................   Passed    0.09 sec
	        Start 255: test vmap gather
	255/264 Test #255: test vmap gather ....................................................   Passed    0.06 sec
	        Start 256: test vmap take_along_axis with unmapped input and mapped index
	256/264 Test #256: test vmap take_along_axis with unmapped input and mapped index ......   Passed    0.07 sec
	        Start 257: test vmap scatter
	257/264 Test #257: test vmap scatter ...................................................   Passed    0.09 sec
	        Start 258: test vmap SVD
	258/264 Test #258: test vmap SVD .......................................................   Passed    0.04 sec
	        Start 259: test vmap dynamic slices
	259/264 Test #259: test vmap dynamic slices ............................................   Passed    0.11 sec
	        Start 260: test vmap floor_divide integer
	260/264 Test #260: test vmap floor_divide integer ......................................   Passed    0.12 sec
	        Start 261: test vulkan complex scalar view multiply regression
	261/264 Test #261: test vulkan complex scalar view multiply regression .................   Passed    0.09 sec
	        Start 262: test vulkan complex abs general layout regression
	262/264 Test #262: test vulkan complex abs general layout regression ...................   Passed    0.06 sec
	        Start 263: tests
	263/264 Test #263: tests ...............................................................   Passed   32.77 sec
	        Start 264: teardown
	264/264 Test #264: teardown ............................................................   Passed    1.06 sec
	
	100% tests passed, 0 tests failed out of 264
	
	Total Test time (real) =  91.21 sec



---
2026.7.27

All fixed for basci primtives which may contain certain roll backs to CPUs.

Next: need to add C++ test cases for FAST primitives.  

	Running tests...
	Test project /home/jc/Downloads/vdss/mlx-opencwl/mlx-opencl726/mlx-opencl/build
	Connected to MAKE jobserver
	        Start   1: test simple allocations
	  1/251 Test   #1: test simple allocations .............................................   Passed    0.04 sec
	        Start   2: test large allocations
	  2/251 Test   #2: test large allocations ..............................................   Passed    0.16 sec
	        Start   3: test arg reduce small
	  3/251 Test   #3: test arg reduce small ...............................................   Passed    0.06 sec
	        Start   4: test arg reduce against cpu
	  4/251 Test   #4: test arg reduce against cpu .........................................   Passed    0.05 sec
	        Start   5: test arg reduce bool
	  5/251 Test   #5: test arg reduce bool ................................................   Passed    0.03 sec
	        Start   6: test arg reduce edge cases
	  6/251 Test   #6: test arg reduce edge cases ..........................................   Passed    0.07 sec
	        Start   7: test arg reduce irregular strides
	  7/251 Test   #7: test arg reduce irregular strides ...................................   Passed    0.06 sec
	        Start   8: test array basics
	  8/251 Test   #8: test array basics ...................................................   Passed    0.05 sec
	        Start   9: test array types
	  9/251 Test   #9: test array types ....................................................   Passed    0.05 sec
	        Start  10: test array metadata
	 10/251 Test  #10: test array metadata .................................................   Passed    0.09 sec
	        Start  11: test array iteration
	 11/251 Test  #11: test array iteration ................................................   Passed    0.07 sec
	        Start  12: test array shared buffer
	 12/251 Test  #12: test array shared buffer ............................................   Passed    0.07 sec
	        Start  13: test make empty array
	 13/251 Test  #13: test make empty array ...............................................   Passed    0.04 sec
	        Start  14: test make array from user buffer
	 14/251 Test  #14: test make array from user buffer ....................................   Passed    0.08 sec
	        Start  15: test negative indexing for shape/strides
	 15/251 Test  #15: test negative indexing for shape/strides ............................   Passed    0.05 sec
	        Start  16: test stop gradient
	 16/251 Test  #16: test stop gradient ..................................................   Passed    0.10 sec
	        Start  17: test jvp
	 17/251 Test  #17: test jvp ............................................................   Passed    0.06 sec
	        Start  18: test vjp
	 18/251 Test  #18: test vjp ............................................................   Passed    0.06 sec
	        Start  19: test grad
	 19/251 Test  #19: test grad ...........................................................   Passed    0.07 sec
	        Start  20: test transform container reuse does not accumulate stale wrappers
	 20/251 Test  #20: test transform container reuse does not accumulate stale wrappers ...   Passed    0.06 sec
	        Start  21: test creation grads
	 21/251 Test  #21: test creation grads .................................................   Passed    0.07 sec
	        Start  22: test op vjps
	 22/251 Test  #22: test op vjps ........................................................   Passed    1.89 sec
	        Start  23: test gather and take grads
	 23/251 Test  #23: test gather and take grads ..........................................   Passed    1.20 sec
	        Start  24: test slice grads
	 24/251 Test  #24: test slice grads ....................................................   Passed    0.43 sec
	        Start  25: test min and max vjp
	 25/251 Test  #25: test min and max vjp ................................................   Passed    0.12 sec
	        Start  26: test reshape and transpose grads
	 26/251 Test  #26: test reshape and transpose grads ....................................   Passed    0.11 sec
	        Start  27: test copy grads
	 27/251 Test  #27: test copy grads .....................................................   Passed    0.09 sec
	        Start  28: test matmul vjp
	 28/251 Test  #28: test matmul vjp .....................................................   Passed    0.10 sec
	        Start  29: test concatenate grads
	 29/251 Test  #29: test concatenate grads ..............................................   Passed    0.07 sec
	        Start  30: test split grads
	 30/251 Test  #30: test split grads ....................................................   Passed    0.07 sec
	        Start  31: test comparison grads
	 31/251 Test  #31: test comparison grads ...............................................   Passed    0.10 sec
	        Start  32: test as_strided grads
	 32/251 Test  #32: test as_strided grads ...............................................   Passed    0.12 sec
	        Start  33: test jvp from vjp
	 33/251 Test  #33: test jvp from vjp ...................................................   Passed    2.14 sec
	        Start  34: test complex gradients
	 34/251 Test  #34: test complex gradients ..............................................   Passed    0.42 sec
	        Start  35: test scan grads
	 35/251 Test  #35: test scan grads .....................................................   Passed    0.15 sec
	        Start  36: test update state
	 36/251 Test  #36: test update state ...................................................   Passed    0.08 sec
	        Start  37: test grad types
	 37/251 Test  #37: test grad types .....................................................   Passed    0.07 sec
	        Start  38: test grad dynamic slices
	 38/251 Test  #38: test grad dynamic slices ............................................   Passed    0.13 sec
	        Start  39: test masked_scatter autograd
	 39/251 Test  #39: test masked_scatter autograd ........................................   Passed    0.09 sec
	        Start  40: test matmul
	 40/251 Test  #40: test matmul .........................................................   Passed    0.16 sec
	        Start  41: test simple compile
	 41/251 Test  #41: test simple compile .................................................   Passed    0.13 sec
	        Start  42: test compile with grad
	 42/251 Test  #42: test compile with grad ..............................................   Passed    0.10 sec
	        Start  43: test compile inputs with primitive
	 43/251 Test  #43: test compile inputs with primitive ..................................   Passed    0.78 sec
	        Start  44: test compile with created array
	 44/251 Test  #44: test compile with created array .....................................   Passed    0.06 sec
	        Start  45: test nested compile
	 45/251 Test  #45: test nested compile .................................................   Passed    0.07 sec
	        Start  46: test enable and disable compile
	 46/251 Test  #46: test enable and disable compile .....................................   Passed    0.06 sec
	        Start  47: test simplify scalars
	 47/251 Test  #47: test simplify scalars ...............................................   Passed    0.06 sec
	        Start  48: test simplify
	 48/251 Test  #48: test simplify .......................................................   Passed    0.05 sec
	        Start  49: test simplify noops
	 49/251 Test  #49: test simplify noops .................................................   Passed    0.03 sec
	        Start  50: test no simplify
	 50/251 Test  #50: test no simplify ....................................................   Passed    0.05 sec
	        Start  51: test simplify multi output
	 51/251 Test  #51: test simplify multi output ..........................................   Passed    0.05 sec
	        Start  52: test compile unary fused
	 52/251 Test  #52: test compile unary fused ............................................   Passed    0.11 sec
	        Start  53: test compile binary fused
	 53/251 Test  #53: test compile binary fused ...........................................   Passed    0.06 sec
	        Start  54: test compile gelu
	 54/251 Test  #54: test compile gelu ...................................................   Passed    0.11 sec
	        Start  55: test compile tape with outside parents
	 55/251 Test  #55: test compile tape with outside parents ..............................   Passed    0.14 sec
	        Start  56: test compile across streams
	 56/251 Test  #56: test compile across streams .........................................   Passed    0.05 sec
	        Start  57: test compile internal output
	 57/251 Test  #57: test compile internal output ........................................   Passed    0.07 sec
	        Start  58: test compile deep graph
	 58/251 Test  #58: test compile deep graph .............................................   Passed    0.11 sec
	        Start  59: test compile repeat input
	 59/251 Test  #59: test compile repeat input ...........................................   Passed    0.09 sec
	        Start  60: test compile compiled function
	 60/251 Test  #60: test compile compiled function ......................................   Passed    0.06 sec
	        Start  61: test transform compiled function
	 61/251 Test  #61: test transform compiled function ....................................   Passed    0.03 sec
	        Start  62: test fusion kernel reuse
	 62/251 Test  #62: test fusion kernel reuse ............................................   Passed    0.08 sec
	        Start  63: test fusion types
	 63/251 Test  #63: test fusion types ...................................................   Passed    0.06 sec
	        Start  64: test shapeless compile
	 64/251 Test  #64: test shapeless compile ..............................................   Passed    0.08 sec
	        Start  65: test compile strides
	 65/251 Test  #65: test compile strides ................................................   Passed    0.08 sec
	        Start  66: test compile change streams
	 66/251 Test  #66: test compile change streams .........................................   Passed    0.06 sec
	        Start  67: test compile lambda
	 67/251 Test  #67: test compile lambda .................................................   Passed    0.05 sec
	        Start  68: test compile with no-ops
	 68/251 Test  #68: test compile with no-ops ............................................   Passed    0.06 sec
	        Start  69: test compile random bits
	 69/251 Test  #69: test compile random bits ............................................   Passed    0.07 sec
	        Start  70: test arange
	 70/251 Test  #70: test arange .........................................................   Passed    0.12 sec
	        Start  71: test astype
	 71/251 Test  #71: test astype .........................................................   Passed    0.07 sec
	        Start  72: test full
	 72/251 Test  #72: test full ...........................................................   Passed    0.11 sec
	        Start  73: test simple custom vjp
	 73/251 Test  #73: test simple custom vjp ..............................................   Passed    0.10 sec
	        Start  74: test checkpointing
	 74/251 Test  #74: test checkpointing ..................................................   Passed    0.24 sec
	        Start  75: test device placement
	 75/251 Test  #75: test device placement ...............................................   Passed    0.06 sec
	        Start  76: test einsum path
	 76/251 Test  #76: test einsum path ....................................................   Passed    0.05 sec
	        Start  77: test einsum
	 77/251 Test  #77: test einsum .........................................................   Passed    0.13 sec
	        Start  78: test eval
	 78/251 Test  #78: test eval ...........................................................   Passed    0.08 sec
	        Start  79: test eval multiple
	 79/251 Test  #79: test eval multiple ..................................................   Passed    0.11 sec
	        Start  80: test eval with tracer when not tracing
	 80/251 Test  #80: test eval with tracer when not tracing ..............................   Passed    0.07 sec
	        Start  81: test eval graph retention when not tracing
	 81/251 Test  #81: test eval graph retention when not tracing ..........................   Passed    0.06 sec
	        Start  82: test export basic functions
	 82/251 Test  #82: test export basic functions .........................................   Passed    0.11 sec
	        Start  83: test export function with no inputs
	 83/251 Test  #83: test export function with no inputs .................................   Passed    0.10 sec
	        Start  84: test export multi output primitives
	 84/251 Test  #84: test export multi output primitives .................................   Passed    0.10 sec
	        Start  85: test export primitives with state
	 85/251 Test  #85: test export primitives with state ...................................   Passed    0.06 sec
	        Start  86: test export functions with kwargs
	 86/251 Test  #86: test export functions with kwargs ...................................   Passed    0.05 sec
	        Start  87: test export function with variable inputs
	 87/251 Test  #87: test export function with variable inputs ...........................   Passed    0.07 sec
	        Start  88: test export function on different stream
	 88/251 Test  #88: test export function on different stream ............................   Passed    0.04 sec
	        Start  89: test fft basics
	 89/251 Test  #89: test fft basics .....................................................   Passed    1.54 sec
	        Start  90: test real ffts
	 90/251 Test  #90: test real ffts ......................................................   Passed    0.26 sec
	        Start  91: test fftn
	 91/251 Test  #91: test fftn ...........................................................   Passed    0.75 sec
	        Start  92: test fft with provided shape
	 92/251 Test  #92: test fft with provided shape ........................................   Passed    0.05 sec
	        Start  93: test fft vmap
	 93/251 Test  #93: test fft vmap .......................................................   Passed    0.72 sec
	        Start  94: test fft grads
	 94/251 Test  #94: test fft grads ......................................................   Passed    1.08 sec
	        Start  95: test fftshift and ifftshift
	 95/251 Test  #95: test fftshift and ifftshift .........................................   Passed    0.11 sec
	        Start  96: test gpu arange
	 96/251 Test  #96: test gpu arange .....................................................   Passed    0.07 sec
	        Start  97: test gpu full
	 97/251 Test  #97: test gpu full .......................................................   Passed    0.07 sec
	        Start  98: test gpu astype
	 98/251 Test  #98: test gpu astype .....................................................   Passed    0.08 sec
	        Start  99: test gpu reshape
	 99/251 Test  #99: test gpu reshape ....................................................   Passed    0.07 sec
	        Start 100: test gpu reduce
	100/251 Test #100: test gpu reduce .....................................................   Passed    0.11 sec
	        Start 101: test gpu reduce with axes
	101/251 Test #101: test gpu reduce with axes ...........................................   Passed    0.07 sec
	        Start 102: test gpu binary ops
	102/251 Test #102: test gpu binary ops .................................................   Passed    0.10 sec
	        Start 103: test gpu unary ops
	103/251 Test #103: test gpu unary ops ..................................................   Passed    0.10 sec
	        Start 104: test gpu random
	104/251 Test #104: test gpu random .....................................................   Passed    0.06 sec
	        Start 105: test gpu matmul
	105/251 Test #105: test gpu matmul .....................................................   Passed    0.12 sec
	        Start 106: test gpu validation
	106/251 Test #106: test gpu validation .................................................   Passed    0.09 sec
	        Start 107: test memory info
	107/251 Test #107: test memory info ....................................................   Passed    0.08 sec
	        Start 108: test scatter_prod with NaN does not hang
	108/251 Test #108: test scatter_prod with NaN does not hang ............................   Passed    0.07 sec
	        Start 109: [mlx.core.linalg.norm] no ord
	109/251 Test #109: [mlx.core.linalg.norm] no ord .......................................   Passed    0.33 sec
	        Start 110: [mlx.core.linalg.norm] double ord
	110/251 Test #110: [mlx.core.linalg.norm] double ord ...................................   Passed    0.64 sec
	        Start 111: [mlx.core.linalg.norm] string ord
	111/251 Test #111: [mlx.core.linalg.norm] string ord ...................................   Passed    1.46 sec
	        Start 112: test QR factorization
	112/251 Test #112: test QR factorization ...............................................   Passed    0.13 sec
	        Start 113: test SVD factorization
	113/251 Test #113: test SVD factorization ..............................................   Passed    0.62 sec
	        Start 114: test matrix inversion
	114/251 Test #114: test matrix inversion ...............................................   Passed    0.29 sec
	        Start 115: test matrix cholesky
	115/251 Test #115: test matrix cholesky ................................................   Passed    0.27 sec
	        Start 116: test matrix pseudo-inverse
	116/251 Test #116: test matrix pseudo-inverse ..........................................   Passed    0.49 sec
	        Start 117: test cross product
	117/251 Test #117: test cross product ..................................................   Passed    0.13 sec
	        Start 118: test matrix eigh
	118/251 Test #118: test matrix eigh ....................................................   Passed    0.15 sec
	        Start 119: test lu
	119/251 Test #119: test lu .............................................................   Passed    0.71 sec
	        Start 120: test solve
	120/251 Test #120: test solve ..........................................................   Passed    0.16 sec
	        Start 121: test solve_triangluar
	121/251 Test #121: test solve_triangluar ...............................................   Passed    0.11 sec
	        Start 122: test det
	122/251 Test #122: test det ............................................................   Passed    0.08 sec
	        Start 123: test slogdet
	123/251 Test #123: test slogdet ........................................................   Passed    0.09 sec
	        Start 124: test save_safetensors
	124/251 Test #124: test save_safetensors ...............................................   Passed    0.09 sec
	        Start 125: test safetensors file boundary validation
	125/251 Test #125: test safetensors file boundary validation ...........................   Passed    0.07 sec
	        Start 126: test gguf
	126/251 Test #126: test gguf ...........................................................   Passed    0.11 sec
	        Start 127: test gguf metadata
	127/251 Test #127: test gguf metadata ..................................................   Passed    0.09 sec
	        Start 128: test single array serialization
	128/251 Test #128: test single array serialization .....................................   Passed    0.59 sec
	        Start 129: test copy
	129/251 Test #129: test copy ...........................................................   Passed    0.07 sec
	        Start 130: test reshape
	130/251 Test #130: test reshape ........................................................   Passed    0.06 sec
	        Start 131: test flatten
	131/251 Test #131: test flatten ........................................................   Passed    0.06 sec
	        Start 132: test unflatten
	132/251 Test #132: test unflatten ......................................................   Passed    0.05 sec
	        Start 133: test squeeze and expand
	133/251 Test #133: test squeeze and expand .............................................   Passed    0.06 sec
	        Start 134: test slice
	134/251 Test #134: test slice ..........................................................   Passed    0.11 sec
	        Start 135: test slice update
	135/251 Test #135: test slice update ...................................................   Passed    0.10 sec
	        Start 136: test slice update add
	136/251 Test #136: test slice update add ...............................................   Passed    0.10 sec
	        Start 137: test dynamic slice
	137/251 Test #137: test dynamic slice ..................................................   Passed    0.09 sec
	        Start 138: test dynamic slice update
	138/251 Test #138: test dynamic slice update ...........................................   Passed    0.10 sec
	        Start 139: test split
	139/251 Test #139: test split ..........................................................   Passed    0.09 sec
	        Start 140: test swap and move axes
	140/251 Test #140: test swap and move axes .............................................   Passed    0.06 sec
	        Start 141: test transpose
	141/251 Test #141: test transpose ......................................................   Passed    0.09 sec
	        Start 142: test comparison ops
	142/251 Test #142: test comparison ops .................................................   Passed    0.13 sec
	        Start 143: test is nan
	143/251 Test #143: test is nan .........................................................   Passed    0.10 sec
	        Start 144: test is inf
	144/251 Test #144: test is inf .........................................................   Passed    0.11 sec
	        Start 145: test all close
	145/251 Test #145: test all close ......................................................   Passed    0.13 sec
	        Start 146: test is close
	146/251 Test #146: test is close .......................................................   Passed    0.14 sec
	        Start 147: test reduction ops
	147/251 Test #147: test reduction ops ..................................................   Passed    1.18 sec
	        Start 148: test irregular binary ops
	148/251 Test #148: test irregular binary ops ...........................................   Passed    0.10 sec
	        Start 149: test arithmetic unary ops
	149/251 Test #149: test arithmetic unary ops ...........................................   Passed    0.70 sec
	        Start 150: test error functions
	150/251 Test #150: test error functions ................................................   Passed    0.11 sec
	        Start 151: test arithmetic binary ops
	151/251 Test #151: test arithmetic binary ops ..........................................   Passed    0.28 sec
	        Start 152: test broadcast
	152/251 Test #152: test broadcast ......................................................   Passed    0.09 sec
	        Start 153: test gather
	153/251 Test #153: test gather .........................................................   Passed    0.59 sec
	        Start 154: test take
	154/251 Test #154: test take ...........................................................   Passed    2.53 sec
	        Start 155: test take along axis
	155/251 Test #155: test take along axis ................................................   Passed    1.97 sec
	        Start 156: test put along axis
	156/251 Test #156: test put along axis .................................................   Passed    0.09 sec
	        Start 157: test scatter
	157/251 Test #157: test scatter ........................................................   Passed    0.31 sec
	        Start 158: test masked_scatter
	158/251 Test #158: test masked_scatter .................................................   Passed    0.09 sec
	        Start 159: test is positive infinity
	159/251 Test #159: test is positive infinity ...........................................   Passed    0.11 sec
	        Start 160: test is negative infinity
	160/251 Test #160: test is negative infinity ...........................................   Passed    0.11 sec
	        Start 161: test scatter types
	161/251 Test #161: test scatter types ..................................................   Passed    0.15 sec
	        Start 162: test complex ops
	162/251 Test #162: test complex ops ....................................................   Passed    1.27 sec
	        Start 163: test as_strided op
	163/251 Test #163: test as_strided op ..................................................   Passed    0.10 sec
	        Start 164: test scan op
	164/251 Test #164: test scan op ........................................................   Passed    0.08 sec
	        Start 165: test pad
	165/251 Test #165: test pad ............................................................   Passed    0.08 sec
	        Start 166: test power
	166/251 Test #166: test power ..........................................................   Passed    0.56 sec
	        Start 167: test where
	167/251 Test #167: test where ..........................................................   Passed    0.11 sec
	        Start 168: test stack
	168/251 Test #168: test stack ..........................................................   Passed    0.08 sec
	        Start 169: test full_like
	169/251 Test #169: test full_like ......................................................   Passed    0.10 sec
	        Start 170: test eye
	170/251 Test #170: test eye ............................................................   Passed    0.11 sec
	        Start 171: test tri
	171/251 Test #171: test tri ............................................................   Passed    0.09 sec
	        Start 172: test tril
	172/251 Test #172: test tril ...........................................................   Passed    0.08 sec
	        Start 173: test triu
	173/251 Test #173: test triu ...........................................................   Passed    0.06 sec
	        Start 174: test identity
	174/251 Test #174: test identity .......................................................   Passed    0.06 sec
	        Start 175: test eye with positive k offset
	175/251 Test #175: test eye with positive k offset .....................................   Passed    0.07 sec
	        Start 176: test eye with negative k offset
	176/251 Test #176: test eye with negative k offset .....................................   Passed    0.08 sec
	        Start 177: test basic clipping
	177/251 Test #177: test basic clipping .................................................   Passed    0.30 sec
	        Start 178: test clipping with only min
	178/251 Test #178: test clipping with only min .........................................   Passed    0.07 sec
	        Start 179: test clipping with only max
	179/251 Test #179: test clipping with only max .........................................   Passed    0.26 sec
	        Start 180: test linspace
	180/251 Test #180: test linspace .......................................................   Passed    0.10 sec
	        Start 181: test quantize dequantize
	181/251 Test #181: test quantize dequantize ............................................   Passed    0.08 sec
	        Start 182: test repeat
	182/251 Test #182: test repeat .........................................................   Passed    0.11 sec
	        Start 183: tile
	183/251 Test #183: tile ................................................................   Passed    0.06 sec
	        Start 184: tensordot
	184/251 Test #184: tensordot ...........................................................   Passed    0.11 sec
	        Start 185: outer
	185/251 Test #185: outer ...............................................................   Passed    0.11 sec
	        Start 186: inner
	186/251 Test #186: inner ...............................................................   Passed    0.12 sec
	        Start 187: test divmod
	187/251 Test #187: test divmod .........................................................   Passed    0.11 sec
	        Start 188: test diagonal
	188/251 Test #188: test diagonal .......................................................   Passed    0.13 sec
	        Start 189: test diag
	189/251 Test #189: test diag ...........................................................   Passed    0.12 sec
	        Start 190: test issubdtype
	190/251 Test #190: test issubdtype .....................................................   Passed    0.06 sec
	        Start 191: test atleast_1d
	191/251 Test #191: test atleast_1d .....................................................   Passed    0.06 sec
	        Start 192: test atleast_1d vector
	192/251 Test #192: test atleast_1d vector ..............................................   Passed    0.06 sec
	        Start 193: test atleast_2d
	193/251 Test #193: test atleast_2d .....................................................   Passed    0.06 sec
	        Start 194: test atleast_2d vector
	194/251 Test #194: test atleast_2d vector ..............................................   Passed    0.06 sec
	        Start 195: test atleast_3d
	195/251 Test #195: test atleast_3d .....................................................   Passed    0.04 sec
	        Start 196: test atleast_3d vector
	196/251 Test #196: test atleast_3d vector ..............................................   Passed    0.04 sec
	        Start 197: test topk
	197/251 Test #197: test topk ...........................................................   Passed    0.05 sec
	        Start 198: test meshgrid
	198/251 Test #198: test meshgrid .......................................................   Passed    0.09 sec
	        Start 199: test conv1d
	199/251 Test #199: test conv1d .........................................................   Passed    0.10 sec
	        Start 200: test conv2d
	200/251 Test #200: test conv2d .........................................................   Passed    0.12 sec
	        Start 201: test trace
	201/251 Test #201: test trace ..........................................................   Passed    0.11 sec
	        Start 202: test view
	202/251 Test #202: test view ...........................................................   Passed    0.06 sec
	        Start 203: test roll
	203/251 Test #203: test roll ...........................................................   Passed    0.06 sec
	        Start 204: test contiguous
	204/251 Test #204: test contiguous .....................................................   Passed    0.05 sec
	        Start 205: test bitwise shift operations
	205/251 Test #205: test bitwise shift operations .......................................   Passed    0.13 sec
	        Start 206: test conv_transpose1d with output_padding
	206/251 Test #206: test conv_transpose1d with output_padding ...........................   Passed    0.05 sec
	        Start 207: test conv_transpose2d with output_padding
	207/251 Test #207: test conv_transpose2d with output_padding ...........................   Passed    0.05 sec
	        Start 208: test conv_transpose3d with output_padding
	208/251 Test #208: test conv_transpose3d with output_padding ...........................   Passed    0.07 sec
	        Start 209: test fp8 conversion
	209/251 Test #209: test fp8 conversion .................................................   Passed    0.10 sec
	        Start 210: test max min with nan
	210/251 Test #210: test max min with nan ...............................................   Passed    0.05 sec
	        Start 211: test random key
	211/251 Test #211: test random key .....................................................   Passed    0.09 sec
	        Start 212: test global rng
	212/251 Test #212: test global rng .....................................................   Passed    0.06 sec
	        Start 213: test random split
	213/251 Test #213: test random split ...................................................   Passed    0.05 sec
	        Start 214: test random bits
	214/251 Test #214: test random bits ....................................................   Passed    0.75 sec
	        Start 215: test random uniform
	215/251 Test #215: test random uniform .................................................   Passed    0.82 sec
	        Start 216: test random normal
	216/251 Test #216: test random normal ..................................................   Passed    0.69 sec
	        Start 217: test random multivariate_normal
	217/251 Test #217: test random multivariate_normal .....................................   Passed    0.06 sec
	        Start 218: test random randint
	218/251 Test #218: test random randint .................................................   Passed    0.60 sec
	        Start 219: test random bernoulli
	219/251 Test #219: test random bernoulli ...............................................   Passed    0.08 sec
	        Start 220: Test truncated normal
	220/251 Test #220: Test truncated normal ...............................................   Passed    0.43 sec
	        Start 221: test categorical
	221/251 Test #221: test categorical ....................................................   Passed    0.76 sec
	        Start 222: test laplace
	222/251 Test #222: test laplace ........................................................   Passed    0.90 sec
	        Start 223: test stream management
	223/251 Test #223: test stream management ..............................................   Passed    0.06 sec
	        Start 224: test default stream in threads
	224/251 Test #224: test default stream in threads ......................................   Passed    0.06 sec
	        Start 225: test access stream in other thread
	225/251 Test #225: test access stream in other thread ..................................   Passed    0.07 sec
	        Start 226: test new stream in threads
	226/251 Test #226: test new stream in threads ..........................................   Passed    0.06 sec
	        Start 227: test thread local stream
	227/251 Test #227: test thread local stream ............................................   Passed    0.09 sec
	        Start 228: test get streams
	228/251 Test #228: test get streams ....................................................   Passed    0.05 sec
	        Start 229: test asynchronous launch
	229/251 Test #229: test asynchronous launch ............................................   Passed    0.06 sec
	        Start 230: test stream placement
	230/251 Test #230: test stream placement ...............................................   Passed    0.05 sec
	        Start 231: test scheduler races
	231/251 Test #231: test scheduler races ................................................   Passed    0.88 sec
	        Start 232: test type promotion
	232/251 Test #232: test type promotion .................................................   Passed    0.07 sec
	        Start 233: test normalize axis
	233/251 Test #233: test normalize axis .................................................   Passed    0.06 sec
	        Start 234: test finfo
	234/251 Test #234: test finfo ..........................................................   Passed    0.06 sec
	        Start 235: test iinfo
	235/251 Test #235: test iinfo ..........................................................   Passed    0.06 sec
	        Start 236: test simple vmap
	236/251 Test #236: test simple vmap ....................................................   Passed    0.18 sec
	        Start 237: test vmap with eval
	237/251 Test #237: test vmap with eval .................................................   Passed    0.09 sec
	        Start 238: test vmap comparison ops
	238/251 Test #238: test vmap comparison ops ............................................   Passed    0.08 sec
	        Start 239: test vmap creation ops
	239/251 Test #239: test vmap creation ops ..............................................   Passed    0.11 sec
	        Start 240: test vmap slice
	240/251 Test #240: test vmap slice .....................................................   Passed    0.11 sec
	        Start 241: test vmap concatenate
	241/251 Test #241: test vmap concatenate ...............................................   Passed    0.10 sec
	        Start 242: test vmap gather
	242/251 Test #242: test vmap gather ....................................................   Passed    0.05 sec
	        Start 243: test vmap take_along_axis with unmapped input and mapped index
	243/251 Test #243: test vmap take_along_axis with unmapped input and mapped index ......   Passed    0.04 sec
	        Start 244: test vmap scatter
	244/251 Test #244: test vmap scatter ...................................................   Passed    0.11 sec
	        Start 245: test vmap SVD
	245/251 Test #245: test vmap SVD .......................................................   Passed    0.06 sec
	        Start 246: test vmap dynamic slices
	246/251 Test #246: test vmap dynamic slices ............................................   Passed    0.06 sec
	        Start 247: test vmap floor_divide integer
	247/251 Test #247: test vmap floor_divide integer ......................................   Passed    0.07 sec
	        Start 248: test vulkan complex scalar view multiply regression
	248/251 Test #248: test vulkan complex scalar view multiply regression .................   Passed    0.04 sec
	        Start 249: test vulkan complex abs general layout regression
	249/251 Test #249: test vulkan complex abs general layout regression ...................   Passed    0.04 sec
	        Start 250: tests
	250/251 Test #250: tests ...............................................................   Passed   30.78 sec
	        Start 251: teardown
	251/251 Test #251: teardown ............................................................   Passed    1.07 sec
	
	100% tests passed, 0 tests failed out of 251
	
	Total Test time (real) =  81.88 sec


---
2026.7.26

One error case in test scatter types.

	Linear algebra related to AnyMagma is fixed.
	

	
	99% tests passed, 3 tests failed out of 237
	
	Total Test time (real) =  75.29 sec
	
	The following tests FAILED:
		147 - test scatter types (Failed)
		236 - tests (Failed)
		237 - teardown (Not Run)



---
2026.7.25

99% tests passed, 1 tests failed out of 222

Total Test time (real) = 113.21 sec

The following tests FAILED:

	222 - teardown (Not Run)

So parity tests are almost done, except for: 

    some fallbacks on strange cases of scattering and fp8 conversion
	linear algebra related to AnyMagma (shouldn't be a problem for all have been done with fixing CLMagma)
	
	
2026.7.24

  96% tests passed, 8 tests failed out of 224

  Total Test time (real) =  72.42 sec

  The following tests FAILED:

	172 - test conv1d (SEGFAULT)
	180 - test conv_transpose2d with output_padding (Failed)
	181 - test conv_transpose3d with output_padding (Failed)
	182 - test fp8 conversion (Failed)
	194 - test categorical (SEGFAULT)
	198 - test access stream in other thread (Failed)
	223 - tests (SEGFAULT)
	224 - teardown (Not Run)


2026.7.20

82% tests passed, 42 tests failed out of 239

Total Test time (real) =  79.48 sec

The following tests FAILED:

96 - test fftshift and ifftshift (Failed)  
116 - test single array serialization (Failed)  
118 - test reshape (Failed)  
123 - test slice update (Failed)  
124 - test slice update add (Failed)  
127 - test split (Failed)  
129 - test transpose (Failed)  
130 - test comparison ops (Failed)  
135 - test reduction ops (SEGFAULT)  
137 - test arithmetic unary ops (Failed)  
138 - test error functions (Failed)  
139 - test arithmetic binary ops (Failed)  
140 - test broadcast (Failed)  
142 - test take (Subprocess aborted)  
144 - test put along axis (Failed)  
145 - test scatter (Subprocess aborted)  
149 - test scatter types (Failed)  
151 - test as_strided op (SEGFAULT)  
169 - test quantize dequantize (Failed)  
170 - test repeat (Failed)  
171 - tile (Failed)  
172 - tensordot (Failed)  
175 - test divmod (Failed)  
187 - test conv1d (SEGFAULT)  
190 - test view (Failed)  
191 - test roll (Failed)  
195 - test conv_transpose2d with output_padding (Failed)  
196 - test conv_transpose3d with output_padding (Failed)  
197 - test fp8 conversion (Failed)  
198 - test max min with nan (Failed)  
200 - test global rng (Failed)  
201 - test random split (Failed)  
202 - test random bits (Subprocess aborted)  
206 - test random randint (Failed)  
207 - test random bernoulli (Failed)  
208 - Test truncated normal (Failed)  
209 - test categorical (Failed)  
213 - test access stream in other thread (Failed)  
224 - test simple vmap (Failed)  
232 - test vmap scatter (Failed)  
238 - tests (SEGFAULT)  
239 - teardown (Not Run)

2026.7.6
# Convolution Tests

The test suite verifies the correctness of convolution operations on both CPU and GPU backends. The following parameters are covered:

- **Symmetric padding** (per spatial dimension)
- **Stride** (1D, 2D, and 3D with various values)
- **Dilation** (kernel dilation)
- **Flip** (convolution with flipped kernel)
- **Groups** (grouped convolution)
- **Edge cases** (kernel larger than input, zero-size output)

Each test generates random input and weight tensors, computes the convolution on CPU (reference) and GPU (OpenCL), and compares the results with a tolerance. All tests passed on the tested hardware.

Additionally, performance benchmarks are provided separately to measure speedups.


2026.7.5
- Huge no. of time tick-tocks have been spent on fixing old clMagma problems offering on [AnyMagma](https://github.com/octaveoclx/AnyMagma) to pass all single card tests.
- Implemeted Scan (Prefix Sum) Primitives.

## ✅ Latest Milestone: Scan (Prefix Sum) Primitives – All Tests Pass

The OpenCL backend now fully supports **prefix scan (cumulative reduction)** operations. The complete test suite has been validated against the CPU reference implementation, confirming both **correctness** and **performance** across many workloads.

### Operations Supported

| Operation              | Variants                                     |
|------------------------|----------------------------------------------|
| **Cumulative Sum**     | inclusive, exclusive, forward, reverse      |
| **Cumulative Product** | inclusive, exclusive, forward, reverse      |
| **Cumulative Maximum** | forward                                      |
| **Cumulative Minimum** | forward                                      |

All operations are accelerated on the OpenCL device (GPU) and produce bit‑exact results compared to the CPU fallback.

### Test Coverage

- **1D Tensors**  
  - Small arrays (10 elements) – verify basic per‑workgroup logic.  
  - Large arrays (2048 elements) – exercise cross‑workgroup reduction and the two‑stage reduction path.

- **Multi‑Dimensional Tensors**  
  - 2D arrays (3×4, 64×64) with scanning along axis=0 and axis=1.  
  - 3D arrays (16×32×16) with scanning along axis=1.

- **Data Types**  
  - `float32` – default floating‑point type.  
  - `int32` – integer scan.

- **Edge Cases**  
  - Empty arrays (zero‑size tensors) are handled cleanly without crashes or errors.

### Validation Strategy

- **Reference**: All GPU outputs are compared against the CPU implementation of the same primitive using a tolerance of `1e‑5` for floating‑point types.  
- **Reproducibility**: Random input data is generated with a fixed seed, ensuring deterministic results.  
- **Performance**: Large‑array tests confirm that the kernel correctly decomposes work across multiple work‑groups when the scan dimension exceeds a single work‑group’s capacity.

### Practical Applications

These scan primitives are essential building blocks for:

- Prefix sums in attention mechanisms and cumulative loss calculations.  
- Cumulative products in normalization layers (e.g., layer normalization, RMSNorm).  
- Cumulative min/max for gradient clipping, boundary checks, or running statistics.  
- Parallel prefix algorithms used in sorting, stream compaction, and more.

**Status:** ✅ All tests PASS.

---

## 📅 Detailed Progress Log (Reverse Chronological)

### 2026-06-27
- **Distributed send & recv** via [PoCL](https://github.com/pocl/pocl), tested on two machines for P2P copy using pocl‑remote.
- Fixed old clMAGMA problems (via [AnyMagma](https://github.com/octaveoclx/AnyMagma)) to make inverse and LU decomposition ready for MLX‑OpenCL.

### 2026-06-21
- **1D FFT** single‑dimension/axis support via [VkFFT](https://github.com/DTolm/VkFFT).

### 2026-06-20
- Integrated [AnyMagma](https://github.com/octaveoclx/AnyMagma) (clMAGMA) for matrix inversion.  
  Initially encountered issues with small‑matrix inversion; resolved by using underlayered functions instead of `getri`.  
  As of 6.22, this clMAGMA problem has been fixed with an update in AnyMagma.

### 2026-06-19 – Matrix Multiplication (`matmul`)
- **Primary accelerator:** [CLBlast](https://github.com/CNugteren/CLBlast) – an optimized OpenCL BLAS library.
- **Supported data types:**
  - `float32` – fully accelerated (single and batched GEMM).
  - `float64` – attempted if device supports double precision (otherwise CPU fallback).
  - `float16` – attempted via CLBlast’s `Hgemm`; falls back to CPU if not available.
  - `complex64` – support included CGEMM.
- **Features:**
  - Batched matrix multiplication (3D+ tensors) via strided batched GEMM.
  - Automatic handling of non‑contiguous inputs/outputs (via staging).
  - Transparent fallback to CPU if CLBlast is unavailable or fails.

### 2026-06-18 – Scatter Operations

The following scatter operations are fully implemented and validated:

| Operation     | Description                     |
|---------------|---------------------------------|
| `scatter`     | Replace (single‑ and multi‑axis) |
| `scatter_add` | Accumulate by addition          |
| `scatter_prod`| Accumulate by multiplication    |
| `scatter_max` | Accumulate by maximum           |
| `scatter_min` | Accumulate by minimum           |

**Key Features:**
- Index types: `int32` and `int64`.
- Data types: `float16`, `float32`.
- Negative axes are automatically normalized.
- Empty tensors and out‑of‑bounds indices are handled gracefully.

All operations are tested with stride‑aware comparison logic, ensuring correctness for both contiguous and non‑contiguous layouts.

### Shape & View Operations

| Operation | Implementation Status |
|-----------|-----------------------|
| `Reshape`, `Flatten`, `Unflatten`, `ExpandDims`, `Squeeze`, `BroadcastAxes` | ✅ GPU (zero‑copy shared buffer) |
| `Transpose` | ✅ GPU (zero‑copy) |
| `View` | ✅ GPU (shared buffer or CPU fallback) |

### Slicing & Concatenation

| Operation              | Implementation Status |
|------------------------|-----------------------|
| `Slice`                | ✅ GPU (dedicated kernel `slice_unary`, all tests passed) |
| `DynamicSlice`         | ✅ GPU (via `copy_gpu_inplace`) |
| `SliceUpdate`          | ✅ GPU (dedicated kernel `slice_update_unary`, with row‑contiguous check) |
| `DynamicSliceUpdate`   | ✅ GPU (dedicated kernel `slice_update_unary`) |
| `Concatenate`          | ✅ GPU (via `copy_gpu_inplace`) |

### 2026-06-17 – Unary Operations

The following unary primitives have dedicated OpenCL kernel implementations and pass all unit tests.

| Category                  | Operations                                                               |
|---------------------------|--------------------------------------------------------------------------|
| **Basic Math**            | `Abs`, `Negative`, `Square`, `Ceil`, `Floor`, `Round`, `Sign`           |
| **Exponential & Log**     | `Exp`, `Expm1`, `Log`, `Log1p` (supports natural, base‑2, base‑10)      |
| **Trigonometric**         | `Sin`, `Cos`, `Tan`, `ArcSin`, `ArcCos`, `ArcTan`                       |
| **Hyperbolic & Inverse**  | `Sinh`, `Cosh`, `Tanh`, `ArcSinh`, `ArcCosh`, `ArcTanh`                 |
| **Power & Root**          | `Sqrt`, `Rsqrt` (controlled via `recip` parameter)                     |
| **Special Functions**     | `Erf`, `ErfInv`                                                         |
| **Logical & Bitwise**     | `LogicalNot`, `BitwiseInvert`                                           |
| **Complex**               | `Real`, `Imag`, `Conjugate`                                             |
| **Activation**            | `Sigmoid` (dedicated primitive)                                         |

**NN Functions That Do NOT Require Separate Implementation**  
These are composed from already‑supported basic operations:

- `ReLU` → `maximum(0, x)`
- `Leaky ReLU` → `maximum(negative_slope * x, x)`
- `PReLU` → `max(0, x) + a * min(0, x)`
- `Swish / SiLU` → `x * sigmoid(x)`
- `GELU` → `0.5 * x * (1 + erf(x / sqrt(2)))`
- `Softmax` → `exp(x) / sum(exp(x))`
- `LogSoftmax` → `log(softmax(x))`
- `ELU`, `SELU` – use `exp`, `where`, and arithmetic.

Since their building blocks are already GPU‑accelerated, these high‑level functions automatically run on the OpenCL backend without extra kernel development.

### 2026-06-16
- **Copy improvements:**  
  - `copy_unary` now correctly handles arbitrary strides, enabling proper GPU‑side copies for 3D transposed data.
- **Transpose** and **Reshape** are now GPU‑accelerated using zero‑copy views (`transpose_in_eval`, `reshape_in_eval`), eliminating segmentation faults.
- **reshape_gpu** now only uses zero‑copy when the input is row‑contiguous; otherwise forces an explicit copy to produce a truly contiguous output.

### 2026-06-13
- Added **erfinv** (from Prof. Mike Giles’s code) and **FP64** support.
- Full set of unary operations now coded.

### 2026-06-11
- **FP16 support in CLBlast** for Apple Silicon and NVIDIA GPUs (with help from an ICD wrapper).
- **bf16** simulated via float, with promote/demote macros in kernels.
- Support for **UMA** (Apple Silicon, Intel Xe laptop GPU+CPU) and standard copy‑buffer behavior for discrete GPUs.

### 2026-06-09
- Flexible type support using the same kernel differentiated by the `TYPE` macro.
- Direct binary add and broadcast add working for all supported types.

### 2026-06-08
- Aligned with [Vulkan backend (2026.3.5)](https://github.com/NripeshN/mlx/commit/09371e55508518caadcc05f1aa2ea3d2225fdcac).  
  Core GPU kernel dispatch functions (binary, unary, reduce, softmax, scan, etc.) are placeholder implementations; actual OpenCL kernel code is being written.

### 2026-06-07
- Successfully created and built a basic OpenCL framework aligned with [Vulkan backend (2026.3.4)](https://github.com/NripeshN/mlx/commit/d64d1ffb7479cfa46b7cb8525f6a46704ab25498).

---

## Why MLX + OpenCL Is a Promising Direction

MLX has significant untapped potential when combined with OpenCL. Here’s why the time is right to start this work.

### 1. MLX’s Architecture Is Naturally Suited for OpenCL
MLX has a clean, layered design with a well‑defined backend abstraction (`Primitive::eval_gpu`). Existing Metal and Vulkan backends demonstrate how to implement compute kernels without heavy runtime dependencies. Adding an OpenCL backend fits directly into this model – reusing the same 100–200 core primitives.

### 2. A Manageable Number of Primitives Makes Collaboration Feasible
Unlike PyTorch (which has 2000+ operators), MLX requires only about 100–200 kernel primitives to reach full functionality. This small scale means a small team (or even a dedicated individual) can realistically implement all required GPU kernels for OpenCL.

### 3. PoCL‑Remote Enables Distributed Training – Like NCCL but Open
[PoCL‑remote](http://portablecl.org/docs/html/remote.html) allows OpenCL devices across a network to appear as local devices. By building a collective communication layer on top (AllReduce, Broadcast, etc.), we can create an **NCCL‑like distributed training framework** that works on any hardware supporting OpenCL. This is especially valuable in the era of big data, where cost‑effective consumer GPUs or accelerators can be interconnected via standard Ethernet.

### 4. Lower the Risk and Shorten the Development Curve

The widespread success of CUDA in accelerating machine learning workloads, together with the recent emergence of a Vulkan backend for MLX in just the past few months, provides an important and practical reference for this work.

We leverage several mature OpenCL‑based libraries:

- **CLBlast** – Optimised BLAS, heavily tuned for matrix multiplication.
- **vkFFT** – Provides an OpenCL interface for FFT; valuable for spectral operations.
- **AnySparse** – Our revived version of clSparse, offering efficient sparse solvers.
- **AnyMagma** – Our revived version of clMAGMA, useful for matrix decompositions and dense linear algebra.
- **AnyArray** – Derived from Octave’s ocl; serves as our version of a GPU array, similar to MATLAB’s gpuArray.
- **PoCL** – Experience configuring PoCL for dual devices on Apple Silicon and using PoCL‑remote for cluster setups.

### 5. Why MLX Reduces the Number of Operators – from DeepSeek

In traditional frameworks like PyTorch’s ATen, covering various combinations (e.g., the gradient of `sin(cos(x))`, batched `sin`, or a fused `sin+cos+exp` kernel) often requires:

- Explicitly implementing forward operators: `Sin`, `Cos`, `Mul`, `Exp`, etc.
- Explicitly implementing backward operators: `SinBackward`, `CosBackward`, `MulBackward`, etc.
- Explicitly implementing batched versions: `BatchSin`, `BatchCos` (or relying on broadcasting, which often still requires separate optimizations).
- Manually writing fused kernels like `FusedSinCosExpKernel` and their corresponding backward pass.

MLX, in contrast, implements only the most basic forward kernels (e.g., `sin`, `cos`, `mul`, `exp`) along with their VJP (vector-Jacobian product) rules. Then, through three powerful function transforms:

- `grad` → automatically generates the reverse pass for any arbitrarily complex function.
- `vmap` → automatically generates batched versions.
- `compile` → automatically generates fused kernels.

The synergy of these three transforms allows MLX to cover the same functional space that would require hundreds or even thousands of operators in frameworks like PyTorch, using only a few dozen basic primitives.

### Summary

- ✅ MLX’s simple backend interface lowers the porting effort.
- ✅ A small set of primitives keeps the task tractable.
- ✅ PoCL‑remote offers a path to open, multi‑vendor distributed training.

This work brings MLX one step closer to becoming a truly portable, high‑performance machine learning framework, ready to run on a wide variety of hardware from laptops to multi‑node clusters.
```

If you are interested in contributing to an OpenCL backend for MLX, let’s connect!

From Prof. Jinchuan Tang



# MLX

[**Quickstart**](#quickstart) | [**Installation**](#installation) |
[**Documentation**](https://ml-explore.github.io/mlx/build/html/index.html) |
[**Examples**](#examples)

[![CircleCI](https://circleci.com/gh/ml-explore/mlx.svg?style=svg)](https://circleci.com/gh/ml-explore/mlx)

MLX is an array framework for machine learning on Apple silicon,
brought to you by Apple machine learning research.

Some key features of MLX include:

- **Familiar APIs**: MLX has a Python API that closely follows NumPy. MLX
   also has fully featured C++, [C](https://github.com/ml-explore/mlx-c), and
   [Swift](https://github.com/ml-explore/mlx-swift/) APIs, which closely mirror
   the Python API. MLX has higher-level packages like `mlx.nn` and
   `mlx.optimizers` with APIs that closely follow PyTorch to simplify building
   more complex models.

- **Composable function transformations**: MLX supports composable function
  transformations for automatic differentiation, automatic vectorization,
  and computation graph optimization.

- **Lazy computation**: Computations in MLX are lazy. Arrays are only
  materialized when needed.

- **Dynamic graph construction**: Computation graphs in MLX are constructed
  dynamically. Changing the shapes of function arguments does not trigger
  slow compilations, and debugging is simple and intuitive.

- **Multi-device**: Operations can run on any of the supported devices
  (currently the CPU and the GPU).

- **Unified memory**: A notable difference from MLX and other frameworks
  is the *unified memory model*. Arrays in MLX live in shared memory.
  Operations on MLX arrays can be performed on any of the supported
  device types without transferring data.

MLX is designed by machine learning researchers for machine learning
researchers. The framework is intended to be user-friendly, but still efficient
to train and deploy models. The design of the framework itself is also
conceptually simple. We intend to make it easy for researchers to extend and
improve MLX with the goal of quickly exploring new ideas.

The design of MLX is inspired by frameworks like
[NumPy](https://numpy.org/doc/stable/index.html),
[PyTorch](https://pytorch.org/), [Jax](https://github.com/google/jax), and
[ArrayFire](https://arrayfire.org/).

## Examples

The [MLX examples repo](https://github.com/ml-explore/mlx-examples) has a
variety of examples, including:

- [Transformer language model](https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm) training.
- Large-scale text generation with
  [LLaMA](https://github.com/ml-explore/mlx-examples/tree/main/llms/llama) and
  finetuning with [LoRA](https://github.com/ml-explore/mlx-examples/tree/main/lora).
- Generating images with [Stable Diffusion](https://github.com/ml-explore/mlx-examples/tree/main/stable_diffusion).
- Speech recognition with [OpenAI's Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper).

## Quickstart

See the [quick start
guide](https://ml-explore.github.io/mlx/build/html/usage/quick_start.html)
in the documentation.

## Installation

MLX is available on [PyPI](https://pypi.org/project/mlx/). To install MLX on
macOS, run:

```bash
pip install mlx
```

To install the CUDA backend on Linux, run:

```bash
pip install mlx[cuda]
```

To install a CPU-only Linux package, run:

```bash
pip install mlx[cpu]
```

Checkout the
[documentation](https://ml-explore.github.io/mlx/build/html/install.html#)
for more information on building the C++ and Python APIs from source.

## Contributing

Check out the [contribution guidelines](https://github.com/ml-explore/mlx/tree/main/CONTRIBUTING.md) for more information
on contributing to MLX. See the
[docs](https://ml-explore.github.io/mlx/build/html/install.html) for more
information on building from source, and running tests.

We are grateful for all of [our
contributors](https://github.com/ml-explore/mlx/tree/main/ACKNOWLEDGMENTS.md#Individual-Contributors). If you contribute
to MLX and wish to be acknowledged, please add your name to the list in your
pull request.

## Citing MLX

The MLX software suite was initially developed with equal contribution by Awni
Hannun, Jagrit Digani, Angelos Katharopoulos, and Ronan Collobert. If you find
MLX useful in your research and wish to cite it, please use the following
BibTex entry:

```text
@software{mlx2023,
  author = {Awni Hannun and Jagrit Digani and Angelos Katharopoulos and Ronan Collobert},
  title = {{MLX}: Efficient and flexible machine learning on Apple silicon},
  url = {https://github.com/ml-explore},
  version = {0.0},
  year = {2023},
}
```
