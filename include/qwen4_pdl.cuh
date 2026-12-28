#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace mayun_q4 {

// =========================================================================
// 100% Original MaYun V1.0.0 Blackwell sm_120a Hardware PDL & L2 Cache Primitives
//   - Verified hardware-legal on RTX 5060 Ti (sm_120a, CUDA 13.0):
//       * griddepcontrol.launch_dependents / wait (PDL)
//       * cp.async.cg.shared.global.L2::256B (L2 sector prefetch for reused tiles)
//       * createpolicy.fractional.L2::evict_first.b64 + ld.global.L2::cache_hint
//       * cp.async.bulk.prefetch.L2.global (1-warp L2 prefetch during PCIe wait)
//     NOTE: cp.async.cg.shared.global.L2::cache_hint is NOT supported on consumer
//     sm_120a (throws Xid 13 Illegal Instruction Parameter) and is never emitted.
// =========================================================================

inline bool mayun_pdl_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("MAYUN_PDL");
        return (e != nullptr && std::atoi(e) != 0); // opt-in for A/B; default off until verified >= baseline on C=1
    }();
    return en;
}

template <typename KernelFn, typename... Args>
inline void mayun_launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args
) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (mayun_pdl_enabled()) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, args...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(args...);
}

#if defined(__CUDACC__)

__device__ __forceinline__ void mayun_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void mayun_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint64_t mayun_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 mayun_ld_u4_evict_first(const uint4* ptr, uint64_t ef_pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(ef_pol));
    return v;
#else
    (void)ef_pol;
    return __ldcs(ptr);
#endif
}

__device__ __forceinline__ void mayun_cp_async16_l2_256b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(s), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void mayun_prefetch_l2_chunk(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr), "r"(bytes) : "memory");
#else
    (void)ptr; (void)bytes;
#endif
}

#endif // __CUDACC__

} // namespace mayun_q4
