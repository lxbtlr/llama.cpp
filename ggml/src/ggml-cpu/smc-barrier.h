#pragma once

// C interface to SmcBarrier (ggml/src/ggml-cpu/smc_barrier), a barrier built from
// self-modifying code. Used by ggml_barrier when built with GGML_CPU_SMC_BARRIER.

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_smc_barrier;

// Builds a barrier for n threads. cpus (n entries, or NULL) gives the CPU each tid is
// pinned to, used to group slots by NUMA node; with NULL, tid t is assumed to run on
// CPU t. The layout is the architecture's default SmcBarrier unless the environment
// variable GGML_SMC_BARRIER_FLAGS gives SmcBarrier flags (e.g. 0x50 for
// kNumaPage | kAuto). Returns NULL if the barrier cannot be built.
struct ggml_smc_barrier * ggml_smc_barrier_new(int n, const int * cpus);
void                      ggml_smc_barrier_free(struct ggml_smc_barrier * b);

// Called by thread tid (0..n-1). Every thread must call it the same number of times.
void ggml_smc_barrier_wait(struct ggml_smc_barrier * b, int tid);

// Flags the barrier was built with.
unsigned ggml_smc_barrier_flags(const struct ggml_smc_barrier * b);

#ifdef __cplusplus
}
#endif
