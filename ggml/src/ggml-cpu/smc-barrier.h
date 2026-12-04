#pragma once

// C interface to SmcBarrier (ggml/src/ggml-cpu/smc_barrier), a barrier built from
// self-modifying code. Used by ggml_barrier when built with GGML_CPU_SMC_BARRIER.

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_smc_barrier;

// A threadpool can use two barriers: the main one, and one for serial barriers, where
// a single thread did all the work before the barrier and the others only wait for it
// (serial -> broadcast). Their layouts are SmcBarrier flags:
//   main    GGML_SMC_BARRIER_FLAGS, default kNumaPage | kAuto on x86 and
//           kHybrid | kDataRelease | kPadded | kBatch on AArch64
//   serial  GGML_SMC_BARRIER_SERIAL_FLAGS, or "off" for none (serial barriers then use
//           the main one); default kHybrid | kPadded on x86 (flag arrivals, one SMC
//           release line) and off on AArch64
enum ggml_smc_barrier_role {
    GGML_SMC_BARRIER_MAIN,
    GGML_SMC_BARRIER_SERIAL,
};

// Builds the barrier of a role for n threads. cpus (n entries, or NULL) gives the CPU
// each tid is pinned to, used to group slots by NUMA node; with NULL, tid t is assumed
// to run on CPU t. Returns NULL if the role has no barrier or it cannot be built.
struct ggml_smc_barrier * ggml_smc_barrier_new(int n, const int * cpus, enum ggml_smc_barrier_role role);
void                      ggml_smc_barrier_free(struct ggml_smc_barrier * b);

// Called by thread tid (0..n-1). Every thread must call it the same number of times.
void ggml_smc_barrier_wait(struct ggml_smc_barrier * b, int tid);

// Flags the barrier was built with.
unsigned ggml_smc_barrier_flags(const struct ggml_smc_barrier * b);

#ifdef __cplusplus
}
#endif
