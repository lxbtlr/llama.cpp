#include "smc-barrier.h"

#include "ggml-impl.h"
#include "smc_barrier.hpp"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

struct ggml_smc_barrier {
    SmcBarrier impl;

    ggml_smc_barrier(int n, unsigned flags, const int * groups) : impl(n, flags, groups) {}
};

// default layout, as in aria: on AArch64 every code patch costs a system-serialized
// ic ivau, so use the hybrid with no SMC at all (the fastest SmcBarrier on Neoverse-N1)
static unsigned ggml_smc_barrier_default_flags(void) {
#if defined(__aarch64__)
    return SmcBarrier::kHybrid | SmcBarrier::kDataRelease | SmcBarrier::kPadded | SmcBarrier::kBatch;
#else
    return SmcBarrier::kNumaPage | SmcBarrier::kAuto;
#endif
}

// NUMA node of a CPU from sysfs (the nodeN entry in its directory), 0 if unknown
static int ggml_smc_node_of(int cpu) {
    char path[64];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", cpu);
    DIR * dir = opendir(path);
    if (!dir) {
        return 0;
    }
    int node = 0;
    while (struct dirent * e = readdir(dir)) {
        if (strncmp(e->d_name, "node", 4) == 0 && e->d_name[4] >= '0' && e->d_name[4] <= '9') {
            node = atoi(e->d_name + 4);
            break;
        }
    }
    closedir(dir);
    return node;
}

struct ggml_smc_barrier * ggml_smc_barrier_new(int n, const int * cpus) {
    unsigned flags = ggml_smc_barrier_default_flags();
    if (const char * env = getenv("GGML_SMC_BARRIER_FLAGS")) {
        flags = (unsigned) strtoul(env, NULL, 0);
    }

    std::vector<int> groups;
    if (cpus) {
        groups.resize(n);
        for (int t = 0; t < n; t++) {
            groups[t] = ggml_smc_node_of(cpus[t]);
        }
    }

    try {
        return new ggml_smc_barrier(n, flags, cpus ? groups.data() : nullptr);
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: cannot build SMC barrier for %d threads (flags 0x%x): %s\n", __func__, n, flags, e.what());
        return NULL;
    }
}

void ggml_smc_barrier_free(struct ggml_smc_barrier * b) {
    delete b;
}

void ggml_smc_barrier_wait(struct ggml_smc_barrier * b, int tid) {
    b->impl.wait(tid);
}

unsigned ggml_smc_barrier_flags(const struct ggml_smc_barrier * b) {
    return b->impl.flags();
}
