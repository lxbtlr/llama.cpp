#include "smc-barrier.h"

#include "ggml-impl.h"
#include "smc_barrier.hpp"

#include <dirent.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

struct ggml_smc_barrier {
    SmcBarrier impl;

    ggml_smc_barrier(int n, unsigned flags, const int * groups) : impl(n, flags, groups) {}
};

#if defined(__x86_64__)
static bool ggml_smc_cpu_is_intel(void) {
    unsigned a, b, c, d;
    if (!__get_cpuid(0, &a, &b, &c, &d)) {
        return false;
    }
    char vendor[13];
    memcpy(vendor + 0, &b, 4);
    memcpy(vendor + 4, &d, 4);
    memcpy(vendor + 8, &c, 4);
    vendor[12] = 0;
    return strcmp(vendor, "GenuineIntel") == 0;
}
#endif

// Layout of a role; false if the role has no barrier. Defaults, from llama.cpp decode:
//   AArch64  the hybrid with no SMC at all (data release): every code patch costs a
//            system-serialized ic ivau, and it was the fastest release on Neoverse-N1
//   Intel    the hybrid with one SMC release line (kHybrid | kPadded): the fastest for
//            all barriers on a 4-socket Xeon (dubliner), serial ones and others alike
//   other    kNumaPage | kAuto (x86)
// No default uses a separate serial barrier.
static bool ggml_smc_barrier_layout(enum ggml_smc_barrier_role role, unsigned * flags) {
    const char * env = getenv(role == GGML_SMC_BARRIER_SERIAL ? "GGML_SMC_BARRIER_SERIAL_FLAGS" : "GGML_SMC_BARRIER_FLAGS");
    if (env) {
        if (strcmp(env, "off") == 0) {
            return false;
        }
        *flags = (unsigned) strtoul(env, NULL, 0);
        return true;
    }
    if (role == GGML_SMC_BARRIER_SERIAL) {
        return false;
    }
#if defined(__aarch64__)
    *flags = SmcBarrier::kHybrid | SmcBarrier::kDataRelease | SmcBarrier::kPadded | SmcBarrier::kBatch;
#else
    *flags = ggml_smc_cpu_is_intel() ? SmcBarrier::kHybrid | SmcBarrier::kPadded
                                     : SmcBarrier::kNumaPage | SmcBarrier::kAuto;
#endif
    return true;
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

struct ggml_smc_barrier * ggml_smc_barrier_new(int n, const int * cpus, enum ggml_smc_barrier_role role) {
    unsigned flags = 0;
    if (!ggml_smc_barrier_layout(role, &flags)) {
        return NULL;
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
