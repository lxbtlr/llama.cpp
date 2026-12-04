#pragma once

// Per-barrier timestamps for the CPU threadpool (GGML_CPU_BARRIER_STATS).
//
// With the environment variable GGML_BARRIER_STATS=<prefix> set, each threadpool records,
// for graphs SKIP .. SKIP+GRAPHS-1 of its lifetime (GGML_BARRIER_STATS_SKIP, default 8;
// GGML_BARRIER_STATS_GRAPHS, default 16):
//   - per graph, the time the main thread kicks the workers and the thread count
//   - per thread and graph, the time it starts computing the graph
//   - per thread and barrier, its arrival and departure times and the node / op before it
// and writes them to <prefix>-<pid>-<n>.csv when the threadpool is freed. Every thread passes
// the same barriers in the same order, so records line up by their index within a graph.

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#if defined(__x86_64__)
#include <x86intrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_barrier_stats_kind {
    GGML_BARRIER_STATS_START    = 0, // thread starts computing the graph (arrive = leave)
    GGML_BARRIER_STATS_NODE     = 1, // barrier after a graph node
    GGML_BARRIER_STATS_INTERNAL = 2, // barrier inside an op
};

struct ggml_barrier_stats_rec {
    uint64_t arrive;
    uint64_t leave;
    int32_t  graph;
    int32_t  node;
    uint16_t op;
    uint8_t  kind;
    uint8_t  serial; // the barrier was classified serial (one thread worked before it)
};

struct ggml_barrier_stats_thread {
    struct ggml_barrier_stats_rec * rec;
    int64_t                         n;
    int64_t                         dropped;
    int32_t                         graph; // graph of the thread's latest start record
} __attribute__((aligned(64)));

struct ggml_barrier_stats {
    bool     active; // the current graph is recorded (written by the main thread before the kickoff)
    int32_t  graph;  // graph index in the threadpool's lifetime
    int32_t  skip;
    int32_t  graphs;
    int      n_threads;
    int64_t  cap;    // records per thread
    uint64_t t0;     // clock at creation, and CLOCK_MONOTONIC ns, to convert ticks to ns at the end
    int64_t  t0_ns;
    uint64_t * kick;     // per recorded graph: clock at the kickoff
    int32_t  * kick_nth; // per recorded graph: thread count
    struct ggml_barrier_stats_thread * threads;
    char prefix[512];
};

// NULL unless GGML_BARRIER_STATS is set
struct ggml_barrier_stats * ggml_barrier_stats_new(int n_threads);
// writes the CSV and frees
void ggml_barrier_stats_free(struct ggml_barrier_stats * s);

// main thread, before waking the workers for a new graph
void ggml_barrier_stats_graph_begin(struct ggml_barrier_stats * s, int n_threads);
// each thread, at the start of every graph: allocates its record buffer on first use
void ggml_barrier_stats_thread_init(struct ggml_barrier_stats * s, int ith);

static inline uint64_t ggml_barrier_stats_now(void) {
#if defined(__x86_64__)
    return __rdtsc();
#elif defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    return 0;
#endif
}

static inline void ggml_barrier_stats_record(struct ggml_barrier_stats * s, int ith, int kind, int node, int op,
                                             bool serial, uint64_t arrive, uint64_t leave) {
    struct ggml_barrier_stats_thread * t = &s->threads[ith];
    if (!t->rec || t->n == s->cap) {
        t->dropped++;
        return;
    }
    struct ggml_barrier_stats_rec * r = &t->rec[t->n++];
    r->arrive = arrive;
    r->leave  = leave;
    if (kind == GGML_BARRIER_STATS_START) {
        // s->graph can move on to the next graph before a slow thread records its final barrier
        t->graph = s->graph;
    }
    r->graph  = t->graph;
    r->node   = node;
    r->op     = (uint16_t) op;
    r->kind   = (uint8_t) kind;
    r->serial = serial;
}

#ifdef __cplusplus
}
#endif
