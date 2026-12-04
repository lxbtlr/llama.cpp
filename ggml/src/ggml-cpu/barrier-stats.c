#include "barrier-stats.h"

#include "ggml-impl.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// records per thread and graph: a decode step has ~1000 barriers
#define GGML_BARRIER_STATS_PER_GRAPH 4096

static int64_t ggml_barrier_stats_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static int ggml_barrier_stats_env(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

struct ggml_barrier_stats * ggml_barrier_stats_new(int n_threads) {
    const char * prefix = getenv("GGML_BARRIER_STATS");
    if (!prefix || !*prefix) {
        return NULL;
    }

    struct ggml_barrier_stats * s = calloc(1, sizeof(*s));
    s->graph     = -1;
    s->skip      = ggml_barrier_stats_env("GGML_BARRIER_STATS_SKIP", 8);
    s->graphs    = ggml_barrier_stats_env("GGML_BARRIER_STATS_GRAPHS", 16);
    s->n_threads = n_threads;
    s->cap       = (int64_t) s->graphs * GGML_BARRIER_STATS_PER_GRAPH;
    s->kick      = calloc(s->graphs, sizeof(*s->kick));
    s->kick_nth  = calloc(s->graphs, sizeof(*s->kick_nth));
    // one cache line per thread; the record buffers are allocated by their threads
    // (ggml_barrier_stats_thread_init), so they are local to each thread's NUMA node
    const size_t threads_size = ((n_threads * sizeof(*s->threads)) + 63) & ~(size_t) 63;
    s->threads   = aligned_alloc(64, threads_size);
    memset(s->threads, 0, threads_size);
    snprintf(s->prefix, sizeof(s->prefix), "%s", prefix);

    s->t0_ns = ggml_barrier_stats_mono_ns();
    s->t0    = ggml_barrier_stats_now();
    return s;
}

void ggml_barrier_stats_thread_init(struct ggml_barrier_stats * s, int ith) {
    struct ggml_barrier_stats_thread * t = &s->threads[ith];
    if (t->rec) {
        return;
    }
    t->rec = malloc(s->cap * sizeof(struct ggml_barrier_stats_rec));
    // first touch by the owning thread, before the recorded graphs, so page faults and
    // remote writes stay out of the measured barriers
    memset(t->rec, 0, s->cap * sizeof(struct ggml_barrier_stats_rec));
}

void ggml_barrier_stats_graph_begin(struct ggml_barrier_stats * s, int n_threads) {
    s->graph++;
    const int g = s->graph - s->skip;
    s->active = g >= 0 && g < s->graphs;
    if (s->active) {
        s->kick_nth[g] = n_threads;
        s->kick[g]     = ggml_barrier_stats_now();
    }
}

void ggml_barrier_stats_free(struct ggml_barrier_stats * s) {
    if (!s) {
        return;
    }

    // ticks per ns over the threadpool's lifetime (TSC on x86, the generic timer on AArch64)
    const uint64_t t1    = ggml_barrier_stats_now();
    const int64_t  t1_ns = ggml_barrier_stats_mono_ns();
    const double   tick_ns = t1 > s->t0 && t1_ns > s->t0_ns ? (double) (t1_ns - s->t0_ns) / (double) (t1 - s->t0) : 1.0;
    const uint64_t base  = s->kick[0];

    static atomic_int seq = 0;
    char path[600];
    snprintf(path, sizeof(path), "%s-%d-%d.csv", s->prefix, (int) getpid(), atomic_fetch_add(&seq, 1));

    FILE * f = fopen(path, "w");
    if (!f) {
        GGML_LOG_WARN("%s: cannot write %s\n", __func__, path);
    } else {
        fprintf(f, "graph,tid,kind,node,op,serial,arrive_ns,leave_ns\n");
        // kickoffs: tid -1, node = thread count
        for (int g = 0; g < s->graphs && g <= s->graph - s->skip; g++) {
            const double t = ((double) s->kick[g] - (double) base) * tick_ns;
            fprintf(f, "%d,-1,kick,%d,NONE,0,%.1f,%.1f\n", g + s->skip, s->kick_nth[g], t, t);
        }
        static const char * kinds[] = { "start", "node", "internal" };
        int64_t dropped = 0;
        for (int i = 0; i < s->n_threads; i++) {
            const struct ggml_barrier_stats_thread * th = &s->threads[i];
            dropped += th->dropped;
            for (int64_t j = 0; j < th->n; j++) {
                const struct ggml_barrier_stats_rec * r = &th->rec[j];
                fprintf(f, "%d,%d,%s,%d,%s,%d,%.1f,%.1f\n", r->graph, i, kinds[r->kind], r->node,
                        r->op < GGML_OP_COUNT ? ggml_op_name((enum ggml_op) r->op) : "NONE", r->serial,
                        ((double) r->arrive - (double) base) * tick_ns, ((double) r->leave - (double) base) * tick_ns);
            }
        }
        fclose(f);
        if (dropped) {
            GGML_LOG_WARN("%s: %lld records dropped (buffer full)\n", __func__, (long long) dropped);
        }
    }

    for (int i = 0; i < s->n_threads; i++) {
        free(s->threads[i].rec);
    }
    free(s->threads);
    free(s->kick);
    free(s->kick_nth);
    free(s);
}
