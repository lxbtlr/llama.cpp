#!/usr/bin/env bash
#
# Compare the stock CPU barrier with the SMC barrier (GGML_CPU_SMC_BARRIER).
#
# Both builds must use GGML_OPENMP=OFF so the only difference is the barrier:
#
#   cmake -B build-base  -DGGML_OPENMP=OFF
#   cmake -B build-smc   -DGGML_OPENMP=OFF -DGGML_CPU_SMC_BARRIER=ON -DGGML_CPU_SMC_ASMJIT_ROOT=<prefix>
#   cmake --build <dir> --target test-barrier llama-bench llama-completion
#
# Steps (-k, comma-separated, default all):
#   barrier  test-barrier ns per graph node (2000 tiny matmuls, barrier dominated)
#   tg       llama-bench token generation (-p 0 -n N): batch 1, barrier sensitive
#   pp       llama-bench prompt processing (-p N -n 0): compute bound, the control
#   check    greedy llama-completion output must be identical for every build/layout
#   stats    (not in the default) per-barrier timestamps from GGML_CPU_BARRIER_STATS=ON builds:
#            llama-bench tg on the first model, then scripts/barrier-stats.py per thread count
#            (GGML_BARRIER_STATS_SKIP / _GRAPHS pick the recorded graphs, default 8 / 16)
#
# Every run pins one thread per CPU (--cpu-strict 1) to the first T CPUs of the CPU
# list, by default the first SMT thread of each physical core, NUMA node by node.
#
# Output in -o DIR: barrier.csv, bench.csv, check.txt, summary.md, env.txt

set -euo pipefail

usage() {
    cat <<EOF
usage: $0 -B BASE_BUILD -S SMC_BUILD -m MODEL[,MODEL] [options]
  -B DIR      stock build directory (binaries in DIR/bin)
  -S DIR      SMC build directory
  -m LIST     models (.gguf), comma-separated; check uses the first
  -t LIST     thread counts (default: 1,2,4,... up to the CPU count, plus the CPU count)
  -c CPUS     CPU list to pin to, e.g. 0-15 or 0,2,4 (default: one CPU per physical core)
  -L LIST     SMC layouts (default: default). MAIN runs one barrier, MAIN/SERIAL adds the
              one for serial barriers; each is a GGML_SMC_BARRIER_FLAGS /
              GGML_SMC_BARRIER_SERIAL_FLAGS value or "default" (the build's default),
              e.g. default, 0x81, default/0x81, default/default
  -k LIST     steps: barrier,tg,pp,check,stats (default: barrier,tg,pp,check)
  -r N        llama-bench repetitions (default: 10)
  -n N        tokens generated for tg and check (default: 128)
  -p N        prompt tokens for pp (default: 512)
  -R N        test-barrier rounds (default: 200)
  -P N        threadpool poll level (default: 50, the llama-bench default)
  -M MODE     model memory placement: none (default: mmap, the page cache wherever the
              file was first read) or interleave (read into memory, -lm none, interleaved
              over the NUMA nodes of the run's CPUs with numactl: the same every run)
  -o DIR      output directory (default: smc-bench-<host>-<time>)
EOF
    exit 1
}

base= smc= models= threads= cpus= layouts=default steps=barrier,tg,pp,check
reps=10 n_gen=128 n_prompt=512 rounds=200 poll=50 mem_mode=none out=

while getopts "B:S:m:t:c:L:k:r:n:p:R:P:M:o:h" opt; do
    case $opt in
        B) base=$OPTARG ;;   S) smc=$OPTARG ;;     m) models=$OPTARG ;;
        t) threads=$OPTARG ;; c) cpus=$OPTARG ;;   L) layouts=$OPTARG ;;
        k) steps=$OPTARG ;;  r) reps=$OPTARG ;;    n) n_gen=$OPTARG ;;
        p) n_prompt=$OPTARG ;; R) rounds=$OPTARG ;; P) poll=$OPTARG ;;
        M) mem_mode=$OPTARG ;; o) out=$OPTARG ;;   *) usage ;;
    esac
done
[[ -n $base && -n $smc && -n $models ]] || usage
case $mem_mode in
    none) ;;
    interleave) command -v numactl > /dev/null || { echo "error: -M interleave needs numactl" >&2; exit 1; } ;;
    *) usage ;;
esac

has_step() { [[ ",$steps," == *",$1,"* ]]; }

# --- CPUs and thread counts -------------------------------------------------

# expand "0-3,8" -> "0 1 2 3 8"
expand_cpus() {
    local part lo hi
    for part in ${1//,/ }; do
        lo=${part%-*} hi=${part#*-}
        seq "$lo" "$hi"
    done | tr '\n' ' '
}

if [[ -z $cpus ]]; then
    # first SMT thread of each core, node by node
    cpu_list=($(lscpu -p=CPU,CORE,NODE | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n |
                awk -F, '!seen[$2]++ { print $1 }'))
else
    cpu_list=($(expand_cpus "$cpus"))
fi
n_cpus=${#cpu_list[@]}

if [[ -z $threads ]]; then
    threads=
    for ((t = 1; t < n_cpus; t *= 2)); do threads+="$t,"; done
    threads+=$n_cpus
fi
for t in ${threads//,/ }; do
    (( t <= n_cpus )) || { echo "error: $t threads but only $n_cpus CPUs in the list" >&2; exit 1; }
done

# first t CPUs of the list, comma-separated
cpus_for() { local IFS=,; echo "${cpu_list[*]:0:$1}"; }

# model memory placement for a run on the first t CPUs (-M): sets mem (command prefix)
# and load (llama.cpp load-mode arguments)
declare -A node_of
while IFS=, read -r c _ n; do node_of[$c]=${n:-0}; done < <(lscpu -p=CPU,CORE,NODE | grep -v '^#')
mem_for() {
    mem=() load=()
    [[ $mem_mode == interleave ]] || return 0
    local c nodes=
    for c in "${cpu_list[@]:0:$1}"; do
        [[ ",$nodes," == *",${node_of[$c]},"* ]] || nodes+=${nodes:+,}${node_of[$c]}
    done
    mem=(numactl "--interleave=$nodes")
    load=(-lm none)
}

# first t CPUs of the list as a hex mask of any width (for llama-bench / llama-completion -C)
mask_for() {
    local t=$1 c max=0 i d s=
    for c in "${cpu_list[@]:0:t}"; do (( c > max )) && max=$c; done
    local -a nib=()
    for ((i = 0; i <= max / 4; i++)); do nib[i]=0; done
    for c in "${cpu_list[@]:0:t}"; do (( nib[c / 4] |= 1 << (c % 4) )); done
    for ((i = max / 4; i >= 0; i--)); do printf -v d '%x' "${nib[i]}"; s+=$d; done
    echo "0x$s"
}

# --- builds -----------------------------------------------------------------

# run configurations: "name dir layout"; layout "-" is the stock barrier
configs=("base $base -")
for l in ${layouts//,/ }; do
    configs+=("smc-${l//\//+} $smc $l")  # names become file names: no "/"
done

for dir in "$base" "$smc"; do
    for b in test-barrier llama-bench llama-completion; do
        [[ -x $dir/bin/$b ]] || { echo "error: missing $dir/bin/$b" >&2; exit 1; }
    done
done

# run a command under a configuration's barrier layout: MAIN or MAIN/SERIAL; without
# "/SERIAL" the serial barrier is off, so a plain layout is a single barrier
run_cfg() {
    local layout=$1; shift
    local main=${layout%%/*} serial=off
    [[ $layout == */* ]] && serial=${layout#*/}
    local -a vars=(-u GGML_SMC_BARRIER_FLAGS -u GGML_SMC_BARRIER_SERIAL_FLAGS)
    if [[ $layout != - ]]; then
        [[ $main == default ]] || vars+=("GGML_SMC_BARRIER_FLAGS=$main")
        [[ $serial == default ]] || vars+=("GGML_SMC_BARRIER_SERIAL_FLAGS=$serial")
    fi
    env "${vars[@]}" "$@"
}

out=${out:-smc-bench-$(hostname -s)-$(date +%Y%m%dT%H%M%S)}
mkdir -p "$out"

{
    echo "host: $(hostname)"
    echo "date: $(date -Is)"
    echo "cpus: ${cpu_list[*]}"
    echo "threads: $threads"
    echo "layouts: $layouts"
    echo "models: $models"
    echo "reps: $reps n_gen: $n_gen n_prompt: $n_prompt rounds: $rounds poll: $poll memory: $mem_mode"
    for dir in "$base" "$smc"; do
        echo "build $dir: $(grep -E '^(GGML_OPENMP|GGML_CPU_SMC_BARRIER|CMAKE_BUILD_TYPE|GGML_NATIVE):' "$dir/CMakeCache.txt" 2>/dev/null | tr '\n' ' ')"
    done
    echo
    lscpu
} > "$out/env.txt"

log() { echo "[$(date +%H:%M:%S)] $*" >&2; }

# --- barrier: test-barrier --------------------------------------------------

if has_step barrier; then
    echo "config,threads,ns_per_node,usec_per_graph" > "$out/barrier.csv"
    for cfg in "${configs[@]}"; do
        read -r name dir layout <<< "$cfg"
        for t in ${threads//,/ }; do
            (( t > 1 )) || continue
            log "barrier $name t=$t"
            res=$(run_cfg "$layout" "$dir/bin/test-barrier" "$t" "$rounds" "$(cpus_for "$t")" 2>&1) || {
                echo "error: test-barrier failed ($name, $t threads):" >&2; echo "$res" >&2; exit 1; }
            ns=$(echo "$res" | awk '/nsec per-node/ { print $1; exit }')
            us=$(echo "$res" | awk '/usec per-iter/ { print $1; exit }')
            echo "$name,$t,$ns,$us" >> "$out/barrier.csv"
        done
    done
fi

# --- tg / pp: llama-bench ---------------------------------------------------

bench() {
    local name=$1 dir=$2 layout=$3 model=$4 t=$5; shift 5
    mem_for "$t"
    run_cfg "$layout" "${mem[@]}" "$dir/bin/llama-bench" -m "$model" -t "$t" -C "$(mask_for "$t")" --cpu-strict 1 \
        --poll "$poll" -r "$reps" -o csv "${load[@]}" "$@" 2>> "$out/bench.log" |
        awk -v cfg="$name" -v hdr="$hdr_done" 'NR == 1 { if (!hdr) print "config," $0; next } { print "\"" cfg "\"," $0 }'
    hdr_done=1
}

if has_step tg || has_step pp; then
    : > "$out/bench.csv"; : > "$out/bench.log"
    hdr_done=
    for model in ${models//,/ }; do
        for t in ${threads//,/ }; do
            for cfg in "${configs[@]}"; do
                read -r name dir layout <<< "$cfg"
                if has_step tg; then
                    log "tg $name $(basename "$model") t=$t"
                    bench "$name" "$dir" "$layout" "$model" "$t" -p 0 -n "$n_gen" >> "$out/bench.csv"
                fi
                if has_step pp; then
                    log "pp $name $(basename "$model") t=$t"
                    bench "$name" "$dir" "$layout" "$model" "$t" -p "$n_prompt" -n 0 >> "$out/bench.csv"
                fi
            done
        done
    done
fi

# --- check: identical greedy output -----------------------------------------

if has_step check; then
    model=${models%%,*}
    prompt="The history of the printing press begins"
    : > "$out/check.txt"
    status=0
    for t in ${threads//,/ }; do
        ref=
        for cfg in "${configs[@]}"; do
            read -r name dir layout <<< "$cfg"
            log "check $name t=$t"
            txt="$out/check-$name-t$t.txt"
            mem_for "$t"
            run_cfg "$layout" "${mem[@]}" "$dir/bin/llama-completion" -m "$model" -p "$prompt" -n "$n_gen" \
                --temp 0 -s 1 -no-cnv -t "$t" -C "$(mask_for "$t")" --cpu-strict 1 --poll "$poll" "${load[@]}" \
                < /dev/null > "$txt" 2>> "$out/check.log"
            if [[ -z $ref ]]; then
                ref=$txt
            elif cmp -s "$ref" "$txt"; then
                echo "t=$t $name: identical to $(basename "$ref")" >> "$out/check.txt"
            else
                echo "t=$t $name: DIFFERS from $(basename "$ref")" >> "$out/check.txt"
                status=1
            fi
        done
    done
    cat "$out/check.txt" >&2
    (( status == 0 )) || log "check: outputs differ"
fi

# --- stats: per-barrier timestamps ------------------------------------------

if has_step stats; then
    model=${models%%,*}
    export GGML_BARRIER_STATS_SKIP=${GGML_BARRIER_STATS_SKIP:-8}
    export GGML_BARRIER_STATS_GRAPHS=${GGML_BARRIER_STATS_GRAPHS:-16}
    # enough decode steps to cover the recorded graphs after the warmup
    n_stats=$(( GGML_BARRIER_STATS_SKIP + GGML_BARRIER_STATS_GRAPHS + 8 ))
    mkdir -p "$out/stats"
    : > "$out/stats.log"
    for t in ${threads//,/ }; do
        (( t > 1 )) || continue
        specs=()
        for cfg in "${configs[@]}"; do
            read -r name dir layout <<< "$cfg"
            log "stats $name t=$t"
            prefix="$out/stats/$name-t$t"
            mem_for "$t"
            GGML_BARRIER_STATS=$prefix run_cfg "$layout" "${mem[@]}" "$dir/bin/llama-bench" -m "$model" -t "$t" \
                -C "$(mask_for "$t")" --cpu-strict 1 --poll "$poll" -r 1 -p 0 -n "$n_stats" -o csv "${load[@]}" \
                > "$prefix.bench.csv" 2>> "$out/stats.log"
            csv=$(ls "$prefix"-*.csv)
            [[ $(echo "$csv" | wc -l) == 1 ]] || { echo "error: expected one stats file for $prefix" >&2; exit 1; }
            specs+=("$name=$csv")
        done
        {
            python3 "$(dirname "$0")/barrier-stats.py" "${specs[@]}" 2>> "$out/stats.log"
            # throughput of the instrumented runs, to compare with an uninstrumented tg run
            echo "## Tokens/s of the instrumented runs (tg$n_stats, 1 repetition)"
            echo
            echo "| config | tokens/s |"
            echo "|---|---|"
            for cfg in "${configs[@]}"; do
                read -r name dir layout <<< "$cfg"
                awk -v cfg="$name" 'NR == 1 { n = split($0, h, ","); for (i = 1; i <= n; i++) col[h[i]] = i; next }
                    { split(substr($0, 2, length($0) - 2), f, "\",\""); printf "| %s | %.2f |\n", cfg, f[col["avg_ts"]] }' \
                    "$out/stats/$name-t$t.bench.csv"
            done
            echo
        } > "$out/stats-t$t.md"
    done
fi

# --- summary ----------------------------------------------------------------

{
    echo "# SMC barrier vs stock barrier: $(hostname -s)"
    echo
    echo "CPUs: ${cpu_list[*]}; model memory: $mem_mode"
    echo

    if [[ -s $out/barrier.csv ]]; then
        echo "## test-barrier (ns per node, lower is better)"
        echo
        awk -F, '
            NR == 1 { next }
            { v[$1, $2] = $3; if (!($1 in seen)) { seen[$1] = 1; cfg[++nc] = $1 } if (!($2 in st)) { st[$2] = 1; th[++nt] = $2 } }
            END {
                printf "| threads |"; for (c = 1; c <= nc; c++) printf " %s |", cfg[c]
                for (c = 2; c <= nc; c++) printf " %s / base |", cfg[c]; print ""
                printf "|---|"; for (c = 1; c < 2 * nc; c++) printf "---|"; print ""
                for (i = 1; i <= nt; i++) {
                    printf "| %s |", th[i]
                    for (c = 1; c <= nc; c++) printf " %s |", v[cfg[c], th[i]]
                    for (c = 2; c <= nc; c++) printf " %.3f |", v[cfg[c], th[i]] / v[cfg[1], th[i]]
                    print ""
                }
            }' "$out/barrier.csv"
        echo
    fi

    if [[ -s $out/bench.csv ]]; then
        echo "## llama-bench (tokens/s, higher is better; ratio = config / base)"
        echo
        awk '
            NR == 1 {
                n = split($0, h, ",")
                for (i = 1; i <= n; i++) col[h[i]] = i
                next
            }
            {
                line = substr($0, 2, length($0) - 2)
                split(line, f, "\",\"")
                c = f[col["config"]]
                key = f[col["model_type"]] SUBSEP (f[col["n_prompt"]] > 0 ? "pp" f[col["n_prompt"]] : "tg" f[col["n_gen"]]) SUBSEP f[col["n_threads"]]
                ts[key, c] = f[col["avg_ts"]]; sd[key, c] = f[col["stddev_ts"]]
                if (!(key in sk)) { sk[key] = 1; keys[++nk] = key }
                if (!(c in sc)) { sc[c] = 1; cfg[++nc] = c }
            }
            END {
                printf "| model | test | threads |"; for (c = 1; c <= nc; c++) printf " %s |", cfg[c]
                for (c = 2; c <= nc; c++) printf " %s / base |", cfg[c]; print ""
                printf "|---|---|---|"; for (c = 1; c < 2 * nc; c++) printf "---|"; print ""
                for (k = 1; k <= nk; k++) {
                    split(keys[k], p, SUBSEP)
                    printf "| %s | %s | %s |", p[1], p[2], p[3]
                    for (c = 1; c <= nc; c++) printf " %.2f ± %.2f |", ts[keys[k], cfg[c]], sd[keys[k], cfg[c]]
                    for (c = 2; c <= nc; c++) printf " %.3f |", ts[keys[k], cfg[c]] / ts[keys[k], cfg[1]]
                    print ""
                }
            }' "$out/bench.csv"
        echo
    fi

    if [[ -s $out/check.txt ]]; then
        echo "## greedy output check ($(basename "${models%%,*}"), $n_gen tokens)"
        echo
        sed 's/^/- /' "$out/check.txt"
        echo
    fi

    for f in "$out"/stats-t*.md; do
        [[ -s $f ]] || continue
        echo "# Barrier stats, $(basename "$f" .md | sed 's/stats-t/threads /') ($(basename "${models%%,*}"))"
        echo
        sed 's/^## /### /' "$f"
    done
} > "$out/summary.md"

log "done: $out/summary.md"
cat "$out/summary.md"
