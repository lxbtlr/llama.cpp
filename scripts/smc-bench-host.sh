#!/usr/bin/env bash
#
# Set up and run the SMC barrier comparison (smc-bench.sh) on this host, with
# everything under one shared ROOT (e.g. NFS), so several hosts share sources,
# AsmJit installs and models but each gets its own -march=native builds:
#
#   ROOT/llama.cpp                 this repo, with submodules
#   ROOT/deps/asmjit               AsmJit source at ASMJIT_REV
#   ROOT/deps/asmjit-<arch>        static PIC AsmJit install, one per architecture
#   ROOT/build/<host>-base|smc     stock and GGML_CPU_SMC_BARRIER builds (GGML_OPENMP=OFF)
#   ROOT/build/<host>-*-stats      the same with GGML_CPU_BARRIER_STATS=ON (built by "stats")
#   ROOT/models/*.gguf             models (smc-bench.sh -m)
#   ROOT/results/<host>-<time>/    smc-bench.sh output
#
# usage: smc-bench-host.sh setup
#        smc-bench-host.sh submit NODE [smc-bench.sh options]   (exclusive Slurm job running "run" on NODE)
#        smc-bench-host.sh submit NODE stats [smc-bench.sh options]   (the same, running "stats")
#        smc-bench-host.sh run [smc-bench.sh options, e.g. -t 2,4,8 -L default,0x81]
#        smc-bench-host.sh stats [smc-bench.sh options]   (build the stats builds, run the stats step)
#
# ROOT defaults to the parent of this repo; MODELS (comma-separated) to every
# ROOT/models/*.gguf, smallest first.

set -euo pipefail

ASMJIT_REV=677a10bac2c24f7e068cf1f9e675bf51c7b534ea

repo=$(cd "$(dirname "$0")/.." && pwd)
ROOT=${ROOT:-$(dirname "$repo")}
host=$(hostname -s)
arch=$(uname -m)
jobs=$(nproc)

asmjit_src=$ROOT/deps/asmjit
asmjit=$ROOT/deps/asmjit-$arch
base=$ROOT/build/$host-base
smc=$ROOT/build/$host-smc
base_stats=$base-stats
smc_stats=$smc-stats

# AsmJit needs CMake >= 3.24; a newer CMake for this architecture can go in ROOT/deps/cmake-<arch>.
# Only the building modes use it: submit must not pass it to jobs on other architectures.
use_deps_cmake() {
    if [[ -x $ROOT/deps/cmake-$arch/bin/cmake ]]; then
        PATH=$ROOT/deps/cmake-$arch/bin:$PATH
    fi
}

log() { echo "[$(date +%H:%M:%S) $host] $*" >&2; }

setup_asmjit() {
    if [[ -f $asmjit/lib/libasmjit.a || -f $asmjit/lib64/libasmjit.a ]]; then
        log "asmjit-$arch present"
        return
    fi
    [[ -d $asmjit_src ]] || { echo "error: missing $asmjit_src (git clone https://github.com/asmjit/asmjit)" >&2; exit 1; }
    [[ $(git -C "$asmjit_src" rev-parse HEAD) == "$ASMJIT_REV" ]] || {
        echo "error: $asmjit_src is not at $ASMJIT_REV" >&2; exit 1; }

    # build and install under host-private names, then rename into place: hosts of
    # the same architecture may race here
    local tmp=$ROOT/deps/.asmjit-$arch-$host
    rm -rf "$tmp" "$tmp-build"
    log "building asmjit-$arch"
    {
        cmake -S "$asmjit_src" -B "$tmp-build" -DASMJIT_STATIC=ON -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$tmp" &&
        cmake --build "$tmp-build" -j "$jobs" &&
        cmake --install "$tmp-build"
    } > "$tmp-build.log" 2>&1 || { tail -20 "$tmp-build.log" >&2; exit 1; }
    if mv -T "$tmp" "$asmjit" 2>/dev/null; then
        log "installed $asmjit"
    else
        log "asmjit-$arch installed by another host meanwhile"
        rm -rf "$tmp"
    fi
    rm -rf "$tmp-build" "$tmp-build.log"
}

setup_build() {
    local dir=$1; shift
    log "configuring $dir"
    mkdir -p "$dir"
    cmake -S "$repo" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF "$@" > "$dir/configure.log" 2>&1 || {
        tail -20 "$dir/configure.log" >&2; exit 1; }
    log "building $dir"
    cmake --build "$dir" -j "$jobs" --target test-barrier llama-bench llama-completion > "$dir/build.log" 2>&1 || {
        tail -30 "$dir/build.log" >&2; exit 1; }
}

case ${1:-} in
    setup)
        [[ -f $repo/ggml/src/ggml-cpu/smc_barrier/src/smc_barrier.cpp ]] || {
            echo "error: smc_barrier submodule missing: git -C $repo submodule update --init --recursive" >&2; exit 1; }
        use_deps_cmake
        setup_asmjit
        setup_build "$base"
        setup_build "$smc" -DGGML_CPU_SMC_BARRIER=ON -DGGML_CPU_SMC_ASMJIT_ROOT="$asmjit"
        log "setup done: $base $smc"
        ;;
    submit)
        # run (or stats) on NODE as an exclusive Slurm job (whole node, all memory)
        shift
        node=${1:?usage: smc-bench-host.sh submit NODE [stats] [smc-bench.sh options]}; shift
        mode=run
        if [[ ${1:-} == stats ]]; then
            mode=stats; shift
        fi
        mkdir -p "$ROOT/results"
        sbatch --exclusive --mem=0 --nodelist="$node" --partition="${PARTITION:-cheese}" \
            --job-name="smc-$mode-$node" --output="$ROOT/results/slurm-%x-%j.out" \
            --wrap="$(printf '%q ' "$repo/scripts/smc-bench-host.sh" "$mode" "$@")"
        ;;
    stats)
        # per-barrier timestamps: builds with GGML_CPU_BARRIER_STATS=ON, built inside the job
        shift
        log "slurm job ${SLURM_JOB_ID:-none}, $(nproc) cpus usable: $(taskset -cp $$ | sed 's/.*: //')"
        use_deps_cmake
        setup_build "$base_stats" -DGGML_CPU_BARRIER_STATS=ON
        setup_build "$smc_stats" -DGGML_CPU_BARRIER_STATS=ON -DGGML_CPU_SMC_BARRIER=ON -DGGML_CPU_SMC_ASMJIT_ROOT="$asmjit"
        if [[ -z ${MODELS:-} ]]; then
            MODELS=$(ls -S -r "$ROOT"/models/*.gguf | head -1)
        fi
        out=$ROOT/results/$host-stats-$(date +%Y%m%dT%H%M%S)
        exec "$repo/scripts/smc-bench.sh" -B "$base_stats" -S "$smc_stats" -m "$MODELS" -o "$out" -k stats "$@"
        ;;
    run)
        shift
        log "slurm job ${SLURM_JOB_ID:-none}, $(nproc) cpus usable: $(taskset -cp $$ | sed 's/.*: //')"
        # bring both builds up to date with the checkout, inside the job (incremental)
        use_deps_cmake
        setup_build "$base"
        setup_build "$smc" -DGGML_CPU_SMC_BARRIER=ON -DGGML_CPU_SMC_ASMJIT_ROOT="$asmjit"
        if [[ -z ${MODELS:-} ]]; then
            MODELS=$(ls -S -r "$ROOT"/models/*.gguf | paste -sd, -)
        fi
        out=$ROOT/results/$host-$(date +%Y%m%dT%H%M%S)
        exec "$repo/scripts/smc-bench.sh" -B "$base" -S "$smc" -m "$MODELS" -o "$out" "$@"
        ;;
    *)
        sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
