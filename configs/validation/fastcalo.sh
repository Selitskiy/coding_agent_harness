#!/usr/bin/env bash
# Validate the two configured FastCalo GPU builds, independently of agent output.
set -euo pipefail

fail() {
    printf 'FastCalo validation failed: %s\n' "$*" >&2
    exit 1
}

cache_value() {
    local key=$1 cache=$2 line
    while IFS= read -r line; do
        case "$line" in
            "$key":*=*) printf '%s\n' "${line#*=}"; return 0 ;;
        esac
    done < "$cache"
    fail "missing $key in $cache"
}

require_tool() {
    [[ "$1" == /* && -f "$1" && -x "$1" ]] || fail "required tool is unavailable: $1"
}

project_dir=${FASTCALO_PROJECT_DIR:-$PWD}
if [[ -z ${FASTCALO_PROJECT_DIR:-} && -d "$project_dir/FCS-GPU-Cuda" ]]; then
    project_dir=$project_dir/FCS-GPU-Cuda
fi
[[ -d "$project_dir" ]] || fail "project directory is unavailable: $project_dir"
project_dir=$(cd -- "$project_dir" && pwd -P)
source_dir=$project_dir/FastCaloSimAnalyzer
[[ -f "$source_dir/CMakeLists.txt" ]] || fail "missing source CMakeLists.txt: $source_dir"

jobs=${FASTCALO_BUILD_JOBS:-4}
run_timeout=${FASTCALO_RUN_TIMEOUT_SECONDS:-300}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail "FASTCALO_BUILD_JOBS must be a positive integer"
[[ "$run_timeout" =~ ^[1-9][0-9]*$ ]] || fail "FASTCALO_RUN_TIMEOUT_SECONDS must be a positive integer"
timeout_command=$(command -v timeout) || fail "timeout is unavailable"
export FCS_DATAPATH=${FCS_DATAPATH:-${HOME:?}/FastCaloSimInputs}
[[ -d "$FCS_DATAPATH" ]] || fail "FCS_DATAPATH directory is unavailable: $FCS_DATAPATH"

runtime_logs=$(mktemp -d "${TMPDIR:-/tmp}/fastcalo-validation.XXXXXX")
trap 'rm -rf -- "$runtime_logs"' EXIT

run_mode() (
    # ROOT and each build's setup must not leak into the other backend.
    local mode=$1 gpu=$2 omp=$3
    local build_dir=$project_dir/build_$mode cache cmake cxx root_setup library_dir install_dir binary
    cache=$build_dir/CMakeCache.txt
    [[ -f "$cache" ]] || fail "configure build_$mode first; missing $cache"
    [[ $(cache_value CMAKE_HOME_DIRECTORY "$cache") == "$source_dir" ]] || fail "build_$mode uses a different source directory"
    cmake=$(cache_value CMAKE_COMMAND "$cache")
    cxx=$(cache_value CMAKE_CXX_COMPILER "$cache")
    require_tool "$cmake"
    require_tool "$cxx"
    require_tool "$(cache_value CMAKE_C_COMPILER "$cache")"
    require_tool "$(cache_value CMAKE_MAKE_PROGRAM "$cache")"
    if [[ "$mode" == cuda ]]; then
        require_tool "$(cache_value CMAKE_CUDA_COMPILER "$cache")"
    fi
    root_setup=$(cache_value ROOTSYS "$cache")/bin/thisroot.sh
    [[ -r "$root_setup" ]] || fail "ROOT setup is unavailable: $root_setup"
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
    unset OMP_TARGET_OFFLOAD
    # Third-party environment scripts may reference unset optional variables.
    set +u
    source "$root_setup"
    set -euo pipefail
    unset OMP_TARGET_OFFLOAD
    export LD_LIBRARY_PATH="$(dirname -- "$(dirname -- "$cxx")")/lib:${LD_LIBRARY_PATH:-}"
    # cmake_command supplies OpenBLAS through -L; reuse cached library paths
    # without executing its configure command or evaluating shell text.
    local -a compiler_flags
    local flag next_library=0
    read -r -a compiler_flags <<< "$(cache_value CMAKE_CXX_FLAGS "$cache")"
    for flag in "${compiler_flags[@]}"; do
        if [[ "$next_library" == 1 ]]; then
            export LD_LIBRARY_PATH="$flag:$LD_LIBRARY_PATH"
            next_library=0
        elif [[ "$flag" == -L ]]; then
            next_library=1
        elif [[ "$flag" == -L?* ]]; then
            export LD_LIBRARY_PATH="${flag#-L}:$LD_LIBRARY_PATH"
        fi
    done
    printf '\n=== FastCalo %s: configure and build ===\n' "$mode"
    "$cmake" -S "$source_dir" -B "$build_dir" "-DENABLE_GPU=$gpu" "-DENABLE_OMPGPU=$omp"
    [[ ${gpu^^} == "$(cache_value ENABLE_GPU "$cache" | tr '[:lower:]' '[:upper:]')" ]] || fail "build_$mode did not enable the requested GPU backend"
    [[ ${omp^^} == "$(cache_value ENABLE_OMPGPU "$cache" | tr '[:lower:]' '[:upper:]')" ]] || fail "build_$mode did not select the requested OpenMP backend"
    "$cmake" --build "$build_dir" --parallel "$jobs" --target runTFCSSimulation
    library_dir=$(cache_value CMAKE_LIBRARY_OUTPUT_DIRECTORY "$cache")
    [[ "$library_dir" == "$build_dir/"*/lib ]] || fail "unexpected build_$mode library output directory: $library_dir"
    install_dir=${library_dir%/lib}
    [[ -r "$install_dir/setup.sh" ]] || fail "build_$mode setup is unavailable: $install_dir/setup.sh"
    binary=$install_dir/bin/runTFCSSimulation
    require_tool "$binary"
    set +u
    source "$install_dir/setup.sh"
    set -euo pipefail
    cd -- "$build_dir"
    export LD_LIBRARY_PATH="$library_dir:${LD_LIBRARY_PATH:-}"
    if [[ "$mode" == omp ]]; then
        export OMP_TARGET_OFFLOAD=MANDATORY
    else
        unset OMP_TARGET_OFFLOAD
    fi
    printf '\n=== FastCalo %s: run one event ===\n' "$mode"
    # Check this process's output only; build logs or prior output cannot pass.
    local -a statuses
    set +e
    "$timeout_command" --foreground --kill-after=5s "$run_timeout" "$binary" \
        --nEvents 1 --seed 42 --debug 1 --pdgId 11 --energy 65536 --etaMin 0.2 \
        2>&1 | tee "$runtime_logs/$mode.log"
    statuses=("${PIPESTATUS[@]}")
    set -e
    [[ ${statuses[0]} == 0 ]] || fail "$mode simulation exited with status ${statuses[0]}"
    [[ ${statuses[1]} == 0 ]] || fail "could not capture $mode simulation output"
    grep -Fxq 'Test Complete' "$runtime_logs/$mode.log" || fail "$mode simulation did not print Test Complete"
)

run_mode cuda ON OFF
run_mode omp OFF ON
printf '\nFastCalo validation passed: CUDA and mandatory OpenMP simulations completed.\n'
