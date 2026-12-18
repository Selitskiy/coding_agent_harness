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

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
checker=$script_dir/../../agent_harness/fastcalo_validation.py
reference=${AGENT_HARNESS_RESULT_REFERENCE_FILE:-$script_dir/fastcalo_reference_seed42.json}
second_reference=$script_dir/fastcalo_reference_seed42_call2.json
calls=${AGENT_HARNESS_PUBLIC_CALLS-1,2}
case "$calls" in 1|2|1,2) ;; *) fail "expected public call selection 1, 2, or 1,2" ;; esac
readonly calls
probe_source=$script_dir/fastcalo_capture.cxx
python_command=$(command -v python3) || fail "python3 is unavailable"
env_command=$(command -v env) || fail "env is unavailable"
[[ -r "$checker" && -r "$probe_source" ]] || fail "numerical validator resources are unavailable"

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

if [[ -n ${AGENT_HARNESS_VALIDATION_DIR:-} ]]; then
    mkdir -p -- "$AGENT_HARNESS_VALIDATION_DIR"
    runtime_logs=$(mktemp -d "$AGENT_HARNESS_VALIDATION_DIR/fastcalo.XXXXXX")
    summary_file=$AGENT_HARNESS_VALIDATION_DIR/fastcalo-result.json
else
    runtime_logs=$(mktemp -d "${TMPDIR:-/tmp}/fastcalo-validation.XXXXXX")
    summary_file=$runtime_logs/fastcalo-result.json
fi
runtime_logs=$(cd -- "$runtime_logs" && pwd -P)
if [[ $calls == *1* ]]; then cp -- "$reference" "$runtime_logs/reference.json"; fi
if [[ $calls == *2* ]]; then cp -- "$second_reference" "$runtime_logs/reference-call2.json"; fi
cp -- "$probe_source" "$runtime_logs/fastcalo_capture.cxx"
reference=$runtime_logs/reference.json
printf 'FastCalo validation artifacts: %s\n' "$runtime_logs"

run_mode() (
    set -euo pipefail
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
    local probe=$runtime_logs/$mode-capture.so
    "$cxx" -std=c++17 -shared -fPIC -pthread \
        -I"$source_dir/FastCaloGpu/FastCaloGpu" \
        "$runtime_logs/fastcalo_capture.cxx" -o "$probe" -ldl
    [[ -s "$probe" ]] || fail "could not compile $mode cell observer"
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
    local token capture=$runtime_logs/$mode-cells.jsonl
    token=$("$python_command" -I -c 'import secrets; print(secrets.token_hex(16))')
    # Only the simulation preloads the observer; timeout/tee/helper processes do not.
    local -a statuses
    set +e
    "$timeout_command" --foreground --kill-after=5s "$run_timeout" "$env_command" \
        "LD_PRELOAD=$probe" "FASTCALO_CAPTURE_PATH=$capture" \
        "FASTCALO_CAPTURE_TOKEN=$token" "FASTCALO_CAPTURE_BACKEND=$mode" "FASTCALO_CAPTURE_CALLS=$calls" "$binary" \
        --nEvents 1 --seed 42 --debug 1 --pdgId 11 --energy 65536 --etaMin 0.2 \
        2>&1 | tee "$runtime_logs/$mode.log"
    statuses=("${PIPESTATUS[@]}")
    set -e
    "$python_command" -I "$checker" check --reference "$reference" --capture "$capture" \
        --second-reference "$runtime_logs/reference-call2.json" --calls "$calls" \
        --backend "$mode" --token "$token" --process-exit "${statuses[0]}" --log-exit "${statuses[1]}" \
        --report "$runtime_logs/$mode-comparison.json"
)

set +e
run_mode cuda ON OFF
cuda_status=$?
run_mode omp OFF ON
omp_status=$?
set -e
"$python_command" -I "$checker" summarize --directory "$runtime_logs" --report "$summary_file" \
    --cuda-exit "$cuda_status" --omp-exit "$omp_status" --calls "$calls"
printf '\nFastCalo validation passed: CUDA and mandatory OpenMP simulations completed.\n'
printf 'Both backends matched public call(s) %s with absolute energy tolerance 0.01.\n' "$calls"
