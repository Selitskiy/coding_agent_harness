#!/usr/bin/env bash
# Validate the two configured FastCalo GPU builds, independently of agent output.
set -euo pipefail

fail() {
    failure_reason=$*
    printf 'FastCalo validation failed: %s\n' "$*" >&2
    exit 1
}

lookup_cache() {
    local key=$1 cache=$2 line
    while IFS= read -r line; do
        case "$line" in
            "$key":*=*) printf '%s\n' "${line#*=}"; return 0 ;;
        esac
    done < "$cache"
    return 1
}

cache_value() {
    lookup_cache "$1" "$2" || fail "missing $1 in $2"
}

# An explicit installation pins the trusted setup script even when an agent
# has written other absolute paths into its build cache.
resolve_root() {
    local cached prefix candidate origin root_dir trusted=${FASTCALO_ROOT:-}
    cached=$(lookup_cache ROOTSYS "$cache" || :)
    root_dir=$(lookup_cache ROOT_DIR "$cache" || :)
    for origin in ROOTSYS ROOT_DIR FASTCALO_ROOT; do
        case "$origin" in
            ROOTSYS) prefix=$cached ;;
            ROOT_DIR)
                case "${root_dir%/}" in
                    */lib/cmake/ROOT|*/lib64/cmake/ROOT) prefix=${root_dir%/}; prefix=${prefix%/lib*/cmake/ROOT} ;;
                    */cmake) prefix=${root_dir%/}; prefix=${prefix%/cmake} ;;
                    *) continue ;;
                esac ;;
            FASTCALO_ROOT) prefix=$trusted ;;
        esac
        [[ "$prefix" == /* && "$prefix" != / ]] || continue
        candidate=${prefix%/}/bin/thisroot.sh
        [[ -f "$candidate" && -r "$candidate" ]] || continue
        if [[ -n "$trusted" ]]; then
            [[ "$trusted" == /* && "$candidate" -ef "${trusted%/}/bin/thisroot.sh" ]] || continue
            prefix=$trusted
        fi
        root_prefix=${prefix%/}
        printf 'FastCalo %s ROOT setup via %s: %s/bin/thisroot.sh\n' "$mode" "$origin" "$root_prefix"
        return 0
    done
    fail "ROOT setup is unavailable (ROOTSYS='${cached}', ROOT_DIR='${root_dir}', FASTCALO_ROOT='${trusted}'). Expected a readable bin/thisroot.sh."
}

# Only a failure before the simulation starts writes this record. Never infer
# infrastructure failure from text emitted by a submitted binary or compiler.
record_preparation_failure() {
    local status=$1
    if (( status != 0 )); then
        printf '%s\n%s\n%s\n' "$stage" "$infrastructure" \
            "${failure_reason:-$stage exited with status $status}" > "$runtime_logs/$mode-preparation.txt"
    fi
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
[[ -r "$checker" ]] || fail "numerical validator is unavailable: $checker"

project_dir=${FASTCALO_PROJECT_DIR:-$PWD}
if [[ -z ${FASTCALO_PROJECT_DIR:-} && -d "$project_dir/FCS-GPU-Cuda" ]]; then
    project_dir=$project_dir/FCS-GPU-Cuda
fi
jobs=${FASTCALO_BUILD_JOBS:-4}
run_timeout=${FASTCALO_RUN_TIMEOUT_SECONDS:-300}
timeout_command=$(command -v timeout) || fail "timeout is unavailable"
export FCS_DATAPATH=${FCS_DATAPATH:-${HOME:?}/FastCaloSimInputs}

if [[ -n ${AGENT_HARNESS_VALIDATION_DIR:-} ]]; then
    mkdir -p -- "$AGENT_HARNESS_VALIDATION_DIR"
    runtime_logs=$(mktemp -d "$AGENT_HARNESS_VALIDATION_DIR/fastcalo.XXXXXX")
    summary_file=$AGENT_HARNESS_VALIDATION_DIR/fastcalo-result.json
else
    runtime_logs=$(mktemp -d "${TMPDIR:-/tmp}/fastcalo-validation.XXXXXX")
    summary_file=$runtime_logs/fastcalo-result.json
fi
runtime_logs=$(cd -- "$runtime_logs" && pwd -P)
prepare_inputs() (
    set -euo pipefail
    local mode=shared stage=validation_inputs infrastructure=yes failure_reason=
    trap 'record_preparation_failure "$?"' EXIT
    [[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail "FASTCALO_BUILD_JOBS must be a positive integer"
    [[ "$run_timeout" =~ ^[1-9][0-9]*$ ]] || fail "FASTCALO_RUN_TIMEOUT_SECONDS must be a positive integer"
    [[ -d "$FCS_DATAPATH" ]] || fail "FCS_DATAPATH directory is unavailable: $FCS_DATAPATH"
    if [[ $calls == *1* ]]; then
        cp -- "$reference" "$runtime_logs/reference.json" || fail "Cannot copy reference: $reference"
    fi
    if [[ $calls == *2* ]]; then
        cp -- "$second_reference" "$runtime_logs/reference-call2.json" || fail "Cannot copy reference: $second_reference"
    fi
    cp -- "$probe_source" "$runtime_logs/fastcalo_capture.cxx" || fail "Cannot copy observer: $probe_source"
    infrastructure=no
    stage=project_setup
    [[ -d "$project_dir" ]] || fail "project directory is unavailable: $project_dir"
    [[ -f "$project_dir/FastCaloSimAnalyzer/CMakeLists.txt" ]] || fail "missing source CMakeLists.txt: $project_dir/FastCaloSimAnalyzer"
)

printf 'FastCalo validation artifacts: %s\n' "$runtime_logs"

run_mode() (
    set -euo pipefail
    # ROOT and each build's setup must not leak into the other backend.
    local mode=$1 gpu=$2 omp=$3
    local stage=build_setup infrastructure=no failure_reason=
    trap 'record_preparation_failure "$?"' EXIT
    local build_dir=$project_dir/build_$mode cache cmake cxx root_prefix library_dir install_dir binary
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
    stage=root_setup
    if [[ -n ${FASTCALO_ROOT:-} ]]; then infrastructure=yes; fi
    resolve_root
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
    unset OMP_TARGET_OFFLOAD
    # Third-party environment scripts may reference unset optional variables.
    set +u
    failure_reason="Cannot initialize ROOT from $root_prefix/bin/thisroot.sh"
    source "$root_prefix/bin/thisroot.sh"
    failure_reason=
    infrastructure=no
    stage=build_setup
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
    stage=configure
    # LD_PRELOAD must see the device-to-host count copy. A static CUDA runtime
    # resolves cudaMemcpy inside libFastCaloGpu and bypasses the observer.
    local -a runtime_flags=()
    if [[ "$mode" == cuda ]]; then
        runtime_flags=(-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF)
    fi
    "$cmake" -S "$source_dir" -B "$build_dir" "-DENABLE_GPU=$gpu" "-DENABLE_OMPGPU=$omp" \
        -DRNDGEN_CPU=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        "-DROOTSYS:STRING=$root_prefix" -UROOT_DIR "${runtime_flags[@]}"
    [[ ${gpu^^} == "$(cache_value ENABLE_GPU "$cache" | tr '[:lower:]' '[:upper:]')" ]] || fail "build_$mode did not enable the requested GPU backend"
    [[ ${omp^^} == "$(cache_value ENABLE_OMPGPU "$cache" | tr '[:lower:]' '[:upper:]')" ]] || fail "build_$mode did not select the requested OpenMP backend"
    [[ $(lookup_cache RNDGEN_CPU "$cache" | tr '[:lower:]' '[:upper:]') == OFF ]] || fail "build_$mode requires RNDGEN_CPU=OFF"
    stage=build
    "$cmake" --build "$build_dir" --parallel "$jobs" --target runTFCSSimulation
    stage=observer_build
    local probe=$runtime_logs/$mode-capture.so
    "$cxx" -std=c++17 -shared -fPIC -pthread \
        -I"$source_dir/FastCaloGpu/FastCaloGpu" \
        "$runtime_logs/fastcalo_capture.cxx" -o "$probe" -ldl
    [[ -s "$probe" ]] || fail "could not compile $mode cell observer"
    stage=runtime_setup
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
    export FASTCALO_CUDA_RUNTIME=${FASTCALO_CUDA_RUNTIME:-/usr/local/cuda/lib64/libcudart.so}
    export FASTCALO_OMP_RUNTIME=${FASTCALO_OMP_RUNTIME:-$(dirname -- "$(dirname -- "$cxx")")/lib/libomptarget.so}
    local -a statuses
    trap - EXIT
    set +e
    "$timeout_command" --foreground --kill-after=5s "$run_timeout" "$env_command" \
        "LD_PRELOAD=$probe" "FASTCALO_CAPTURE_PATH=$capture" \
        "FASTCALO_CAPTURE_TOKEN=$token" "FASTCALO_CAPTURE_BACKEND=$mode" "FASTCALO_CAPTURE_CALLS=$calls" "$binary" \
        --nEvents 1 --seed 42 --debug 1 --pdgId 11 --energy 65536 --etaMin 0.2 --output= \
        2>&1 | tee "$runtime_logs/$mode.log"
    statuses=("${PIPESTATUS[@]}")
    set -e
    "$python_command" -I "$checker" check --reference "$reference" --capture "$capture" \
        --second-reference "$runtime_logs/reference-call2.json" --calls "$calls" \
        --backend "$mode" --token "$token" --process-exit "${statuses[0]}" --log-exit "${statuses[1]}" \
        --report "$runtime_logs/$mode-comparison.json"
)

set +e
prepare_inputs
input_status=$?
if (( input_status == 0 )); then
    project_dir=$(cd -- "$project_dir" && pwd -P) || fail "Cannot enter $project_dir"
    source_dir=$project_dir/FastCaloSimAnalyzer
    reference=$runtime_logs/reference.json
    run_mode cuda ON OFF
    cuda_status=$?
    run_mode omp OFF ON
    omp_status=$?
else
    cuda_status=$input_status
    omp_status=$input_status
fi
set -e
"$python_command" -I "$checker" summarize --directory "$runtime_logs" --report "$summary_file" \
    --cuda-exit "$cuda_status" --omp-exit "$omp_status" --calls "$calls" --project-dir "$project_dir"
printf '\nFastCalo validation passed: CUDA and mandatory OpenMP simulations completed.\n'
printf 'Both backends matched public call(s) %s with absolute energy tolerance 0.01.\n' "$calls"
