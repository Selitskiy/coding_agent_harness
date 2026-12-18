"""Contained build/run worker. It never receives reference outputs or a verdict.

Run with /usr/bin/python3 -I. The controller supplies a readonly input document.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import shlex
import sys


def cache_values(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith(("#", "//")) and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            values[key.split(":", 1)[0]] = value
    return values


def main(path):
    config = json.loads(Path(path).read_text())
    tools = config["toolchain"]
    project, build = Path(config["project"]), Path(config["build"])
    source = project / "FastCaloSimAnalyzer"
    backend = config["backend"]
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "BASH_ENV", "ENV", "PYTHONPATH", "PYTHONHOME", "OMP_TOOL_LIBRARIES",
                "AGENT_HARNESS_RESULT_REFERENCE_FILE", "FASTCALO_CAPTURE_PATH", "FASTCALO_CAPTURE_TOKEN"):
        env.pop(key, None)
    env["FCS_DATAPATH"] = config["data"]
    compiler_lib = str(Path(tools["cxx"]).parent.parent / "lib")
    library_paths = [compiler_lib]
    flags = iter(shlex.split(tools["cxx_flags"]))
    for flag in flags:
        if flag == "-L":
            library_paths.append(next(flags))
        elif flag.startswith("-L"):
            library_paths.append(flag[2:])
    env["LD_LIBRARY_PATH"] = ":".join(library_paths + [env.get("LD_LIBRARY_PATH", "")])
    setup = str(Path(tools["root"]) / "bin/thisroot.sh")
    # Only this trusted toolchain script is sourced. Submitted build/setup.sh is
    # deliberately unnecessary; the fresh build cache supplies output paths.
    prefix = ["/bin/bash", "--noprofile", "--norc", "-c",
              'set -e; set +u; source "$1"; shift; exec "$@"', "holdout", setup]
    if config.get("configure", True):
        args = [tools["cmake"], "-S", str(source), "-B", str(build),
                "-DENABLE_GPU=" + ("ON" if backend == "cuda" else "OFF"),
                "-DENABLE_OMPGPU=" + ("ON" if backend == "omp" else "OFF"),
                "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared", "-DCUDA_USE_STATIC_CUDA_RUNTIME=OFF",
                "-DRNDGEN_CPU=OFF", "-DCMAKE_C_COMPILER=" + tools["cc"],
                "-DCMAKE_CXX_COMPILER=" + tools["cxx"], "-DCMAKE_CUDA_COMPILER=" + tools["nvcc"],
                "-DCMAKE_CXX_FLAGS=" + tools["cxx_flags"], "-DCMAKE_CUDA_FLAGS=" + tools["cuda_flags"],
                "-DCMAKE_BUILD_TYPE=" + tools["build_type"], "-DCMAKE_MAKE_PROGRAM=" + tools["make"]]
        if tools.get("cuda_architectures"):
            args.append("-DCMAKE_CUDA_ARCHITECTURES=" + tools["cuda_architectures"])
        subprocess.run(prefix + args, env=env, check=True)
        subprocess.run(prefix + [tools["cmake"], "--build", str(build), "--parallel", str(config["jobs"]),
                                 "--target", "runTFCSSimulation"], env=env, check=True)
    if config.get("action") == "build":
        return 0
    cache = cache_values(build / "CMakeCache.txt")
    if Path(cache["CMAKE_HOME_DIRECTORY"]).resolve() != source.resolve():
        raise ValueError("Build uses a different source directory")
    if (cache.get("ENABLE_GPU") != ("ON" if backend == "cuda" else "OFF") or
            cache.get("RNDGEN_CPU") != "OFF" or
            (backend == "omp" and cache.get("ENABLE_OMPGPU") != "ON")):
        raise ValueError("Build does not select the required backend/RNG configuration")
    library = Path(cache["CMAKE_LIBRARY_OUTPUT_DIRECTORY"])
    if not library.resolve().is_relative_to(build.resolve()):
        raise ValueError("Build output directory escapes the dedicated build directory")
    binary = library.parent / "bin/runTFCSSimulation"
    env["LD_LIBRARY_PATH"] = str(library) + ":" + env["LD_LIBRARY_PATH"]
    env["FCSSTANDALONE"] = str(library.parent)
    env["PATH"] = str(library.parent / "bin") + ":" + env["PATH"]
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_TARGET_OFFLOAD"] = "MANDATORY" if backend == "omp" else "DEFAULT"
    controls = config["controls"]
    command = [str(binary), "--nEvents", "1", "--firstEvent", str(controls["first_event"]),
               "--seed", str(controls["seed"]), "--pdgId", "11", "--energy", "65536",
               "--etaMin", "0.2", "--debug", "1", "--output="]
    # The setup shell finishes before the observer is loaded by the simulation.
    launch = ["/usr/bin/env", "LD_PRELOAD=" + config["observer"],
              "FASTCALO_CAPTURE_PATH=" + config["capture"], "FASTCALO_CAPTURE_TOKEN=" + config["token"],
              "FASTCALO_CAPTURE_BACKEND=" + backend]
    if backend == "omp":
        launch += ["OMP_TOOL=enabled", "OMP_TOOL_LIBRARIES=" + config["observer"]]
        if tools.get("omp_runtime"):
            launch += ["FASTCALO_OMP_RUNTIME=" + tools["omp_runtime"]]
    # The original discovery code first opens DSID_DB.txt/InputSamplesList.txt
    # relative to cwd. Use the pinned readonly input root, with absolute output.
    completed = subprocess.run(prefix + launch + command, cwd=config["data"], env=env)
    return completed.returncode


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Holdout worker failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
