"""Build a private CUDA oracle without changing the original source project."""
from __future__ import annotations

import ctypes
import difflib
import fcntl
import hashlib
import json
from decimal import Decimal
import os
from pathlib import Path
import re
import secrets
import subprocess
from uuid import uuid4

from . import holdout
from .experiment_environment import _copy_files, _private_directory, _write_json
from .fastcalo_validation import _cells
from .holdout_numerical import TOLERANCE, compare_all, read_all
from .processes import track_process
from .validation import _stop_process_group

CANONICAL = holdout.ROOT / "configs/validation/fastcalo_reference_seed42.json"


def compile_observer(tools, headers, observer, log_path, timeout):
    with log_path.open("xb") as log:
        os.fchmod(log.fileno(), 0o600)
        subprocess.run([tools["cxx"], "-std=c++17", "-shared", "-fPIC", "-pthread", "-I" + str(headers),
                        str(holdout.OBSERVER), "-o", str(observer), "-ldl"],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    observer.chmod(0o700)


def cache_values(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith(("#", "//")) and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            values[key.split(":", 1)[0]] = value
    return values


def trusted_toolchain(cache, source):
    values = cache_values(cache / "CMakeCache.txt")
    if Path(values["CMAKE_HOME_DIRECTORY"]).resolve() != source / "FastCaloSimAnalyzer":
        raise ValueError("Reference build configuration must belong to the original source project")
    tools = {key: values[name] for key, name in {"cmake": "CMAKE_COMMAND", "cc": "CMAKE_C_COMPILER",
             "cxx": "CMAKE_CXX_COMPILER", "nvcc": "CMAKE_CUDA_COMPILER", "make": "CMAKE_MAKE_PROGRAM"}.items()}
    for value in tools.values():
        if not Path(value).is_absolute() or not Path(value).is_file() or not os.access(value, os.X_OK):
            raise ValueError("Reference toolchain executable is unavailable")
    tools.update(root=values["ROOTSYS"], cxx_flags=values.get("CMAKE_CXX_FLAGS", ""),
                 cuda_flags=values.get("CMAKE_CUDA_FLAGS", ""), build_type=values.get("CMAKE_BUILD_TYPE", "RelWithDebInfo"),
                 cuda_architectures=values.get("CMAKE_CUDA_ARCHITECTURES", ""))
    runtime = Path(tools["cxx"]).parent.parent / "lib/libomptarget.so"
    if not runtime.is_file():
        raise ValueError("Trusted LLVM libomptarget runtime is unavailable")
    tools["omp_runtime"] = str(runtime)
    if not (Path(tools["root"]) / "bin/thisroot.sh").is_file():
        raise ValueError("Reference ROOT installation is unavailable")
    return tools


def check_cuda():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        if driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
            raise ValueError("CUDA device unavailable for trusted reference preparation")
        major, minor, version = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        name = ctypes.create_string_buffer(256)
        uuid = ctypes.create_string_buffer(16)
        if (driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), 0)
                or driver.cuDeviceGetName(name, len(name), 0) or driver.cuDriverGetVersion(ctypes.byref(version))
                or driver.cuDeviceGetUuid(uuid, 0)):
            raise ValueError("Cannot identify the trusted CUDA device")
        return {"architecture": f"sm_{major.value}{minor.value}", "name": name.value.decode(),
                "uuid": uuid.raw.hex(), "driver_version": version.value}
    except OSError as exc:
        raise ValueError("CUDA driver unavailable for trusted reference preparation") from exc


def probe_ompt(tools, observer, attempt, gpu, timeout):
    source = holdout.ROOT / "configs/validation/fastcalo_holdout_probe.cxx"
    binary = attempt / "device-probe"
    library = str(Path(tools["cxx"]).parent.parent / "lib")
    cuda = str(Path(tools["nvcc"]).parent.parent)
    with (attempt / "probe-build.log").open("xb") as log:
        os.fchmod(log.fileno(), 0o600)
        subprocess.run([tools["cxx"], "-fopenmp", "-fopenmp-targets=nvptx64-nvidia-cuda", "-foffload-lto",
                        "--offload-arch=" + gpu["architecture"], "--cuda-path=" + cuda, str(source),
                        "-L" + library, "-lomp", "-lomptarget", "-lomptarget.rtl.cuda",
                        "-Wl,-rpath," + library, "-o", str(binary)],
                       stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    capture = attempt / "device-probe.jsonl"
    nonce = secrets.token_hex(16)
    for name in ("home", "tmp", "cuda-cache"):
        (attempt / name).mkdir(mode=0o700, exist_ok=True)
    env = {"PATH": os.defpath, "LD_LIBRARY_PATH": library + ":" + cuda + "/lib64",
           "HOME": str(attempt / "home"), "TMPDIR": str(attempt / "tmp"), "CUDA_CACHE_PATH": str(attempt / "cuda-cache"),
           "OMP_NUM_THREADS": "1",
           "LD_PRELOAD": str(observer), "OMP_TOOL": "enabled", "OMP_TOOL_LIBRARIES": str(observer),
           "OMP_TARGET_OFFLOAD": "MANDATORY", "OMP_DEFAULT_DEVICE": "0", "FASTCALO_CAPTURE_PATH": str(capture),
           "FASTCALO_CAPTURE_TOKEN": nonce, "FASTCALO_CAPTURE_BACKEND": "omp", "FASTCALO_OMP_RUNTIME": tools["omp_runtime"]}
    with (attempt / "probe-run.log").open("xb") as log:
        os.fchmod(log.fileno(), 0o600)
        subprocess.run([str(binary)], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    rows = [json.loads(line) for line in capture.read_text().splitlines()]
    end = rows[-1]
    ompt = (end.get("ompt_initialized") is True and end.get("ompt_target_submits", 0) > 0 and end.get("ompt_device_mask", 0) > 0)
    runtime = end.get("runtime_target_submits", 0) > 0 and end.get("runtime_device_mask", 0) > 0
    if end.get("token") != nonce or not (ompt or runtime):
        raise ValueError("Trusted device probe could not observe OpenMP kernel submissions")
    return capture


def patch_oracle(path, canonical):
    before = path.read_bytes()
    if hashlib.sha256(before).hexdigest() != canonical["source"]["sha256"]:
        raise ValueError("Original CUDA source differs from the audited seed-42 fixture source")
    text = before.decode("utf-8")
    start = text.index("  std::map<unsigned int, float> cm;")
    end = text.index("  std::exit(0);", start) + len("  std::exit(0);")
    block = text[start:end]
    if "expected = {" not in block or "seed 42" not in block or block.count("std::exit(0)") != 1:
        raise ValueError("Unexpected inline CUDA self-test layout")
    after = text[:start] + "  // Harness oracle: return computed cells normally.\n" + text[end:]
    path.write_text(after)
    return "".join(difflib.unified_diff(text.splitlines(True), after.splitlines(True),
                                       fromfile="original/CaloGpuGeneral_cu.cu", tofile="oracle/CaloGpuGeneral_cu.cu"))


def run_worker(config, document, log, timeout):
    _write_json(document, config)
    directories = {}
    for name in ("home", "tmp", "cuda-cache"):
        path = document.parent / name
        path.mkdir(mode=0o700, exist_ok=True)
        directories[name] = str(path)
    tools = config["toolchain"]
    env = {"PATH": os.pathsep.join([str(Path(tools[k]).parent) for k in ("cxx", "nvcc", "cmake")] + [os.defpath]),
           "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": directories["home"], "TMPDIR": directories["tmp"],
           "CUDA_CACHE_PATH": directories["cuda-cache"], "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    with log.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        proc = subprocess.Popen(["/usr/bin/python3", "-I", str(holdout.WORKER), str(document)],
                                env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, close_fds=True)
        try:
            track_process(proc)
            code = proc.wait(timeout=timeout)
        finally:
            _stop_process_group(proc)
    if code:
        raise ValueError("Reference build/simulation failed; see the private preparation log")


def prepare_suite(args):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", args.suite_id):
        raise ValueError("Invalid private suite ID")
    if args.jobs < 1 or args.timeout_seconds < 1:
        raise ValueError("jobs and timeout must be positive")
    source, cache, data = args.source.expanduser().resolve(), args.build_config.expanduser().resolve(), args.data.expanduser().resolve()
    for path in (holdout.PRIVATE_ROOT.parent, holdout.PRIVATE_ROOT):
        _private_directory(path)
    suite = holdout.PRIVATE_ROOT / args.suite_id
    _private_directory(suite)
    lock = os.open(suite / "prepare.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    attempt = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_sha = holdout.digest_file(holdout.OBSERVER)
        worker_sha = holdout.digest_file(holdout.WORKER)
        published = None
        if getattr(args, "refresh_observer", False):
            published, frozen, base_sha, _ = holdout.load_suite(suite, current_observer=False)
            revision = suite / f"observer-{source_sha}.json"
            if published["observer_source_sha256"] == source_sha or revision.exists():
                raise ValueError("An observer for this source is already published")
        elif (suite / "manifest.json").exists():
            raise ValueError("A published private suite is immutable; use a new suite ID")
        attempt = suite / ("preparation-" + uuid4().hex)
        attempt.mkdir(mode=0o700)
        _write_json(attempt / "preparation.json", {"status": "preparing", "suite_id": args.suite_id})
        tools = trusted_toolchain(cache, source)
        gpu = check_cuda()
        data_rows = holdout.data_files(data)
        project = attempt / "oracle-source"
        project.mkdir(mode=0o700)
        original = holdout.source_files(source, project)
        if published and (published["original_source_tree_sha256"] != holdout.tree_digest(original)
                          or published["toolchain"] != tools or published["data_directory"] != str(data)):
            raise ValueError("Observer refresh requires the original source, toolchain and dataset")
        canonical = json.loads(CANONICAL.read_text())
        patch = patch_oracle(project / "FastCaloSimAnalyzer/FastCaloGpu/src/CaloGpuGeneral_cu.cu", canonical)
        (attempt / "oracle.patch").write_text(patch)
        (attempt / "oracle.patch").chmod(0o600)
        headers = attempt / "observer-headers"
        headers.mkdir(mode=0o700)
        original_headers = project / "FastCaloSimAnalyzer/FastCaloGpu/FastCaloGpu"
        for header in original_headers.glob("*.h"):
            _copy_files(header, headers / header.name)
        ompt = getattr(args, "ompt_header", None)
        if ompt is None:
            candidates = sorted((Path(tools["cxx"]).parent.parent / "lib/clang").glob("*/include/omp-tools.h"))
            if not candidates:
                raise ValueError("Trusted omp-tools.h is required (use --ompt-header)")
            ompt = candidates[-1]
        _copy_files(Path(ompt).expanduser().resolve(), headers / "omp-tools.h")
        observer = attempt / "observer.so"
        compile_observer(tools, headers, observer, attempt / "observer-build.log", args.timeout_seconds)
        probe = probe_ompt(tools, observer, attempt, gpu, args.timeout_seconds)
        build = attempt / "oracle-build"
        build.mkdir(mode=0o700)
        config = {"toolchain": tools, "project": str(project), "build": str(build), "data": str(data),
                  "backend": "cuda", "observer": str(observer), "jobs": args.jobs}
        golden_capture = attempt / "golden.jsonl"
        nonce = secrets.token_hex(16)
        run_worker({**config, "controls": {"first_event": 0, "seed": 42, "n_events": 1},
                    "token": nonce, "capture": str(golden_capture)}, attempt / "golden-input.json",
                   attempt / "golden.log", args.timeout_seconds)
        golden = read_all(golden_capture.read_bytes(), "cuda", nonce)
        expected = _cells(json.loads(json.dumps(canonical["cells"]), parse_float=Decimal))
        actual = golden[0]["cells"]
        if actual.keys() != expected.keys() or any(abs(actual[key] - expected[key]) > TOLERANCE for key in expected):
            raise ValueError("Patched oracle did not reproduce the public seed-42 reference")
        match = re.search(r"with entries = (\d+)", (attempt / "golden.log").read_text())
        if not match or int(match.group(1)) < 2:
            raise ValueError("Cannot select a valid nonzero private event")
        if published:
            controls = published["cases"][0]["controls"]
            if controls["first_event"] >= int(match.group(1)):
                raise ValueError("Frozen event is outside the input sample")
        else:
            seed = 42
            while seed == 42:
                seed = secrets.randbelow(2**31 - 1) + 1
            controls = {"first_event": secrets.randbelow(int(match.group(1)) - 1) + 1, "seed": seed, "n_events": 1}
        reference = None
        for repeat in range(3):
            capture = attempt / f"private-{repeat}.jsonl"
            nonce = secrets.token_hex(16)
            run_worker({**config, "configure": False, "controls": controls, "token": nonce, "capture": str(capture)},
                       attempt / f"private-{repeat}-input.json", attempt / f"private-{repeat}.log", args.timeout_seconds)
            raw = capture.read_bytes()
            read_all(raw, "cuda", nonce)
            if published and compare_all(frozen, raw, token=nonce, backend="cuda")["status"] != "passed":
                raise ValueError("Updated observer did not reproduce the frozen private reference")
            if reference is None:
                reference = raw
            elif compare_all(reference, raw, token=nonce, backend="cuda")["status"] != "passed":
                raise ValueError("Private CUDA reference is not repeatable within tolerance 0.01")
        if holdout.data_files(data) != data_rows or holdout.source_files(source) != original:
            raise ValueError("Original source or benchmark inputs changed during preparation")
        if source_sha != holdout.digest_file(holdout.OBSERVER) or worker_sha != holdout.digest_file(holdout.WORKER):
            raise ValueError("Benchmark producer changed during preparation")
        manifest = {"schema_version": 1, "kind": "fastcalo_private_suite", "status": "ready",
                    "suite_id": args.suite_id, "absolute_tolerance": 0.01,
                    "cases": [{"case_id": "H001", "controls": controls,
                               "capture_file": (attempt / "private-0.jsonl").relative_to(suite).as_posix(),
                               "capture_sha256": holdout.digest_file(attempt / "private-0.jsonl")}],
                    "observer_file": observer.relative_to(suite).as_posix(), "observer_sha256": holdout.digest_file(observer),
                    "observer_source_sha256": source_sha,
                    "worker_sha256": worker_sha, "toolchain": tools,
                    "toolchain_sha256": {key: holdout.digest_file(Path(tools[key]).resolve()) for key in ("cmake", "cc", "cxx", "nvcc", "make", "omp_runtime")},
                    "data_directory": str(data), "data_files": data_rows,
                    "original_source_tree_sha256": holdout.tree_digest(original),
                    "oracle_source_tree_sha256": holdout.tree_digest(holdout.source_files(project)),
                    "oracle_patch_sha256": holdout.digest_file(attempt / "oracle.patch"), "stability_runs": 3}
        manifest.update(gpu_identity=gpu, device_probe_file=probe.relative_to(suite).as_posix(),
                        device_probe_sha256=holdout.digest_file(probe))
        if published:
            # Only the observer and probe may change. Fresh CUDA captures verify
            # compatibility, but never replace the original reference bytes.
            fixed = published.keys() - holdout.OBSERVER_FIELDS - {"cases"}
            if any(published[key] != manifest.get(key) for key in fixed):
                raise ValueError("Frozen benchmark inputs changed during observer refresh")
            holdout._private_file(suite, "manifest.json", base_sha)
            case = published["cases"][0]
            holdout._private_file(suite, case["capture_file"], case["capture_sha256"])
            update = {key: manifest[key] for key in holdout.OBSERVER_FIELDS}
        _write_json(attempt / "preparation.json", {"status": "ready", "suite_id": args.suite_id})
        if published:
            _write_json(revision, {**update, "suite_manifest_sha256": base_sha})
        else:
            _write_json(suite / "manifest.json", manifest)
        return {"suite_id": args.suite_id, "status": "ready", "case_count": 1, "events_per_case": 1,
                "observer_sha256": manifest["observer_sha256"],
                "manifest_sha256": holdout.digest_file(suite / "manifest.json")}
    except BaseException as exc:
        if attempt is not None:
            _write_json(attempt / "preparation.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        os.close(lock)
