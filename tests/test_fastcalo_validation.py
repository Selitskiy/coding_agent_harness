import json
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_harness.cli import render_result
from agent_harness.fidelity import attach_fidelity
from agent_harness.validation import resolve_validation, run_validation


VALIDATOR = Path(__file__).resolve().parents[1] / "configs/validation/fastcalo.sh"
REFERENCE = VALIDATOR.with_name("fastcalo_reference_seed42.json")


@unittest.skipUnless(shutil.which("g++"), "requires a host C++ compiler for a stub shared library")
class FastCaloValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = tempfile.TemporaryDirectory(prefix="fastcalo-stub-")
        cls.addClassCleanup(cls.native.cleanup)
        cls.stub = Path(cls.native.name) / "stub.so"
        subprocess.run([shutil.which("g++"), "-x", "c++", "-shared", "-fPIC", "-o", str(cls.stub), "-"],
                       input="extern \"C\" void stub() {}", text=True, check=True, capture_output=True)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="fastcalo-validator-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "FCS-GPU-Cuda"
        self.source = self.project / "FastCaloSimAnalyzer"
        self.source.mkdir(parents=True)
        (self.source / "CMakeLists.txt").write_text("# synthetic project\n")
        self.record = self.root / "invocations.jsonl"
        self.tools = self.root / "tool chain/bin"
        self.tools.mkdir(parents=True)
        self.root_setup = self.root / "ROOT/bin/thisroot.sh"
        self.root_setup.parent.mkdir(parents=True)
        self.root_setup.write_text("export VALIDATOR_ROOT_READY=1\n")
        self.data = self.root / "input data"
        self.data.mkdir()
        self.cmake = self.tools / "cmake"
        self.executable(self.cmake, """import json, os, pathlib, sys
args = sys.argv[1:]
build = pathlib.Path(args[1] if args[0] == '--build' else args[args.index('-B') + 1])
mode = build.name.removeprefix('build_')
event = 'build' if args[0] == '--build' else 'configure'
with open(os.environ['VALIDATOR_RECORD'], 'a') as stream:
    stream.write(json.dumps(dict(event=event, mode=mode, argv=args,
                                offload=os.environ.get('OMP_TARGET_OFFLOAD'))) + '\\n')
assert os.environ.get('VALIDATOR_ROOT_READY') == '1'
if event == 'configure':
    cache = build / 'CMakeCache.txt'
    contents = cache.read_text()
    for name in ('ENABLE_GPU', 'ENABLE_OMPGPU', 'RNDGEN_CPU'):
        value = next(arg.split('=', 1)[1] for arg in args if arg.startswith('-D' + name + '='))
        if name == 'RNDGEN_CPU' and os.environ.get('VALIDATOR_CPU_RNG') == mode:
            value = 'ON'
        contents = '\\n'.join(line for line in contents.splitlines() if not line.startswith(name + ':'))
        contents += '\\n' + name + ':BOOL=' + value + '\\n'
    cache.write_text(contents)
elif os.environ.get('VALIDATOR_FAIL_BUILD') == mode:
    sys.exit(13)
# A build log marker must never substitute for a runtime marker.
print('Test Complete (build output only)')
""")
        for tool in ("cc", "nvcc", "make"):
            self.executable(self.tools / tool, "import sys\nsys.exit(0)\n")
        self.executable(self.tools / "cxx", """import os, shutil, sys
shutil.copyfile(os.environ['VALIDATOR_STUB_SO'], sys.argv[sys.argv.index('-o') + 1])
""")
        for mode in ("cuda", "omp"):
            build = self.project / f"build_{mode}"
            prefix = build / "x86_64-ubuntu2204-clang181-opt"
            (prefix / "lib").mkdir(parents=True)
            (prefix / "bin").mkdir()
            (prefix / "setup.sh").write_text(
                f"export VALIDATOR_SETUP_MODE={mode}\n"
                + ("export VALIDATOR_CUDA_ONLY=1\n" if mode == "cuda" else "")
            )
            self.executable(prefix / "bin/runTFCSSimulation", """import json, os, pathlib, sys, time
mode = pathlib.Path(__file__).parents[2].name.removeprefix('build_')
assert os.environ.get('VALIDATOR_SETUP_MODE') == mode
assert os.environ['LD_LIBRARY_PATH'].split(':')[0] == str(pathlib.Path(__file__).parents[1] / 'lib')
with open(os.environ['VALIDATOR_RECORD'], 'a') as stream:
    stream.write(json.dumps(dict(event='run', mode=mode, argv=sys.argv[1:], cwd=os.getcwd(),
                                offload=os.environ.get('OMP_TARGET_OFFLOAD'),
                                cuda_only=os.environ.get('VALIDATOR_CUDA_ONLY'),
                                library_path=os.environ.get('LD_LIBRARY_PATH'))) + '\\n')
print('diagnostic-' + mode, file=sys.stderr)
if os.environ.get('VALIDATOR_NO_CELLS') != mode:
    cells = json.loads(pathlib.Path(os.environ['VALIDATOR_REFERENCE']).read_text())['cells']
    if os.environ.get('VALIDATOR_BAD_ENERGY') == mode:
        cells[0]['energy'] += 1
    if os.environ.get('VALIDATOR_SEVEN_CELLS') == mode:
        cells = cells[:7]
    token = os.environ['FASTCALO_CAPTURE_TOKEN']
    calls = os.environ['FASTCALO_CAPTURE_CALLS'].split(',')
    records = [dict(type='capture_start', schema_version=2 if '2' in calls else 1,
                    backend=mode, token=token, pid=os.getpid())]
    if '1' in calls:
        records.append(dict(type='cells', call_index=0, calo_sample=1, pdg_id=11, nhits=1220, count=len(cells), cells=cells,
                            device_copy=True, target_submits=2, target_devices=[0],
                            offload_evidence='cuda-launch-kernel' if mode=='cuda' else 'llvm-target-kernel-v18' ))
    if '2' in calls and os.environ.get('VALIDATOR_MISSING_SECOND') != mode:
        second = pathlib.Path(os.environ['VALIDATOR_REFERENCE']).with_name('fastcalo_reference_seed42_call2.json')
        cells = json.loads(second.read_text())['cells']
        if os.environ.get('VALIDATOR_BAD_SECOND') == mode:
            cells[0]['energy'] += 1
        records.append(dict(type='cells', call_index=1, calo_sample=2, pdg_id=11, nhits=4944, count=len(cells), cells=cells,
                            device_copy=True, target_submits=2, target_devices=[0],
                            offload_evidence='cuda-launch-kernel' if mode=='cuda' else 'llvm-target-kernel-v18' ))
    records.append(dict(type='capture_end', token=token, calls=2, returned_calls=2))
    if os.environ.get('VALIDATOR_NO_FOOTER') == mode:
        records.pop()
    pathlib.Path(os.environ['FASTCALO_CAPTURE_PATH']).write_text(''.join(json.dumps(r) + '\\n' for r in records))
if os.environ.get('VALIDATOR_MISLEADING_MARKER') == mode:
    print('Test Complete was not reached')
elif os.environ.get('VALIDATOR_NO_MARKER') != mode:
    print('Test Complete')
if os.environ.get('VALIDATOR_FAIL_RUN') == mode:
    sys.exit(9)
if os.environ.get('VALIDATOR_SLEEP') == mode:
    time.sleep(3)
""")
            values = {"CMAKE_COMMAND": self.cmake, "CMAKE_C_COMPILER": self.tools / "cc",
                      "CMAKE_CXX_COMPILER": self.tools / "cxx", "CMAKE_CUDA_COMPILER": self.tools / "nvcc",
                      "CMAKE_MAKE_PROGRAM": self.tools / "make", "CMAKE_HOME_DIRECTORY": self.source,
                      "CMAKE_LIBRARY_OUTPUT_DIRECTORY": prefix / "lib", "CMAKE_CXX_FLAGS": "",
                      "ROOTSYS": self.root_setup.parent.parent,
                      "ENABLE_GPU": "OFF", "ENABLE_OMPGPU": "OFF"}
            (build / "CMakeCache.txt").write_text(
                "".join(f"{key}:STRING={value}\n" for key, value in values.items())
            )

    def executable(self, path, source):
        path.write_text(f"#!{sys.executable}\n" + source, encoding="utf-8")
        path.chmod(0o755)

    def validate(self, **overrides):
        environment = os.environ.copy()
        for name in ("FASTCALO_PROJECT_DIR", "FASTCALO_ROOT", "FASTCALO_RUN_TIMEOUT_SECONDS", "VALIDATOR_FAIL_BUILD",
                     "VALIDATOR_FAIL_RUN", "VALIDATOR_NO_MARKER", "VALIDATOR_MISLEADING_MARKER", "VALIDATOR_SLEEP",
                     "VALIDATOR_NO_CELLS", "VALIDATOR_BAD_ENERGY", "VALIDATOR_SEVEN_CELLS", "VALIDATOR_NO_FOOTER"):
            environment.pop(name, None)
        environment.update(FCS_DATAPATH=str(self.data), VALIDATOR_RECORD=str(self.record),
                           FASTCALO_BUILD_JOBS="2", OMP_TARGET_OFFLOAD="DISABLED",
                           VALIDATOR_REFERENCE=str(REFERENCE), VALIDATOR_STUB_SO=str(self.stub),
                           AGENT_HARNESS_VALIDATION_DIR=str(self.root / "validation"), **overrides)
        return subprocess.run(["/bin/bash", str(VALIDATOR)], cwd=self.root, env=environment,
                              capture_output=True, text=True, timeout=10)

    def events(self):
        return [json.loads(line) for line in self.record.read_text().splitlines()] if self.record.exists() else []

    def set_cuda_root(self, *entries):
        cache = self.project / "build_cuda/CMakeCache.txt"
        lines = [line for line in cache.read_text().splitlines() if not line.startswith(("ROOTSYS:", "ROOT_DIR:"))]
        cache.write_text("\n".join([*lines, *entries]) + "\n")

    def managed_validation(self, **overrides):
        env = dict(FCS_DATAPATH=str(self.data), VALIDATOR_RECORD=str(self.record),
                   VALIDATOR_REFERENCE=str(REFERENCE), VALIDATOR_STUB_SO=str(self.stub), FASTCALO_ROOT="")
        env.update(overrides)
        spec = resolve_validation({"validation": {"command": ["/bin/bash", str(VALIDATOR)],
                                                  "env": env}}, self.root, self.root)
        result = run_validation(spec, self.root)
        self.assertEqual(json.loads((self.root / "validation/metadata.json").read_text()), result)
        return result

    def test_root_dir_recovers_empty_missing_and_stale_rootsys(self):
        root = self.root_setup.parent.parent
        for entries, layout in ((["ROOTSYS:STRING="], "cmake"), ([], "lib/cmake/ROOT"),
                                (["ROOTSYS:STRING=/nonexistent"], "lib64/cmake/ROOT")):
            with self.subTest(layout=layout):
                self.set_cuda_root(*entries, f"ROOT_DIR:PATH={root}/{layout}/")
                result = self.validate(FASTCALO_ROOT=str(root))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("cuda ROOT setup via ROOT_DIR", result.stdout)
                self.assertIn(f"-DROOTSYS:STRING={root}", self.events()[-6]["argv"])
                self.assertIn("omp ROOT setup via ROOTSYS", result.stdout)

    def test_configured_root_pins_the_setup_script_and_handles_absent_cache_keys(self):
        other = self.root / "untrusted"
        (other / "bin").mkdir(parents=True)
        (other / "bin/thisroot.sh").write_text("exit 99\n")
        for entries in ([], [f"ROOTSYS:STRING={other}", f"ROOT_DIR:PATH={other}/cmake"]):
            self.set_cuda_root(*entries)
            result = self.validate(FASTCALO_ROOT=str(self.root_setup.parent.parent))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("cuda ROOT setup via FASTCALO_ROOT", result.stdout)

    def test_unresolved_cache_is_retryable_and_keeps_other_backend_measurements(self):
        self.set_cuda_root("ROOTSYS:STRING=", "ROOT_DIR:PATH=relative/cmake")
        validation = self.managed_validation()
        self.assertEqual(validation["status"], "failed")
        self.assertFalse(validation["infrastructure_failure"])
        self.assertIn("ROOT setup is unavailable", validation["error"])
        result = dict(validation=validation, status="validation_failed", exit_code=0, duration_seconds=1,
                      task_status="failed", run_dir=str(self.root))
        attach_fidelity(result, [1, 2], [])
        text = render_result("fixture", result)
        self.assertIn("Validation error: CUDA root setup", text)
        self.assertIn("ROOT setup is unavailable", text)
        self.assertIn("Task status: FAILURE", text)
        self.assertNotIn("?/46", text)
        for n in (1, 2):
            row = validation["fidelity_tests"][f"public_call_{n}"]
            self.assertEqual(row["status"], "not_run")
            self.assertEqual(row["backends"]["cuda"]["failure_stage"], "root_setup")
            self.assertIn(f"Public call {n}: NOT RUN — CUDA NOT RUN (root setup) | OpenMP PASSED", text)

    def test_trusted_root_failure_and_shared_input_failure_stop_retries(self):
        for env, stage in (({"FASTCALO_ROOT": str(self.root / "missing")}, "root_setup"),
                           ({"FCS_DATAPATH": str(self.root / "missing")}, "validation_inputs")):
            with self.subTest(stage=stage):
                validation = self.managed_validation(**env)
                self.assertTrue(validation["infrastructure_failure"])
                for backend in validation["numerical_validation"]["backends"].values():
                    self.assertFalse(backend["execution_started"])
                    self.assertEqual(backend["failure_stage"], stage)
                self.assertTrue(all(row["status"] == "not_run" for row in validation["fidelity_tests"].values()))
        self.assertFalse(self.events())

    def test_unusable_trusted_setup_explains_failure_in_terminal(self):
        self.root_setup.write_text("return 7\n")
        validation = self.managed_validation(FASTCALO_ROOT=str(self.root_setup.parent.parent))
        self.assertTrue(validation["infrastructure_failure"])
        result = dict(validation=validation, status="validation_failed", exit_code=0, duration_seconds=1,
                      task_status="failed", run_dir=str(self.root))
        attach_fidelity(result, [1, 2], [])
        text = render_result("fixture", result)
        self.assertEqual(text.count("Cannot initialize ROOT from"), 1)
        self.assertIn(str(self.root_setup), text)
        self.assertIn("Agent retries stopped", text)
        self.assertIn("Task status: FAILURE (public validation blocked by infrastructure)", text)

    def test_submission_errors_stay_retryable_even_if_root_is_unavailable(self):
        (self.project / "build_cuda/CMakeCache.txt").unlink()
        validation = self.managed_validation(FASTCALO_ROOT=str(self.root / "missing"))
        self.assertFalse(validation["infrastructure_failure"])
        self.assertIn("configure build_cuda first", validation["error"])

    def test_real_numerical_failure_takes_priority_over_unexecuted_backend(self):
        self.set_cuda_root()
        validation = self.managed_validation(VALIDATOR_BAD_ENERGY="omp")
        first = validation["fidelity_tests"]["public_call_1"]
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["backends"]["cuda"]["status"], "not_run")
        self.assertEqual(first["backends"]["omp"]["status"], "failed")
        self.assertEqual(validation["fidelity_tests"]["public_call_2"]["status"], "not_run")

    def test_reconfigures_builds_and_runs_both_backends_with_mandatory_openmp(self):
        result = self.validate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        events = self.events()
        self.assertEqual([(event["event"], event["mode"]) for event in events],
                         [(action, mode) for mode in ("cuda", "omp") for action in ("configure", "build", "run")])
        for event in events:
            mode = event["mode"]
            if event["event"] == "configure":
                self.assertIn(f"-DENABLE_GPU={'ON' if mode == 'cuda' else 'OFF'}", event["argv"])
                self.assertIn(f"-DENABLE_OMPGPU={'ON' if mode == 'omp' else 'OFF'}", event["argv"])
                self.assertIn("-DRNDGEN_CPU=OFF", event["argv"])
                self.assertIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", event["argv"])
                for flag in ("-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared", "-DCUDA_USE_STATIC_CUDA_RUNTIME=OFF"):
                    self.assertEqual(flag in event["argv"], mode == "cuda")
            elif event["event"] == "run":
                self.assertEqual(event["argv"], ["--nEvents", "1", "--seed", "42", "--debug", "1",
                                                 "--pdgId", "11", "--energy", "65536", "--etaMin", "0.2", "--output="])
                self.assertEqual(event["cwd"], str(self.project / f"build_{mode}"))
                self.assertEqual(event["offload"], "MANDATORY" if mode == "omp" else None)
                self.assertEqual(event["cuda_only"], "1" if mode == "cuda" else None)
            if event["event"] != "run":
                self.assertIsNone(event["offload"])
        self.assertIn("diagnostic-cuda", result.stdout + result.stderr)
        self.assertIn("diagnostic-omp", result.stdout + result.stderr)

    def test_cpu_rng_override_blocks_the_affected_backend(self):
        validation = self.managed_validation(VALIDATOR_CPU_RNG="omp")
        self.assertEqual(validation["status"], "failed")
        self.assertIn("RNDGEN_CPU=OFF", validation["error"])
        backends = validation["numerical_validation"]["backends"]
        self.assertEqual(backends["cuda"]["status"], "passed")
        self.assertEqual(backends["omp"]["failure_stage"], "configure")
        self.assertFalse(backends["omp"]["execution_started"])
        self.assertEqual(backends["omp"]["build_configuration"]["rndgen_cpu"], "ON")

    def test_validation_records_effective_flags_on_numerical_failure(self):
        build = self.project / "build_omp"
        with (build / "CMakeCache.txt").open("a") as stream:
            stream.write("CMAKE_BUILD_TYPE:STRING=RelWithDebInfo\nCMAKE_CXX_FLAGS_RELWITHDEBINFO:STRING=-O2 -g -DNDEBUG\n")
        (build / "compile_commands.json").write_text(json.dumps([{
            "file": str(self.source / "FastCaloGpu/src/CaloGpuGeneral_omp.cxx"),
            "command": "clang++ -O2 -DNDEBUG -fopenmp --offload-arch=sm_86 -DAPI_KEY=private-value -O0 -c x.cxx"
        }]))
        validation = self.managed_validation(VALIDATOR_SEVEN_CELLS="omp")
        self.assertEqual(validation["status"], "failed")
        backends = validation["numerical_validation"]["backends"]
        self.assertEqual(backends["cuda"]["build_configuration"]["coverage"], "cache")
        settings = backends["omp"]["build_configuration"]
        self.assertEqual(settings["coverage"], "compile_commands")
        self.assertEqual(settings["rndgen_cpu"], "OFF")
        self.assertEqual(settings["build_type"], "RelWithDebInfo")
        self.assertEqual(settings["cxx"]["optimization"], "-O2")
        unit = settings["translation_units"]["CaloGpuGeneral_omp.cxx"]
        self.assertIn("-fopenmp", unit["flags"])
        self.assertIn("--offload-arch=sm_86", unit["flags"])
        self.assertEqual(unit["optimization"], "-O0")
        self.assertNotIn("private-value", json.dumps(validation))

    def test_harness_frozen_reference_is_used_and_reported(self):
        frozen = self.root / "frozen-reference.json"
        frozen.write_text(json.dumps(json.loads(REFERENCE.read_text()), indent=4) + "\n")
        result = self.validate(AGENT_HARNESS_RESULT_REFERENCE_FILE=str(frozen))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "validation/fastcalo-result.json").read_text())
        expected_hash = hashlib.sha256(frozen.read_bytes()).hexdigest()
        self.assertNotEqual(expected_hash, hashlib.sha256(REFERENCE.read_bytes()).hexdigest())
        for backend in ("cuda", "omp"):
            self.assertEqual(report["backends"][backend]["reference_sha256"], expected_hash)
        self.assertIn("validation passed", result.stdout)

    def test_build_failure_prevents_runtime_and_success(self):
        result = self.validate(VALIDATOR_FAIL_BUILD="cuda")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([event["mode"] for event in self.events() if event["event"] == "run"], ["omp"])
        self.assertNotIn("validation passed", result.stdout)
        cuda = json.loads((self.root / "validation/fastcalo-result.json").read_text())["backends"]["cuda"]
        self.assertEqual(cuda["status"], "not_run")
        self.assertEqual(cuda["failure_stage"], "build")
        self.assertFalse(cuda["infrastructure_failure"])

    def test_nonzero_runtime_fails_even_after_completion_marker(self):
        result = self.validate(VALIDATOR_FAIL_RUN="omp")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([event["mode"] for event in self.events() if event["event"] == "run"], ["cuda", "omp"])
        self.assertIn("omp simulation exited with status 9", result.stdout)
        self.assertNotIn("validation passed", result.stdout)

    def test_numerical_output_is_required_even_when_runtime_and_build_print_success(self):
        result = self.validate(VALIDATOR_NO_CELLS="omp")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("build output only", result.stdout)
        self.assertIn("Invalid numerical output", result.stdout)
        self.assertNotIn("validation passed", result.stdout)

    def test_runtime_timeout_fails_instead_of_accepting_partial_output(self):
        result = self.validate(VALIDATOR_SLEEP="omp", FASTCALO_RUN_TIMEOUT_SECONDS="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("omp simulation exited with status 124", result.stdout)
        self.assertNotIn("validation passed", result.stdout)

    def test_misleading_completion_message_does_not_pass(self):
        result = self.validate(VALIDATOR_MISLEADING_MARKER="omp", VALIDATOR_BAD_ENERGY="omp")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Test Complete was not reached", result.stdout)
        self.assertIn("cell energies exceed absolute tolerance", result.stdout)
        self.assertNotIn("validation passed", result.stdout)

    def test_valid_numerical_output_does_not_need_a_success_marker(self):
        result = self.validate(VALIDATOR_NO_MARKER="omp")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "validation/fastcalo-result.json").read_text())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["backends"]["omp"]["actual_cells"], 46)
        for backend in report["backends"].values():
            self.assertEqual([r["matched_cell_ids"] for r in backend["calls"]], [46, 79])

    def test_second_call_fails_independently_for_either_backend(self):
        for backend in ("cuda", "omp"):
            for option in ("VALIDATOR_BAD_SECOND", "VALIDATOR_MISSING_SECOND"):
                with self.subTest(backend=backend, option=option):
                    result = self.validate(**{option: backend})
                    self.assertNotEqual(result.returncode, 0)
                    report = json.loads((self.root / "validation/fastcalo-result.json").read_text())
                    self.assertEqual([r["status"] for r in report["backends"][backend]["calls"]],
                                     ["passed", "failed"])

    def test_only_requested_call_is_scored(self):
        for calls, option in (("1", "VALIDATOR_BAD_SECOND"), ("2", "VALIDATOR_BAD_ENERGY")):
            result = self.validate(AGENT_HARNESS_PUBLIC_CALLS=calls, **{option: "omp"})
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((self.root / "validation/fastcalo-result.json").read_text())
            self.assertEqual([r["call_index"] for r in report["backends"]["omp"]["calls"]], [int(calls)-1])

    def test_seven_cells_and_premature_exit_cannot_pass(self):
        for option in ("VALIDATOR_SEVEN_CELLS", "VALIDATOR_NO_FOOTER"):
            with self.subTest(option=option):
                result = self.validate(**{option: "omp"})
                self.assertNotEqual(result.returncode, 0)
                report = json.loads((self.root / "validation/fastcalo-result.json").read_text())
                self.assertEqual(report["backends"]["omp"]["status"], "failed")

    def test_each_backend_library_directory_precedes_inherited_backend_paths(self):
        prefix = "x86_64-ubuntu2204-clang181-opt/lib"
        inherited = ":".join(str(self.project / f"build_{mode}" / prefix) for mode in ("cuda", "omp"))
        result = self.validate(LD_LIBRARY_PATH=inherited)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for event in self.events():
            if event["event"] == "run":
                expected = str(self.project / f"build_{event['mode']}" / prefix)
                self.assertEqual(event["library_path"].split(":")[0], expected)

    def test_missing_cache_tool_setup_binary_or_data_fails_closed(self):
        prefix = self.project / "build_cuda/x86_64-ubuntu2204-clang181-opt"
        paths = [self.project / "build_cuda/CMakeCache.txt", self.cmake, self.tools / "cxx",
                 self.root_setup, prefix / "setup.sh", prefix / "bin/runTFCSSimulation", self.data]
        for path in paths:
            with self.subTest(missing=path.name):
                hidden = path.with_name(path.name + ".hidden")
                path.rename(hidden)
                try:
                    result = self.validate()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("validation passed", result.stdout)
                finally:
                    hidden.rename(path)

    def test_explicit_project_directory_override_is_supported(self):
        result = self.validate(FASTCALO_PROJECT_DIR=str(self.project))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
