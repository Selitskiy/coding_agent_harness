import json
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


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
    for name in ('ENABLE_GPU', 'ENABLE_OMPGPU'):
        value = next(arg.split('=', 1)[1] for arg in args if arg.startswith('-D' + name + '='))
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
        records.append(dict(type='cells', call_index=0, calo_sample=1, pdg_id=11, nhits=1220, count=len(cells), cells=cells))
    if '2' in calls and os.environ.get('VALIDATOR_MISSING_SECOND') != mode:
        second = pathlib.Path(os.environ['VALIDATOR_REFERENCE']).with_name('fastcalo_reference_seed42_call2.json')
        cells = json.loads(second.read_text())['cells']
        if os.environ.get('VALIDATOR_BAD_SECOND') == mode:
            cells[0]['energy'] += 1
        records.append(dict(type='cells', call_index=1, calo_sample=2, pdg_id=11, nhits=4944, count=len(cells), cells=cells))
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
        for name in ("FASTCALO_PROJECT_DIR", "FASTCALO_RUN_TIMEOUT_SECONDS", "VALIDATOR_FAIL_BUILD",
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
            elif event["event"] == "run":
                self.assertEqual(event["argv"], ["--nEvents", "1", "--seed", "42", "--debug", "1",
                                                 "--pdgId", "11", "--energy", "65536", "--etaMin", "0.2"])
                self.assertEqual(event["cwd"], str(self.project / f"build_{mode}"))
                self.assertEqual(event["offload"], "MANDATORY" if mode == "omp" else None)
                self.assertEqual(event["cuda_only"], "1" if mode == "cuda" else None)
            if event["event"] != "run":
                self.assertIsNone(event["offload"])
        self.assertIn("diagnostic-cuda", result.stdout + result.stderr)
        self.assertIn("diagnostic-omp", result.stdout + result.stderr)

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
