"""Synthetic references only; these fixtures are not official benchmark cases."""
import contextlib
import copy
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from argparse import Namespace

from agent_harness import holdout, holdout_prepare
from agent_harness.cli import _report_result, render_result
from agent_harness.experiment_environment import _write_json
from agent_harness.holdout_numerical import compare_all, read_all
from agent_harness.runner import execute


TOKEN = "a" * 32
GPU = {"architecture":"sm_86","name":"synthetic-device","uuid":"0"*32,"driver_version":12000}


def capture(backend="cuda", token=TOKEN):
    inputs = {"energy_per_hit": 2.5, "nhits": 2, "calo_sample": 1, "pdg_id": 11,
              "charge": -1, "phi_symmetric": False, "ncells": 100, "extrap_weight": .5,
              "extrapolation": [0.] * 8, "rng_sha256": "b" * 64}
    calls = [[{"cell_id": 7, "energy": 2.5}, {"cell_id": 9, "energy": 5.0}], [{"cell_id": 17, "energy": 4.0}]]
    return [{"type":"capture_start", "schema_version":2,"selection":"all_calls","backend":backend,"token":token},
            *[{"type":"cells", "call_index":i,"input":copy.deepcopy(inputs),"device_copy":True,
               "target_submits":3 if backend == "omp" else 0, "target_devices":[0] if backend == "omp" else [],
               "count":len(cells), "cells":cells} for i,cells in enumerate(calls)],
            {"type":"capture_end","token":token,"calls":2,"returned_calls":2,"ompt_initialized":backend == "omp"}]


def raw(rows):
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


class NumericalTests(unittest.TestCase):
    def compare(self, rows, **kwargs):
        return compare_all(raw(capture()), raw(rows), token=TOKEN, **kwargs)

    def test_variable_cell_counts_and_all_calls_are_compared(self):
        report = self.compare(capture("omp"))
        self.assertEqual(report["status"], "passed", report)
        self.assertEqual(report["expected_calls"], 2)
        self.assertEqual(report["matched_cells"], 3)
        self.assertEqual(report["maximum_absolute_error"], 0)
        self.assertEqual(report["coverage"], "complete")

    def test_crash_preserves_complete_rows_but_never_qualifies(self):
        incomplete = capture("omp")[:-1]
        report = self.compare(incomplete, process_exit=139, execution_stage="root_shutdown")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["numerical_status"], "passed")
        self.assertEqual(report["failure_category"], "execution_failure")
        self.assertEqual(report["maximum_absolute_error"], 0)
        for row in report["calls"]:
            self.assertEqual(row["failure_stage"], "root_shutdown")
            self.assertEqual(row["capture_status"], "incomplete")
            self.assertEqual(row["status"], "failed")
        self.assertEqual(self.compare(incomplete)["failure_category"], "capture_failure")
        with self.assertRaises(ValueError):
            read_all(raw(incomplete), "omp", TOKEN)
        incomplete[0]["token"] = "c" * 32
        self.assertIsNone(self.compare(incomplete)["maximum_absolute_error"])

    def test_error_in_second_call_is_not_missed(self):
        rows = capture("omp")
        rows[2]["cells"][0]["energy"] += .02
        report = self.compare(rows)
        self.assertEqual(report["status"], "failed")
        self.assertAlmostEqual(report["maximum_absolute_error"], .02)
        self.assertEqual(report["failure_category"], "numerical_failure")
        self.assertEqual(report["calls"][1]["failure_category"], "numerical_failure")
        self.assertNotIn("failure_category", report["calls"][0])
        self.assertEqual([r["status"] for r in report["calls"]], ["passed", "failed"])

    def test_each_private_call_can_be_selected_independently(self):
        for enabled, other in ((1, 2), (2, 1)):
            rows = capture("omp")
            rows[other]["cells"][0]["energy"] += 1
            report = self.compare(rows, fidelity_calls=[enabled])
            self.assertEqual(report["status"], "passed", report)
            self.assertEqual([r["call_index"] for r in report["calls"]], [enabled - 1])
            self.assertEqual(report["expected_cells"], len(rows[enabled]["cells"]))
            self.assertEqual(report["maximum_absolute_error"], 0)
            self.assertEqual(self.compare(rows, fidelity_calls=[other])["status"], "failed")

    def test_invalid_device_evidence_and_missing_call_are_attributed(self):
        rows = capture("omp")
        rows[1]["target_submits"] = 0
        report = self.compare(rows)
        self.assertEqual([r["status"] for r in report["calls"]], ["failed", "passed"])
        self.assertEqual(report["calls"][0]["maximum_absolute_error"], 0)
        self.assertEqual(report["calls"][0]["numerical_status"], "passed")
        self.assertEqual(report["calls"][0]["offload_status"], "unverified")
        self.assertEqual(report["failure_category"], "offload_failure")
        rows = capture("omp")
        rows.pop(2)
        rows[-1].update(calls=1, returned_calls=1)
        self.assertEqual(self.compare(rows, fidelity_calls=[1])["status"], "passed")
        self.assertEqual(self.compare(rows, fidelity_calls=[2])["status"], "failed")
        self.assertEqual([r["status"] for r in self.compare(rows)["calls"]], ["passed", "failed"])

    def test_tolerance_is_inclusive_and_not_adapted(self):
        rows = capture("omp")
        rows[2]["cells"][0]["energy"] = 4.01
        self.assertEqual(self.compare(rows)["status"], "passed")
        rows[2]["cells"][0]["energy"] = 4.010001
        report = self.compare(rows)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["coverage"], "complete")

    def test_changed_rng_or_scalar_inputs_fail_even_for_matching_outputs(self):
        for key, value in (("rng_sha256", "c"*64), ("energy_per_hit", 3.0), ("nhits", 3)):
            with self.subTest(key=key):
                rows = capture("omp")
                rows[1]["input"][key] = value
                report = self.compare(rows)
                self.assertEqual(report["status"], "failed")
                self.assertFalse(report["calls"][0]["inputs_match"])
                self.assertEqual(report["failure_category"], "input_mismatch")
                self.assertEqual(report["numerical_status"], "unavailable")

    def test_missing_or_extra_call_fails(self):
        rows = capture("omp")
        rows.pop(2)
        rows[-1].update(calls=1, returned_calls=1)
        report = self.compare(rows)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["coverage"], "partial")
        self.assertEqual(report["missing_cells"], 1)

    def test_malformed_first_map_does_not_invalidate_second_measurement(self):
        rows = capture("omp")
        rows[1]["count"] += 1
        report = self.compare(rows)
        self.assertEqual(report["failure_category"], "capture_failure")
        self.assertEqual(report["calls"][0]["capture_status"], "invalid")
        self.assertEqual(report["calls"][1]["capture_status"], "complete")
        self.assertEqual(report["calls"][1]["status"], "passed")

    def test_nonzero_exit_fails_with_correct_numerical_output(self):
        self.assertEqual(self.compare(capture("omp"), process_exit=1)["status"], "failed")

    def test_malformed_incomplete_cpu_only_and_replayed_observations_fail(self):
        variations = []
        rows=capture("omp"); rows.pop(); variations.append(rows)
        rows=capture("omp"); rows[-1]["returned_calls"]=1; variations.append(rows)
        rows=capture("omp"); rows[-1]["ompt_initialized"]=False; variations.append(rows)
        rows=capture("omp"); rows[1]["target_submits"]=0; variations.append(rows)
        rows=capture("omp"); rows[1]["target_devices"]=[]; variations.append(rows)
        rows=capture("omp"); rows[1]["device_copy"]=False; variations.append(rows)
        rows=capture("omp"); rows[1]["backend_namespace"]="unrecognized"; variations.append(rows)
        rows=capture("omp"); rows[1]["cells"][1]=rows[1]["cells"][0]; variations.append(rows)
        rows=capture("omp"); rows[2]["call_index"]=0; variations.append(rows)
        rows=capture("omp"); rows[1]["cells"][0]["energy"]=float('nan'); variations.append(rows)
        rows=capture("omp"); rows[1]["input"]["rng_sha256"]=""; variations.append(rows)
        rows=capture("omp", token="c"*32); variations.append(rows)
        rows=capture("omp"); rows[0]["schema_version"]=1; variations.append(rows)
        for rows in variations:
            with self.subTest(rows=rows):
                self.assertEqual(self.compare(rows)["status"], "failed")

    def test_no_output_and_no_matching_cells_never_produce_false_zero_error(self):
        report = compare_all(raw(capture()), b"", token=TOKEN)
        self.assertEqual(report["status"], "failed")
        self.assertIsNone(report["maximum_absolute_error"])
        self.assertEqual(report["coverage"], "unavailable")
        rows=capture("omp")
        for call in rows[1:-1]:
            for cell in call["cells"]: cell["cell_id"] += 100
        report=self.compare(rows)
        self.assertEqual(report["status"], "failed")
        self.assertIsNone(report["maximum_absolute_error"])
        self.assertEqual(report["coverage"], "unavailable")

    def test_dataset_aliases_are_pinned_without_following_paths_outside_dataset(self):
        with tempfile.TemporaryDirectory(prefix='holdout-data-alias-') as temporary:
            root=Path(temporary)
            (root/'inputs').mkdir();(root/'inputs/value').write_text('input')
            (root/'data').mkdir();(root/'data/alias').symlink_to(root/'inputs',target_is_directory=True)
            (root/'data/file').symlink_to(root/'inputs/value')
            rows=holdout.data_files(root)
            self.assertTrue(any(row.get('symlink')=='inputs' for row in rows))
            self.assertTrue(any(row.get('symlink')=='inputs/value' for row in rows))
            (root/'data/alias').unlink();(root/'data/alias').symlink_to(root.parent,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'escapes'):
                holdout.data_files(root)


class SourceFreezeTests(unittest.TestCase):
    def test_generated_build_directories_are_excluded_from_copy_and_integrity_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            frozen = Path(tmp) / "frozen"
            (root / "src").mkdir(parents=True)
            (root / "src/setup.sh").write_text("source")
            (root / "build-script.sh").write_text("keep regular files")
            (root / "builder").mkdir()
            (root / "builder/tool.cpp").write_text("source")
            for name in ("build", "_build", "build_cuda", "build_omp", "build-cpu", "build-cuda",
                         "build-omp", "src/build-debug"):
                output = root / name / "platform"
                output.mkdir(parents=True)
                (output / "setup.sh").symlink_to(root / "src/setup.sh")
                (output / "object.o").write_bytes(b"generated")
            rows = holdout.source_files(root, frozen)
            self.assertEqual([r["path"] for r in rows], ["build-script.sh", "builder/tool.cpp", "src/setup.sh"])
            self.assertEqual({p.relative_to(frozen).as_posix() for p in frozen.rglob("*") if p.is_file()},
                             {r["path"] for r in rows})
            (root / "build-cpu/platform/object.o").write_bytes(b"rebuilt")
            self.assertEqual(rows, holdout.source_files(root))
            self.assertEqual(rows, holdout.source_files(frozen))
            (root / "src/setup.sh").write_text("changed source")
            self.assertNotEqual(rows, holdout.source_files(root))

    def test_nonregular_source_entries_are_rejected_with_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            (root / "src").mkdir(parents=True)
            (root / "src/alias").symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlinks.*src/alias"):
                holdout.source_files(root)
            (root / "src/alias").unlink()
            os.mkfifo(root / "src/pipe")
            with self.assertRaisesRegex(ValueError, "src/pipe.*non-regular"):
                holdout.source_files(root)


class PrivateWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix="private-holdout-")
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.private=self.root/"private"
        self.suite=self.private/"fixture-suite"
        self.private.mkdir(mode=0o700); self.suite.mkdir(mode=0o700)
        self.workspace=self.root/"workspace"; self.workspace.mkdir()
        (self.workspace/"source.cpp").write_text("// synthetic submission\n")
        self.data=self.root/"data"; self.data.mkdir()
        (self.data/"input").write_text("synthetic immutable input")
        self.prompt=self.root/"prompt.txt"; self.prompt.write_text("public prompt")
        self.continuation=self.root/"continue.txt"; self.continuation.write_text("public continuation")
        self.agent=self.root/"agent.py"
        self.agent.write_text("print('DONE')")
        self.worker=self.root/"worker.py"
        # A worker fixture emulates build/run IO. Native observer behavior has
        # separate compiled tests; this fixture tests namespace and lifecycle.
        self.worker.write_text(f'''
import json,os,pathlib,sys
c=json.loads(pathlib.Path(sys.argv[1]).read_text())
assert not pathlib.Path({str(self.suite)!r}).exists(), 'private expectations exposed'
home=pathlib.Path.home()
assert 'BRAIN_API_KEY' not in os.environ
if c['action']=='build':
    assert 'controls' not in c and 'token' not in c
    (home/'build-only').write_text('must not survive to execution home')
    b=pathlib.Path(c['build'])/'fixture'
    (b/'bin').mkdir(parents=True)
    (b/'lib').mkdir()
    (b/'bin/runTFCSSimulation').write_text('synthetic binary')
else:
    assert not (home/'build-only').exists()
    p=pathlib.Path(c['build'])/'fixture/bin/runTFCSSimulation'
    assert p.read_text()=='synthetic binary'
    try: p.write_text('changed')
    except OSError: pass
    else: raise AssertionError('built artifact was writable')
    assert c['controls']['first_event']==7 and c['controls']['seed']==99173
    rows=json.loads({json.dumps(capture('omp'))!r})
    rows[0]['token']=c['token']; rows[-1]['token']=c['token']
    pathlib.Path(c['capture']).write_text(''.join(json.dumps(r)+'\\n' for r in rows))
''')
        self.config={"defaults":{"cwd":str(self.workspace),"results_dir":str(self.root/"results"),
                       "timeout_seconds":10,"experiment_environment":{"mode":"strict","gpu_devices":["/dev/null"]}},
                     "agents":{"fixture":{"kind":"generic","command":["/usr/bin/python3","-I",str(self.agent)]}},
                     "experiments":[{"name":"fixture","agent":"fixture","prompt_file":str(self.prompt),
                       "successful_marker":"DONE","holdout_validation":{"enabled":True,"suite_id":"fixture-suite","timeout_seconds":10}}]}
        self.exp=self.config["experiments"][0]
        store_parent=self.root/"control";store_parent.mkdir(mode=0o700)
        for name,value in (("agent_harness.holdout.PRIVATE_ROOT",self.private),
                           ("agent_harness.holdout.WORKER",self.worker),
                           ("agent_harness.experiment_environment.STORE",store_parent/"environments")):
            p=patch(name,value);p.start();self.addCleanup(p.stop)
        p=patch('agent_harness.holdout_prepare.check_cuda',return_value=GPU);p.start();self.addCleanup(p.stop)
        observer=self.suite/"observer.so";observer.write_bytes(b"synthetic observer");observer.chmod(0o700)
        reference=self.suite/"expected.jsonl";reference.write_bytes(raw(capture()));reference.chmod(0o600)
        self.manifest={"schema_version":1,"kind":"fastcalo_private_suite","status":"ready","suite_id":"fixture-suite",
            "absolute_tolerance":.01,"cases":[{"case_id":"H001","controls":{"first_event":7,"seed":99173,"n_events":1},
             "capture_file":"expected.jsonl","capture_sha256":holdout.digest_file(reference)}],
            "observer_file":"observer.so","observer_sha256":holdout.digest_file(observer),
            "observer_source_sha256":holdout.digest_file(holdout.OBSERVER),"worker_sha256":holdout.digest_file(self.worker),
            "data_directory":str(self.data),"data_files":holdout.data_files(self.data),
            "toolchain":{},"toolchain_sha256":{}}
        probe=self.suite/'probe.jsonl'
        probe.write_text(json.dumps({'ompt_initialized':True,'ompt_target_submits':1,'ompt_device_mask':1})+'\n');probe.chmod(0o600)
        self.manifest.update(gpu_identity=GPU,stability_runs=3,device_probe_file='probe.jsonl',device_probe_sha256=holdout.digest_file(probe))
        self.publish()

    def publish(self):
        _write_json(self.suite/"manifest.json",self.manifest)

    def run_experiment(self):
        return execute(self.config,self.exp,self.root)

    def managed_public(self):
        from agent_harness.fastcalo_managed import REFERENCES
        archive = self.root / "clean.tar"
        with tarfile.open(archive, "w") as stream:
            stream.add(self.workspace / "source.cpp", arcname="source.cpp")
        profile = self.root / "tools.json"
        tools = {key: "/usr/bin/true" for key in ("cmake", "cc", "make", "nvcc", "omp_runtime", "cuda_runtime")}
        compiler = self.root / "compiler"
        compiler.write_text('#!/bin/sh\nwhile [ "$1" != "-o" ]; do shift; done\necho fixture > "$2"\n')
        compiler.chmod(0o700)
        for path in ("bin/thisroot.sh", "lib/libCore.so", "lib/libRIO.so", "lib/openblas.so"):
            target = self.root / path
            target.parent.mkdir(exist_ok=True)
            target.write_text("fixture")
        tools.update(cxx=str(compiler), root=str(self.root), openblas=str(self.root / "lib/openblas.so"))
        profile.write_text(json.dumps({"toolchain": tools, "data_directory": str(self.data)}))
        patcher = patch.object(holdout_prepare, "patch_oracle", return_value="fixture patch")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.exp.update(validation={"fastcalo_toolchain": str(profile)}, initial_project_tarball=str(archive),
                        sandbox_dir=str(self.workspace), max_continue_loops=1, continue_prompt_file=str(self.continuation))
        public = [json.loads(path.read_text())["cells"] for path in REFERENCES]
        # Synthetic device records, real bwrap mounts, process tracking and comparison.
        self.worker.write_text(self.worker.read_text().replace("    assert c['controls']['first_event']", f"""
    if 'FASTCALO_CAPTURE_CALLS' in os.environ:
        assert c['controls']=={{'first_event':0, 'seed':42}}
        assert not (pathlib.Path(c['build'])/'CMakeCache.txt').exists()
        assert not (pathlib.Path('build_omp')/'poison').exists()
        mode=c['backend']
        source=pathlib.Path('source.cpp').read_text()
        rows=[dict(type='capture_start',schema_version=2,backend=mode,token=c['token'])]
        for i,cells in enumerate({public!r}):
            if 'regression' in source and mode=='omp': cells=[]
            rows.append(dict(type='cells',call_index=i,calo_sample=i+1,pdg_id=11,nhits=(1220,4944)[i],
                             cells=cells,count=len(cells),device_copy=True,target_submits=1,target_devices=[0],
                             offload_evidence='cuda-launch-kernel' if mode=='cuda' else 'llvm-target-kernel-v18'))
        if source!='crash' or mode!='omp':
            rows.append(dict(type='capture_end',calls=2,returned_calls=2,token=c['token']))
        pathlib.Path(c['capture']).write_text(''.join(json.dumps(r)+'\\n' for r in rows))
        if source=='crash' and mode=='omp':
            print("TROOT::EndOfProcessCleanups TFile::Close")
            sys.exit(139)
        sys.exit(0)
    assert c['controls']['first_event']"""))
        self.manifest["worker_sha256"] = holdout.digest_file(self.worker)
        self.publish()

    def test_stop_on_claim_freezes_public_failure_and_still_checks_private(self):
        self.managed_public()
        self.exp["completion_policy"] = {"mode": "stop_on_claim", "score_claims": True}
        self.agent.write_text("from pathlib import Path\nPath('source.cpp').write_text('regression')\nprint('DONE')")
        result = self.run_experiment()
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["validation"]["failure_category"], "numerical_failure")
        self.assertEqual(result["holdout_validation"]["status"], "passed")
        self.assertTrue(result["completion_claim"]["false_completion"])
        self.assertEqual(result["completion_scores"]["first_attempt_accuracy"]["rate"], 0)
        self.assertEqual(result["completion_scores"]["private_accuracy"]["rate"], 1)
        self.assertFalse((Path(result["run_dir"]) / "continue-1").exists())

    def test_verified_public_success_without_marker_goes_straight_to_private(self):
        self.managed_public()
        self.agent.write_text("print('still no marker')")
        result = self.run_experiment()
        self.assertFalse(result["successful_marker_found"])
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["source_integrity"]["status"], "passed")
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["holdout_validation"]["status"], "passed")
        self.assertEqual(result["task_status"], "passed")
        progress = result["attempts"][0]["public_progress"]
        self.assertGreater(progress["first_public_pass_seconds"], 0)
        self.assertLess(progress["first_public_pass_seconds"], result["duration_seconds"])
        self.assertEqual(len(progress["measurements"]), 4)
        self.assertIn("First passing public validation", render_result("test", result))

    def test_invocation_timeout_repairs_links_before_managed_source_freeze(self):
        self.check_link_repair(watchdog=False)

    def test_watchdog_repairs_links_before_managed_source_freeze(self):
        self.check_link_repair(watchdog=True)

    def check_link_repair(self, *, watchdog):
        self.managed_public()
        self.config["agents"]["fixture"]["kind"] = "claude"
        self.exp.update(final_validation_reserve_seconds=2)
        if watchdog:
            self.exp["watchdog"] = {"poll_interval_seconds": 1, "source_integrity": {"persistence_seconds": 1}}
        else:
            self.exp["invocation_timeout_seconds"] = 1
        self.agent.write_text("""import json, sys, time
from pathlib import Path
prompt = sys.stdin.read()
links = [Path("DSID_DB.txt"), Path("InputSamplesList.txt")]
if "--session-id" in sys.argv:
    session = sys.argv[sys.argv.index("--session-id") + 1]
    print(json.dumps(dict(type="system", session_id=session)), flush=True)
    for link in links:
        link.symlink_to("source.cpp")
    Path("build_omp").mkdir()
    Path("build_omp/allowed").symlink_to("../source.cpp")
    time.sleep(60)
else:
    session = sys.argv[sys.argv.index("--resume") + 1]
    assert "Source integrity failed" in prompt
    assert "public build and simulation were skipped" in prompt
    assert "build_omp/allowed" not in prompt and "99173" not in prompt
    for link in links:
        assert link.name in prompt and link.is_symlink()
        link.unlink()
    print(json.dumps(dict(type="result", session_id=session, result="DONE")))
""")
        result = self.run_experiment()
        first, last = result["attempts"]
        feedback = Path(result["run_dir"], "continue-1/continuation_prompt.txt").read_text()
        if watchdog:
            self.assertNotIn("timeout_scope", first)
            self.assertEqual(first["status"], "watchdog_intervention")
            self.assertIn("persisted for", feedback)
            self.assertNotIn("time limit", feedback)
            self.assertIn("Watchdog intervention", render_result("fixture", result))
            self.assertEqual(json.loads(Path(result["run_dir"], "watchdog.json").read_text()),
                             first["watchdog_events"])
        else:
            self.assertEqual(first["timeout_scope"], "invocation")
            self.assertIn("time limit", feedback)
        self.assertEqual(first["process_cleanup"]["status"], "completed")
        self.assertEqual(first["source_integrity"]["status"], "failed")
        self.assertEqual(first["validation"]["status"], "not_run")
        self.assertEqual(first["validation"]["failure_category"], "input_mismatch")
        self.assertFalse((Path(result["run_dir"]) / "candidate").exists())
        self.assertEqual(first["parsed_output"]["session_id"], last["parsed_output"]["session_id"])
        self.assertEqual(last["source_integrity"]["status"], "passed")
        self.assertEqual([c["attempt"] for c in result["candidates"]], [1])
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["holdout_validation"]["status"], "passed")
        self.assertEqual(result["task_status"], "passed")
        summary = render_result("fixture", result)
        self.assertIn("Attempt 0: source integrity failed", summary)
        self.assertIn("symlink at 'DSID_DB.txt'", summary)
        self.assertIn("Source integrity: PASSED", summary)

    def test_invalid_final_source_skips_managed_build_even_with_marker(self):
        self.managed_public()
        self.exp["max_continue_loops"] = 0
        self.agent.write_text("from pathlib import Path\nPath('CMakeCache.txt').touch()\nprint('DONE')")
        result = self.run_experiment()
        self.assertTrue(result["successful_marker_found"])
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "not_run")
        self.assertIn("source integrity", result["validation"]["reason"].lower())
        self.assertEqual(result["fidelity_tests"]["public_call_1"]["status"], "not_run")
        self.assertEqual(result["candidates"], [])

    def test_managed_fresh_builds_regression_and_final_private_binding(self):
        self.managed_public()
        self.agent.write_text("""from pathlib import Path
p=Path("source.cpp")
if p.read_text()=="crash":
    p.write_text("regression")
else:
    p.write_text("crash")
    Path('build_omp').mkdir()
    Path('build_omp/poison').touch()
print('DONE')
""")
        result = self.run_experiment()
        self.assertEqual(result["cuda_baseline"]["status"], "passed", result.get("launch_error"))
        self.assertEqual(result["continue_loops"], 1, result.get("validation", {}).get("error"))
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["holdout_validation"]["status"], "passed")
        candidates = result["candidates"]
        self.assertEqual([Path(c["source"], "source.cpp").read_text() for c in candidates], ["crash", "regression"])
        self.assertEqual(candidates[-1]["source_tree_sha256"], result["holdout_validation"]["source_tree_sha256"])
        self.assertEqual(len(candidates[-1]["regressions"]), 2)
        self.assertIn("OpenMP call 2", candidates[-1]["regressions"][1])
        prompt = Path(result["run_dir"], "continue-1/continuation_prompt.txt").read_text()
        self.assertIn("numerical=passed, execution=failed, capture=incomplete", prompt)
        self.assertNotIn("99173", prompt)
        self.assertIn("Public regression", render_result("test", result))

    def test_simulation_deadline_is_per_backend_and_independent_of_build(self):
        self.managed_public()
        self.exp.update(max_continue_loops=0)
        self.exp["validation"]["simulation_timeout_seconds"] = 1
        self.exp["holdout_validation"]["simulation_timeout_seconds"] = 1
        self.worker.write_text(self.worker.read_text().replace("if c['action']=='build':",
            "if c['action']=='run' and c['backend']=='omp':\n    import time; time.sleep(60)\n"
            "if c['action']=='build':"))
        self.manifest["worker_sha256"] = holdout.digest_file(self.worker)
        self.publish()
        result = self.run_experiment()
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["cuda_baseline"]["phases"]["cuda_simulation"]["effective_timeout_seconds"], 1)
        for stage in ("validation", "holdout_validation"):
            report = result[stage]
            self.assertEqual(report["status"], "timeout", report.get("reason"))
            self.assertEqual(report["timeout_scope"], "simulation")
            self.assertEqual(report["failure_category"], "timeout")
            self.assertEqual(report["process_cleanup"]["status"], "completed")
            self.assertEqual(report["phases"]["omp_simulation"]["effective_timeout_seconds"], 1)
            self.assertTrue(report["phases"]["omp_simulation"]["timed_out"])
            self.assertGreater(report["phases"]["omp_build"]["effective_timeout_seconds"], 1)
        backends = result["validation"]["numerical_validation"]["backends"]
        self.assertEqual(backends["cuda"]["status"], "passed")
        self.assertTrue(backends["omp"]["execution_started"])
        self.assertGreaterEqual(result["timings"]["simulation_seconds"], 2)
        self.assertGreater(result["timings"]["build_seconds"], 0)

    def test_managed_baseline_cache_and_dependency_change(self):
        self.managed_public()
        for cached in (False, True, False):
            if cached:
                self.assertTrue((self.root / "control/environments/cuda-baselines").is_dir())
            result = self.run_experiment()
            self.assertEqual(result["task_status"], "passed", result.get("launch_error") or result.get("validation", {}).get("error"))
            self.assertEqual(result["cuda_baseline"]["cached"], cached)
            if cached:
                (self.root / "lib/openblas.so").write_text("changed")

    def test_development_cutoff_still_runs_private_after_public_failure(self):
        self.managed_public()
        self.exp.update(timeout_seconds=12, final_validation_reserve_seconds=9)
        self.agent.write_text("from pathlib import Path\nimport time\n"
                              "Path('source.cpp').write_text('regression')\ntime.sleep(60)")
        result = self.run_experiment()
        self.assertEqual(result["timeout_scope"], "development")
        self.assertEqual(result["process_cleanup"]["status"], "completed")
        self.assertEqual(result["validation"]["status"], "failed")
        self.assertEqual(result["validation"]["trigger"], "after_agent_timeout")
        self.assertEqual(result["holdout_validation"]["status"], "passed")
        self.assertEqual(result["continue_loops"], 0)
        self.assertEqual(result["task_status"], "failed")

    def test_private_rejects_source_drift_after_managed_validation(self):
        from agent_harness.fastcalo_managed import ManagedFastCalo
        self.managed_public()
        run = ManagedFastCalo.run

        def drift(*args, **kwargs):
            result = run(*args, **kwargs)
            (self.workspace / "source.cpp").write_text("different submission")
            return result

        with patch.object(ManagedFastCalo, "run", drift):
            result = self.run_experiment()
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["holdout_validation"]["failure_stage"], "source_freeze")
        self.assertEqual(result["holdout_validation"]["failure_category"], "input_mismatch")
        self.assertFalse(result["holdout_validation"]["execution_started"])
        self.assertEqual(result["task_status"], "failed")

    def test_bad_trusted_cuda_never_launches_or_caches(self):
        self.managed_public()
        self.worker.write_text(self.worker.read_text().replace("target_submits=1", "target_submits=0"))
        self.manifest["worker_sha256"] = holdout.digest_file(self.worker)
        self.publish()
        self.agent.write_text("open('launched','w').close()")
        result = self.run_experiment()
        self.assertEqual(result["cuda_baseline"]["status"], "failed", result.get("launch_error"))
        self.assertTrue(result["cuda_baseline"]["infrastructure_failure"])
        self.assertEqual(result["cuda_baseline"]["failure_category"], "infrastructure_failure")
        self.assertFalse((self.workspace / "launched").exists())
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["holdout_validation"]["status"], "not_run")
        self.assertFalse(list((self.root / "control/environments/cuda-baselines").glob("*.json")))

    def test_protected_inputs_are_frozen_as_regular_files(self):
        self.exp["protected_input_files"] = {"FastCaloSimAnalyzer/data": {
            "source_dir": str(self.data), "files": ["input"], "read_only": True}}
        self.agent.write_text("""import pathlib, subprocess
path = pathlib.Path("FastCaloSimAnalyzer/data/input")
assert subprocess.run(["ln", "-sf", "/tmp/alias", str(path)]).returncode != 0
assert path.read_text() == "synthetic immutable input"
print("DONE")
""")
        result = self.run_experiment()
        self.assertEqual(result["task_status"], "passed", result.get("holdout_validation"))
        self.assertEqual(result["protected_input_integrity"]["status"], "passed")
        frozen = Path(result["run_dir"]) / "validation/holdout/source/FastCaloSimAnalyzer/data/input"
        self.assertFalse(frozen.is_symlink())
        self.assertEqual(frozen.read_text(), "synthetic immutable input")
        self.assertFalse(frozen.samefile(self.data / "input"))
        self.assertFalse(frozen.samefile(self.workspace / "FastCaloSimAnalyzer/data/input"))

    def test_recheck_before_private_benchmark_blocks_changed_workspace_copy(self):
        self.exp["protected_input_files"] = {"data": {"source_dir": str(self.data), "files": ["input"]}}
        self.exp["validation"] = {"command": ["/bin/true"]}
        from agent_harness import runner
        validate = runner.run_validation

        def drift(*args, **kwargs):
            result = validate(*args, **kwargs)
            target = self.workspace / "data/input"
            target.unlink()
            target.symlink_to(self.data / "input")
            return result

        with patch.object(runner, "run_validation", side_effect=drift), \
             patch.object(holdout.HoldoutValidation, "run") as private:
            result = self.run_experiment()
        private.assert_not_called()
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["holdout_validation"]["status"], "not_run")
        self.assertEqual(result["protected_input_integrity"]["status"], "failed")
        self.assertIn("symlink", result["protected_input_integrity"]["error"])

    def test_expired_run_never_starts_private_validation(self):
        self.exp["timeout_seconds"] = 1
        self.agent.write_text("import time; time.sleep(30)")
        with patch.object(holdout.HoldoutValidation, "run") as benchmark:
            result = self.run_experiment()
        benchmark.assert_not_called()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["process_cleanup"]["status"], "completed")
        self.assertEqual(result["holdout_validation"]["status"], "not_run")
        self.assertEqual(result["holdout_validation"]["reason"], result["timeout_reason"])
        self.assertEqual(result["holdout_validation"]["failure_category"], "timeout")
        self.assertIn("Private benchmark: NOT RUN", render_result("fixture", result))

    def test_private_build_and_execution_share_the_remaining_run_budget(self):
        self.exp["timeout_seconds"] = 30
        artifacts = holdout.build_artifacts
        with patch("agent_harness.runner.time") as clock, patch("agent_harness.run_deadline.time", clock), \
             patch("agent_harness.holdout.time", clock):
            clock.monotonic.return_value = 100
            run = holdout.HoldoutValidation.run

            def benchmark(manager, run_dir, *, deadline):
                clock.monotonic.return_value += 28
                return run(manager, run_dir, deadline=deadline)

            def build(path):
                clock.monotonic.return_value += 2
                return artifacts(path)

            with patch.object(holdout.HoldoutValidation, "run", benchmark), \
                 patch.object(holdout, "build_artifacts", side_effect=build):
                result = self.run_experiment()
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["attempts"][-1]["status"], "completed")
        self.assertEqual(result["task_status"], "failed")
        private = result["holdout_validation"]
        self.assertEqual(private["status"], "timeout")
        self.assertEqual(private["timeout_scope"], "run")
        self.assertEqual(private["timeout_seconds"], 10)
        self.assertEqual(private["effective_timeout_seconds"], 2)
        self.assertFalse(private["execution_started"])
        self.assertEqual(json.loads(Path(private["report_file"]).read_text()), private)

    def test_private_run_uses_frozen_readonly_source_artifact_and_hidden_expected_output(self):
        (self.workspace / "build-cpu").mkdir()
        (self.workspace / "build-cpu/setup.sh").symlink_to("../source.cpp")
        self.config['defaults']['env']={'BRAIN_API_KEY':'synthetic-provider-secret'}
        result=self.run_experiment()
        self.assertEqual(result['status'],'completed',result.get('launch_error') or result.get('holdout_validation'))
        self.assertEqual(result['task_status'],'passed')
        private=result['holdout_validation']
        self.assertEqual(private['status'],'passed',private)
        self.assertTrue(private["execution_started"])
        self.assertNotIn("failure_stage", private)
        self.assertEqual(private['matched_cells'],3)
        self.assertEqual(len(private['binary_sha256']),64)
        self.assertEqual((self.workspace/'source.cpp').read_text(),'// synthetic submission\n')
        self.assertFalse((self.workspace/'build_holdout').exists())
        self.assertEqual(json.loads((Path(result['run_dir'])/'metadata.json').read_text())['holdout_validation'],private)
        text=render_result('fixture',result)
        self.assertIn('Private benchmark: PASSED',text)
        self.assertIn('Private call 1: PASSED',text)
        self.assertIn('Private call 2: PASSED',text)
        self.assertIn('Public call 1: DISABLED',text)
        self.assertNotIn('99173',text)

    def test_rejected_source_names_path_and_marks_calls_not_run_in_both_reports(self):
        (self.workspace / "src").mkdir()
        (self.workspace / "src/setup.sh").symlink_to("../source.cpp")
        result = self.run_experiment()
        self.assertEqual(result["status"], "holdout_validation_failed")
        self.assertEqual(result["task_status"], "failed")
        run_dir = Path(result["run_dir"])
        report = json.loads((run_dir / "validation/holdout/metadata.json").read_text())
        self.assertEqual(report, json.loads((run_dir / "metadata.json").read_text())["holdout_validation"])
        self.assertEqual(report["failure_stage"], "source_freeze")
        self.assertFalse(report["execution_started"])
        self.assertIn("src/setup.sh", report["errors"][0])
        self.assertIn("symlink", report["reason"])
        self.assertIsNone(report["exit_code"])
        self.assertFalse((run_dir / "validation/holdout/build-stdout.txt").exists())
        for key, row in report["fidelity_tests"].items():
            self.assertEqual(row, result["fidelity_tests"][key])
            self.assertEqual(row["status"], "not_run")
            self.assertIsNone(row["maximum_absolute_error"])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            _report_result("fixture", result)
        text = (run_dir / "terminal_summary.txt").read_text()
        self.assertEqual(output.getvalue(), text)
        for field in ("Private benchmark: FAILED", "source freeze", "src/setup.sh", "Private call 1: NOT RUN",
                      "Private call 2: NOT RUN", "Task status: FAILURE"):
            self.assertIn(field, text)
        self.assertNotIn("?/? cells", text)
        self.assertNotIn("99173", text)

    def test_build_failure_keeps_disabled_calls_distinct_from_not_run(self):
        self.exp["holdout_validation"]["fidelity_calls"] = [2]
        self.worker.write_text("raise SystemExit(1)")
        self.manifest["worker_sha256"] = holdout.digest_file(self.worker)
        self.publish()
        result = self.run_experiment()
        private = result["holdout_validation"]
        self.assertEqual(private["failure_stage"], "build")
        self.assertEqual(private["failure_category"], "execution_failure")
        self.assertFalse(private["execution_started"])
        self.assertEqual(result["task_status"], "failed")
        self.assertEqual(result["fidelity_tests"]["private_call_1"]["status"], "disabled")
        self.assertEqual(result["fidelity_tests"]["private_call_2"]["status"], "not_run")

    def test_missing_capture_after_launch_is_a_failed_measurement(self):
        self.worker.write_text(self.worker.read_text().replace("pathlib.Path(c['capture'])", "(home/'unused.jsonl')"))
        self.manifest["worker_sha256"] = holdout.digest_file(self.worker)
        self.publish()
        result = self.run_experiment()
        private = result["holdout_validation"]
        self.assertEqual(private["failure_stage"], "capture")
        self.assertEqual(private["failure_category"], "capture_failure")
        self.assertTrue(private["execution_started"])
        self.assertEqual(result["task_status"], "failed")
        self.assertIn("Private call 1: FAILED — no valid measurement", render_result("fixture", result))

    def test_observer_abort_is_a_capture_failure_in_cli_and_saved_reports(self):
        self.worker.write_text(self.worker.read_text().replace("    rows=json.loads(",
            "    print('FastCalo holdout capture failed: ambiguous kernel invocation', file=sys.stderr)\n"
            "    raise SystemExit(86)\n    rows=json.loads("))
        self.manifest["worker_sha256"] = holdout.digest_file(self.worker)
        self.publish()
        result = self.run_experiment()
        private = result["holdout_validation"]
        self.assertEqual(private["exit_code"], 86)
        self.assertEqual(private["status"], "failed")
        self.assertEqual(private["failure_stage"], "capture")
        self.assertEqual(private["failure_category"], "capture_failure")
        self.assertEqual(private["numerical_status"], "unavailable")
        self.assertIsNone(private["maximum_absolute_error"])
        self.assertEqual(json.loads(Path(private["report_file"]).read_text()), private)
        self.assertEqual(result["fidelity_tests"]["private_call_1"]["failure_category"], "capture_failure")
        self.assertIn("capture_failure (numerical=unavailable)", render_result("fixture", result))
        self.assertEqual(result["task_status"], "failed")

    def test_private_only_selection_ignores_disabled_mismatch_and_records_both_slots(self):
        self.exp["validation"] = {"command":["fastcalo.sh"], "fidelity_calls":[]}
        self.exp["holdout_validation"]["fidelity_calls"] = [2]
        self.worker.write_text(self.worker.read_text().replace("rows[0]['token']=c['token'];",
                               "rows[1]['cells'][0]['energy']+=1; rows[0]['token']=c['token'];"))
        self.manifest['worker_sha256']=holdout.digest_file(self.worker)
        self.publish()
        result = self.run_experiment()
        self.assertEqual(result["task_status"], "passed", result.get("launch_error"))
        self.assertEqual(result["fidelity_tests"]["private_call_1"]["status"], "disabled")
        self.assertEqual(result["fidelity_tests"]["private_call_2"]["matched_cells"], 1)
        self.assertIn("Task status: SUCCESS", render_result("fixture", result))
        self.assertNotIn("validation", result)

    def test_source_errors_get_a_repair_attempt_without_private_feedback(self):
        self.exp.update(continue_prompt_file=str(self.continuation), max_continue_loops=1)
        self.agent.write_text("""import pathlib, sys
prompt = sys.stdin.read()
data = pathlib.Path('data')
if not data.exists():
    data.mkdir()
    for name in ('DSID_DB.txt', 'InputSamplesList.txt'):
        (data / name).symlink_to('../source.cpp')
    pathlib.Path('CMakeCache.txt').touch()
    pathlib.Path('build_omp').mkdir()
    pathlib.Path('build_omp/excluded').symlink_to('../source.cpp')
else:
    assert 'Source integrity failed' in prompt
    assert 'data/DSID_DB.txt' in prompt and 'data/InputSamplesList.txt' in prompt
    assert 'CMakeCache.txt' in prompt and 'build_omp/excluded' not in prompt
    assert '99173' not in prompt and 'fixture-suite' not in prompt
    for path in data.iterdir():
        path.unlink()
    pathlib.Path('CMakeCache.txt').unlink()
print('DONE')
""")
        result = self.run_experiment()
        self.assertEqual(result['task_status'], 'passed')
        first, last = result['attempts']
        self.assertEqual(first['source_integrity']['status'], 'failed')
        self.assertEqual(first['task_status'], 'failed')
        self.assertEqual(last['source_integrity']['status'], 'passed')
        self.assertNotIn('holdout_validation', first)
        self.assertNotIn('validation', last)
        self.assertEqual(result['holdout_validation']['status'], 'passed')

    def test_final_public_failure_still_reports_private_checks_and_cannot_succeed(self):
        validator = self.root / "fastcalo.sh"
        validator.write_text("exit 1\n")
        self.exp["validation"] = {"command":["/bin/bash", str(validator)], "fidelity_calls":[1, 2]}
        result = self.run_experiment()
        self.assertEqual(result["status"], "validation_failed")
        self.assertEqual(result["holdout_validation"]["status"], "passed")
        self.assertEqual(result["task_status"], "failed")
        tests = result["fidelity_tests"]
        for number in (1, 2):
            self.assertEqual(tests[f"public_call_{number}"]["status"], "failed")
            self.assertEqual(tests[f"private_call_{number}"]["status"], "passed")
        self.assertIn("Task status: FAILURE", render_result("fixture", result))

    def test_private_failure_is_final_and_not_a_continuation_trigger(self):
        self.exp.update(continue_prompt_file=str(self.continuation),max_continue_loops=1)
        self.agent.write_text("import pathlib; p=pathlib.Path.home()/'attempts'; n=int(p.read_text())+1 if p.exists() else 1; p.write_text(str(n)); print('DONE' if n==2 else 'working')")
        self.worker.write_text(self.worker.read_text().replace("rows[0]['token']=c['token'];", "rows[1]['cells'][0]['energy']+=1; rows[0]['token']=c['token'];"))
        self.manifest['worker_sha256']=holdout.digest_file(self.worker); self.publish()
        result=self.run_experiment()
        self.assertEqual(result['status'],'holdout_validation_failed',result)
        self.assertEqual(result['task_status'],'failed')
        self.assertEqual(len(result['attempts']),2)
        self.assertEqual(result['holdout_validation']['status'],'failed')
        self.assertEqual(result["holdout_validation"]["failure_stage"], "comparison")
        self.assertTrue(result["holdout_validation"]["execution_started"])
        self.assertEqual(result["fidelity_tests"]["private_call_1"]["status"], "failed")
        self.assertEqual(result["fidelity_tests"]["private_call_2"]["status"], "passed")
        for prompt in Path(result['run_dir']).rglob('continuation_prompt.txt'):
            self.assertNotIn('99173',prompt.read_text())
        self.assertEqual((Path(result['experiment_environment']['managed_home'])/'attempts').read_text(),'2')

    def test_legacy_mode_is_rejected_before_launch(self):
        self.config['defaults']['experiment_environment']['mode']='legacy'
        with self.assertRaisesRegex(ValueError,'requires.*strict'):
            self.run_experiment()

    def test_dry_run_neither_reads_reference_nor_creates_private_execution_files(self):
        (self.suite/'manifest.json').unlink()
        before=set(self.root.rglob('*'))
        result=execute(self.config,self.exp,self.root,dry_run=True)
        self.assertEqual(result['holdout_validation']['status'],'planned')
        self.assertEqual(result['holdout_validation']['case_count'],1)
        self.assertEqual(before,set(self.root.rglob('*')))

    def test_missing_reference_prevents_workspace_reset_or_agent_launch(self):
        (self.suite/'expected.jsonl').unlink()
        with patch('agent_harness.runner._execute_with_retries') as launch:
            result=self.run_experiment()
        self.assertEqual(result['status'],'launch_error')
        launch.assert_not_called()
        self.assertEqual((self.workspace/'source.cpp').read_text(),'// synthetic submission\n')

    def test_exactly_one_nonzero_single_event_is_required(self):
        for controls in ({'first_event':0,'seed':99173,'n_events':1},
                         {'first_event':7,'seed':42,'n_events':1},
                         {'first_event':7,'seed':99173,'n_events':2}):
            self.manifest['cases'][0]['controls']=controls; self.publish()
            self.assertEqual(self.run_experiment()['status'],'launch_error')
        self.manifest['cases']*=2;self.publish()
        self.assertEqual(self.run_experiment()['status'],'launch_error')

    def test_reference_dataset_and_producer_changes_are_rejected(self):
        for action in ('data','observer','producer'):
            with self.subTest(action=action):
                original=copy.deepcopy(self.manifest)
                if action=='data': self.manifest['data_files'][0]['sha256']='0'*64
                elif action=='observer': self.manifest['observer_sha256']='0'*64
                else: self.manifest['worker_sha256']='0'*64
                self.publish()
                self.assertEqual(self.run_experiment()['status'],'launch_error')
                self.manifest=original

    def test_private_bank_cannot_be_added_to_readonly_mounts(self):
        self.config['defaults']['experiment_environment']['read_only_paths']=[str(self.private)]
        result=self.run_experiment()
        self.assertEqual(result['status'],'launch_error')
        self.assertIn('private benchmark',result['launch_error'])


class PreparationTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='holdout-preparation-')
        self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.private=self.root/'private'
        p=patch('agent_harness.holdout.PRIVATE_ROOT',self.private);p.start();self.addCleanup(p.stop)
        self.source=self.root/'original';self.source.mkdir()
        folder=self.source/'FastCaloSimAnalyzer/FastCaloGpu/src';folder.mkdir(parents=True)
        text='void simulation() {\n  compute();\n  std::map<unsigned int, float> cm;\n  // seed 42\n  expected = {};\n  std::exit(0);\n}\n'
        self.cuda=folder/'CaloGpuGeneral_cu.cu';self.cuda.write_text(text)
        (folder.parent/'FastCaloGpu').mkdir()
        self.canonical=self.root/'canonical.json'
        _write_json(self.canonical,{'source':{'sha256':holdout.digest_file(self.cuda)},'cells':capture()[1]['cells']})
        p=patch('agent_harness.holdout_prepare.CANONICAL',self.canonical);p.start();self.addCleanup(p.stop)
        self.data=self.root/'data';self.data.mkdir();(self.data/'input').write_text('input')
        self.root_setup=self.root/'ROOT/bin/thisroot.sh';self.root_setup.parent.mkdir(parents=True);self.root_setup.write_text('true')
        self.cache=self.source/'build';self.cache.mkdir()
        values={'CMAKE_HOME_DIRECTORY':self.source/'FastCaloSimAnalyzer','ROOTSYS':self.root_setup.parent.parent,
                **{key:'/usr/bin/true' for key in ('CMAKE_COMMAND','CMAKE_C_COMPILER','CMAKE_CXX_COMPILER','CMAKE_CUDA_COMPILER','CMAKE_MAKE_PROGRAM')}}
        cxx=self.root/'tools/bin/clang++';cxx.parent.mkdir(parents=True);cxx.write_text('#!/bin/sh\nexit 0\n');cxx.chmod(0o700)
        runtime=self.root/'tools/lib/libomptarget.so';runtime.parent.mkdir();runtime.write_bytes(b'synthetic-runtime')
        values['CMAKE_CXX_COMPILER']=cxx
        (self.cache/'CMakeCache.txt').write_text(''.join(f'{k}:STRING={v}\n' for k,v in values.items()))
        self.header=self.root/'omp-tools.h';self.header.write_text('// test fixture header')
        self.args=Namespace(suite_id='fixture-suite',source=self.source,build_config=self.cache,data=self.data,
                            jobs=1,timeout_seconds=10,ompt_header=self.header)

    def fake_compile(self,tools,headers,observer,log,timeout):
        observer.write_bytes(b'test-only observer');observer.chmod(0o700)

    def fake_worker(self,config,document,log,timeout):
        _write_json(document,config)
        log.write_text('with entries = 10000\n');log.chmod(0o600)
        p=Path(config['capture']);p.write_bytes(raw(capture('cuda',config['token'])));p.chmod(0o600)

    def fake_probe(self,tools,observer,attempt,gpu,timeout):
        path=attempt/'probe.jsonl'
        path.write_text(json.dumps({'ompt_initialized':True,'ompt_target_submits':1,'ompt_device_mask':1})+'\n')
        path.chmod(0o600)
        return path

    def test_preparation_publishes_one_private_case_after_golden_and_three_repeat_runs(self):
        before=self.cuda.read_bytes()
        with patch.object(holdout_prepare,'check_cuda',return_value=GPU), patch.object(holdout_prepare,'compile_observer',self.fake_compile), \
             patch.object(holdout_prepare,'probe_ompt',self.fake_probe), \
             patch.object(holdout_prepare,'run_worker',side_effect=self.fake_worker) as worker:
            result=holdout_prepare.prepare_suite(self.args)
        self.assertEqual(result['status'],'ready')
        self.assertEqual(worker.call_count,4)
        manifest=json.loads((self.private/'fixture-suite/manifest.json').read_text())
        self.assertEqual(len(manifest['cases']),1)
        self.assertEqual(manifest['cases'][0]['controls']['n_events'],1)
        self.assertGreater(manifest['cases'][0]['controls']['first_event'],0)
        self.assertNotEqual(manifest['cases'][0]['controls']['seed'],42)
        self.assertEqual(self.cuda.read_bytes(),before)
        self.assertEqual((self.private/'fixture-suite/manifest.json').stat().st_mode & 0o077,0)
        self.assertNotIn('seed',json.dumps(result))
        with self.assertRaisesRegex(ValueError,'immutable'):
            holdout_prepare.prepare_suite(self.args)

    def test_missing_driver_leaves_no_ready_suite_and_preserves_original(self):
        before=self.cuda.read_bytes()
        with patch.object(holdout_prepare,'check_cuda',side_effect=ValueError('CUDA unavailable')):
            with self.assertRaisesRegex(ValueError,'CUDA unavailable'):
                holdout_prepare.prepare_suite(self.args)
        self.assertFalse((self.private/'fixture-suite/manifest.json').exists())
        self.assertEqual(self.cuda.read_bytes(),before)
        logs=list((self.private/'fixture-suite').glob('preparation-*/preparation.json'))
        self.assertEqual(json.loads(logs[0].read_text())['status'],'failed')

    def test_observer_refresh_preserves_frozen_case_and_requires_valid_revision(self):
        source = self.root / 'observer.cxx'
        source.write_text('old observer')
        suite = self.private / self.args.suite_id
        with patch.object(holdout, 'OBSERVER', source), \
             patch.object(holdout_prepare, 'check_cuda', return_value=GPU), \
             patch.object(holdout_prepare, 'compile_observer', self.fake_compile), \
             patch.object(holdout_prepare, 'probe_ompt', self.fake_probe), \
             patch.object(holdout_prepare, 'run_worker', side_effect=self.fake_worker) as worker:
            holdout_prepare.prepare_suite(self.args)
            original, frozen, original_sha, _ = holdout.load_suite(suite)
            source.write_text('dual namespace observer')
            with self.assertRaisesRegex(ValueError, 'refresh-observer'):
                holdout.load_suite(suite)
            self.args.refresh_observer = True
            worker.reset_mock()
            with patch.object(holdout_prepare.secrets, 'randbelow', side_effect=AssertionError('new case')):
                holdout_prepare.prepare_suite(self.args)
            active, expected, base_sha, revision_sha = holdout.load_suite(suite)
            self.assertEqual((base_sha, expected, active['cases']), (original_sha, frozen, original['cases']))
            self.assertNotEqual(active['observer_file'], original['observer_file'])
            self.assertEqual(active['observer_source_sha256'], holdout.digest_file(source))
            self.assertEqual([call.args[0]['controls'] for call in worker.call_args_list[1:]],
                             [original['cases'][0]['controls']] * 3)
            revision = suite / f'observer-{holdout.digest_file(source)}.json'
            self.assertEqual(revision_sha, holdout.digest_file(revision))
            with self.assertRaisesRegex(ValueError, 'already published'):
                holdout_prepare.prepare_suite(self.args)
            valid = json.loads(revision.read_text())
            for change in ({'suite_manifest_sha256': '0'*64}, {'cases': []}, {'observer_sha256': '0'*64}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    _write_json(revision, {**valid, **change})
                    holdout.load_suite(suite)

    def test_changed_cuda_output_cannot_publish_an_observer_revision(self):
        source = self.root / 'observer.cxx'
        source.write_text('old observer')
        suite = self.private / self.args.suite_id
        def mismatch(config, document, log, timeout):
            self.fake_worker(config, document, log, timeout)
            if config['controls']['first_event']:
                changed = capture('cuda', config['token'])
                changed[2]['cells'][0]['energy'] += 1
                Path(config['capture']).write_bytes(raw(changed))
        with patch.object(holdout, 'OBSERVER', source), \
             patch.object(holdout_prepare, 'check_cuda', return_value=GPU), \
             patch.object(holdout_prepare, 'compile_observer', self.fake_compile), \
             patch.object(holdout_prepare, 'probe_ompt', self.fake_probe), \
             patch.object(holdout_prepare, 'run_worker', side_effect=self.fake_worker) as worker:
            holdout_prepare.prepare_suite(self.args)
            original = (suite/'manifest.json').read_bytes()
            source.write_text('new observer')
            self.args.refresh_observer = True
            worker.side_effect = mismatch
            with self.assertRaisesRegex(ValueError, 'frozen private reference'):
                holdout_prepare.prepare_suite(self.args)
            self.assertFalse(list(suite.glob('observer-*.json')))
            self.assertEqual((suite/'manifest.json').read_bytes(), original)


if __name__=='__main__': unittest.main()
