from copy import deepcopy
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import unittest

from agent_harness.fastcalo_validation import check_capture, read_capture, summarize


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs/validation/fastcalo_reference_seed42.json"
PROBE = ROOT / "configs/validation/fastcalo_capture.cxx"


class FastCaloNumericalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.capture = self.root / "cells.jsonl"
        self.token = "a" * 32
        self.records = [
            {"type": "capture_start", "schema_version": 1, "backend": "omp", "token": self.token, "pid": 1},
            {"type": "cells", "call_index": 0, "calo_sample": 1, "pdg_id": 11, "nhits": 1220,
             "device_copy": True, "target_submits": 1, "target_devices": [0],
             "offload_evidence": "llvm-target-kernel-v18", "count": 46, "cells": json.loads(REFERENCE.read_text())["cells"]},
            {"type": "capture_end", "token": self.token, "calls": 1, "returned_calls": 1},
        ]

    def check(self, records=None, **options):
        records = self.records if records is None else records
        self.capture.write_text("".join(json.dumps(r) + "\n" for r in records))
        return check_capture(REFERENCE, self.capture, "omp", self.token, **options)

    def test_exact_reference_and_reordered_cells_pass(self):
        self.assertEqual(self.check()["status"], "passed")
        self.records[1]["cells"].reverse()
        self.assertEqual(self.check()["status"], "passed")

    def test_tolerance_is_inclusive_and_every_cell_is_checked(self):
        self.records[1]["cells"][0]["energy"] = 9.80155  # exactly +0.01
        self.assertEqual(self.check()["status"], "passed")
        self.records[1]["cells"][-1]["energy"] = 9.801551
        result = self.check()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["energy_mismatches"][0]["cell_id"], 97327)

    def test_seven_cells_wrong_ids_duplicates_and_declared_count_fail(self):
        variants = []
        seven = deepcopy(self.records)
        seven[1]["cells"] = seven[1]["cells"][:7]
        seven[1]["count"] = 7
        variants.append(seven)
        wrong = deepcopy(self.records)
        wrong[1]["cells"][0]["cell_id"] = 123
        variants.append(wrong)
        duplicate = deepcopy(self.records)
        duplicate[1]["cells"][0]["cell_id"] = duplicate[1]["cells"][1]["cell_id"]
        variants.append(duplicate)
        declared = deepcopy(self.records)
        declared[1]["count"] = 7
        variants.append(declared)
        for records in variants:
            self.assertEqual(self.check(records)["status"], "failed")
        result = self.check(seven)
        self.assertEqual((result["expected_cells"], result["actual_cells"], len(result["missing_cell_ids"])), (46, 7, 39))

    def test_nonfinite_non_numeric_and_boolean_energies_fail(self):
        for value in (float("nan"), float("inf"), float("-inf"), None, "9.79155", True):
            with self.subTest(value=value):
                records = deepcopy(self.records)
                records[1]["cells"][0]["energy"] = value
                self.assertEqual(self.check(records)["status"], "failed")

    def test_historical_seven_cell_mismatches_are_failed_even_with_zero_exit(self):
        observed = [(94830, 1654.77), (94894, 1801.64), (94958, 2046.43), (95022, 1840.81),
                    (95086, 1733.1), (95150, 1791.85), (95214, 1077.07)]
        self.records[1].update(count=7, cells=[{"cell_id": cell, "energy": energy} for cell, energy in observed])
        report = self.check(process_exit=0)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failure_category"], "numerical_failure")
        self.assertEqual(len(report["missing_cell_ids"]), 39)
        self.assertEqual(len(report["energy_mismatches"]), 7)
        self.assertAlmostEqual(report["maximum_absolute_error"], 4249.51)

    def test_absent_empty_truncated_duplicate_or_stale_records_fail(self):
        absent = check_capture(REFERENCE, self.capture, "omp", self.token)
        self.assertEqual(absent["status"], "failed")
        self.assertEqual(absent["failure_category"], "capture_failure")
        self.assertEqual(absent["numerical_status"], "unavailable")
        for records in ([], self.records[:1], self.records[:2], self.records + self.records):
            self.assertEqual(self.check(records)["status"], "failed")
        records = deepcopy(self.records)
        records[0]["token"] = "b" * 32
        self.assertEqual(self.check(records)["status"], "failed")
        records = deepcopy(self.records)
        records[2]["returned_calls"] = 0
        self.assertEqual(self.check(records)["status"], "failed")
        self.capture.write_text('{"type":"capture_start","type":"cells"}\n')
        self.assertEqual(check_capture(REFERENCE, self.capture, "omp", self.token)["status"], "failed")

    def test_shutdown_after_complete_map_is_diagnostic_only(self):
        (self.root / "omp.log").write_text("TFile::Close\nTROOT::EndOfProcessCleanups")
        result = self.check(self.records[:-1], process_exit=139)
        self.assertEqual(result["failure_stage"], "root_shutdown")
        self.assertEqual(result["failure_category"], "execution_failure")
        self.assertEqual(result["execution_status"], "failed")
        self.assertEqual(result["capture_status"], "incomplete")
        self.assertEqual(result["numerical_status"], "passed")
        self.assertEqual(result["matched_cell_ids"], 46)
        self.assertEqual(result["status"], "failed")
        with self.assertRaises(ValueError):
            read_capture(self.capture.read_bytes(), "omp", self.token)
        for change in ({"target_submits": 0}, {"target_devices": []}, {"target_devices": [True]},
                       {"offload_evidence": "cuda-launch-kernel"}, {"device_copy": False}):
            records = deepcopy(self.records)
            records[1].update(change)
            result = self.check(records)
            self.assertEqual(result["numerical_status"], "passed")
            self.assertEqual(result["offload_status"], "unverified")
            self.assertEqual(result["failure_category"], "offload_failure")
            self.assertEqual(result["status"], "failed")

    def test_failed_process_or_log_capture_never_pass(self):
        for args, category in [({"process_exit": 7}, "execution_failure"),
                               ({"process_exit": 124}, "execution_failure"),
                               ({"process_exit": 124, "shell_timeout": True}, "timeout"),
                               ({"log_exit": 1}, "capture_failure")]:
            report = self.check(**args)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["failure_category"], category)

    def test_capture_exit_requires_both_marker_and_exit_code(self):
        self.assertEqual(self.check([], process_exit=86)["failure_category"], "execution_failure")
        (self.root / "omp.log").write_text("FastCalo capture failed: cannot write cell map\n")
        self.assertEqual(self.check([], process_exit=86)["failure_category"], "capture_failure")
        self.assertEqual(self.check([], process_exit=139)["failure_category"], "execution_failure")

    def test_wrong_call_context_and_missing_reference_are_distinct(self):
        self.records[1]["nhits"] += 1
        self.assertEqual(self.check()["failure_category"], "input_mismatch")
        report = check_capture(self.root / "missing.json", self.capture, "omp", self.token)
        self.assertEqual(report["failure_category"], "infrastructure_failure")

    def test_summary_requires_both_current_successful_backend_reports(self):
        for mode in ("cuda", "omp"):
            report = {"kind": "fastcalo_cell_energy", "backend": mode, "status": "passed", "errors": []}
            (self.root / f"{mode}-comparison.json").write_text(json.dumps(report))
        self.assertEqual(summarize(self.root, 0, 0)["status"], "passed")
        self.assertEqual(summarize(self.root, 0, 1)["status"], "failed")
        (self.root / "omp-comparison.json").unlink()
        self.assertEqual(summarize(self.root, 0, 0)["status"], "failed")


@unittest.skipUnless(shutil.which("g++"), "requires a host C++ compiler")
class FastCaloNativeCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="fastcalo-native-")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        header = '''#pragma once
struct Cell_E { unsigned long cellid; float energy; };
struct Chain0_Args { int cs=1; int pdgId=11; unsigned maxhitct=2000; int* hitcells_ct=nullptr; Cell_E* hitcells_E_h=nullptr; };
namespace CaloGpuGeneral { void simulate_hits(float, int, Chain0_Args&); }
'''
        (cls.root / "Args.h").write_text(header)
        cells = json.loads(REFERENCE.read_text())["cells"]
        initializer = ",".join("{" + str(c["cell_id"]) + "UL," + str(c["energy"]) + "f}" for c in cells)
        backend = '''#include "Args.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
extern "C" int cudaMemcpy(void* d,const void* s,size_t n,int) { std::memcpy(d,s,n); return 0; }
extern "C" int cudaMemcpyAsync(void* d,const void* s,size_t n,int,void*) { std::memcpy(d,s,n); return 0; }
extern "C" int cudaStreamSynchronize(void*) { return 0; }
struct Dimensions { unsigned x,y,z; };
extern "C" int cudaLaunchKernel(const void*,Dimensions,Dimensions,void**,size_t,void*) { return 0; }
extern "C" int cudaGetDevice(int* d) { *d=0; return 0; }
extern "C" int cudaGetDeviceCount(int* d) { *d=1; return 0; }
extern "C" int __tgt_target_kernel(void*,long,int,int,void*,void*) { return 0; }
extern "C" int omp_get_num_devices() { return 1; }
extern "C" int omp_get_initial_device() { return -1; }
extern "C" int omp_target_memcpy(void* d,const void* s,size_t n,size_t a,size_t b,int,int) {
  std::memcpy(static_cast<char*>(d)+a,static_cast<const char*>(s)+b,n); return 0;
}
namespace CaloGpuGeneral {
void simulate_hits(float,int,Chain0_Args& args) {
  Cell_E reference[] = {INITIALIZER};
  std::vector<Cell_E> cells(reference, reference+46);
  const char* action=std::getenv("ACTION");
  if (std::strcmp(action,"seven")==0) cells.resize(7);
  if (std::strcmp(action,"bad")==0) cells[0].energy+=1;
  if (std::strcmp(action,"duplicate")==0) cells[0].cellid=cells[1].cellid;
  if (std::strcmp(action,"nan")==0) cells[0].energy=std::numeric_limits<float>::quiet_NaN();
  if (std::strcmp(action,"reverse")==0) std::reverse(cells.begin(),cells.end());
  int count=cells.size(), host_count=0;
  static Cell_E host_cells[100];
  args.hitcells_ct=&count;
  args.hitcells_E_h=host_cells;
  if (std::strcmp(action,"host")!=0) {
    if (std::strcmp(std::getenv("MODE"),"omp")==0) __tgt_target_kernel(nullptr,0,1,1,nullptr,nullptr);
    else cudaLaunchKernel(nullptr,{1,1,1},{1,1,1},nullptr,0,nullptr);
  }
  if (std::strcmp(std::getenv("MODE"),"omp")==0) {
    Cell_E intermediate[100];
    omp_target_memcpy(&host_count,&count,sizeof(int),0,0,-1,0);
    omp_target_memcpy(intermediate,cells.data(),count*sizeof(Cell_E),0,0,-1,0);
    std::copy(intermediate,intermediate+host_count,host_cells);
  } else if (std::strcmp(action,"async")==0) {
    cudaMemcpyAsync(&host_count,&count,sizeof(int),2,nullptr);
    cudaMemcpyAsync(host_cells,cells.data(),count*sizeof(Cell_E),2,nullptr);
  } else {
    cudaMemcpy(&host_count,&count,sizeof(int),2);
    cudaMemcpy(host_cells,cells.data(),count*sizeof(Cell_E),2);
  }
  std::puts("Test Complete");
  if (std::strcmp(action,"early")==0) std::_Exit(0);
  if (std::strcmp(action,"exit")==0) std::exit(0);
}
}
'''.replace("INITIALIZER", initializer)
        (cls.root / "backend.cxx").write_text(backend)
        (cls.root / "main.cxx").write_text('''#include "Args.h"
#include <cstdlib>
#include <cstring>
int main() {
  if (std::getenv("LD_PRELOAD") || std::getenv("FASTCALO_CAPTURE_TOKEN")) return 12;
  if (std::system("true") != 0) return 13;
  const char* action=std::getenv("ACTION");
  if (std::strcmp(action,"none")!=0) {
    Chain0_Args args;
    CaloGpuGeneral::simulate_hits(9.79155f,1220,args);
    CaloGpuGeneral::simulate_hits(9.79155f,1220,args);
  }
  return std::strcmp(action,"nonzero")==0 ? 7 : 0;
}
''')
        compiler = shutil.which("g++")
        for command in (
            [compiler, "-std=c++17", "-shared", "-fPIC", "-pthread", "-I", str(cls.root), str(PROBE), "-o", str(cls.root / "probe.so"), "-ldl"],
            [compiler, "-std=c++17", "-shared", "-fPIC", str(cls.root / "backend.cxx"), "-o", str(cls.root / "libbackend.so")],
            [compiler, "-std=c++17", str(cls.root / "main.cxx"), "-L", str(cls.root), "-lbackend", "-Wl,-rpath,$ORIGIN", "-o", str(cls.root / "simulation")],
        ):
            subprocess.run(command, check=True, capture_output=True, text=True)

    def capture(self, mode="cuda", action="valid"):
        token = secrets.token_hex(16)
        path = self.root / (token + ".jsonl")
        env = {**os.environ, "MODE": mode, "ACTION": action, "LD_PRELOAD": str(self.root / "probe.so"),
               "FASTCALO_CUDA_RUNTIME": str(self.root / "libbackend.so"),
               "FASTCALO_OMP_RUNTIME": str(self.root / "libbackend.so"),
               "FASTCALO_CAPTURE_PATH": str(path), "FASTCALO_CAPTURE_TOKEN": token, "FASTCALO_CAPTURE_BACKEND": mode}
        process = subprocess.run([str(self.root / "simulation")], env=env, capture_output=True, text=True, timeout=5)
        return check_capture(REFERENCE, path, mode, token, process.returncode), path

    def test_native_cuda_and_omp_capture_actual_results_and_normal_completion(self):
        for mode in ("cuda", "omp"):
            for action in ("valid", "reverse"):
                with self.subTest(mode=mode, action=action):
                    result, path = self.capture(mode, action)
                    self.assertEqual(result["status"], "passed", result)
                    self.assertEqual(result["observed_gpu_calls"], 2)
                    self.assertEqual(result["actual_cells"], 46)
                    self.assertEqual(len(path.read_text().splitlines()), 3)
        self.assertEqual(self.capture("cuda", "async")[0]["status"], "passed")

    def test_success_markers_wrong_data_missing_calls_and_early_exit_fail(self):
        for mode in ("cuda", "omp"):
            for action in ("host", "seven", "bad", "duplicate", "nan", "none", "early", "exit", "nonzero"):
                with self.subTest(mode=mode, action=action):
                    result, _ = self.capture(mode, action)
                    self.assertEqual(result["status"], "failed", result)


if __name__ == "__main__":
    unittest.main()
