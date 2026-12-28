"""Compiled ABI/OMPT fixtures, without requiring or pretending to use a GPU."""
import ctypes.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from agent_harness.holdout import OBSERVER, WORKER
from agent_harness.holdout_numerical import compare_all, read_all


ARGS = r'''
#pragma once
#define MAXHITS 200000
#define MAXHITCT 2000
struct Cell_E { unsigned long cellid; float energy; };
struct Chain0_Args {
 double extrapol_eta_ent=0,extrapol_phi_ent=0,extrapol_r_ent=0,extrapol_z_ent=0;
 double extrapol_eta_ext=0,extrapol_phi_ext=0,extrapol_r_ext=0,extrapol_z_ext=0;
 float extrapWeight=.5f; int pdgId=11; double charge=-1; int cs=1;
 bool is_phi_symmetric=false; float* rand=nullptr; int* hitcells_ct=nullptr;
 unsigned long ncells=100; unsigned int maxhitct=2000; Cell_E* hitcells_E_h=nullptr;
};
'''

STUB = r'''
#include "Args.h"
#include <omp-tools.h>
#include <cstdlib>
#include <cstring>
#include <cstdint>
static ompt_callback_target_t target=nullptr;
static ompt_callback_target_submit_t submit=nullptr;
static unsigned long sequence=0;
extern "C" ompt_set_result_t register_callback(ompt_callbacks_t which, ompt_callback_t callback) {
 if(which==ompt_callback_target) target=reinterpret_cast<ompt_callback_target_t>(callback);
 if(which==ompt_callback_target_submit) submit=reinterpret_cast<ompt_callback_target_submit_t>(callback);
 return ompt_set_always;
}
extern "C" ompt_interface_fn_t lookup_callback(const char*) {
 return reinterpret_cast<ompt_interface_fn_t>(register_callback);
}
extern "C" int cudaMemcpy(void* dst,const void* src,size_t n,int) {std::memcpy(dst,src,n);return 0;}
extern "C" int omp_target_memcpy(void* dst,const void* src,size_t n,size_t a,size_t b,int,int) {
 std::memcpy(static_cast<char*>(dst)+a,static_cast<const char*>(src)+b,n);return 0;
}
extern "C" int omp_get_initial_device(){return 1;}
extern "C" int omp_get_default_device(){return 0;}
extern "C" int omp_get_num_devices(){return 1;}
extern "C" int __tgt_target_kernel(void*,int64_t,int32_t,int32_t,void*,void*) {
 return std::getenv("STUB_RUNTIME_FAIL") ? -1 : 0;
}
bool use_omp(){auto v=std::getenv("OMP_TARGET_OFFLOAD");return v && !std::strcmp(v,"MANDATORY");}
static void simulate(Chain0_Args& a) {
 auto index=sequence++;
 if(std::getenv("STUB_EARLY_EXIT")) std::exit(0);
 auto id=index+1;
 if(use_omp() && std::getenv("STUB_RUNTIME")) {
   __tgt_target_kernel(nullptr,-1,1,1,nullptr,nullptr);
 } else if(use_omp() && !std::getenv("STUB_NO_KERNEL")) {
   if(target) target(ompt_target,ompt_scope_begin,0,nullptr,id,nullptr);
   if(submit) submit(id,1,1);
   if(submit && std::getenv("STUB_MULTI_KERNEL")) submit(id,2,1);
   if(target) target(ompt_target,ompt_scope_end,0,nullptr,id,nullptr);
 }
 *a.hitcells_ct=index==0?2:1;
 a.hitcells_E_h[0]={index==0?7UL:17UL,index==0?2.5f:4.0f};
 a.hitcells_E_h[1]={9,5.0f};
 if(std::getenv("STUB_BAD_CELL") && index==1) a.hitcells_E_h[0].energy+=1;
 int host_count=0;
 if(!std::getenv("STUB_NO_COPY")) {
   if(use_omp()) omp_target_memcpy(&host_count,a.hitcells_ct,sizeof(int),0,0,1,0);
   else cudaMemcpy(&host_count,a.hitcells_ct,sizeof(int),2);
 }
}
namespace CaloGpuGeneral_cu { void simulate_hits(float,int,Chain0_Args&); }
namespace CaloGpuGeneral_omp { void simulate_hits(float,int,Chain0_Args&); }
#ifndef OMP_ONLY
namespace CaloGpuGeneral_cu {
#ifdef FORWARD
// Route recursion through the exported symbol, as a direct self-call can
// bypass dynamic interposition even in an unoptimized shared library.
static void recurse(float e,int n,Chain0_Args& a) { simulate_hits(e,n,a); }
void simulate_hits(float e,int n,Chain0_Args& a) {
 if(std::getenv("STUB_RECURSE")) recurse(e,n,a);
 if(std::getenv("STUB_PRE_WORK")) simulate(a);
 if(std::getenv("STUB_ENERGY")) ++e;
 if(std::getenv("STUB_HITS")) --n;
 if(std::getenv("STUB_SCALAR")) ++a.cs;
 if(std::getenv("STUB_RNG")) a.rand[0]=.75f;
 auto copy=a;
 CaloGpuGeneral_omp::simulate_hits(e,n,std::getenv("STUB_ARGS")?copy:a);
 if(std::getenv("STUB_REPEAT")) CaloGpuGeneral_omp::simulate_hits(e,n,a);
 if(std::getenv("STUB_POST_WORK")) simulate(a);
}
#else
void simulate_hits(float,int,Chain0_Args& a) { simulate(a); }
#endif
}
#endif
#ifndef CU_ONLY
namespace CaloGpuGeneral_omp {
void simulate_hits(float e,int n,Chain0_Args& a) {
#ifdef REVERSE
 CaloGpuGeneral_cu::simulate_hits(e,n,a);
#else
#ifdef FORWARD
 if(std::getenv("STUB_CYCLE")) CaloGpuGeneral_cu::simulate_hits(e,n,a);
#endif
 simulate(a);
#endif
}
}
#endif
namespace CaloGpuGeneral {
void simulate_hits(float e,int n,Chain0_Args& a) {
 float randoms[6]={.1f,.2f,.3f,.4f,.5f,.6f}; static int count=0; static Cell_E cells[2];
 if(use_omp() && std::getenv("STUB_BAD_RNG")) randoms[0]=.125f;
 a.rand=randoms; a.hitcells_ct=&count; a.hitcells_E_h=cells;
 if(std::getenv("STUB_NO_BACKEND")) return;
#if !defined(OMP_ONLY) && !defined(REVERSE)
 CaloGpuGeneral_cu::simulate_hits(e,n,a);
#endif
#if !defined(CU_ONLY) && !defined(FORWARD)
 CaloGpuGeneral_omp::simulate_hits(e,n,a);
#endif
}
}
'''

MAIN = r'''
#include "Args.h"
#include <omp-tools.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
extern "C" ompt_interface_fn_t lookup_callback(const char*);
namespace CaloGpuGeneral {void simulate_hits(float,int,Chain0_Args&);}
int main(){
 using Tool=ompt_start_tool_result_t* (*)(unsigned int,const char*);
 auto tool=reinterpret_cast<Tool>(dlsym(RTLD_DEFAULT,"ompt_start_tool"));
 if(tool && !std::getenv("STUB_NO_TOOL")) tool(201811,"fixture")->initialize(lookup_callback,0,nullptr);
 std::puts("with entries = 10000");
 for(int i=0;i<2;++i){Chain0_Args args;CaloGpuGeneral::simulate_hits(2.5,2,args);}
}
'''


@unittest.skipUnless(shutil.which('g++'), 'requires a host C++ compiler')
class NativeObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates=list(Path('/usr/lib').glob('llvm-*/lib/clang/*/include/omp-tools.h'))
        candidates += list(Path('/home/atif/spack/opt/spack').glob('*/gcc-11.4.0/llvm-18*/lib/clang/*/include/omp-tools.h'))
        if not candidates or not ctypes.util.find_library('crypto'):
            raise unittest.SkipTest('requires trusted omp-tools.h and libcrypto')
        temporary=tempfile.TemporaryDirectory(prefix='holdout-native-')
        cls.addClassCleanup(temporary.cleanup);cls.root=Path(temporary.name)
        cls.include=cls.root/'include';cls.include.mkdir()
        (cls.include/'Args.h').write_text(ARGS)
        shutil.copyfile(candidates[0],cls.include/'omp-tools.h')
        (cls.root/'stub.cxx').write_text(STUB);(cls.root/'main.cxx').write_text(MAIN)
        common=['g++','-std=c++17','-I'+str(cls.include)]
        cls.observer=cls.root/'observer.so'
        subprocess.run(common+['-shared','-fPIC','-pthread',str(OBSERVER),'-o',str(cls.observer),'-ldl'],check=True,capture_output=True)
        cls.binaries = {}
        for name, flags in [('stub', ['-DCU_ONLY']), ('omp_only', ['-DOMP_ONLY']), ('both', []),
                            ('forward', ['-DFORWARD']), ('reverse', ['-DREVERSE'])]:
            library = cls.root / f'lib{name}.so'
            binary = cls.root / f'simulation-{name}'
            subprocess.run(common + flags + ['-shared', '-fPIC', str(cls.root/'stub.cxx'), '-o', str(library)],
                           check=True, capture_output=True)
            subprocess.run(common + [str(cls.root/'main.cxx'), '-L'+str(cls.root), '-l'+name,
                                     '-Wl,-rpath,'+str(cls.root), '-o', str(binary), '-ldl'],
                           check=True, capture_output=True)
            cls.binaries[name] = binary
        cls.binary = cls.binaries['stub']

    def run_capture(self,backend,*,variant='stub',**overrides):
        temporary=tempfile.TemporaryDirectory(prefix='holdout-observation-');self.addCleanup(temporary.cleanup)
        path=Path(temporary.name)/'capture.jsonl'
        env={**os.environ,'LD_PRELOAD':str(self.observer),'FASTCALO_CAPTURE_PATH':str(path),
             'FASTCALO_CAPTURE_TOKEN':'a'*32,'FASTCALO_CAPTURE_BACKEND':backend,
             'OMP_TARGET_OFFLOAD':'MANDATORY' if backend=='omp' else 'DEFAULT',**overrides}
        result=subprocess.run([str(self.binaries[variant])],env=env,capture_output=True,text=True,timeout=10)
        return result,path.read_bytes() if path.exists() else b''

    def test_actual_observer_interposes_both_abis_and_records_every_call(self):
        cuda,reference=self.run_capture('cuda')
        self.assertEqual(cuda.returncode,0,cuda.stderr)
        for variant, namespace in [('stub', 'CaloGpuGeneral_cu'), ('omp_only', 'CaloGpuGeneral_omp')]:
            with self.subTest(namespace=namespace):
                omp,actual=self.run_capture('omp',variant=variant)
                self.assertEqual(omp.returncode,0,omp.stderr)
                calls=read_all(actual,'omp','a'*32)
                self.assertEqual([len(c['cells']) for c in calls],[2,1])
                self.assertEqual([c['target_submits'] for c in calls],[1,1])
                comparison=compare_all(reference,actual,token='a'*32)
                self.assertEqual(comparison['status'],'passed',comparison)
                self.assertEqual([row['backend_namespace'] for row in comparison['calls']], [namespace, namespace])

    def test_forwarding_records_one_logical_call_with_all_inner_kernels(self):
        _, reference = self.run_capture('cuda')
        for variant, namespace in [('forward', 'CaloGpuGeneral_omp'), ('reverse', 'CaloGpuGeneral_cu')]:
            with self.subTest(variant=variant):
                result, actual = self.run_capture('omp', variant=variant, STUB_MULTI_KERNEL='1')
                self.assertEqual(result.returncode, 0, result.stderr)
                report = compare_all(reference, actual, token='a'*32)
                self.assertEqual(report['status'], 'passed', report)
                self.assertEqual([(r['backend_namespace'], r['target_submits']) for r in report['calls']],
                                 [(namespace, 2), (namespace, 2)])
                for flag in ('STUB_NO_KERNEL', 'STUB_NO_COPY'):
                    _, actual = self.run_capture('omp', variant=variant, **{flag: '1'})
                    self.assertEqual(compare_all(reference, actual, token='a'*32)['status'], 'failed')

    def test_forwarding_rejects_ambiguity_and_changed_inputs(self):
        for flag in ('RECURSE', 'CYCLE', 'REPEAT', 'PRE_WORK', 'POST_WORK', 'ENERGY', 'HITS',
                     'SCALAR', 'RNG', 'ARGS'):
            with self.subTest(flag=flag):
                result, actual = self.run_capture('omp', variant='forward', **{'STUB_'+flag: '1'})
                self.assertEqual(result.returncode, 86, result.stderr)
                self.assertIn('FastCalo holdout capture failed:', result.stderr)
                with self.assertRaises(ValueError):
                    read_all(actual, 'omp', 'a'*32)

    def test_each_host_call_requires_exactly_one_compatible_backend(self):
        for backend, variant, options, reason in (
                ('omp', 'both', {}, 'ambiguous kernel invocation'),
                ('omp', 'stub', {'STUB_NO_BACKEND': '1'}, 'missing backend simulate_hits'),
                ('cuda', 'omp_only', {}, 'unexpected OpenMP backend'),
                ('cuda', 'forward', {}, 'unexpected OpenMP backend')):
            with self.subTest(reason=reason):
                result, actual = self.run_capture(backend, variant=variant, **options)
                self.assertEqual(result.returncode, 86)
                self.assertIn(reason, result.stderr)
                with self.assertRaises(ValueError):
                    read_all(actual, backend, 'a'*32)

    def test_cpu_only_no_tool_and_early_exit_are_rejected(self):
        for key in ('STUB_NO_KERNEL','STUB_NO_TOOL','STUB_EARLY_EXIT','STUB_NO_COPY'):
            with self.subTest(key=key):
                result,actual=self.run_capture('omp',**{key:'1'})
                with self.assertRaises(ValueError): read_all(actual,'omp','a'*32)

    def test_random_stream_and_later_call_output_corruption_are_detected(self):
        _,reference=self.run_capture('cuda')
        for key in ('STUB_BAD_RNG','STUB_BAD_CELL'):
            with self.subTest(key=key):
                result,actual=self.run_capture('omp',**{key:'1'})
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertEqual(compare_all(reference,actual,token='a'*32)['status'],'failed')

    def test_llvm_runtime_evidence_requires_successful_real_target_entry(self):
        _,reference=self.run_capture('cuda')
        for fail in (False,True):
            env={'STUB_RUNTIME':'1','STUB_NO_TOOL':'1','FASTCALO_OMP_RUNTIME':str(self.root/'libstub.so')}
            if fail: env['STUB_RUNTIME_FAIL']='1'
            result,actual=self.run_capture('omp',**env)
            self.assertEqual(result.returncode,0,result.stderr)
            report=compare_all(reference,actual,token='a'*32)
            self.assertEqual(report['status'],'failed' if fail else 'passed',report)

    def test_real_worker_configures_fresh_build_and_ignores_submitted_setup_script(self):
        temporary=tempfile.TemporaryDirectory(prefix='holdout-worker-');self.addCleanup(temporary.cleanup)
        root=Path(temporary.name);project=root/'project';(project/'FastCaloSimAnalyzer').mkdir(parents=True)
        build=root/'build';build.mkdir();output=root/'output';output.mkdir();data=root/'data';data.mkdir()
        setup=root/'ROOT/bin/thisroot.sh';setup.parent.mkdir(parents=True);setup.write_text('export FIXTURE_ROOT_READY=1\n')
        cmake=root/'cmake'
        cmake.write_text(f'''#!/usr/bin/python3
import json,pathlib,shutil,sys
a=sys.argv[1:]
if a[0]!='--build':
 b=pathlib.Path(a[a.index('-B')+1]);s=a[a.index('-S')+1];p=b/'fixture'
 (p/'bin').mkdir(parents=True,exist_ok=True);(p/'lib').mkdir(exist_ok=True)
 shutil.copyfile({str(self.binary)!r},p/'bin/runTFCSSimulation');(p/'bin/runTFCSSimulation').chmod(0o700)
 (p/'setup.sh').write_text('exit 99\\n')
 values={{'CMAKE_HOME_DIRECTORY':s,'CMAKE_LIBRARY_OUTPUT_DIRECTORY':str(p/'lib'),'ENABLE_GPU':'OFF','ENABLE_OMPGPU':'ON','RNDGEN_CPU':'OFF'}}
 (b/'CMakeCache.txt').write_text(''.join(k+':STRING='+v+'\\n' for k,v in values.items()))
''');cmake.chmod(0o700)
        config={'toolchain':{'cmake':str(cmake),'cc':'/usr/bin/true','cxx':'/usr/bin/true','nvcc':'/usr/bin/true',
                            'root':str(setup.parent.parent),'cxx_flags':'','cuda_flags':'','build_type':'Release','make':'/usr/bin/true'},
                'project':str(project),'build':str(build),'data':str(data),'backend':'omp','jobs':1,
                'controls':{'first_event':7,'seed':99173,'n_events':1},'observer':str(self.observer),
                'capture':str(output/'capture.jsonl'),'token':'a'*32}
        document=root/'input.json';document.write_text(json.dumps(config))
        result=subprocess.run(['/usr/bin/python3','-I',str(WORKER),str(document)],capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertEqual(len(read_all((output/'capture.jsonl').read_bytes(),'omp','a'*32)),2)


if __name__=='__main__': unittest.main()
