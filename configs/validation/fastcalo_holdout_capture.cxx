// Trusted all-call observer. Compile against the original, frozen ABI headers.
// No expected energies, event selectors, or acceptance decisions are embedded.
#include "Args.h"
#include <omp-tools.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <pthread.h>
#include <string>
#include <vector>
#include <cstdint>
#include <unistd.h>

namespace {
FILE* output = nullptr;
pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
pid_t owner = 0;
char token[33] = {}, backend[8] = {};
char trusted_runtime[4096] = {};
unsigned long calls = 0, returned = 0;
std::atomic<bool> tool_ready{false};
std::atomic<unsigned long> all_submits{0};
std::atomic<unsigned long long> all_devices{0};
std::atomic<unsigned long> runtime_submits{0};
std::atomic<unsigned long long> runtime_devices{0};
enum class BackendState { ready, entered, forwarding, forwarded, returned };
struct Context {
  Chain0_Args* args;
  int count = -1;
  unsigned count_copies = 0;
  bool device_copy = false;
  BackendState state = BackendState::ready;
  const char* backend_namespace = nullptr;
  Chain0_Args* backend_args = nullptr;
  const void* random_input = nullptr;
  int hits = 0;
  std::string input;
  std::atomic<unsigned long> submits{0};
  std::atomic<unsigned long long> devices{0};
  std::atomic<unsigned long> runtime_submits{0};
  unsigned long inner_submits = 0, inner_runtime_submits = 0;
  unsigned inner_copies = 0;
};
thread_local Context* active = nullptr;
std::map<ompt_id_t, Context*>& targets() {
  static std::map<ompt_id_t, Context*> value;
  return value;
}
[[noreturn]] void fatal(const char* reason) {
  std::fprintf(stderr, "FastCalo holdout capture failed: %s\n", reason);
  std::_Exit(86);
}
template<class F> F next(const char* name) {
  void* symbol = dlsym(RTLD_NEXT, name);
  if (!symbol) fatal(name);
  return reinterpret_cast<F>(symbol);
}
void finish() {
  if (getpid() != owner || !output) return;
  pthread_mutex_lock(&lock);
  std::fprintf(output, "{\"type\":\"capture_end\",\"token\":\"%s\",\"calls\":%lu,\"returned_calls\":%lu,\"ompt_initialized\":%s,\"ompt_target_submits\":%lu,\"ompt_device_mask\":%llu,\"runtime_target_submits\":%lu,\"runtime_device_mask\":%llu}\n",
               token, calls, returned, tool_ready ? "true" : "false", all_submits.load(), all_devices.load(), runtime_submits.load(), runtime_devices.load());
  if (std::fclose(output) != 0) fatal("cannot finish capture");
  output = nullptr;
  pthread_mutex_unlock(&lock);
}
__attribute__((constructor)) void start() {
  const char* path = std::getenv("FASTCALO_CAPTURE_PATH");
  const char* nonce = std::getenv("FASTCALO_CAPTURE_TOKEN");
  const char* mode = std::getenv("FASTCALO_CAPTURE_BACKEND");
  if (!path || !nonce || !mode || std::strlen(nonce) != 32 ||
      std::strspn(nonce, "0123456789abcdef") != 32 ||
      (std::strcmp(mode, "cuda") && std::strcmp(mode, "omp"))) fatal("invalid configuration");
  std::strcpy(token, nonce); std::strcpy(backend, mode); owner = getpid();
  const char* runtime = std::getenv("FASTCALO_OMP_RUNTIME");
  if (runtime && runtime[0] == '/' && std::strlen(runtime) < sizeof(trusted_runtime)) std::strcpy(trusted_runtime, runtime);
  int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0 || !(output = fdopen(fd, "w"))) fatal("output must be a fresh file");
  std::fprintf(output, "{\"type\":\"capture_start\",\"schema_version\":2,\"selection\":\"all_calls\",\"backend\":\"%s\",\"token\":\"%s\"}\n", backend, token);
  if (std::fflush(output) || std::atexit(finish)) fatal("cannot initialize capture");
  // Keep the observer in this process; ROOT may exec unrelated helpers.
  unsetenv("LD_PRELOAD"); unsetenv("FASTCALO_CAPTURE_PATH");
  unsetenv("FASTCALO_CAPTURE_TOKEN"); unsetenv("FASTCALO_CAPTURE_BACKEND");
  unsetenv("OMP_TOOL_LIBRARIES");
  unsetenv("FASTCALO_OMP_RUNTIME");
}
void observe_count(void* dst, const void* src, size_t bytes, bool device_copy) {
  if (getpid() == owner && active && src == active->args->hitcells_ct && bytes == sizeof(int)) {
    std::memcpy(&active->count, dst, sizeof(int));
    ++active->count_copies;
    active->device_copy = device_copy;
  }
}
std::string random_hash(Chain0_Args& args, int nhits) {
  if (nhits < 0 || nhits > MAXHITS || !args.rand) fatal("invalid random-number input");
  std::vector<float> values(static_cast<size_t>(nhits) * 3);
  size_t bytes = values.size() * sizeof(float);
  if (!std::strcmp(backend, "cuda")) {
    using Copy = int (*)(void*, const void*, size_t, int);
    if (next<Copy>("cudaMemcpy")(values.data(), args.rand, bytes, 2)) fatal("cannot read CUDA random input");
  } else {
    using Copy = int (*)(void*, const void*, size_t, size_t, size_t, int, int);
    using Device = int (*)();
    int host = next<Device>("omp_get_initial_device")();
    int device = next<Device>("omp_get_default_device")();
    if (host == device || next<Copy>("omp_target_memcpy")(values.data(), args.rand, bytes, 0, 0, host, device))
      fatal("cannot read OpenMP device random input");
  }
  for (float value : values) if (!std::isfinite(value)) fatal("nonfinite random input");
  static void* crypto = [] {
    void* handle = dlopen("libcrypto.so.3", RTLD_NOW | RTLD_LOCAL);
    if (!handle) handle = dlopen("libcrypto.so.1.1", RTLD_NOW | RTLD_LOCAL);
    if (!handle) fatal("libcrypto SHA256 unavailable");
    return handle;
  }();
  using Sha = unsigned char* (*)(const unsigned char*, size_t, unsigned char*);
  static Sha sha = reinterpret_cast<Sha>(dlsym(crypto, "SHA256"));
  if (!sha) fatal("SHA256 unavailable");
  unsigned char digest[32]; char hex[65];
  sha(reinterpret_cast<const unsigned char*>(values.data()), bytes, digest);
  for (int i = 0; i < 32; ++i) std::sprintf(hex + 2*i, "%02x", digest[i]);
  return std::string(hex, 64);
}
void target_callback(ompt_target_t, ompt_scope_endpoint_t endpoint, int device,
                     ompt_data_t*, ompt_id_t id, const void*) {
  if (getpid() != owner) return;
  pthread_mutex_lock(&lock);
  if (endpoint == ompt_scope_begin && device >= 0 && device < 63) {
    targets()[id] = active;
    all_devices.fetch_or(1ULL << device);
    if (active) active->devices.fetch_or(1ULL << device);
  } else if (endpoint == ompt_scope_end) targets().erase(id);
  pthread_mutex_unlock(&lock);
}
void submit_callback(ompt_id_t target, ompt_id_t, unsigned int) {
  if (getpid() != owner) return;
  pthread_mutex_lock(&lock);
  auto found = targets().find(target);
  if (found != targets().end()) {
    all_submits.fetch_add(1);
    if (found->second) found->second->submits.fetch_add(1);
  }
  pthread_mutex_unlock(&lock);
}
int initialize_tool(ompt_function_lookup_t lookup, int, ompt_data_t*) {
  auto set = reinterpret_cast<ompt_set_callback_t>(lookup("ompt_set_callback"));
  if (!set) return 0;
  auto target = set(ompt_callback_target, reinterpret_cast<ompt_callback_t>(target_callback));
  auto submit = set(ompt_callback_target_submit, reinterpret_cast<ompt_callback_t>(submit_callback));
  tool_ready = target >= ompt_set_sometimes && submit >= ompt_set_sometimes;
  return tool_ready ? 1 : 0;
}
void finalize_tool(ompt_data_t*) {}
} // namespace

extern "C" ompt_start_tool_result_t* ompt_start_tool(unsigned int, const char*) {
  static ompt_start_tool_result_t result{initialize_tool, finalize_tool, {0}};
  return &result;
}
// LLVM 18 ABI: llvmorg-18.1.3/openmp/libomptarget/include/omptarget.h.
// A zero return means execution was transferred to a target device. Resolve
// the implementation from the controller-pinned library, never a port shim.
extern "C" int __tgt_target_kernel(void* loc, int64_t device, int32_t teams,
                                    int32_t threads, void* host, void* args) {
  using F = int (*)(void*, int64_t, int32_t, int32_t, void*, void*);
  static F real = [] {
    if (!trusted_runtime[0]) fatal("trusted LLVM runtime path is required");
    void* handle = dlopen(trusted_runtime, RTLD_NOW | RTLD_LOCAL);
    if (!handle) fatal("trusted LLVM runtime unavailable");
    void* symbol = dlsym(handle, "__tgt_target_kernel");
    if (!symbol || symbol == reinterpret_cast<void*>(__tgt_target_kernel)) fatal("invalid LLVM kernel entry");
    return reinterpret_cast<F>(symbol);
  }();
  int status = real(loc, device, teams, threads, host, args);
  if (status == 0 && getpid() == owner) {
    using Device = int (*)();
    int actual = device < 0 ? next<Device>("omp_get_default_device")() : static_cast<int>(device);
    int initial = next<Device>("omp_get_initial_device")();
    int count = next<Device>("omp_get_num_devices")();
    if (actual >= 0 && actual < count && actual != initial && actual < 63) {
      runtime_submits.fetch_add(1); runtime_devices.fetch_or(1ULL << actual);
      if (active) { active->runtime_submits.fetch_add(1); active->devices.fetch_or(1ULL << actual); }
    }
  }
  return status;
}
extern "C" int cudaMemcpy(void* dst, const void* src, size_t bytes, int kind) {
  using F = int (*)(void*, const void*, size_t, int);
  int status = next<F>("cudaMemcpy")(dst, src, bytes, kind);
  if (!status && (kind == 2 || kind == 4)) observe_count(dst, src, bytes, true);
  return status;
}
extern "C" int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, void* stream) {
  using F = int (*)(void*, const void*, size_t, int, void*);
  int status = next<F>("cudaMemcpyAsync")(dst, src, bytes, kind, stream);
  if (!status && active && (kind == 2 || kind == 4)) {
    using Sync = int (*)(void*);
    if (next<Sync>("cudaStreamSynchronize")(stream)) fatal("asynchronous copy failed");
    observe_count(dst, src, bytes, true);
  }
  return status;
}
extern "C" int omp_target_memcpy(void* dst, const void* src, size_t bytes, size_t dst_offset,
                                  size_t src_offset, int dst_device, int src_device) {
  using F = int (*)(void*, const void*, size_t, size_t, size_t, int, int);
  int status = next<F>("omp_target_memcpy")(dst, src, bytes, dst_offset, src_offset, dst_device, src_device);
  if (!status && active && src_offset == 0) {
    using Device = int (*)();
    int host = next<Device>("omp_get_initial_device")();
    if (dst_device == host) observe_count(static_cast<char*>(dst) + dst_offset, src, bytes, src_device != host);
  }
  return status;
}
namespace {
using SimulateHits = void (*)(float, int, Chain0_Args&);

std::string capture_input(float energy, int nhits, Chain0_Args& args) {
  auto hash = random_hash(args, nhits);
  char text[2048];
  int length = std::snprintf(text, sizeof(text),
    "{\"energy_per_hit\":%.9g,\"nhits\":%d,\"calo_sample\":%d,\"pdg_id\":%d,\"charge\":%.17g,\"phi_symmetric\":%s,\"ncells\":%lu,\"extrap_weight\":%.9g,\"extrapolation\":[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g],\"rng_sha256\":\"%s\"}",
    static_cast<double>(energy), nhits, args.cs, args.pdgId, args.charge,
    args.is_phi_symmetric ? "true" : "false", args.ncells, static_cast<double>(args.extrapWeight),
    args.extrapol_eta_ent, args.extrapol_phi_ent, args.extrapol_r_ent, args.extrapol_z_ent,
    args.extrapol_eta_ext, args.extrapol_phi_ext, args.extrapol_r_ext, args.extrapol_z_ext, hash.c_str());
  if (length < 0 || static_cast<size_t>(length) >= sizeof(text)) fatal("input context overflow");
  return text;
}

// One logical backend per host call. An OpenMP compatibility wrapper may
// delegate once to the other ABI while its own stack frame is still active.
void observe_backend(SimulateHits real, const char* name, float energy, int nhits, Chain0_Args& args) {
  if (getpid() != owner || !active) return real(energy, nhits, args);
  Context& call = *active;
  if (call.state == BackendState::ready) {
    call.state = BackendState::entered;
    call.backend_namespace = name;
    call.backend_args = &args;
    call.random_input = args.rand;
    call.hits = nhits;
    call.input = capture_input(energy, nhits, args);
    real(energy, nhits, args);
    if (call.state == BackendState::forwarded &&
        (call.submits != call.inner_submits || call.runtime_submits != call.inner_runtime_submits ||
         call.count_copies != call.inner_copies))
      fatal("ambiguous kernel invocation after forwarding");
    call.state = BackendState::returned;
    return;
  }
  if (call.state != BackendState::entered || std::strcmp(backend, "omp") ||
      !std::strcmp(call.backend_namespace, name) || call.submits || call.runtime_submits || call.count_copies)
    fatal("ambiguous kernel invocation");
  if (&args != call.backend_args || nhits != call.hits || args.rand != call.random_input ||
      capture_input(energy, nhits, args) != call.input)
    fatal("changed forwarded simulation input");
  call.state = BackendState::forwarding;
  call.backend_namespace = name;
  real(energy, nhits, args);
  call.inner_submits = call.submits.load();
  call.inner_runtime_submits = call.runtime_submits.load();
  call.inner_copies = call.count_copies;
  call.state = BackendState::forwarded;
}
} // namespace
namespace CaloGpuGeneral_cu {
void simulate_hits(float energy, int nhits, Chain0_Args& args) {
  static SimulateHits real = next<SimulateHits>("_ZN17CaloGpuGeneral_cu13simulate_hitsEfiR11Chain0_Args");
  observe_backend(real, "CaloGpuGeneral_cu", energy, nhits, args);
}
}
namespace CaloGpuGeneral_omp {
void simulate_hits(float energy, int nhits, Chain0_Args& args) {
  if (getpid() == owner && active && std::strcmp(backend, "omp"))
    fatal("unexpected OpenMP backend in CUDA reference");
  static SimulateHits real = next<SimulateHits>("_ZN18CaloGpuGeneral_omp13simulate_hitsEfiR11Chain0_Args");
  observe_backend(real, "CaloGpuGeneral_omp", energy, nhits, args);
}
}
namespace CaloGpuGeneral {
void simulate_hits(float energy, int nhits, Chain0_Args& args) {
  using F = void (*)(float, int, Chain0_Args&);
  static F real = next<F>("_ZN14CaloGpuGeneral13simulate_hitsEfiR11Chain0_Args");
  if (getpid() != owner) { real(energy, nhits, args); return; }
  if (active) fatal("recursive host simulation");
  pthread_mutex_lock(&lock);
  if (!output) fatal("call after finalization");
  unsigned long index = calls++;
  pthread_mutex_unlock(&lock);
  Context context{&args};
  active = &context;
  real(energy, nhits, args);
  active = nullptr;
  int devices = 0, host = -1;
  if (!std::strcmp(backend, "omp")) {
    using Device = int (*)();
    devices = next<Device>("omp_get_num_devices")();
    host = next<Device>("omp_get_initial_device")();
  }
  pthread_mutex_lock(&lock);
  ++returned;
  if (context.state != BackendState::returned)
    fatal("missing backend simulate_hits call in CaloGpuGeneral_cu or CaloGpuGeneral_omp");
  if (!context.count_copies || context.count < 0 ||
      context.count > MAXHITCT || static_cast<unsigned>(context.count) > args.maxhitct || !args.hitcells_E_h)
    fatal("incomplete kernel input/output observation");
  const char* evidence = context.runtime_submits ? "llvm-target-kernel-v18" : "ompt";
  unsigned long submitted = context.runtime_submits ? context.runtime_submits.load() : context.submits.load();
  std::fprintf(output, "{\"type\":\"cells\",\"call_index\":%lu,\"backend_namespace\":\"%s\",\"input\":%s,\"device_copy\":%s,\"offload_evidence\":\"%s\",\"target_submits\":%lu,\"target_devices\":[",
               index, context.backend_namespace, context.input.c_str(), context.device_copy ? "true" : "false", evidence, submitted);
  bool first = true;
  for (int i = 0; i < devices && i < 63; ++i) if (i != host && (context.devices.load() & (1ULL << i))) {
    std::fprintf(output, "%s%d", first ? "" : ",", i); first = false;
  }
  std::fprintf(output, "],\"count\":%d,\"cells\":[", context.count);
  for (int i = 0; i < context.count; ++i) {
    const Cell_E& cell = args.hitcells_E_h[i];
    std::fprintf(output, "%s{\"cell_id\":%llu,\"energy\":", i ? "," : "", static_cast<unsigned long long>(cell.cellid));
    if (std::isfinite(cell.energy)) std::fprintf(output, "%.9g", static_cast<double>(cell.energy));
    else std::fprintf(output, "null");
    std::fprintf(output, "}");
  }
  std::fprintf(output, "]}\n");
  if (std::fflush(output)) fatal("cannot write cell map");
  pthread_mutex_unlock(&lock);
}
}
