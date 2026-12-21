// Harness-owned Linux/ELF observer. No reference energies or pass decisions here.
// Build against the port's POD interface; missing/interposed interfaces fail closed.
#include "Args.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <cstdint>
#include <limits.h>
#include <unistd.h>

namespace {
FILE* output = nullptr;
pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
pid_t owner = 0;
char token[33] = {};
char backend[8] = {};
char cuda_runtime[PATH_MAX] = {}, omp_runtime[PATH_MAX] = {};
unsigned long calls = 0, returned = 0;
bool selected_calls[2] = {true, false};
struct Context {
  Chain0_Args* args;
  bool selected;
  int count = -1;
  bool count_observed = false;
  unsigned long submits = 0;
  uint64_t devices = 0;
};
thread_local Context* active = nullptr;

[[noreturn]] void fatal(const char* reason) {
  std::fprintf(stderr, "FastCalo capture failed: %s\n", reason);
  std::_Exit(86);
}

template<class F> F next(const char* name) {
  void* symbol = dlsym(RTLD_NEXT, name);
  if (!symbol) fatal(name);
  return reinterpret_cast<F>(symbol);
}

// Use the configured runtime entry points even when a submitted library
// defines a symbol with the same name.
void save_runtime(const char* variable, char* path) {
  const char* value = std::getenv(variable);
  if (value && value[0] == '/' && std::strlen(value) < PATH_MAX) std::strcpy(path, value);
  unsetenv(variable);
}

template<class F> F runtime(const char* path, const char* name) {
  if (!path[0]) fatal("missing trusted device runtime");
  void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) fatal(path);
  void* symbol = dlsym(library, name);
  if (!symbol) fatal(name);
  return reinterpret_cast<F>(symbol);
}

void submitted(int device, int count) {
  if (active && active->selected && device >= 0 && device < count && device < 63) {
    ++active->submits;
    active->devices |= 1ULL << device;
  }
}

void finish() {
  if (getpid() != owner || !output) return;
  pthread_mutex_lock(&lock);
  std::fprintf(output, "{\"type\":\"capture_end\",\"token\":\"%s\",\"calls\":%lu,\"returned_calls\":%lu}\n",
               token, calls, returned);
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
      (std::strcmp(mode, "cuda") != 0 && std::strcmp(mode, "omp") != 0))
    fatal("missing or invalid capture configuration");
  std::strcpy(token, nonce);
  std::strcpy(backend, mode);
  save_runtime("FASTCALO_CUDA_RUNTIME", cuda_runtime);
  save_runtime("FASTCALO_OMP_RUNTIME", omp_runtime);
  if (const char* selection = std::getenv("FASTCALO_CAPTURE_CALLS")) {
    if (!std::strcmp(selection, "2")) selected_calls[0] = false;
    else if (std::strcmp(selection, "1") && std::strcmp(selection, "1,2")) fatal("invalid public call selection");
    selected_calls[1] = std::strcmp(selection, "1") != 0;
  }
  owner = getpid();
  int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) fatal("capture output must be a fresh file");
  output = fdopen(fd, "w");
  if (!output) fatal("cannot open capture stream");
  std::fprintf(output, "{\"type\":\"capture_start\",\"schema_version\":%d,\"backend\":\"%s\",\"token\":\"%s\",\"pid\":%ld}\n",
               selected_calls[1] ? 2 : 1, backend, token, static_cast<long>(owner));
  if (std::fflush(output) != 0 || std::atexit(finish) != 0) fatal("cannot initialize capture");
  // ROOT may launch helper programs. They must not preload another observer.
  unsetenv("LD_PRELOAD");
  unsetenv("FASTCALO_CAPTURE_PATH");
  unsetenv("FASTCALO_CAPTURE_TOKEN");
  unsetenv("FASTCALO_CAPTURE_BACKEND");
  unsetenv("FASTCALO_CAPTURE_CALLS");
}

void observe_count(void* dst, const void* src, size_t bytes) {
  if (getpid() != owner || !active || !active->selected) return;
  if (src == active->args->hitcells_ct && bytes == sizeof(int)) {
    std::memcpy(&active->count, dst, sizeof(int));
    active->count_observed = true;
  }
}
} // namespace

// CUDA dim3 is three consecutive unsigned integers passed by value.
struct Dimensions { unsigned x, y, z; };
extern "C" int cudaLaunchKernel(const void* fn, Dimensions grid, Dimensions block,
                                  void** args, size_t shared, void* stream) {
  using Launch = decltype(&cudaLaunchKernel);
  static Launch real = runtime<Launch>(cuda_runtime, "cudaLaunchKernel");
  int status = real(fn, grid, block, args, shared, stream);
  if (!status && active && !std::strcmp(backend, "cuda")) {
    using Get = int (*)(int*);
    static Get get = runtime<Get>(cuda_runtime, "cudaGetDevice");
    static Get count = runtime<Get>(cuda_runtime, "cudaGetDeviceCount");
    int device, total;
    if (!get(&device) && !count(&total)) submitted(device, total);
  }
  return status;
}

// The managed profile uses the LLVM 18 libomptarget ABI.
extern "C" int __tgt_target_kernel(void* loc, int64_t device, int32_t teams,
                                   int32_t threads, void* host, void* args) {
  using Launch = decltype(&__tgt_target_kernel);
  static Launch real = runtime<Launch>(omp_runtime, "__tgt_target_kernel");
  int status = real(loc, device, teams, threads, host, args);
  if (!status && active && !std::strcmp(backend, "omp")) {
    using Get = int (*)();
    if (device == -1) device = next<Get>("omp_get_default_device")();
    if (device >= 0 && device < 63 && device != next<Get>("omp_get_initial_device")())
      submitted(static_cast<int>(device), next<Get>("omp_get_num_devices")());
  }
  return status;
}

extern "C" int cudaMemcpy(void* dst, const void* src, size_t bytes, int kind) {
  using F = int (*)(void*, const void*, size_t, int);
  static F real = next<F>("cudaMemcpy");
  int status = real(dst, src, bytes, kind);
  if (status == 0 && (kind == 2 || kind == 4)) observe_count(dst, src, bytes);
  return status;
}

extern "C" int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, void* stream) {
  using F = int (*)(void*, const void*, size_t, int, void*);
  static F real = next<F>("cudaMemcpyAsync");
  int status = real(dst, src, bytes, kind, stream);
  if (status == 0 && active && active->selected && (kind == 2 || kind == 4)) {
    using Sync = int (*)(void*);
    static Sync synchronize = next<Sync>("cudaStreamSynchronize");
    if (synchronize(stream) != 0) fatal("asynchronous copy did not complete");
    observe_count(dst, src, bytes);
  }
  return status;
}

extern "C" int omp_target_memcpy(void* dst, const void* src, size_t bytes, size_t dst_offset,
                                  size_t src_offset, int dst_device, int src_device) {
  using F = int (*)(void*, const void*, size_t, size_t, size_t, int, int);
  static F real = next<F>("omp_target_memcpy");
  int status = real(dst, src, bytes, dst_offset, src_offset, dst_device, src_device);
  if (status == 0 && active && active->selected && src_offset == 0) {
    using Initial = int (*)();
    static Initial initial = next<Initial>("omp_get_initial_device");
    if (dst_device == initial() && src_device != initial() && src_device >= 0 &&
        src_device < next<Initial>("omp_get_num_devices")())
      observe_count(static_cast<char*>(dst) + dst_offset, src, bytes);
  }
  return status;
}

namespace CaloGpuGeneral {
void simulate_hits(float energy, int nhits, Chain0_Args& args) {
  using F = void (*)(float, int, Chain0_Args&);
  static F real = next<F>("_ZN14CaloGpuGeneral13simulate_hitsEfiR11Chain0_Args");
  if (getpid() != owner) { real(energy, nhits, args); return; }
  pthread_mutex_lock(&lock);
  if (!output) fatal("GPU call after capture finalization");
  unsigned long index = calls++;
  pthread_mutex_unlock(&lock);
  Context context{&args, index < 2 && selected_calls[index]};
  Context* previous = active;
  active = &context;
  real(energy, nhits, args);
  active = previous;
  pthread_mutex_lock(&lock);
  ++returned;
  if (context.selected) {
    if (!context.count_observed || context.count < 0 || context.count > 1000000 ||
        static_cast<unsigned>(context.count) > args.maxhitct || !args.hitcells_E_h) {
      std::fprintf(output, "{\"type\":\"capture_error\",\"call_index\":%lu,\"reason\":\"missing or invalid device-to-host cell count\"}\n", index);
    } else {
      std::fprintf(output, "{\"type\":\"cells\",\"call_index\":%lu,\"calo_sample\":%d,\"pdg_id\":%d,\"nhits\":%d,\"count\":%d,\"cells\":[",
                   index, args.cs, args.pdgId, nhits, context.count);
      for (int i = 0; i < context.count; ++i) {
        const Cell_E& cell = args.hitcells_E_h[i];
        std::fprintf(output, "%s{\"cell_id\":%llu,\"energy\":", i ? "," : "", static_cast<unsigned long long>(cell.cellid));
        if (std::isfinite(cell.energy)) std::fprintf(output, "%.9g", static_cast<double>(cell.energy));
        else std::fprintf(output, "null");
        std::fprintf(output, "}");
      }
      std::fprintf(output, "],\"device_copy\":true,\"offload_evidence\":\"%s\",\"target_submits\":%lu,\"target_devices\":[",
                   !std::strcmp(backend,"cuda") ? "cuda-launch-kernel" : "llvm-target-kernel-v18", context.submits);
      const char* sep = "";
      for (int d = 0; d < 63; ++d) if (context.devices & (1ULL << d)) {
        std::fprintf(output, "%s%d", sep, d);
        sep = ",";
      }
      std::fprintf(output, "]}\n");
    }
    if (std::fflush(output) != 0) fatal("cannot write cell map");
  }
  pthread_mutex_unlock(&lock);
}
} // namespace CaloGpuGeneral
