// Trusted preparation probe: verify device execution and OMPT submission events.
#include <omp.h>
int main() {
  int value = 0, host = 1;
#pragma omp target map(from: value, host)
  { value = 17; host = omp_is_initial_device(); }
  return value == 17 && host == 0 ? 0 : 1;
}
