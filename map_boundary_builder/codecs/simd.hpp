#pragma once

// The Winograd and depthwise kernels work on four FP32 channels at
// once. Keep one implementation. SIMDe lowers the very same operations
// to baseline SSE2 on x86-64, with no AVX or FMA requirement.
#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#else
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/arm/neon.h>
#endif
