#ifndef INFINI_CCL_BACKENDS_CCL_NCCL_MARS_API_H_
#define INFINI_CCL_BACKENDS_CCL_NCCL_MARS_API_H_

#include "backends/ccl/nccl/api.h"
#include "devices/mars/runtime_.h"

namespace infini::ccl {

// HPCC's NCCL-compat header (cu-bridge nccl.h) `#define ncclBfloat16
// hcclBfloat16` when the HCCL build supports bf16; fall back to
// `ncclNumTypes` otherwise (bf16 is required for TP4 parity).
template <>
struct NcclDataTypeTraits<Device::Type::kMars> {
#if defined(ncclBfloat16)
  static constexpr ncclDataType_t kBFloat16 = ncclBfloat16;
#else
  static constexpr ncclDataType_t kBFloat16 = ncclNumTypes;
#endif
};

template <>
struct CclApi<BackendType::kNccl, Device::Type::kMars>
    : NcclApi<Device::Type::kMars> {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_NCCL_MARS_API_H_
