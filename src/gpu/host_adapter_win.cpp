// host_adapter.h's real calls: the adapter is an IDXGIAdapter3 (EnumAdapterByLuid's, gpu-host-5b's create()).
#include "larp/gpu/host_adapter.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>

namespace larp::gpu::host {

namespace {

i32 real_memory(void* adapter, u32 group, MemoryInfo* out) {
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  const HRESULT hr = static_cast<IDXGIAdapter3*>(adapter)->QueryVideoMemoryInfo(
      0, static_cast<DXGI_MEMORY_SEGMENT_GROUP>(group), &info);
  *out = {info.Budget, info.CurrentUsage, info.AvailableForReservation, info.CurrentReservation};
  return hr;
}

i32 real_desc(void* adapter, AdapterInfo* out) {
  DXGI_ADAPTER_DESC1 d{};
  const HRESULT hr = static_cast<IDXGIAdapter3*>(adapter)->GetDesc1(&d);
  if (FAILED(hr)) return hr;
  for (usize i = 0; i < out->description.size(); ++i) out->description[i] = static_cast<u16>(d.Description[i]);
  out->vendor = d.VendorId;
  out->dedicated = d.DedicatedVideoMemory;
  out->luid = Luid{d.AdapterLuid.LowPart, d.AdapterLuid.HighPart};
  out->flags = d.Flags;
  return hr;
}

i32 real_umd_version(void* adapter, i64* out) {
  LARGE_INTEGER umd{};
  const HRESULT hr = static_cast<IDXGIAdapter3*>(adapter)->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd);
  *out = umd.QuadPart;
  return hr;
}

}  // namespace

AdapterCalls real_adapter_calls() noexcept {
  AdapterCalls c;
  c.memory = real_memory;
  c.desc = real_desc;
  c.umd_version = real_umd_version;
  return c;
}

}  // namespace larp::gpu::host
