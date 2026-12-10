// larp-gpu rt.rs: the descriptions and the prebuild (see rt_describe.h).
#include "larp/gpu/rt_describe.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>

#include "larp/core/log.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

std::atomic<u64> g_bottom{0}, g_top{0}, g_stream{0};
std::array<std::atomic<u64>, kRefusals> g_zero{};
std::mutex g_asks_lock;
std::map<u64, u32> g_top_asks;

template <typename T>
std::optional<T> read_as(const ReadTitle& read, u64 at) {
  if (at == 0) return std::nullopt;
  T v{};
  if (!read(at, &v, sizeof v)) return std::nullopt;
  return v;
}

}  // namespace

std::string_view refusal_name(Refusal r) noexcept {
  switch (r) {
    case Refusal::VertexFormat: return "vertex format";
    case Refusal::IndexFormat: return "index format";
    case Refusal::Alignment: return "alignment";
    case Refusal::NoCopy: return "no host copy";
    case Refusal::Procedural: return "procedural";
    case Refusal::Layout: return "array of pointers";
    case Refusal::Unreadable: return "unreadable";
    case Refusal::Header: return "format 16 header";
  }
  return "?";
}

std::expected<Header, Refusal> header(const ReadTitle& read, u64 at) {
  const auto kind = read_as<u32>(read, at);
  const auto flags = read_as<u32>(read, at + 4);
  const auto count = read_as<u32>(read, at + 8);
  const auto layout = read_as<u32>(read, at + 12);
  const auto descs = read_as<u64>(read, at + 16);
  if (!kind || !flags || !count || !layout || !descs) return std::unexpected(Refusal::Unreadable);
  if (*count > 0 && *layout != 0) return std::unexpected(Refusal::Layout);
  return Header{*kind == 0, *flags & 0x3F, *count, *descs};
}

std::expected<Described, Refusal> describe(const ReadTitle& read, u64 g, u64 stand_in) {
  const auto r = [&](u64 at) { return read_as<u32>(read, at); };
  const auto r64 = [&](u64 at) { return read_as<u64>(read, at); };
  const auto type = r(g);
  if (!type) return std::unexpected(Refusal::Unreadable);
  if (*type != 0) return std::unexpected(Refusal::Procedural);
  const auto flags = r(g + 4);
  const auto transform = r64(g + 8);
  const auto index_format = r(g + 16);
  const auto vertex_format = r(g + 20);
  const auto indices = r(g + 24);
  const auto vertices = r(g + 28);
  const auto ib = r64(g + 32);
  const auto vb = r64(g + 40);
  const auto stride_word = r64(g + 48);
  if (!flags || !transform || !index_format || !vertex_format || !indices || !vertices || !ib || !vb || !stride_word)
    return std::unexpected(Refusal::Unreadable);
  // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of
  // a packed index buffer's triangles.
  const u64 stride = *stride_word & 0x7FFF;
  const bool swap = (*stride_word & 0x8000) != 0;
  const auto comp = component(*vertex_format);
  if (!comp) return std::unexpected(Refusal::VertexFormat);
  if (*vertices > 0 && stride % *comp != 0) return std::unexpected(Refusal::Alignment);
  // What the build reads: the decoded positions of format 16, else the
  // title's vertices.
  const DXGI_FORMAT vertex_host =
      *vertex_format == 16 ? DXGI_FORMAT_R32G32B32_FLOAT : static_cast<DXGI_FORMAT>(*vertex_format);
  const u64 stride_host = *vertex_format == 16 ? 12 : stride;
  DXGI_FORMAT index_host = DXGI_FORMAT_UNKNOWN;
  u32 count_host = *indices;
  switch (*index_format) {
    case 0: break;
    case 57: case 42: index_host = static_cast<DXGI_FORMAT>(*index_format); break;
    case 53:
      index_host = DXGI_FORMAT_R16_UINT;
      count_host = *indices / 3 * 3;
      break;
    default: return std::unexpected(Refusal::IndexFormat);
  }
  const auto present = [&](bool yes) { return yes ? stand_in : u64{0}; };
  Described d;
  d.desc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
  d.desc.Flags = static_cast<D3D12_RAYTRACING_GEOMETRY_FLAGS>(*flags & 3);
  auto& t = d.desc.Triangles;
  t.Transform3x4 = present(*transform != 0);
  t.IndexFormat = index_host;
  t.VertexFormat = vertex_host;
  t.IndexCount = count_host;
  t.VertexCount = *vertices;
  t.IndexBuffer = present(*index_format != 0);
  t.VertexBuffer.StartAddress = present(*vertices > 0);
  t.VertexBuffer.StrideInBytes = stride_host;
  d.index_format = *index_format;
  d.vertex_format = *vertex_format;
  d.transform = *transform;
  d.indices = *indices;
  d.vertices = *vertices;
  d.ib = *ib;
  d.vb = *vb;
  d.stride = stride;
  d.swap = swap;
  return d;
}

D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS host_inputs(
    bool top, u32 flags, u32 count, std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geometries, u64 instances) {
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
  inputs.Type = top ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
                    : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
  inputs.Flags = static_cast<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS>(flags);
  inputs.NumDescs = top ? count : static_cast<UINT>(geometries.size());
  inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  if (top)
    inputs.InstanceDescs = instances;
  else
    inputs.pGeometryDescs = geometries.data();
  return inputs;
}

std::array<u64, 3> prebuild(const ReadTitle& read, const PrebuildInfo& info_of, u64 stand_in, u64 inputs,
                            u64 stream) {
  if (stream != 0) {
    g_stream.fetch_add(1, std::memory_order_relaxed);
    static std::once_flag said;
    std::call_once(said, [&] {
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: a prebuild with a stream description; answered with the host's sizes "
                           "of its inputs, the description not read stream={:#x}",
                           stream));
    });
  }
  const auto h = header(read, inputs);
  if (!h) {
    g_zero[static_cast<usize>(h.error())].fetch_add(1, std::memory_order_relaxed);
    return {0, 0, 0};
  }
  std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries;
  if (!h->top) {
    for (u64 i = 0; i < std::min(h->count, kMostGeometries); ++i) {
      const auto d = describe(read, h->descs + i * kGeometryBytes, stand_in);
      if (!d) {
        g_zero[static_cast<usize>(d.error())].fetch_add(1, std::memory_order_relaxed);
        return {0, 0, 0};
      }
      geometries.push_back(d->desc);
    }
  }
  const u64 instances = h->top && h->count > 0 ? stand_in : 0;
  const auto host = host_inputs(h->top, h->flags, h->count, geometries, instances);
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
  info_of(host, info);
  (h->top ? g_top : g_bottom).fetch_add(1, std::memory_order_relaxed);
  if (h->top && info.ResultDataMaxSizeInBytes > 0) {
    const std::lock_guard held(g_asks_lock);
    u32& most = g_top_asks[info.ResultDataMaxSizeInBytes];
    most = std::max(most, h->count);
  }
  // A scratch of 0 is the title's word for no structure as much as a result of
  // 0; D3D12 may need none for a structure it builds: the title is told 256
  // bytes (the scratch's alignment) for it.
  const u64 result = info.ResultDataMaxSizeInBytes;
  const u64 scratch =
      result > 0 ? std::max<u64>(info.ScratchDataSizeInBytes, 256) : info.ScratchDataSizeInBytes;
  return {result, scratch, info.UpdateScratchDataSizeInBytes};
}

std::map<u64, u32> top_asks() {
  const std::lock_guard held(g_asks_lock);
  return g_top_asks;
}

detail::PrebuildCounts detail::prebuild_counts() {
  PrebuildCounts c;
  c.bottom = g_bottom.load();
  c.top = g_top.load();
  c.stream = g_stream.load();
  for (usize i = 0; i < kRefusals; ++i) c.zero[i] = g_zero[i].load();
  return c;
}

void detail::reset_for_test() {
  g_bottom = 0;
  g_top = 0;
  g_stream = 0;
  for (auto& z : g_zero) z = 0;
  const std::lock_guard held(g_asks_lock);
  g_top_asks.clear();
}

}  // namespace larp::gpu::rt
