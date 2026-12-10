// larp-gpu rt.rs: a builder call's structures as the host builds them (see
// rt_jobs.h).
#include "larp/gpu/rt_jobs.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>

#include "larp/core/log.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";
constexpr u32 kCompactedSize = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;

JobsHooks g_hooks;
std::array<std::atomic<u64>, kRefusals> g_refused{};
std::atomic<u64> g_post_asked{0}, g_post_other{0};
std::mutex g_said_lock;
std::vector<u32> g_said_kinds;

template <typename T>
std::optional<T> read_as(const ReadTitle& read, u64 at) {
  if (at == 0) return std::nullopt;
  T v{};
  if (!read(at, &v, sizeof v)) return std::nullopt;
  return v;
}

}  // namespace

void set_jobs_hooks(const JobsHooks& hooks) noexcept { g_hooks = hooks; }

std::vector<u64> post_asks(const ReadTitle& read, u64 d) {
  const auto n = read_as<u32>(read, d + 0x30);
  const auto at = read_as<u64>(read, d + 0x38);
  if (!n || !at) return {};
  std::vector<u64> asks;
  for (u64 p = 0; p < std::min<u32>(*n, 16); ++p) {
    const auto dest = read_as<u64>(read, *at + p * 16);
    const auto kind = read_as<u32>(read, *at + p * 16 + 8);
    if (!dest || !kind || *dest == 0) continue;
    if (*kind == kCompactedSize) {
      g_post_asked.fetch_add(1, std::memory_order_relaxed);
      asks.push_back(*dest);
      continue;
    }
    g_post_other.fetch_add(1, std::memory_order_relaxed);
    const std::lock_guard held(g_said_lock);
    if (std::ranges::find(g_said_kinds, *kind) == g_said_kinds.end()) {
      g_said_kinds.push_back(*kind);
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: the title asks for post-build information of a type other than the "
                           "compacted size; not answered kind={} dest={:#x}",
                           *kind, *dest));
    }
  }
  return asks;
}

std::expected<Geometry, Refusal> geometry(const ReadTitle& read, u64 g, std::vector<CopyUse>& copies) {
  const auto described = describe(read, g, 0);
  if (!described) return std::unexpected(described.error());
  const Described& d = *described;
  const auto comp = component(d.vertex_format);
  if (!comp) return std::unexpected(Refusal::VertexFormat);
  const auto copy_of = [&](u64 at, u64 len) -> std::expected<u64, Refusal> {
    const auto c = g_hooks.find != nullptr ? g_hooks.find(at, len) : std::nullopt;
    if (!c || c->left < len) return std::unexpected(Refusal::NoCopy);
    copies.push_back(CopyUse{c->copy, at, len});
    return c->gpu;
  };
  Geometry out;
  out.desc = d.desc;
  // The title's bytes now: it wrote them before the call and does not again
  // while the record is in use.
  if (d.transform != 0) {
    const auto bytes = read_as<std::array<u32, 12>>(read, d.transform);
    if (!bytes) return std::unexpected(Refusal::Unreadable);
    out.transform = Job::Transform{0, d.transform, *bytes};
  }
  // Vertex format 16: its header, before the vertex buffer, is read with the
  // vertices from the same host copy.
  const bool quantised = d.vertex_format == 16;
  u64 vertex_gpu = 0;
  if (d.vertices > 0) {
    const u64 len = u64{d.vertices - 1} * d.stride + vertex_bytes(d.vertex_format);
    u64 gpu = 0;
    if (quantised) {
      if (d.vb < kHeader) return std::unexpected(Refusal::Header);
      const u64 header = d.vb - kHeader;
      const u64 readable = g_hooks.readable_header != nullptr ? g_hooks.readable_header(header, d.vb) : header;
      if (!read_as<std::array<u32, 8>>(read, readable)) return std::unexpected(Refusal::Header);
      const auto c = copy_of(header, kHeader + len);
      if (!c) return std::unexpected(c.error());
      gpu = *c + kHeader;
    } else {
      const auto c = copy_of(d.vb, len);
      if (!c) return std::unexpected(c.error());
      gpu = *c;
    }
    if (gpu % *comp != 0) return std::unexpected(Refusal::Alignment);
    if (quantised) {
      const u64 header = gpu - kHeader;
      // (the decoded buffer's address is set when it is made)
      out.positions = Job::Positions{0, {header & ~u64{15}, header & 15}, d.vertices, static_cast<u32>(d.stride)};
    } else {
      vertex_gpu = gpu;
    }
  }
  u64 index_gpu = 0;
  switch (d.index_format) {
    case 0: break;
    case 57:
    case 42: {
      const u64 size = d.index_format == 57 ? 2 : 4;
      const auto c = copy_of(d.ib, u64{d.indices} * size);
      if (!c) return std::unexpected(c.error());
      if (*c % size != 0) return std::unexpected(Refusal::Alignment);
      index_gpu = *c;
      break;
    }
    default: {  // 53 (describe takes no other)
      const u64 len = g_hooks.packed_indices != nullptr ? g_hooks.packed_indices(d.ib) : 0;
      if (len == 0) return std::unexpected(Refusal::Unreadable);
      const auto c = copy_of(d.ib, len);
      if (!c) return std::unexpected(c.error());
      if (*c % 4 != 0) return std::unexpected(Refusal::Alignment);
      out.decode = Job::Decode{0, {*c & ~u64{15}, *c & 15}, d.indices / 3, d.swap};
    }
  }
  auto& t = out.desc.Triangles;
  t.Transform3x4 = 0;
  t.IndexBuffer = index_gpu;
  t.VertexBuffer.StartAddress = vertex_gpu;
  return out;
}

std::optional<Job> job(const ReadTitle& read, u64 dest, u64 inputs, std::vector<CopyUse>& copies) {
  const auto refuse = [&](Refusal r) -> std::optional<Job> {
    g_refused[static_cast<usize>(r)].fetch_add(1, std::memory_order_relaxed);
    if (g_hooks.lost != nullptr) g_hooks.lost(dest);
    return std::nullopt;
  };
  const auto h = header(read, inputs);
  if (!h) return refuse(h.error());
  Job j;
  j.dest = dest;
  j.top = h->top;
  j.flags = h->flags;
  j.count = h->count;
  if (h->count == 0) return j;
  if (h->top) {
    // 64-byte instance descriptions in title memory.
    const u64 len = u64{h->count} * 64;
    const auto c = g_hooks.find != nullptr ? g_hooks.find(h->descs, len) : std::nullopt;
    if (!c || c->left < len) return refuse(Refusal::NoCopy);
    if (c->gpu % 4 != 0) return refuse(Refusal::Alignment);
    j.instances = std::pair{c->gpu, static_cast<u32>(c->gpu & 15)};
    copies.push_back(CopyUse{c->copy, h->descs, len});
    return j;
  }
  std::vector<CopyUse> mine;
  for (u64 i = 0; i < std::min(h->count, kMostGeometries); ++i) {
    auto g = geometry(read, h->descs + i * kGeometryBytes, mine);
    if (!g) return refuse(g.error());
    const usize at = j.geometries.size();
    if (g->decode) j.decodes.push_back({at, g->decode->source, g->decode->triangles, g->decode->swap});
    if (g->positions)
      j.positions.push_back({at, g->positions->source, g->desc.Triangles.VertexCount, g->positions->stride});
    if (g->transform) j.transforms.push_back({at, g->transform->at, g->transform->bytes});
    j.geometries.push_back(g->desc);
  }
  copies.insert(copies.end(), mine.begin(), mine.end());
  return j;
}

void size_job(const PrebuildInfo& info, u64 stand_in, Job& job) {
  auto geometries = job.geometries;
  for (const auto& t : job.transforms) geometries[t.geometry].Triangles.Transform3x4 = stand_in;
  for (const auto& d : job.decodes) geometries[d.geometry].Triangles.IndexBuffer = stand_in;
  for (const auto& p : job.positions) geometries[p.geometry].Triangles.VertexBuffer.StartAddress = stand_in;
  const u64 instances = job.top && job.count > 0 ? stand_in : 0;
  const auto inputs = host_inputs(job.top, job.flags & ~u32{0x20}, job.count, geometries, instances);
  job.info = {};
  info(inputs, job.info);
}

std::pair<u64, std::string_view> build_need(const Job& job, std::optional<u64> standing) noexcept {
  const bool update = (job.flags & 0x20) != 0;
  if (update && standing) return {*standing, "an update"};
  if (update) return {job.info.ResultDataMaxSizeInBytes, "an update with no structure, a full build"};
  return {job.info.ResultDataMaxSizeInBytes, "a build"};
}

JobCounts job_counts() {
  JobCounts c;
  for (usize i = 0; i < kRefusals; ++i) c.refused[i] = g_refused[i].load();
  c.post_asked = g_post_asked.load();
  c.post_other_type = g_post_other.load();
  return c;
}

void detail::reset_jobs_for_test() {
  for (auto& r : g_refused) r = 0;
  g_post_asked = 0;
  g_post_other = 0;
  const std::lock_guard held(g_said_lock);
  g_said_kinds.clear();
  g_hooks = {};
}

}  // namespace larp::gpu::rt
