// Host ray tracing's build jobs (rt.rs): post-build asks, geometries with the
// build's host addresses (host copies, decodes, transforms) and their
// refusals, top levels' instances, sizes and what a build at a destination
// needs. Title memory and host copies are faked.
#include <cstring>
#include <map>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_jobs.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

std::map<u64, std::vector<u8>> g_mem;
void put(u64 at, const void* data, usize len) {
  g_mem[at].assign(static_cast<const u8*>(data), static_cast<const u8*>(data) + len);
}
const rt::ReadTitle kRead = [](u64 at, void* into, usize len) {
  for (const auto& [start, bytes] : g_mem)
    if (at >= start && at + len <= start + bytes.size()) {
      std::memcpy(into, bytes.data() + (at - start), len);
      return true;
    }
  return false;
};

// Host copies: title [0x10'0000, 0x20'0000) at host 0xC000'0000 + offset (with
// g_skew added), the rest none.
u64 g_skew = 0;
std::vector<u64> g_lost;
u64 g_packed = 0x60;

#pragma pack(push, 1)
struct Inputs {
  u32 kind, flags, count, layout;
  u64 descs;
};
struct GeometryDesc {
  u32 type, flags;
  u64 transform;
  u32 index_format, vertex_format, indices, vertices;
  u64 ib, vb, stride;
};
#pragma pack(pop)

void install() {
  rt::detail::reset_jobs_for_test();
  g_mem.clear();
  g_lost.clear();
  g_skew = 0;
  g_packed = 0x60;
  rt::JobsHooks h;
  h.find = [](u64 at, u64) -> std::optional<rt::JobsHooks::Found> {
    if (at < 0x10'0000 || at >= 0x20'0000) return std::nullopt;
    return rt::JobsHooks::Found{std::make_shared<int>(0), 0xC000'0000ull + (at - 0x10'0000) + g_skew, 0x20'0000 - at};
  };
  h.packed_indices = [](u64) { return g_packed; };
  h.lost = [](u64 dest) { g_lost.push_back(dest); };
  rt::set_jobs_hooks(h);
}

GeometryDesc plain() { return {0, 1, 0, 42, 6, 30, 10, 0x10'1000, 0x10'2000, 12}; }

}  // namespace

TEST(gpu_rt_post_build_asks_are_the_compacted_sizes) {
  install();
  struct Ask {
    u64 dest;
    u32 kind, pad;
  } asks[3] = {{0x500, 0, 0}, {0x600, 3, 0}, {0, 0, 0}};
  put(0x9000, asks, sizeof asks);
  u8 d[80]{};
  const u32 n = 3;
  const u64 at = 0x9000;
  std::memcpy(d + 0x30, &n, 4);
  std::memcpy(d + 0x38, &at, 8);
  put(0x8000, d, sizeof d);
  CHK(rt::post_asks(kRead, 0x8000) == std::vector<u64>{0x500});
  const auto c = rt::job_counts();
  CHK(c.post_asked == 1 && c.post_other_type == 1);
  CHK(rt::post_asks(kRead, 0x7000).empty());
}

TEST(gpu_rt_geometries_take_the_builds_host_addresses) {
  install();
  std::vector<rt::CopyUse> copies;
  GeometryDesc g = plain();
  g.transform = 0x30'0000;
  put(0x1000, &g, sizeof g);
  u32 m[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  put(0x30'0000, m, sizeof m);
  auto r = rt::geometry(kRead, 0x1000, copies);
  REQUIRE(r.has_value());
  CHK(r->desc.Triangles.VertexBuffer.StartAddress == 0xC000'2000ull && r->desc.Triangles.IndexBuffer == 0xC000'1000ull);
  CHK(r->desc.Triangles.Transform3x4 == 0 && r->transform && r->transform->bytes[5] == 1);
  CHK(copies.size() == 2 && copies[0].at == 0x10'2000 && copies[0].len == 9 * 12 + 12 && copies[1].len == 120);
  // Packed indices: decoded from the copy; quantised positions: from the header.
  g = plain();
  g.index_format = 53;
  g.vertex_format = 16;
  g.stride = 0x8008;
  g.indices = 31;
  g.vb = 0x10'2040;
  put(0x1100, &g, sizeof g);
  u32 header[8]{};
  put(0x10'2020, header, sizeof header);
  copies.clear();
  r = rt::geometry(kRead, 0x1100, copies);
  REQUIRE(r.has_value());
  CHK(r->desc.Triangles.IndexBuffer == 0 && r->desc.Triangles.VertexBuffer.StartAddress == 0);
  REQUIRE(r->decode && r->positions);
  CHK(r->decode->source == std::pair<u64, u64>{0xC000'1000ull, 0} && r->decode->triangles == 10 && r->decode->swap);
  CHK(r->positions->source == std::pair<u64, u64>{0xC000'2020ull, 0} && r->positions->stride == 8);
  CHK(copies.size() == 2 && copies[0].at == 0x10'2020 && copies[0].len == 32 + 9 * 8 + 8 && copies[1].len == 0x60);
}

TEST(gpu_rt_geometries_are_refused_by_their_buffers) {
  install();
  std::vector<rt::CopyUse> copies;
  const auto refused = [&](GeometryDesc g) {
    put(0x2000, &g, sizeof g);
    const auto r = rt::geometry(kRead, 0x2000, copies);
    return r ? std::optional<rt::Refusal>() : std::optional<rt::Refusal>(r.error());
  };
  GeometryDesc g = plain();
  g.vb = 0x50'0000;  // no host copy
  CHK(refused(g) == rt::Refusal::NoCopy);
  g = plain();
  g.transform = 0x40'0000;  // unreadable
  CHK(refused(g) == rt::Refusal::Unreadable);
  g_skew = 2;  // a host copy off the component
  CHK(refused(plain()) == rt::Refusal::Alignment);
  g_skew = 0;
  g = plain();
  g.vertex_format = 16;
  g.stride = 8;
  CHK(refused(g) == rt::Refusal::Header);  // no header bytes
  g = plain();
  g.index_format = 53;
  g_packed = 0;
  CHK(refused(g) == rt::Refusal::Unreadable);
}

TEST(gpu_rt_jobs_of_both_levels_and_what_a_build_needs) {
  install();
  std::vector<rt::CopyUse> copies;
  GeometryDesc gs[2] = {plain(), plain()};
  gs[1].transform = 0x30'0000;
  u32 m[12]{};
  put(0x30'0000, m, sizeof m);
  put(0x4000, gs, sizeof gs);
  const Inputs bottom{1, 0x22, 2, 0, 0x4000};
  put(0x3000, &bottom, sizeof bottom);
  auto j = rt::job(kRead, 0xD000, 0x3000, copies);
  REQUIRE(j.has_value());
  CHK(!j->top && j->geometries.size() == 2 && j->transforms.size() == 1 && j->transforms[0].geometry == 1);
  CHK(copies.size() == 4);
  // Sized with the addresses the build sets later present, its update flag off.
  std::vector<D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS> seen;
  u64 transform_seen = 0;
  const rt::PrebuildInfo info = [&](const auto& inputs, auto& out) {
    seen.push_back(inputs);
    transform_seen = inputs.pGeometryDescs[1].Triangles.Transform3x4;
    out.ResultDataMaxSizeInBytes = 4096;
  };
  rt::size_job(info, 0xEEEE00, *j);
  CHK(seen.size() == 1 && seen[0].Flags == 0x2 && transform_seen == 0xEEEE00 && j->info.ResultDataMaxSizeInBytes == 4096);
  CHK(j->geometries[1].Triangles.Transform3x4 == 0);
  // An update where a structure stands needs its bytes; else a full build's.
  CHK(rt::build_need(*j, 2000) == std::pair<u64, std::string_view>{2000, "an update"});
  CHK(rt::build_need(*j, std::nullopt).first == 4096);
  j->flags = 0x2;
  CHK(rt::build_need(*j, 2000) == std::pair<u64, std::string_view>{4096, "a build"});

  // A top level: its instance array's host copy.
  const Inputs top{0, 0, 3, 0, 0x10'4004};
  put(0x3100, &top, sizeof top);
  copies.clear();
  j = rt::job(kRead, 0xD100, 0x3100, copies);
  REQUIRE(j.has_value());
  CHK(j->top && j->instances == std::pair<u64, u32>{0xC000'4004ull, 4} && copies.size() == 1 && copies[0].len == 192);
  // Refused: counted, and the structure lost.
  const Inputs uncopied{0, 0, 3, 0, 0x50'0000};
  put(0x3200, &uncopied, sizeof uncopied);
  CHK(!rt::job(kRead, 0xD200, 0x3200, copies) && g_lost == std::vector<u64>{0xD200});
  CHK(rt::job_counts().refused[static_cast<usize>(rt::Refusal::NoCopy)] == 1);
  // A refused geometry takes none of its job's copies.
  GeometryDesc bad[2] = {plain(), plain()};
  bad[1].type = 1;
  put(0x4100, bad, sizeof bad);
  const Inputs mixed{1, 0, 2, 0, 0x4100};
  put(0x3300, &mixed, sizeof mixed);
  copies.clear();
  CHK(!rt::job(kRead, 0xD300, 0x3300, copies) && copies.empty());
  // No descriptions: a job with none.
  const Inputs none{1, 0, 0, 0, 0};
  put(0x3400, &none, sizeof none);
  CHK(rt::job(kRead, 0xD400, 0x3400, copies).has_value());
}
