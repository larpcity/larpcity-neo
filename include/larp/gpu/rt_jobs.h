// Host ray tracing (part of the port of larp-gpu rt.rs): a builder call's
// structures as the host builds them.
//
// Each description of a build or rehydrate call becomes a job: its inputs
// (rt_describe's header) and, for a bottom level, each geometry in host form
// with the build's addresses: the host copies of its vertex, index and
// instance buffers (shadow), the packed index buffer and quantised positions
// the layer's passes decode, and its transform's 48 bytes as read at the
// call. A job that cannot be built by its buffers is refused by why, and the
// structure there loses any host structure it had.
//
// Not here: the recording of jobs (placing, scratch, transforms, passes,
// builds), and the rest of rt.rs.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/rt_describe.h"

namespace larp::gpu::rt {

// A host copy of title memory the job reads: kept (type-erased) and brought
// up to date on the list the jobs are recorded on.
struct CopyUse {
  std::shared_ptr<void> copy;
  u64 at = 0;
  u64 len = 0;
};

struct JobsHooks {
  // shadow::find(at, len): the copy holding [at, ..), its host address of
  // `at` and the bytes left in it from `at`; none when no copy holds it.
  struct Found {
    std::shared_ptr<void> copy;
    u64 gpu = 0;
    u64 left = 0;
  };
  std::optional<Found> (*find)(u64 at, u64 len) = nullptr;
  // bvh::packed_indices(ib): the bytes of a packed index buffer (0: unread).
  u64 (*packed_indices)(u64 ib) = nullptr;
  // pieces: a quantised header's readable address (a piece's system copy).
  u64 (*readable_header)(u64 header, u64 vb) = nullptr;
  // The structure at `dest` loses any host structure it had.
  void (*lost)(u64 dest) = nullptr;
};
void set_jobs_hooks(const JobsHooks& hooks) noexcept;

// One structure of a call, as the host builds it.
struct Job {
  u64 dest = 0;
  bool top = false;
  u32 flags = 0;
  u32 count = 0;
  // Bottom level: the geometry descriptions (host addresses).
  std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries;
  // Packed index buffers to decode: geometry, (host address on 16, bias),
  // triangles, corner swap.
  struct Decode {
    usize geometry;
    std::pair<u64, u64> source;
    u32 triangles;
    bool swap;
  };
  std::vector<Decode> decodes;
  // Quantised positions to decode: geometry, (header's host address on 16,
  // bias), vertices, stride.
  struct Positions {
    usize geometry;
    std::pair<u64, u64> source;
    u32 vertices;
    u32 stride;
  };
  std::vector<Positions> positions;
  // Each geometry's 3x4 transform: geometry, title address, its 48 bytes.
  struct Transform {
    usize geometry;
    u64 at;
    std::array<u32, 12> bytes;
  };
  std::vector<Transform> transforms;
  // Top level: the title's instance array (host address, its bias from 16).
  std::optional<std::pair<u64, u32>> instances;
  // The host's sizes of it built in full.
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
  // Where the title asks for its compacted size.
  std::vector<u64> posts;
};

// The compacted-size asks of the 80-byte build description at `d` (its
// post-build descriptions: count at +0x30, pointer at +0x38, 16 bytes each).
// Asks of another type are counted and not answered (each type said once).
[[nodiscard]] std::vector<u64> post_asks(const ReadTitle& read, u64 d);

// A geometry description at `g` in host form with the build's addresses (the
// copies it reads appended to `copies`), or why it is refused.
struct Geometry {
  D3D12_RAYTRACING_GEOMETRY_DESC desc{};
  std::optional<Job::Decode> decode;
  std::optional<Job::Positions> positions;
  std::optional<Job::Transform> transform;
};
[[nodiscard]] std::expected<Geometry, Refusal> geometry(const ReadTitle& read, u64 g, std::vector<CopyUse>& copies);

// The host form of the D3D12 inputs at `inputs` for a structure at `dest`
// (the copies it reads appended to `copies`); none when refused (counted;
// the structure there is lost).
[[nodiscard]] std::optional<Job> job(const ReadTitle& read, u64 dest, u64 inputs, std::vector<CopyUse>& copies);

// The host's sizes of `job` built in full into job.info: the prebuild of the
// inputs the build will take, with the addresses it sets later present.
void size_job(const PrebuildInfo& info, u64 stand_in, Job& job);

// The bytes a build at a destination needs, and what it is: an update where
// an updatable structure of its level stands (`standing`: that structure's
// size) needs the source's bytes; else a full build's.
[[nodiscard]] std::pair<u64, std::string_view> build_need(const Job& job, std::optional<u64> standing) noexcept;

struct JobCounts {
  std::array<u64, kRefusals> refused{};
  u64 post_asked = 0;
  u64 post_other_type = 0;
};
[[nodiscard]] JobCounts job_counts();

namespace detail {
void reset_jobs_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
