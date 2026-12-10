// host.rs's host buffers, part one (gpu/host_buffers.h, host_buffers.cpp): notes, names, Counted, read-back and
// upload buffers, on stand-ins. The Rust's one test here (set_switches_read_by_their_words) runs itself in child
// processes over the environment; the switch's words are larp_core's. Every test puts back the tables it changed.
#include <d3d12.h>

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

int g_env = 0, g_switch = 0, g_dred = 0, g_texts = 0, g_heaps = 0, g_created = 0, g_maps = 0, g_committed = 0;
std::optional<std::string> g_note_env;
bool g_names = false, g_castable = true, g_heap_piece = false;
i32 g_create_hr = 0, g_map_hr = 0;
std::vector<std::string> g_lines, g_gone;
std::vector<std::u16string> g_set;
std::vector<uptr> g_released;

ID3D12Device* fake_device() { return reinterpret_cast<ID3D12Device*>(uptr{0x100}); }
ID3D12Resource* fake_res(uptr n) { return reinterpret_cast<ID3D12Resource*>(n); }

struct Saved {
  ho::GoneHooks gone = ho::gone_hooks();
  ~Saved() {
    ho::gone_hooks() = gone;
    ho::set_buffer_calls(ho::BufferCalls{});
    ho::set_device_calls(ho::DeviceCalls{});
    ho::set_create_calls(ho::CreateCalls{});
    ho::detail::reset_buffer_switches();
  }
};

void stand_in() {
  g_env = g_switch = g_dred = g_texts = g_heaps = g_created = g_maps = g_committed = 0;
  g_lines.clear();
  g_gone.clear();
  g_set.clear();
  g_released.clear();
  g_note_env = "1";
  g_names = false;
  g_castable = true;
  g_heap_piece = false;
  g_create_hr = 0;
  g_map_hr = 0;
  ho::detail::reset_buffer_switches();
  ho::DeviceCalls d;
  d.release = [](void* object) { g_released.push_back(reinterpret_cast<uptr>(object)); };
  d.log = [](Level, std::string_view text) { g_lines.emplace_back(text); };
  ho::set_device_calls(d);
  ho::CreateCalls c;
  c.dred_on = [] {
    ++g_dred;
    return false;
  };
  ho::set_create_calls(c);
  ho::gone_hooks().attach = [](ID3D12Resource*, const char* what, std::string shape) {
    g_gone.push_back(std::string(what) + " " + shape);
  };
  ho::BufferCalls b;
  b.note_env = []() -> std::optional<std::string> {
    ++g_env;
    return g_note_env;
  };
  b.name_objects = [] {
    ++g_switch;
    return g_names;
  };
  b.host_device = [] { return fake_device(); };
  b.gpu_address = [](ID3D12Resource*) -> u64 { return 0xabc0000; };
  b.texture_desc = [](ID3D12Resource*, D3D12_RESOURCE_DESC* out) {
    *out = D3D12_RESOURCE_DESC{};
    out->Width = 2048;
    out->Height = 1024;
    out->DepthOrArraySize = 1;
    out->MipLevels = 12;
    out->Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    out->Flags = static_cast<D3D12_RESOURCE_FLAGS>(-1);
  };
  b.allocation_size = [](ID3D12Device*, const D3D12_RESOURCE_DESC&) -> u64 { return 8u << 20; };
  b.as_object = [](void* object) -> void* {
    return g_castable ? reinterpret_cast<void*>(reinterpret_cast<uptr>(object) + 1) : nullptr;
  };
  b.set_name = [](void*, std::u16string_view name) { g_set.emplace_back(name.begin(), name.end()); };
  b.heaps_buffer = [](ID3D12Device*, gpu::heaps::Kind, gpu::hostmem::Pool, u64, u32, u32,
                      const std::source_location&) -> ID3D12Resource* {
    ++g_heaps;
    return g_heap_piece ? fake_res(0x500) : nullptr;
  };
  b.map = [](ID3D12Resource*, void** data) -> i32 {
    ++g_maps;
    if (g_map_hr >= 0) *data = reinterpret_cast<void*>(uptr{0x7000});
    return g_map_hr;
  };
  b.create_committed = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES&, i32, const D3D12_RESOURCE_DESC& desc, u32,
                          ID3D12Resource** out) -> i32 {
    ++g_created;
    CK(desc.Width >= 1);
    if (g_create_hr >= 0) *out = fake_res(0x600);
    return g_create_hr;
  };
  b.committed = [](gpu::hostmem::Pool, const D3D12_HEAP_PROPERTIES&, ID3D12Resource*) { ++g_committed; };
  b.set_resource = [](ID3D12Device*, ID3D12Resource*, gpu::residency::Priority) {};
  ho::set_buffer_calls(b);
}

}  // namespace

TEST(gpu_host_notes_floor_and_once) {
  const Saved saved;
  stand_in();
  // Below 1 MiB the switch is not even read.
  ho::note_buffer("upload", fake_res(0x10), (1u << 20) - 1);
  CK(g_env == 0);
  CK(g_lines.empty());
  ho::note_buffer("upload", fake_res(0x10), 1u << 20);
  ho::note_buffer("read-back", fake_res(0x10), 3u << 20);
  CK(g_env == 1);
  CK(g_lines.size() == 2);
  CK(g_lines[0] == "noted host objects: a buffer made what=\"upload\" size=1048576 at=0xabc0000");
  CK(g_gone.size() == 2 && g_gone[1] == "read-back size=3145728 at=0xabc0000");
  ho::note_texture("target", fake_res(0x20));
  CK(g_lines.size() == 3);
  CK(g_lines[2] ==
     "noted host objects: a texture made, size=8388608 2048x1024x1 levels=12 format=28 flags=0xffffffff "
     "what=\"target\"");
  // Any value but "1" is off.
  stand_in();
  g_note_env = "1 ";
  ho::note_buffer("upload", fake_res(0x10), 5u << 20);
  ho::note_texture("target", fake_res(0x20));
  CK(g_env == 1);
  CK(g_lines.empty() && g_gone.empty());
}

TEST(gpu_host_names_ask_the_text_only_when_named) {
  const Saved saved;
  stand_in();
  ho::name(reinterpret_cast<void*>(uptr{0x40}), [] {
    ++g_texts;
    return std::string("x");
  });
  CK(g_texts == 0);
  CK(g_dred == 1 && g_switch == 1);
  stand_in();
  g_names = true;
  ho::name(reinterpret_cast<void*>(uptr{0x40}), [] {
    ++g_texts;
    return std::string("h\xC3\xA9\xF0\x9F\x98\x80");
  });
  CK(g_texts == 1);
  CK(g_set.size() == 1 && g_set[0] == u"h\u00e9\U0001F600");
  CK(g_released.size() == 1 && g_released[0] == 0x41);
  g_castable = false;
  ho::name(reinterpret_cast<void*>(uptr{0x40}), [] {
    ++g_texts;
    return std::string("y");
  });
  CK(g_texts == 1);
  CK(g_switch == 1);
}

TEST(gpu_host_counted_counts_lists) {
  ho::ReportCounters& k = ho::report_counters();
  const u64 alive = k.alive[0].load();
  const u64 fresh = k.lists[3].load();
  {
    ho::Counted a;
    CK(k.alive[0].load() == alive + 1 && k.lists[3].load() == fresh + 1);
    a.used();
    a.used();
    CK(k.lists[3].load() == fresh);
    ho::Counted b;
    ho::Counted c(std::move(b));
    CK(k.alive[0].load() == alive + 2 && k.lists[3].load() == fresh + 1);
  }
  CK(k.alive[0].load() == alive && k.lists[3].load() == fresh);
}

TEST(gpu_host_read_back_and_upload_buffers) {
  const Saved saved;
  stand_in();
  g_note_env = std::nullopt;
  ho::Host host;
  host.device = fake_device();
  // A heap's piece first.
  g_heap_piece = true;
  CK(host.read_back_buffer(gpu::hostmem::Pool::ReadBack, 64) == fake_res(0x500));
  CK(g_created == 0);
  // None: a committed one.
  g_heap_piece = false;
  CK(host.read_back_buffer(gpu::hostmem::Pool::ReadBack, 0) == fake_res(0x600));
  CK(g_created == 1 && g_committed == 1);
  g_create_hr = static_cast<i32>(0x8007'000E);
  CK(host.read_back_buffer(gpu::hostmem::Pool::ReadBack, 64) == nullptr);
  CK(g_lines.size() == 1 && g_lines[0].starts_with("host buffers: no read-back buffer error="));
  // Upload: the piece's map failing lets it go and makes a committed one.
  g_lines.clear();
  g_create_hr = 0;
  g_heap_piece = true;
  g_map_hr = static_cast<i32>(0x8007'0057);
  const u64 made = ho::report_counters().made[0].load();
  CK(!host.upload_buffer(gpu::hostmem::Pool::Upload, 128).has_value());
  CK(ho::report_counters().made[0].load() == made + 1);
  CK(g_maps == 2);
  CK(g_released.size() == 2 && g_released[0] == 0x500 && g_released[1] == 0x600);
  CK(g_lines.size() == 1 && g_lines[0].starts_with("host buffers: no upload buffer error="));
  g_map_hr = 0;
  const std::optional<ho::UploadBuffer> up = host.upload_buffer(gpu::hostmem::Pool::Upload, 128);
  CK(up.has_value() && up->buffer == fake_res(0x500) && reinterpret_cast<uptr>(up->data) == 0x7000);
  host.device = nullptr;
}
