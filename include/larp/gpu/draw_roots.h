// draw.rs's root views made at a bind and its host command signatures
// (gpu-draw-8a): State::root_uav (a root UAV bound as a one-view table: a raw
// unordered access view of the title buffer's host copy from the address on,
// at a dynamic slot of the list's own kept per heap and address, or a null
// view without an address, without a copy shaders can write; the copy brought
// up to date and, for a shader that writes, copied back when the list has
// run), State::root_srv (the host address a root SRV is bound at: in a block
// the list handed out, or in the title buffer's host copy brought up to date;
// from the 16 bytes below for a shader that adds the rest; none for zeros),
// host_signature and host_signature_made (the host command signature for
// one argument of a kind with records a stride apart, made once: each
// thread keeps the ones it asked for, all threads share the ones made).
//
// The functions are templates over what they ask (`A`) and the state's
// fields (`St`: heaps, root_uav_slots, dynamic, sent, memo, in_upload_block,
// upload_view), so the refdiff runs the same code with stand-ins;
// draw_roots.cpp instantiates them with the layer's modules. The signatures'
// caches (draw.rs's thread-local MINE and static MADE) are given to the walk,
// so the refdiff starts each case afresh.
#pragma once

#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"

namespace larp::gpu::draw {

// D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.
inline constexpr u32 kAllowUnordered = 4;

// root_uav: binds a root UAV at root parameter `param` as a one-view table in
// the bound view heap (heaps[0]). False if the draw must be dropped: no view
// heap with a host heap, or no dynamic slot. `a`: find_in_list, host_flags,
// warn_unwritable, warn_no_heap, heap, host, heap_key, dynamic, left, gpu,
// buffer_gpu, raw_uav_at, null_raw_uav_at, refresh, gpu_writes, gpu_handle,
// list. A root view has no size: the view, the refresh and the copy back
// cover all that is left of the title's buffer.
template <class A, class St>
[[nodiscard]] bool root_uav_by(A& a, St& st, std::optional<u64> address, u32 param, bool compute, bool writes) {
  using Copy = typename A::Copy;
  const auto find = [&](u64 at) -> Copy {
    Copy s = a.find_in_list(at);
    if (!s) return Copy{};
    if ((a.host_flags(s) & kAllowUnordered) == 0) {
      a.warn_unwritable();
      return Copy{};
    }
    return s;
  };
  const auto ready = [&](u64 at, const Copy& s) {
    const u64 len = a.left(s, at);
    a.refresh(s, at, len);
    if (writes) a.gpu_writes(s, at, len);
  };
  if (st.heaps[0] == 0) {
    a.warn_no_heap();
    return false;
  }
  const auto heap = a.heap(st.heaps[0]);
  const auto* host = a.host(heap);
  if (host == nullptr) {
    a.warn_no_heap();
    return false;
  }
  const RootUavKey key{a.heap_key(heap), address.value_or(0), 0};
  u32 index = 0;
  std::optional<std::pair<u64, Copy>> shadow;
  if (const auto it = st.root_uav_slots.find(key); it != st.root_uav_slots.end()) {
    index = it->second.first;
    if (address && it->second.second) shadow = std::pair<u64, Copy>{*address, it->second.second};
  } else {
    if (address) {
      Copy s = find(*address);
      if (s) shadow = std::pair<u64, Copy>{*address, std::move(s)};
    }
    const std::optional<u32> got = a.dynamic(*host, 1);
    if (!got) return false;
    index = *got;
    st.dynamic.emplace_back(key.heap, index, 1u);
    if (shadow) {
      const auto& [at, s] = *shadow;
      const u64 base = a.buffer_gpu(s);
      const u64 offset = a.gpu(s, at) - base;
      // Raw views start on 16 bytes: from the 16 bytes below, and the shader
      // adds the rest to its offsets (USER_VIEW_BIAS).
      const u64 bias = offset & 15;
      const u64 len = a.left(s, at);
      a.raw_uav_at(*host, index, s, offset - bias, len + bias);
    }
    if (!shadow) a.null_raw_uav_at(*host, index);
    using Slot = typename std::remove_cvref_t<decltype(st.root_uav_slots)>::mapped_type;
    st.root_uav_slots.emplace(key, Slot{index, shadow ? shadow->second : Copy{}});
  }
  if (shadow) ready(shadow->first, shadow->second);
  const u64 handle = a.gpu_handle(*host, index);
  st.sent.set(a.list, compute, param, Arg::Table, handle);
  return true;
}

// root_srv: the host address a root SRV at `address` is bound at: of its
// bytes in a block the list handed out, or in the title buffer's host copy,
// brought up to date and held by the list (refresh_root_srv); from the 16
// bytes below for a shader that adds the rest (`biased`). None, for zeros: a
// null address, no host copy, or an address not on 16 bytes of a shader that
// adds nothing. `a`: in_null_page, refresh_root_srv, left, gpu, buffer_gpu,
// warn_not_16, list.
template <class A, class St>
[[nodiscard]] std::optional<u64> root_srv_by(A& a, St& st, u64 address, u64 size, bool biased) {
  if (a.in_null_page(address)) return std::nullopt;
  u64 gpu = 0;
  u64 offset = 0;
  if (st.in_upload_block(address)) {
    const auto view = st.upload_view(a.list, address);
    if (!view) return std::nullopt;
    gpu = std::get<2>(*view);
    offset = std::get<1>(*view);
  } else {
    const auto s = st.memo.find(address, 1, Asker::RootSrv);
    if (!s) return std::nullopt;
    a.refresh_root_srv(s, address, size, a.left(s, address));
    const u64 base = a.buffer_gpu(s);
    gpu = a.gpu(s, address);
    offset = a.gpu(s, address) - base;
  }
  const u64 bias = offset & 15;
  if (biased) return gpu - bias;
  if (bias == 0) return gpu;
  a.warn_not_16(address);
  return std::nullopt;
}

// The signatures made, by (kind, stride): every thread's (draw.rs's MADE)
// and one thread's own (MINE).
template <class Sig>
using SignatureList = std::vector<std::pair<std::pair<u32, u32>, Sig>>;
template <class Sig>
struct SignaturesMade {
  std::mutex lock;
  SignatureList<Sig> made;
};
// What making a signature answered: the signature, none, or the error's text.
template <class Sig>
struct SignatureMade {
  std::optional<Sig> sig;
  std::optional<std::string> error;
};

template <class Sig>
[[nodiscard]] const Sig* signature_in(const SignatureList<Sig>& list, u32 kind, u32 stride) {
  for (const auto& [k, s] : list)
    if (k == std::pair<u32, u32>{kind, stride}) return &s;
  return nullptr;
}

// host_signature_made: from the signatures every thread shares, made once.
// `a`: host_present, create_signature, warn_refused.
template <class A, class Sig>
[[nodiscard]] std::optional<Sig> host_signature_made_by(A& a, u32 kind, u32 stride, SignaturesMade<Sig>& made) {
  std::lock_guard<std::mutex> guard(made.lock);
  if (const Sig* s = signature_in(made.made, kind, stride)) return *s;
  if (!a.host_present()) return std::nullopt;
  SignatureMade<Sig> r = a.create_signature(kind, stride);
  if (r.error) {
    a.warn_refused(*r.error, kind, stride);
    return std::nullopt;
  }
  if (!r.sig) return std::nullopt;
  made.made.emplace_back(std::pair<u32, u32>{kind, stride}, *r.sig);
  return r.sig;
}

// host_signature: the host command signature for one argument of `kind`
// with records `stride` bytes apart (no root arguments, so no root
// signature), made once. Each thread keeps the ones it asked for (`mine`):
// the lock is taken at a thread's first ask of a kind only.
template <class A, class Sig>
[[nodiscard]] std::optional<Sig> host_signature_by(A& a, u32 kind, u32 stride, SignatureList<Sig>& mine,
                                                   SignaturesMade<Sig>& made) {
  if (const Sig* s = signature_in(mine, kind, stride)) return *s;
  std::optional<Sig> signature = host_signature_made_by(a, kind, stride, made);
  if (!signature) return std::nullopt;
  mine.emplace_back(std::pair<u32, u32>{kind, stride}, *signature);
  return signature;
}

// With the layer's modules (draw_roots.cpp).
[[nodiscard]] bool root_uav(State& state, const HostList* list, std::optional<u64> address, u32 param, bool compute,
                            bool writes);
[[nodiscard]] std::optional<u64> root_srv(State& state, const HostList* list, u64 address, u64 size, bool biased);
// The signature (an ID3D12CommandSignature, released with its last
// reference); empty: none.
[[nodiscard]] HostRef host_signature(u32 kind, u32 stride);

}  // namespace larp::gpu::draw
