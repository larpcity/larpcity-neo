// larp-gpu rt.rs: our passes (see rt_passes.h).
#include "larp/gpu/rt_passes.h"

#include <d3dcompiler.h>

#include <bit>
#include <format>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::rt {

const std::string_view kDecode = R"hlsl(
cbuffer C : register(b0) { uint triangles; uint swap; uint bias; uint unused; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
uint u16at(uint o) {
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint2 rec = ib.Load2(bias + 12u + 16u * (tri >> 21));
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    return uint3(u16at(at + 2u * (base + c0)), u16at(at + 2u * (base + c1)), u16at(at + 2u * (base + c2)));
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    uint first = 12u + 16u * blocks;
    uint3 a = corners(2u * p, first, words);
    uint3 b = corners(2u * p + 1u, first, words);
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
)hlsl";

const std::string_view kPositions = R"hlsl(
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint unused; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    outb.Store3(12u * v, asuint(o));
}
)hlsl";

const std::string_view kInstances = R"hlsl(
cbuffer C : register(b0) { uint count; uint entries; uint bias; uint unused; };
ByteAddressBuffer src : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);
RWByteAddressBuffer misses : register(u1);
ByteAddressBuffer copies : register(t2);
RWByteAddressBuffer arrayb : register(u2);
bool before(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint lo = 0u;
        uint hi = entries;
        while (lo < hi) {
            uint mid = (lo + hi) / 2u;
            if (before(table.Load2(16u * mid), blas)) lo = mid + 1u; else hi = mid;
        }
        bool found = false;
        if (lo < entries) {
            uint2 k = table.Load2(16u * lo);
            found = k.x == blas.x && k.y == blas.y;
        }
        if (found) {
            d3.zw = table.Load2(16u * lo + 8u);
            copy = copies.Load(4u * lo);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
            uint was;
            misses.InterlockedAdd(0, 1u, was);
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
)hlsl";

const std::string_view kTriangles = R"hlsl(
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
uint byte_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }
uint half_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu; }
float unorm16(uint h) { return float(h) / 65535.0; }
float snorm16(uint h) { return max(float(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float unorm8(uint b) { return float(b) / 255.0; }
float snorm8(uint b) { return max(float(asint(b << 24u) >> 24) / 127.0, -1.0); }
float3 vertex(uint v) {
    uint a = vbias + stride * min(v, vertices - 1u);
    if (format == 6u) return asfloat(vb.Load3(a));
    if (format == 10u) return f16tof32(uint3(half_at(a), half_at(a + 2u), half_at(a + 4u)));
    if (format == 34u) return float3(f16tof32(uint2(half_at(a), half_at(a + 2u))), 0.0);
    if (format == 13u) return float3(snorm16(half_at(a)), snorm16(half_at(a + 2u)), snorm16(half_at(a + 4u)));
    if (format == 37u) return float3(snorm16(half_at(a)), snorm16(half_at(a + 2u)), 0.0);
    if (format == 11u) return float3(unorm16(half_at(a)), unorm16(half_at(a + 2u)), unorm16(half_at(a + 4u)));
    if (format == 35u) return float3(unorm16(half_at(a)), unorm16(half_at(a + 2u)), 0.0);
    if (format == 24u) {
        uint w = vb.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0;
    }
    if (format == 28u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), unorm8(byte_at(a + 2u)));
    if (format == 31u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), snorm8(byte_at(a + 2u)));
    if (format == 49u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), 0.0);
    if (format == 51u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), 0.0);
    return float3(0.0, 0.0, 0.0);
}
uint index_of(uint k) {
    if (index_size == 0u) return k;
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        return (ib.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu;
    }
    return ib.Load(ibias + 4u * k);
}
float3 placed(float3 p, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u && id.x < triangles) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    uint area = 4u * (geometries + 2u);
    for (uint t = id.x; t < triangles; t += threads) {
        float3 p0 = placed(vertex(index_of(3u * t)), r0, r1, r2);
        float3 p1 = placed(vertex(index_of(3u * t + 1u)), r0, r1, r2);
        float3 p2 = placed(vertex(index_of(3u * t + 2u)), r0, r1, r2);
        uint at = area + 36u * (first + t);
        outb.Store3(at, asuint(p0));
        outb.Store3(at + 12u, asuint(p1));
        outb.Store3(at + 24u, asuint(p2));
    }
}
)hlsl";

const std::string_view kCopy = R"hlsl(
cbuffer C : register(b0) { uint source; uint dest; uint quads; uint threads; };
RWStructuredBuffer<uint> pool : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint s = source >> 2;
    uint d = dest >> 2;
    for (uint q = id.x; q < quads; q += threads) {
        uint off = 4u * q;
        pool[d + off]      = pool[s + off];
        pool[d + off + 1u] = pool[s + off + 1u];
        pool[d + off + 2u] = pool[s + off + 2u];
        pool[d + off + 3u] = pool[s + off + 3u];
    }
}
)hlsl";

namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

std::string blob_text(ID3DBlob* b) {
  if (b == nullptr) return {};
  std::string s(static_cast<const char*>(b->GetBufferPointer()), b->GetBufferSize());
  b->Release();
  return s;
}

HMODULE system_module(const wchar_t* name) {
  if (const HMODULE m = GetModuleHandleW(name)) return m;
  return LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
}

}  // namespace

Pass& Pass::operator=(Pass&& o) noexcept {
  if (this != &o) {
    this->~Pass();
    root = o.root;
    pso = o.pso;
    o.root = nullptr;
    o.pso = nullptr;
  }
  return *this;
}

Pass::~Pass() {
  if (pso != nullptr) pso->Release();
  if (root != nullptr) root->Release();
  pso = nullptr;
  root = nullptr;
}

void Pass::bind(ID3D12GraphicsCommandList* list) const {
  list->SetComputeRootSignature(root);
  list->SetPipelineState(pso);
}

std::expected<std::string, std::string> compile(std::string_view source) {
  using Compile = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT,
                                   UINT, ID3DBlob**, ID3DBlob**);
  const HMODULE m = system_module(L"d3dcompiler_47.dll");
  const auto d3d_compile =
      m == nullptr ? nullptr : reinterpret_cast<Compile>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile")));
  if (d3d_compile == nullptr) return std::unexpected(std::string("no d3dcompiler_47"));
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT hr =
      d3d_compile(source.data(), source.size(), nullptr, nullptr, nullptr, "main", "cs_5_1", 0, 0, &code, &errors);
  std::string text = blob_text(errors);
  if (FAILED(hr) || code == nullptr) {
    if (code != nullptr) code->Release();
    return std::unexpected(text.empty() ? std::format("D3DCompile {:#x}", static_cast<u32>(hr)) : text);
  }
  return blob_text(code);
}

std::expected<std::string, std::string> root_blob(const RootShape& shape) {
  std::vector<D3D12_ROOT_PARAMETER> params;
  D3D12_ROOT_PARAMETER c{};
  c.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  c.Constants.Num32BitValues = shape.constants;
  c.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params.push_back(c);
  for (u32 r = 0; r < shape.srvs; ++r) {
    D3D12_ROOT_PARAMETER p{};
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p.Descriptor.ShaderRegister = r;
    p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params.push_back(p);
  }
  for (u32 r = 0; r < shape.uavs; ++r) {
    D3D12_ROOT_PARAMETER p{};
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p.Descriptor.ShaderRegister = r;
    p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params.push_back(p);
  }
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = static_cast<UINT>(params.size());
  desc.pParameters = params.data();
  using Serialize = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**,
                                     ID3DBlob**);
  const HMODULE m = system_module(L"d3d12.dll");
  const auto serialize = m == nullptr ? nullptr
                                      : reinterpret_cast<Serialize>(
                                            reinterpret_cast<void*>(GetProcAddress(m, "D3D12SerializeRootSignature")));
  if (serialize == nullptr) return std::unexpected(std::string("no d3d12"));
  ID3DBlob* blob = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT hr = serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors);
  std::string text = blob_text(errors);
  if (FAILED(hr) || blob == nullptr) {
    if (blob != nullptr) blob->Release();
    return std::unexpected(text.empty() ? std::format("D3D12SerializeRootSignature {:#x}", static_cast<u32>(hr)) : text);
  }
  return blob_text(blob);
}

std::expected<Pass, std::string> pass(ID3D12Device* device, std::string_view what, std::string_view source,
                                      const RootShape& shape) {
  const auto code = compile(source);
  if (!code) {
    log_text(Level::Warn, kModule,
             std::format("host ray tracing: a pass of ours does not compile what={} errors={}", what, code.error()));
    return std::unexpected(code.error());
  }
  const auto root_bytes = root_blob(shape);
  if (!root_bytes) return std::unexpected(root_bytes.error());
  ID3D12RootSignature* root = nullptr;
  HRESULT hr = device->CreateRootSignature(0, root_bytes->data(), root_bytes->size(), __uuidof(ID3D12RootSignature),
                                           reinterpret_cast<void**>(&root));
  if (FAILED(hr) || root == nullptr) return std::unexpected(std::format("CreateRootSignature {:#x}", static_cast<u32>(hr)));
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root;
  desc.CS = {code->data(), code->size()};
  ID3D12PipelineState* pso = nullptr;
  hr = device->CreateComputePipelineState(&desc, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(&pso));
  if (FAILED(hr) || pso == nullptr) {
    root->Release();
    const std::string error = std::format("{:#x}", static_cast<u32>(hr));
    log_text(Level::Warn, kModule,
             std::format("host ray tracing: a pass of ours has no pipeline what={} error={}", what, error));
    return std::unexpected(error);
  }
  return Pass(root, pso);
}

std::array<float, 3> quantised(const std::array<u32, 8>& header, u32 d0, u32 d1) noexcept {
  const u32 q[3] = {d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16};
  std::array<float, 3> p{};
  for (usize i = 0; i < 3; ++i)
    p[i] = static_cast<float>(q[i]) * std::bit_cast<float>(header[4 + i]) + std::bit_cast<float>(header[i]);
  switch (header[3]) {
    case 0: return {p[2], p[1], p[0]};
    case 1: return {p[1], p[2], p[0]};
    default: return p;
  }
}

}  // namespace larp::gpu::rt
