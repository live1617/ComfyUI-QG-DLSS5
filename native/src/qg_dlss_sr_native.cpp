// qg_dlss_sr_native.dll - self-written native bridge for NVIDIA DLSS Super
// Resolution (NGX Feature 1, SuperSampling) used by ComfyUI-QG-DLSS5.
//
// Exports (x64 C ABI):
//   qg_sr_create(unsigned w, unsigned h, unsigned out_w, unsigned out_h,
//                const char* runtime_dir) -> handle
//       Source RGBA8 is w x h, upscaled RGBA8 output is out_w x out_h.
//       Returns NULL on failure; last_error() is one of:
//         "invalid create arguments"  (zero dimensions or NULL runtime_dir)
//         "LoadNvngxDlss"             (runtime dir / nvngx_dlss.dll / NGX init failure)
//         "CreateGpuResources"        (D3D12 resources or CreateFeature failure)
//       Alpha upscaling is disabled (output alpha is not used by the node),
//       depth is flagged inverted (1 = near) and the render preset is chosen
//       by upscale tier: DLAA/Quality/Balanced -> K, Performance -> M,
//       UltraPerformance -> L.
//   qg_sr_process_rgba(handle, src, dst, in_bytes, out_bytes) -> int
//       0 on success, 6 (ERROR_INVALID_HANDLE) for a NULL handle, 87
//       (ERROR_INVALID_PARAMETER) for NULL buffers / wrong byte sizes,
//       21 (not ready) / 31 (GPU failure) for runtime failures.
//       Depth (0.5) and motion (zero) are synthetic: DLSS SR runs in spatial
//       mode on each image.  The first frame after create/reset uses Reset=1;
//       later frames reuse temporal history until qg_sr_reset() is called.
//   qg_sr_process_rgba_guided(handle, src, motion, depth, dst, in_bytes, out_bytes) -> int
//       Same as qg_sr_process_rgba but with optional per-frame guidance:
//       motion = H x W x 2 float16 (current -> previous, in source pixels),
//       depth  = H x W float32 (normalised inverse depth [0,1], larger = closer,
//       Depth Anything convention).  NULL motion uses zero motion, NULL depth
//       uses constant 0.5; returning to NULL restores those defaults.
//   qg_sr_reset(handle)
//   qg_sr_destroy(handle)
//   qg_sr_info(handle) -> const char*
//   qg_sr_last_error() -> const char*
//
// The DLL talks directly to the NVIDIA NGX core (nvngx.dll from the driver) and
// loads nvngx_dlss.dll from runtime_dir.  It does not contain or redistribute
// any NVIDIA binary.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "qg_ngx_min.h"

#define QG_EXPORT extern "C" __declspec(dllexport)

namespace {

// DLSS SR render preset hint values (NVSDK_NGX_DLSS_Hint_Render_Preset).
static const int QG_SR_PRESET_K = 11;
static const int QG_SR_PRESET_L = 12;
static const int QG_SR_PRESET_M = 13;
// Constant fallback guides (same values as the spatial-only mode).
static const float QG_SR_DEFAULT_DEPTH = 0.5f;

// NVIDIA DLSS 5 recommended render presets per quality tier.
const char* preset_label_for_quality(int quality) {
    switch (quality) {
        case QG_DLSS_PERF_DLAA:
        case QG_DLSS_PERF_MAX_QUALITY:
        case QG_DLSS_PERF_BALANCED:
            return "K";
        case QG_DLSS_PERF_MAX_PERF:
            return "M";
        default:
            return "L";
    }
}

// ------------------------------------------------------------------ logging
// Logging is opt-in: set QG_DLSS5_SR_LOG=1 (default path under Public) or
// QG_DLSS5_SR_LOG=<full path> to enable a diagnostic trace file.
std::wstring log_path() {
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetEnvironmentVariableW(L"QG_DLSS5_SR_LOG", buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (n > 0 && n < sizeof(buf) / sizeof(buf[0])) {
        std::wstring v(buf, n);
        if (v == L"1") {
            CreateDirectoryW(L"C:\\Users\\Public\\QG-DLSS5", nullptr);
            return L"C:\\Users\\Public\\QG-DLSS5\\qg_dlss_sr_native.log";
        }
        return v;
    }
    return std::wstring();
}

void log_line(const char* fmt, ...) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    std::wstring p = log_path();
    if (p.empty()) return;
    FILE* f = _wfopen(p.c_str(), L"a");
    if (!f) return;
    SYSTEMTIME st;
    GetLocalTime(&st);
    fprintf(f, "[%02d:%02d:%02d.%03d] ", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fputc('\n', f);
    fclose(f);
}

// ------------------------------------------------------------------ strings
std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring out((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &out[0], n);
    return out;
}

std::string narrow_ascii(const std::wstring& s) {
    std::string out;
    out.reserve(s.size());
    for (wchar_t c : s) out.push_back(c < 128 ? (char)c : '?');
    return out;
}

bool file_exists(const std::wstring& p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool make_dirs(const std::wstring& dir) {
    if (dir.empty()) return false;
    std::wstring cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        wchar_t c = dir[i];
        cur.push_back(c);
        if ((c == L'\\' || c == L'/') && cur.size() > 3) CreateDirectoryW(cur.c_str(), nullptr);
    }
    CreateDirectoryW(dir.c_str(), nullptr);
    DWORD a = GetFileAttributesW(dir.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

// ------------------------------------------------------------------ last error
thread_local std::string tl_error;

void set_error(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    tl_error = buf;
    log_line("[error] %s", buf);
}

void set_error_r(const char* what, NVSDK_NGX_Result r) {
    set_error("%s (0x%08x)", what, (unsigned)r);
}

// Optional NGX core log sink: only attached when QG_DLSS5_SR_LOG is set, so
// preset selection / feature flags can be verified from the trace file.
void ngx_log_cb(const char* message, int level, uint32_t feature) {
    if (!message) return;
    std::string text(message);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    if (!text.empty()) log_line("[ngx lv=%d f=%u] %s", level, (unsigned)feature, text.c_str());
}

// ------------------------------------------------------------------ NGX core lookup
bool core_has_api(HMODULE mod) {
    return mod && GetProcAddress(mod, "NVSDK_NGX_D3D12_GetCapabilityParameters") &&
           GetProcAddress(mod, "NVSDK_NGX_D3D12_CreateFeature") &&
           GetProcAddress(mod, "NVSDK_NGX_D3D12_EvaluateFeature");
}

std::wstring reg_string(HKEY root, const wchar_t* subkey, const wchar_t* value) {
    HKEY k = nullptr;
    if (RegOpenKeyExW(root, subkey, 0, KEY_READ, &k) != ERROR_SUCCESS) return std::wstring();
    wchar_t buf[1024];
    DWORD type = 0, size = sizeof(buf);
    std::wstring out;
    if (RegQueryValueExW(k, value, nullptr, &type, (LPBYTE)buf, &size) == ERROR_SUCCESS &&
        (type == REG_SZ || type == REG_EXPAND_SZ) && size >= 2) {
        out.assign(buf, (size / sizeof(wchar_t)) - 1);
    }
    RegCloseKey(k);
    return out;
}

HMODULE load_core_dll(const std::wstring& runtime_dir) {
    std::vector<std::wstring> dirs;
    auto add_dir = [&](const std::wstring& dir) {
        if (!dir.empty()) dirs.push_back(dir);
    };

    add_dir(runtime_dir);
    add_dir(reg_string(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath"));
    add_dir(reg_string(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath"));
    add_dir(reg_string(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath"));

    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\nv_dispsi.inf_amd64_*", &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                add_dir(std::wstring(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\") + fd.cFileName);
            }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    wchar_t sys[MAX_PATH];
    UINT n = GetSystemDirectoryW(sys, MAX_PATH);
    if (n > 0 && n < MAX_PATH) add_dir(sys);

    // Prefer the real driver NGX implementation (_nvngx.dll) anywhere before
    // the legacy nvngx.dll compatibility wrapper shipped inside runtime dirs.
    std::vector<std::wstring> candidates;
    for (const auto& d : dirs) candidates.push_back(d + L"\\_nvngx.dll");
    for (const auto& d : dirs) candidates.push_back(d + L"\\nvngx.dll");

    for (const auto& c : candidates) {
        if (!file_exists(c)) continue;
        HMODULE mod = LoadLibraryExW(c.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!mod) {
            log_line("load core candidate failed (%lu): %s", (unsigned long)GetLastError(), narrow_ascii(c).c_str());
            continue;
        }
        if (!core_has_api(mod)) {
            log_line("skip non-NGX-core nvngx.dll: %s", narrow_ascii(c).c_str());
            FreeLibrary(mod);
            continue;
        }
        log_line("NGX core loaded: %s", narrow_ascii(c).c_str());
        return mod;
    }
    return nullptr;
}

// ------------------------------------------------------------------ session
struct SrSession {
    UINT width = 0;
    UINT height = 0;
    UINT out_width = 0;
    UINT out_height = 0;
    UINT in_row_pitch = 0;   // 256-aligned row pitch in bytes (upload)
    UINT out_row_pitch = 0;  // 256-aligned row pitch in bytes (readback)
    uint32_t in_bytes = 0;
    uint32_t out_bytes = 0;

    HMODULE core = nullptr;
    HMODULE feature = nullptr;
    ID3D12Device* device = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12Fence* fence = nullptr;
    HANDLE fence_event = nullptr;
    UINT64 fence_value = 0;

    ID3D12Resource* tex_color = nullptr;
    ID3D12Resource* tex_depth = nullptr;
    ID3D12Resource* tex_mvec = nullptr;
    ID3D12Resource* tex_out = nullptr;
    ID3D12Resource* up_color = nullptr;
    ID3D12Resource* up_depth = nullptr;
    ID3D12Resource* up_mvec = nullptr;
    ID3D12Resource* readback = nullptr;
    uint8_t* up_color_ptr = nullptr;
    uint8_t* up_depth_ptr = nullptr;
    uint8_t* up_mvec_ptr = nullptr;
    uint8_t* readback_ptr = nullptr;

    D3D12_RESOURCE_STATES st_color = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_depth = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_mvec = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_out = D3D12_RESOURCE_STATE_COMMON;

    NVSDK_NGX_Handle* ngx_handle = nullptr;
    NVSDK_NGX_Parameter* params = nullptr;

    bool ngx_ready = false;
    bool ngx_inited = false;  // true only after NVSDK_NGX_D3D12_Init* succeeded
    bool need_reset = true;
    bool motion_custom = false;  // true while up_mvec holds caller-supplied motion
    bool depth_custom = false;   // true while up_depth holds a caller-supplied depth
    uint64_t frame_id = 0;
    int perf_quality = 0;
    std::string info;
    std::mutex mu;
};

std::mutex g_ngx_mu;  // serializes NGX calls across sessions (NGX core is a process singleton)

template <class T>
void safe_release(T*& p) {
    if (p) {
        p->Release();
        p = nullptr;
    }
}

void destroy_d3d(SrSession* s);
void destroy_ngx(SrSession* s);

void cleanup_session(SrSession* s) {
    destroy_ngx(s);
    destroy_d3d(s);
    if (s->feature) { FreeLibrary(s->feature); s->feature = nullptr; }
    if (s->core) { FreeLibrary(s->core); s->core = nullptr; }
}

// ---- D3D12 helpers -------------------------------------------------
ID3D12Resource* make_tex2d(ID3D12Device* dev, UINT w, UINT h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Alignment = 0;
    desc.Width = w;
    desc.Height = h;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = fmt;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = flags;
    ID3D12Resource* res = nullptr;
    HRESULT hr = dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                              D3D12_RESOURCE_STATE_COMMON, nullptr,
                                              IID_ID3D12Resource, (void**)&res);
    if (FAILED(hr)) {
        log_line("CreateCommittedResource(tex %ux%u fmt=%d) failed hr=0x%08lx", w, h, (int)fmt, (unsigned long)hr);
        return nullptr;
    }
    return res;
}

ID3D12Resource* make_linear_buffer(ID3D12Device* dev, UINT64 size, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Alignment = 0;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* res = nullptr;
    HRESULT hr = dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                              IID_ID3D12Resource, (void**)&res);
    if (FAILED(hr)) {
        log_line("CreateCommittedResource(buffer size=%llu type=%d) failed hr=0x%08lx",
                 (unsigned long long)size, (int)type, (unsigned long)hr);
        return nullptr;
    }
    return res;
}

bool gpu_wait(SrSession* s) {
    if (!s->queue || !s->fence || !s->fence_event) return false;
    s->fence_value += 1;
    const UINT64 val = s->fence_value;
    HRESULT hr = s->queue->Signal(s->fence, val);
    if (FAILED(hr)) {
        log_line("fence Signal failed hr=0x%08lx", (unsigned long)hr);
        return false;
    }
    if (s->fence->GetCompletedValue() >= val) return true;
    hr = s->fence->SetEventOnCompletion(val, s->fence_event);
    if (FAILED(hr)) {
        log_line("SetEventOnCompletion failed hr=0x%08lx", (unsigned long)hr);
        return false;
    }
    DWORD w = WaitForSingleObject(s->fence_event, 30000);
    if (w != WAIT_OBJECT_0) {
        log_line("GPU fence wait failed (%lu)", (unsigned long)w);
        return false;
    }
    return true;
}

bool execute_list(SrSession* s) {
    if (!s->cmd || !s->queue) return false;
    HRESULT hr = s->cmd->Close();
    if (FAILED(hr)) {
        log_line("CommandList::Close failed hr=0x%08lx", (unsigned long)hr);
        return false;
    }
    ID3D12CommandList* lists[1] = {s->cmd};
    s->queue->ExecuteCommandLists(1, lists);
    return gpu_wait(s);
}

void transition(SrSession* s, ID3D12Resource* res, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES next) {
    if (!res || cur == next) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = next;
    s->cmd->ResourceBarrier(1, &b);
    cur = next;
}

void copy_upload_to_tex(SrSession* s, ID3D12Resource* upload, ID3D12Resource* tex, DXGI_FORMAT fmt,
                        UINT w, UINT h, UINT row_pitch) {
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = upload;
    src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint.Offset = 0;
    src.PlacedFootprint.Footprint.Format = fmt;
    src.PlacedFootprint.Footprint.Width = w;
    src.PlacedFootprint.Footprint.Height = h;
    src.PlacedFootprint.Footprint.Depth = 1;
    src.PlacedFootprint.Footprint.RowPitch = row_pitch;
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = tex;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst.SubresourceIndex = 0;
    s->cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

void copy_tex_to_readback(SrSession* s, ID3D12Resource* tex, DXGI_FORMAT fmt, UINT w, UINT h, UINT row_pitch) {
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = tex;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = s->readback;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Offset = 0;
    dst.PlacedFootprint.Footprint.Format = fmt;
    dst.PlacedFootprint.Footprint.Width = w;
    dst.PlacedFootprint.Footprint.Height = h;
    dst.PlacedFootprint.Footprint.Depth = 1;
    dst.PlacedFootprint.Footprint.RowPitch = row_pitch;
    s->cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

void zero_motion(SrSession* s) {
    const UINT w = s->width, h = s->height;
    for (UINT y = 0; y < h; ++y) {
        memset(s->up_mvec_ptr + (size_t)y * s->in_row_pitch, 0, (size_t)w * 4);
    }
}

void fill_depth_constant(SrSession* s, float value) {
    const UINT w = s->width, h = s->height;
    for (UINT y = 0; y < h; ++y) {
        float* row = (float*)(s->up_depth_ptr + (size_t)y * s->in_row_pitch);
        for (UINT x = 0; x < w; ++x) row[x] = value;
    }
}

bool create_d3d(SrSession* s) {
    IDXGIFactory4* factory = nullptr;
    HRESULT hr = CreateDXGIFactory2(0, IID_IDXGIFactory4, (void**)&factory);
    if (FAILED(hr) || !factory) {
        set_error("CreateDXGIFactory2 failed (0x%08lx)", (unsigned long)hr);
        if (factory) factory->Release();
        return false;
    }
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a = nullptr;
        HRESULT ehr = factory->EnumAdapters1(i, &a);
        if (ehr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(ehr) || !a) {
            if (a) a->Release();
            log_line("EnumAdapters1(%u) failed hr=0x%08lx", i, (unsigned long)ehr);
            break;
        }
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        if (d.VendorId == 0x10DE && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            adapter = a;
            log_line("adapter: %s luid=%08lx:%08lx", narrow_ascii(d.Description).c_str(),
                     (unsigned long)d.AdapterLuid.HighPart, (unsigned long)d.AdapterLuid.LowPart);
            break;
        }
        a->Release();
    }
    factory->Release();
    if (!adapter) {
        set_error("未找到 NVIDIA 显卡适配器（DLSS 超分需要 NVIDIA RTX 显卡）");
        return false;
    }
    hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_ID3D12Device, (void**)&s->device);
    log_line("D3D12CreateDevice hr=0x%08lx device=%p", (unsigned long)hr, (void*)s->device);
    adapter->Release();
    if (FAILED(hr) || !s->device) {
        set_error("D3D12CreateDevice failed (0x%08lx)", (unsigned long)hr);
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    qd.NodeMask = 0;
    hr = s->device->CreateCommandQueue(&qd, IID_ID3D12CommandQueue, (void**)&s->queue);
    log_line("CreateCommandQueue hr=0x%08lx queue=%p", (unsigned long)hr, (void*)s->queue);
    if (FAILED(hr)) { set_error("CreateCommandQueue failed (0x%08lx)", (unsigned long)hr); return false; }
    hr = s->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator,
                                           (void**)&s->alloc);
    if (FAILED(hr)) { set_error("CreateCommandAllocator failed (0x%08lx)", (unsigned long)hr); return false; }
    hr = s->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s->alloc, nullptr,
                                      IID_ID3D12GraphicsCommandList, (void**)&s->cmd);
    if (FAILED(hr)) { set_error("CreateCommandList failed (0x%08lx)", (unsigned long)hr); return false; }
    s->cmd->Close();
    hr = s->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, (void**)&s->fence);
    if (FAILED(hr)) { set_error("CreateFence failed (0x%08lx)", (unsigned long)hr); return false; }
    s->fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!s->fence_event) { set_error("CreateEvent failed"); return false; }

    const UINT w = s->width, h = s->height, ow = s->out_width, oh = s->out_height;
    const DXGI_FORMAT rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    const DXGI_FORMAT mvfmt = DXGI_FORMAT_R16G16_FLOAT;
    const DXGI_FORMAT dfmt = DXGI_FORMAT_R32_FLOAT;

    s->tex_color = make_tex2d(s->device, w, h, rgba, D3D12_RESOURCE_FLAG_NONE);
    s->tex_depth = make_tex2d(s->device, w, h, dfmt, D3D12_RESOURCE_FLAG_NONE);
    s->tex_mvec = make_tex2d(s->device, w, h, mvfmt, D3D12_RESOURCE_FLAG_NONE);
    s->tex_out = make_tex2d(s->device, ow, oh, rgba, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    log_line("textures color=%p depth=%p mvec=%p out=%p", (void*)s->tex_color, (void*)s->tex_depth,
             (void*)s->tex_mvec, (void*)s->tex_out);

    s->in_row_pitch = ((w * 4u) + 255u) & ~255u;
    s->out_row_pitch = ((ow * 4u) + 255u) & ~255u;
    const UINT64 in_buf_bytes = (UINT64)s->in_row_pitch * h;
    const UINT64 out_buf_bytes = (UINT64)s->out_row_pitch * oh;
    s->up_color = make_linear_buffer(s->device, in_buf_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    s->up_depth = make_linear_buffer(s->device, in_buf_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    s->up_mvec = make_linear_buffer(s->device, in_buf_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    s->readback = make_linear_buffer(s->device, out_buf_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    if (!s->tex_color || !s->tex_depth || !s->tex_mvec || !s->tex_out ||
        !s->up_color || !s->up_depth || !s->up_mvec || !s->readback) {
        if (tl_error.empty()) set_error("创建 D3D12 纹理/缓冲区失败");
        return false;
    }

    auto map_one = [&](ID3D12Resource* res, uint8_t** out, const char* what) -> bool {
        void* p = nullptr;
        HRESULT mhr = res->Map(0, nullptr, &p);
        log_line("map %s hr=0x%08lx ptr=%p", what, (unsigned long)mhr, p);
        if (FAILED(mhr) || !p) {
            *out = nullptr;
            set_error("映射 %s 缓冲失败 (0x%08lx)", what, (unsigned long)mhr);
            return false;
        }
        *out = (uint8_t*)p;
        return true;
    };
    if (!map_one(s->up_color, &s->up_color_ptr, "color") ||
        !map_one(s->up_depth, &s->up_depth_ptr, "depth") ||
        !map_one(s->up_mvec, &s->up_mvec_ptr, "mvec") ||
        !map_one(s->readback, &s->readback_ptr, "readback")) {
        return false;
    }

    // Synthetic fallback guides: constant depth 0.5 and zero motion vectors.
    fill_depth_constant(s, QG_SR_DEFAULT_DEPTH);
    zero_motion(s);
    return true;
}

void destroy_d3d(SrSession* s) {
    if (s->up_color_ptr) { s->up_color->Unmap(0, nullptr); s->up_color_ptr = nullptr; }
    if (s->up_depth_ptr) { s->up_depth->Unmap(0, nullptr); s->up_depth_ptr = nullptr; }
    if (s->up_mvec_ptr) { s->up_mvec->Unmap(0, nullptr); s->up_mvec_ptr = nullptr; }
    if (s->readback_ptr) { s->readback->Unmap(0, nullptr); s->readback_ptr = nullptr; }
    safe_release(s->tex_color);
    safe_release(s->tex_depth);
    safe_release(s->tex_mvec);
    safe_release(s->tex_out);
    safe_release(s->up_color);
    safe_release(s->up_depth);
    safe_release(s->up_mvec);
    safe_release(s->readback);
    safe_release(s->fence);
    safe_release(s->cmd);
    safe_release(s->alloc);
    safe_release(s->queue);
    safe_release(s->device);
    if (s->fence_event) { CloseHandle(s->fence_event); s->fence_event = nullptr; }
}

// ---- NGX ------------------------------------------------------------
int choose_perf_quality(UINT w, UINT h, UINT ow, UINT oh) {
    const double sx = (double)ow / (double)w;
    if (ow == w && oh == h) return QG_DLSS_PERF_DLAA;
    if (sx <= 1.55) return QG_DLSS_PERF_MAX_QUALITY;
    if (sx <= 1.9) return QG_DLSS_PERF_BALANCED;
    if (sx <= 2.2) return QG_DLSS_PERF_MAX_PERF;
    return QG_DLSS_PERF_ULTRA_PERFORMANCE;
}

void push_eval_params(SrSession* s) {
    s->params->Set("Color", s->tex_color);
    s->params->Set("Output", s->tex_out);
    s->params->Set("Depth", s->tex_depth);
    s->params->Set("MotionVectors", s->tex_mvec);
    s->params->Set("Jitter.Offset.X", 0.0f);
    s->params->Set("Jitter.Offset.Y", 0.0f);
    s->params->Set("Sharpness", 0.0f);
    s->params->Set("Reset", (int)(s->need_reset ? 1 : 0));
    s->params->Set("MV.Scale.X", 1.0f);
    s->params->Set("MV.Scale.Y", 1.0f);
    s->params->Set("FrameTimeDeltaInMsec", 0.0f);
    s->params->Set("DLSS.Pre.Exposure", 1.0f);
    s->params->Set("DLSS.Exposure.Scale", 1.0f);
    s->params->Set("DLSS.Input.Color.Subrect.Base.X", (unsigned int)0);
    s->params->Set("DLSS.Input.Color.Subrect.Base.Y", (unsigned int)0);
    s->params->Set("DLSS.Input.Depth.Subrect.Base.X", (unsigned int)0);
    s->params->Set("DLSS.Input.Depth.Subrect.Base.Y", (unsigned int)0);
    s->params->Set("DLSS.Input.MV.Subrect.Base.X", (unsigned int)0);
    s->params->Set("DLSS.Input.MV.Subrect.Base.Y", (unsigned int)0);
    s->params->Set("DLSS.Output.Subrect.Base.X", (unsigned int)0);
    s->params->Set("DLSS.Output.Subrect.Base.Y", (unsigned int)0);
    s->params->Set("DLSS.Render.Subrect.Dimensions.Width", (unsigned int)s->width);
    s->params->Set("DLSS.Render.Subrect.Dimensions.Height", (unsigned int)s->height);
    s->params->Set("DLSS.Indicator.Invert.X.Axis", (int)0);
    s->params->Set("DLSS.Indicator.Invert.Y.Axis", (int)0);
}

bool create_ngx(SrSession* s, const std::wstring& runtime_dir, bool* load_failure) {
    *load_failure = true;
    if (!s->core) {
        set_error("未找到 NVIDIA NGX 核心库 nvngx.dll（需要较新的 NVIDIA 驱动）");
        return false;
    }
    auto fnInit = (FnInit)GetProcAddress(s->core, "NVSDK_NGX_D3D12_Init");
    auto fnInitPid = (FnInitProjectId)GetProcAddress(s->core, "NVSDK_NGX_D3D12_Init_ProjectID");
    auto fnGetCap = (FnGetCapabilityParameters)GetProcAddress(s->core, "NVSDK_NGX_D3D12_GetCapabilityParameters");
    auto fnCreate = (FnCreateFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_CreateFeature");
    auto fnEval = (FnEvaluateFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto fnRelease = (FnReleaseFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_ReleaseFeature");
    if ((!fnInit && !fnInitPid) || !fnGetCap || !fnCreate || !fnEval || !fnRelease) {
        set_error("NGX 核心库缺少所需的 D3D12 导出函数");
        return false;
    }
    std::lock_guard<std::mutex> ngx_lk(g_ngx_mu);

    std::wstring app_data = L"C:\\Users\\Public\\QG-DLSS5\\ngx";
    wchar_t env_buf[MAX_PATH * 2];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", env_buf, (DWORD)(sizeof(env_buf) / sizeof(env_buf[0])));
    if (n > 0 && n < sizeof(env_buf) / sizeof(env_buf[0])) {
        app_data = std::wstring(env_buf, n) + L"\\QG-DLSS5\\ngx";
    }
    if (!make_dirs(app_data)) log_line("warning: 无法创建 NGX 数据目录 %s", narrow_ascii(app_data).c_str());

    std::wstring prev_dir;
    wchar_t prev_buf[MAX_PATH * 2];
    DWORD prev_n = GetDllDirectoryW((DWORD)(sizeof(prev_buf) / sizeof(prev_buf[0])), prev_buf);
    if (prev_n > 0 && prev_n < sizeof(prev_buf) / sizeof(prev_buf[0])) prev_dir.assign(prev_buf, prev_n);
    SetDllDirectoryW(runtime_dir.c_str());
    log_line("calling Init appData=%s device=%p ver=0x%x feature=%p", narrow_ascii(app_data).c_str(),
             (void*)s->device, (unsigned)QG_NGX_API_VERSION, (void*)s->feature);
    NVSDK_NGX_FeatureCommonInfo common{};
    const wchar_t* path_arr[1] = {runtime_dir.c_str()};
    alignas(16) unsigned char internal_data[64] = {0};
    common.PathListInfo.Path = path_arr;
    common.PathListInfo.Length = 1;
    common.InternalData = internal_data;
    const bool trace_ngx = !log_path().empty();
    common.LoggingInfo.LoggingCallback = trace_ngx ? ngx_log_cb : nullptr;
    common.LoggingInfo.MinimumLoggingLevel = trace_ngx ? 5 : 0;
    common.LoggingInfo.DisableOtherLoggingSinks = false;
    NVSDK_NGX_Result r = 0;
    if (fnInitPid) {
        r = fnInitPid("b7c2a1f4-3e5d-4b6a-8c9d-1f2e3d4c5b6a", QG_NGX_ENGINE_CUSTOM,
                      "QG-DLSS5-SR-1.1", app_data.c_str(), s->device, QG_NGX_API_VERSION, &common);
        log_line("Init_ProjectID result=0x%08x", (unsigned)r);
    }
    if (qg_ngx_failed(r) && fnInit) {
        r = fnInit(0x51474453ULL, app_data.c_str(), s->device, QG_NGX_API_VERSION);
        log_line("Init (classic fallback) result=0x%08x", (unsigned)r);
    }
    SetDllDirectoryW(prev_dir.empty() ? nullptr : prev_dir.c_str());
    log_line("Init result=0x%08x (runtimeDir=%s)", (unsigned)r, narrow_ascii(runtime_dir).c_str());
    if (qg_ngx_failed(r)) {
        set_error_r("NVSDK_NGX_D3D12_Init 失败", r);
        return false;
    }
    s->ngx_inited = true;
    *load_failure = false;

    NVSDK_NGX_Parameter* caps = nullptr;
    r = fnGetCap(&caps);
    log_line("GetCapabilityParameters result=0x%08x ptr=%p", (unsigned)r, (void*)caps);
    if (qg_ngx_failed(r) || !caps) {
        set_error_r("NVSDK_NGX_D3D12_GetCapabilityParameters 失败", r);
        return false;
    }
    int available = -1, init_res = 0, needs_driver = -1;
    NVSDK_NGX_Result rr = caps->Get("SuperSampling.Available", &available);
    log_line("SuperSampling.Available get=0x%08x val=%d", (unsigned)rr, available);
    rr = caps->Get("SuperSampling.FeatureInitResult", &init_res);
    log_line("SuperSampling.FeatureInitResult get=0x%08x val=%d (0x%08x)", (unsigned)rr, init_res, (unsigned)init_res);
    rr = caps->Get("SuperSampling.NeedsUpdatedDriver", &needs_driver);
    log_line("SuperSampling.NeedsUpdatedDriver get=0x%08x val=%d", (unsigned)rr, needs_driver);
    if (available == 0) {
        set_error("DLSS 超分不可用（SuperSampling.Available=0, FeatureInitResult=0x%08x）", (unsigned)init_res);
        return false;
    }

    s->params = caps;
    s->perf_quality = choose_perf_quality(s->width, s->height, s->out_width, s->out_height);
    // Alpha upscaling is off: the plugin only consumes RGB (disabling it saves
    // the per-pixel alpha pass).  Depth is flagged inverted so [0,1] inverse
    // depth (larger = closer) matches the guidance contract.
    const int flags = QG_DLSS_FLAG_DEPTH_INVERTED;
    s->params->Set("CreationNodeMask", (unsigned int)1);
    s->params->Set("VisibilityNodeMask", (unsigned int)1);
    s->params->Set("Width", (unsigned int)s->width);
    s->params->Set("Height", (unsigned int)s->height);
    s->params->Set("OutWidth", (unsigned int)s->out_width);
    s->params->Set("OutHeight", (unsigned int)s->out_height);
    s->params->Set("PerfQualityValue", (int)s->perf_quality);
    s->params->Set("DLSS.Feature.Create.Flags", (int)flags);
    // Per-tier render presets (NVIDIA DLSS 5 recommendation):
    // DLAA / Quality / Balanced -> K, Performance -> M, UltraPerformance -> L.
    s->params->Set("DLSS.Hint.Render.Preset.DLAA", (int)QG_SR_PRESET_K);
    s->params->Set("DLSS.Hint.Render.Preset.Quality", (int)QG_SR_PRESET_K);
    s->params->Set("DLSS.Hint.Render.Preset.Balanced", (int)QG_SR_PRESET_K);
    s->params->Set("DLSS.Hint.Render.Preset.Performance", (int)QG_SR_PRESET_M);
    s->params->Set("DLSS.Hint.Render.Preset.UltraPerformance", (int)QG_SR_PRESET_L);
    s->params->Set("DLSS.Enable.Output.Subrects", (int)0);

    if (FAILED(s->alloc->Reset()) || FAILED(s->cmd->Reset(s->alloc, nullptr))) {
        set_error("重置命令列表失败（CreateFeature 前）");
        return false;
    }
    r = fnCreate(s->cmd, QG_NGX_FEATURE_SUPER_SAMPLING, s->params, &s->ngx_handle);
    log_line("CreateFeature(SR) result=0x%08x handle=%p", (unsigned)r, (void*)s->ngx_handle);
    if (qg_ngx_failed(r) || !s->ngx_handle) {
        set_error_r("NVSDK_NGX_D3D12_CreateFeature(Feature 1) 失败", r);
        return false;
    }
    if (!execute_list(s)) {
        set_error("CreateFeature 后 GPU 执行命令列表超时或失败");
        return false;
    }

    char mult[32];
    snprintf(mult, sizeof(mult), "%.2fx", (double)s->out_width / (double)s->width);
    s->info = "bridge=qg-sr-native-1, feature=1, featureName=SuperSampling, init=ngx-core, size=" +
              std::to_string(s->width) + "x" + std::to_string(s->height) + ", output=" +
              std::to_string(s->out_width) + "x" + std::to_string(s->out_height) +
              ", multiplier=" + mult + ", perfQuality=" + std::to_string(s->perf_quality) +
              ", preset=" + preset_label_for_quality(s->perf_quality) +
              ", color=R8G8B8A8_UNORM, depth=guided-or-constant-0.5, motion=guided-or-zero" +
              std::string(", alphaUpscaling=off, depthInverted=1, runtime=") +
              narrow_ascii(runtime_dir);
    s->ngx_ready = true;
    return true;
}

void destroy_ngx(SrSession* s) {
    if (!s->core) return;
    std::lock_guard<std::mutex> lk(g_ngx_mu);
    if (s->ngx_handle) {
        auto fnRelease = (FnReleaseFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_ReleaseFeature");
        if (fnRelease) fnRelease(s->ngx_handle);
        s->ngx_handle = nullptr;
    }
    s->params = nullptr;
    if (s->ngx_inited) {
        auto fnShutdown = (FnShutdown)GetProcAddress(s->core, "NVSDK_NGX_D3D12_Shutdown");
        if (fnShutdown) fnShutdown();
        s->ngx_inited = false;
    }
    s->ngx_ready = false;
}

}  // namespace

// ------------------------------------------------------------------ exports
QG_EXPORT const char* qg_sr_last_error() { return tl_error.c_str(); }

QG_EXPORT const char* qg_sr_info(void* handle) {
    if (!handle) return "";
    SrSession* s = (SrSession*)handle;
    return s->info.c_str();
}

QG_EXPORT void qg_sr_reset(void* handle) {
    if (!handle) return;
    SrSession* s = (SrSession*)handle;
    std::lock_guard<std::mutex> lk(s->mu);
    s->need_reset = true;
    log_line("reset");
}

QG_EXPORT void qg_sr_destroy(void* handle) {
    if (!handle) return;
    SrSession* s = (SrSession*)handle;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        if (s->queue) (void)gpu_wait(s);
        cleanup_session(s);
    }
    delete s;
}

QG_EXPORT void* qg_sr_create(unsigned int width, unsigned int height, unsigned int out_width,
                             unsigned int out_height, const char* runtime_dir) {
    tl_error.clear();
    const char* const ERR_ARGS = "invalid create arguments";
    const char* const ERR_LOAD = "LoadNvngxDlss";
    const char* const ERR_GPU = "CreateGpuResources";
    if (width == 0 || height == 0 || out_width == 0 || out_height == 0 || !runtime_dir || !*runtime_dir) {
        set_error("%s", ERR_ARGS);
        return nullptr;
    }
    std::wstring rt = widen(runtime_dir);
    if (rt.empty()) {
        set_error("%s", ERR_ARGS);
        return nullptr;
    }
    if (!file_exists(rt + L"\\nvngx_dlss.dll")) {
        log_line("[detail] 运行时目录中缺少 nvngx_dlss.dll：%s", runtime_dir);
        set_error("%s", ERR_LOAD);
        return nullptr;
    }
    if (width > 16384u || height > 16384u || out_width > 16384u || out_height > 16384u) {
        log_line("[detail] 尺寸超出 D3D12 纹理上限（最大 16384x16384）：%ux%u -> %ux%u",
                 width, height, out_width, out_height);
        set_error("%s", ERR_GPU);
        return nullptr;
    }

    SrSession* s = new SrSession();
    s->width = width;
    s->height = height;
    s->out_width = out_width;
    s->out_height = out_height;
    s->in_bytes = (uint32_t)((uint64_t)width * height * 4u);
    s->out_bytes = (uint32_t)((uint64_t)out_width * out_height * 4u);
    log_line("create %ux%u -> %ux%u runtimeDir=%s", width, height, out_width, out_height, runtime_dir);

    s->core = load_core_dll(rt);
    if (!s->core) {
        log_line("[detail] 未找到 NVIDIA NGX 核心库 nvngx.dll（已查注册表与驱动目录）");
        cleanup_session(s);
        delete s;
        set_error("%s", ERR_LOAD);
        return nullptr;
    }
    {
        std::wstring feat = rt + L"\\nvngx_dlss.dll";
        s->feature = LoadLibraryExW(feat.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        log_line("feature preload %s -> %p (err=%lu)", narrow_ascii(feat).c_str(), (void*)s->feature,
                 (unsigned long)GetLastError());
    }
    if (!create_d3d(s)) {
        log_line("[detail] %s", tl_error.c_str());
        cleanup_session(s);
        delete s;
        set_error("%s", ERR_GPU);
        return nullptr;
    }
    bool load_failure = true;
    if (!create_ngx(s, rt, &load_failure)) {
        log_line("[detail] %s", tl_error.c_str());
        cleanup_session(s);
        delete s;
        set_error("%s", load_failure ? ERR_LOAD : ERR_GPU);
        return nullptr;
    }
    log_line("sr session ready %ux%u -> %ux%u", width, height, out_width, out_height);
    return s;
}

static int sr_process_impl(SrSession* s, const void* src, const void* motion, const void* depth,
                           void* dst, unsigned int in_bytes, unsigned int out_bytes) {
    if (!src || !dst || in_bytes != s->in_bytes || out_bytes != s->out_bytes) {
        return 87;
    }
    FnEvaluateFeature fnEval = (FnEvaluateFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_EvaluateFeature");
    if (!fnEval || !s->ngx_handle || !s->params || !s->ngx_ready) {
        log_line("[detail] NGX 会话未就绪");
        return 21;
    }

    const UINT w = s->width, h = s->height, ow = s->out_width, oh = s->out_height;

    // Upload source frame (row pitch is 256-aligned).
    const uint8_t* src_bytes = (const uint8_t*)src;
    for (UINT y = 0; y < h; ++y) {
        memcpy(s->up_color_ptr + (size_t)y * s->in_row_pitch, src_bytes + (size_t)y * w * 4, (size_t)w * 4);
    }

    // Optional per-frame guidance: motion is H x W x 2 float16 (4 bytes/pixel),
    // depth is H x W float32 (4 bytes/pixel).  NULL restores the synthetic
    // defaults (zero motion / constant 0.5 depth) so stale guidance never leaks
    // into a later frame.
    if (motion) {
        const uint8_t* m = (const uint8_t*)motion;
        for (UINT y = 0; y < h; ++y) {
            memcpy(s->up_mvec_ptr + (size_t)y * s->in_row_pitch, m + (size_t)y * w * 4, (size_t)w * 4);
        }
        s->motion_custom = true;
    } else if (s->motion_custom) {
        s->motion_custom = false;
        zero_motion(s);
    }
    if (depth) {
        const uint8_t* d = (const uint8_t*)depth;
        for (UINT y = 0; y < h; ++y) {
            memcpy(s->up_depth_ptr + (size_t)y * s->in_row_pitch, d + (size_t)y * w * 4, (size_t)w * 4);
        }
        s->depth_custom = true;
    } else if (s->depth_custom) {
        s->depth_custom = false;
        fill_depth_constant(s, QG_SR_DEFAULT_DEPTH);
    }

    const D3D12_RESOURCE_STATES sv_color = s->st_color;
    const D3D12_RESOURCE_STATES sv_depth = s->st_depth;
    const D3D12_RESOURCE_STATES sv_mvec = s->st_mvec;
    const D3D12_RESOURCE_STATES sv_out = s->st_out;

    std::lock_guard<std::mutex> ngx_lk(g_ngx_mu);
    if (FAILED(s->alloc->Reset()) || FAILED(s->cmd->Reset(s->alloc, nullptr))) {
        set_error("重置命令列表失败");
        return 31;
    }

    transition(s, s->tex_color, s->st_color, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_upload_to_tex(s, s->up_color, s->tex_color, DXGI_FORMAT_R8G8B8A8_UNORM, w, h, s->in_row_pitch);
    transition(s, s->tex_color, s->st_color, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    transition(s, s->tex_depth, s->st_depth, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_upload_to_tex(s, s->up_depth, s->tex_depth, DXGI_FORMAT_R32_FLOAT, w, h, s->in_row_pitch);
    transition(s, s->tex_depth, s->st_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    transition(s, s->tex_mvec, s->st_mvec, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_upload_to_tex(s, s->up_mvec, s->tex_mvec, DXGI_FORMAT_R16G16_FLOAT, w, h, s->in_row_pitch);
    transition(s, s->tex_mvec, s->st_mvec, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    transition(s, s->tex_out, s->st_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    push_eval_params(s);
    NVSDK_NGX_Result r = fnEval(s->cmd, s->ngx_handle, s->params, nullptr);
    log_line("Evaluate(SR) frame=%llu reset=%d motion=%s depth=%s -> 0x%08x",
             (unsigned long long)s->frame_id, s->need_reset ? 1 : 0,
             s->motion_custom ? "guided" : "zero", s->depth_custom ? "guided" : "constant",
             (unsigned)r);
    if (qg_ngx_failed(r)) {
        s->cmd->Close();
        s->st_color = sv_color;
        s->st_depth = sv_depth;
        s->st_mvec = sv_mvec;
        s->st_out = sv_out;
        set_error_r("NVSDK_NGX_D3D12_EvaluateFeature(SR) 失败", r);
        return 31;
    }

    transition(s, s->tex_out, s->st_out, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy_tex_to_readback(s, s->tex_out, DXGI_FORMAT_R8G8B8A8_UNORM, ow, oh, s->out_row_pitch);
    if (!execute_list(s)) {
        s->ngx_ready = false;
        set_error("GPU 等待超时或失败（超分读回）");
        return 31;
    }

    const uint8_t* rb = s->readback_ptr;
    uint8_t* out = (uint8_t*)dst;
    for (UINT y = 0; y < oh; ++y) {
        memcpy(out + (size_t)y * ow * 4, rb + (size_t)y * s->out_row_pitch, (size_t)ow * 4);
    }
    s->need_reset = false;
    s->frame_id += 1;
    return 0;
}

QG_EXPORT int qg_sr_process_rgba(void* handle, const void* src, void* dst, unsigned int in_bytes,
                                 unsigned int out_bytes) {
    tl_error.clear();
    if (!handle) return 6;
    SrSession* s = (SrSession*)handle;
    std::lock_guard<std::mutex> lk(s->mu);
    return sr_process_impl(s, src, nullptr, nullptr, dst, in_bytes, out_bytes);
}

QG_EXPORT int qg_sr_process_rgba_guided(void* handle, const void* src, const void* motion,
                                        const void* depth, void* dst, unsigned int in_bytes,
                                        unsigned int out_bytes) {
    tl_error.clear();
    if (!handle) return 6;
    SrSession* s = (SrSession*)handle;
    std::lock_guard<std::mutex> lk(s->mu);
    return sr_process_impl(s, src, motion, depth, dst, in_bytes, out_bytes);
}
