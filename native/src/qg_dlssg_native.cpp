// qg_dlssg_native.dll - self-written native bridge for NVIDIA DLSS Frame Generation
// (NGX Feature 11) used by ComfyUI-QG-DLSS5.
//
// Exports (x64 C ABI), behaviour aligned with the TE bridge contract:
//   qg_fg_create(unsigned w, unsigned h, const char* settings_json) -> handle
//       returns NULL on failure; last_error() is one of:
//         "invalid create arguments"  (w == 0 || h == 0 || settings_json == NULL)
//         "LoadNvngxDlssg"            (runtime dir / nvngx_dlssg.dll / NGX init failure)
//         "CreateGpuResources"        (D3D12 resources or CreateFeature failure)
//       Odd widths/heights are accepted (no even-size requirement).
//   qg_fg_process_rgba_guided(handle, src, motion, depth, dst, size, &generated) -> int
//       0 on success, 6 (ERROR_INVALID_HANDLE) for a NULL handle, 87
//       (ERROR_INVALID_PARAMETER) for NULL src/dst/generated or a wrong size,
//       21 (not ready) / 31 (GPU failure) for runtime failures.  `*generated` is
//       only written on success (0 = history priming, 1 = frame generated) and
//       left untouched on any failure, matching the TE bridge.
//       motion: optional HxWx2 float16, current -> previous displacement in
//               *source pixels* (zero for static pixels).  Passed to NGX with
//               DLSSG.MvecScaleX/Y = 1.0.
//       depth:  optional HxW float32 normalised inverse-relative depth in
//               [0,1], higher = closer (Depth Anything convention).  Passed to
//               NGX as R32_FLOAT with DLSSG.DepthInverted = 1.
//   qg_fg_process_rgba_multi(handle, src, motion, depth, dst, size, multi_frame_count, &generated) -> int
//       Multi-frame generation (3x/4x/...): evaluates MultiFrameIndex=1..count
//       on the SAME input frame and writes `count` generated RGBA frames
//       back-to-back into dst (size must be >= count * w * h * 4).
//       multi_frame_count: 1 = 2x (same as process_rgba_guided), 2 = 3x,
//       3 = 4x, 4 = 5x, 5 = 6x; valid range is 1..DLSSG.MultiFrameCountMax.
//       *generated = 0 while priming the history, or the number of frames
//       written on success; never touched on failure.  Return codes are the
//       same as process_rgba_guided (87 for NULL pointers, a too-small dst or
//       an out-of-range multi_frame_count).
//   qg_fg_multi_frame_max(handle) -> int
//       DLSSG.MultiFrameCountMax of the current driver (1 = 2x only,
//       3 = up to 4x, 5 = up to 6x); 0 for a NULL handle.
//   qg_fg_reset(handle)
//   qg_fg_destroy(handle)
//   qg_fg_info(handle) -> const char*   (contract fields, see create_ngx)
//   qg_fg_last_error() -> const char*
//
// The DLL talks directly to the NVIDIA NGX core (nvngx.dll from the driver) and
// loads nvngx_dlssg.dll from the directory given in settings_json["runtimeDir"].
// It does not contain or redistribute any NVIDIA binary.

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

// ------------------------------------------------------------------ logging
// Logging is opt-in: set QG_DLSS5_DLSSG_LOG=1 (default path under Public) or
// QG_DLSS5_DLSSG_LOG=<full path> to enable a diagnostic trace file.
std::wstring log_path() {
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetEnvironmentVariableW(L"QG_DLSS5_DLSSG_LOG", buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (n > 0 && n < sizeof(buf) / sizeof(buf[0])) {
        std::wstring v(buf, n);
        if (v == L"1") {
            CreateDirectoryW(L"C:\\Users\\Public\\QG-DLSS5", nullptr);
            return L"C:\\Users\\Public\\QG-DLSS5\\qg_dlssg_native.log";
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

// ------------------------------------------------------------------ tiny JSON
// Only the fields we care about: runtimeDir.
std::string json_string(const std::string& json, const char* key) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return std::string();
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return std::string();
    size_t i = pos + 1;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
    if (i >= json.size() || json[i] != '"') return std::string();
    ++i;
    std::string out;
    while (i < json.size() && json[i] != '"') {
        char c = json[i++];
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= json.size()) break;
        char e = json[i++];
        switch (e) {
            case '\\': out.push_back('\\'); break;
            case '"': out.push_back('"'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (i + 4 <= json.size()) {
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = json[i + k];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    }
                    i += 4;
                    if (cp < 0x80) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                }
                break;
            }
            default: out.push_back(e); break;
        }
    }
    return out;
}

// ------------------------------------------------------------------ last error
thread_local std::string tl_error;
thread_local std::string tl_info;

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

    // Driver store fallback (glob for nv_dispsi inf folders).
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

    // Two passes: prefer the real NGX implementation (_nvngx.dll) from any
    // directory before falling back to the legacy nvngx.dll compat wrapper
    // (which shares the same export names but makes DLSSG Evaluate fail with
    // 0xBAD00005, even if it sits next to nvngx_dlssg.dll in runtimeDir).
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
struct Session {
    UINT width = 0;
    UINT height = 0;
    UINT row_pitch = 0;   // 256-aligned row pitch in bytes for upload/readback
    size_t frame_bytes = 0;

    HMODULE core = nullptr;
    HMODULE feature = nullptr;
    ID3D12Device* device = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cmd = nullptr;
    ID3D12Fence* fence = nullptr;
    HANDLE fence_event = nullptr;
    UINT64 fence_value = 0;

    ID3D12Resource* tex_back = nullptr;
    ID3D12Resource* tex_hudless = nullptr;
    ID3D12Resource* tex_depth = nullptr;
    ID3D12Resource* tex_mvec = nullptr;
    ID3D12Resource* tex_out = nullptr;
    ID3D12Resource* tex_out_real = nullptr;
    ID3D12Resource* up_back = nullptr;
    ID3D12Resource* up_depth = nullptr;
    ID3D12Resource* up_mvec = nullptr;
    uint8_t* up_back_ptr = nullptr;
    uint8_t* up_depth_ptr = nullptr;
    uint8_t* up_mvec_ptr = nullptr;
    // One readback slot per generated frame: all MultiFrameIndex evaluations
    // are recorded into a single command list and read back after one GPU wait.
    std::vector<ID3D12Resource*> readbacks;
    std::vector<uint8_t*> readback_ptrs;

    D3D12_RESOURCE_STATES st_back = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_depth = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_mvec = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_out = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES st_out_real = D3D12_RESOURCE_STATE_COMMON;

    NVSDK_NGX_Handle* ngx_handle = nullptr;
    NVSDK_NGX_Parameter* params = nullptr;

    bool ngx_ready = false;
    bool ngx_inited = false;  // true only after NVSDK_NGX_D3D12_Init* succeeded
    bool need_prime = true;
    uint64_t frame_id = 0;
    bool motion_custom = false;
    bool depth_custom = false;
    int multi_frame_max = 1;  // DLSSG.MultiFrameCountMax (1 => 2x, 3 => 4x, 5 => 6x)

    float m_view_to_clip[16];
    float m_clip_to_view[16];
    float m_clip_to_prev_clip[16];
    float m_prev_clip_to_clip[16];
    float m_clip_to_lens[16];
    std::string info;
    std::mutex mu;
};

std::mutex g_ngx_mu;  // serializes NGX calls across sessions (NGX core is not thread safe)

template <class T>
void safe_release(T*& p) {
    if (p) {
        p->Release();
        p = nullptr;
    }
}

void destroy_d3d(Session* s);
void destroy_ngx(Session* s);

void cleanup_session(Session* s) {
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

bool gpu_wait(Session* s) {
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

bool execute_list(Session* s) {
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

void transition(Session* s, ID3D12Resource* res, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES next) {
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

void copy_upload_to_tex(Session* s, ID3D12Resource* upload, ID3D12Resource* tex, DXGI_FORMAT fmt, UINT w, UINT h) {
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = upload;
    src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    src.PlacedFootprint.Offset = 0;
    src.PlacedFootprint.Footprint.Format = fmt;
    src.PlacedFootprint.Footprint.Width = w;
    src.PlacedFootprint.Footprint.Height = h;
    src.PlacedFootprint.Footprint.Depth = 1;
    src.PlacedFootprint.Footprint.RowPitch = s->row_pitch;
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = tex;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst.SubresourceIndex = 0;
    s->cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

// Ensure at least `count` mapped READBACK buffers exist (one per generated frame).
bool ensure_readback_slots(Session* s, UINT count) {
    const UINT64 buf_bytes = (UINT64)s->row_pitch * s->height;
    while (s->readbacks.size() < count) {
        ID3D12Resource* rb = make_linear_buffer(s->device, buf_bytes,
                                                D3D12_HEAP_TYPE_READBACK,
                                                D3D12_RESOURCE_STATE_COPY_DEST);
        if (!rb) {
            set_error("创建多帧 readback 缓冲失败（slot=%zu）", s->readbacks.size());
            return false;
        }
        void* p = nullptr;
        HRESULT hr = rb->Map(0, nullptr, &p);
        if (FAILED(hr) || !p) {
            safe_release(rb);
            set_error("映射多帧 readback 缓冲失败 (0x%08lx)", (unsigned long)hr);
            return false;
        }
        s->readbacks.push_back(rb);
        s->readback_ptrs.push_back((uint8_t*)p);
        log_line("readback slot %zu ready ptr=%p", s->readbacks.size() - 1, p);
    }
    return true;
}

void copy_tex_to_readback(Session* s, ID3D12Resource* tex, DXGI_FORMAT fmt, UINT w, UINT h, UINT slot) {
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = tex;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = s->readbacks[slot];
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Offset = 0;
    dst.PlacedFootprint.Footprint.Format = fmt;
    dst.PlacedFootprint.Footprint.Width = w;
    dst.PlacedFootprint.Footprint.Height = h;
    dst.PlacedFootprint.Footprint.Depth = 1;
    dst.PlacedFootprint.Footprint.RowPitch = s->row_pitch;
    s->cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

bool create_d3d(Session* s) {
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
        set_error("未找到 NVIDIA 显卡适配器（需要支持 DLSS 帧生成的 RTX 显卡）");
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

    const UINT w = s->width, h = s->height;
    const DXGI_FORMAT rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    const DXGI_FORMAT mvfmt = DXGI_FORMAT_R16G16_FLOAT;
    const DXGI_FORMAT dfmt = DXGI_FORMAT_R32_FLOAT;

    s->tex_back = make_tex2d(s->device, w, h, rgba, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    s->tex_depth = make_tex2d(s->device, w, h, dfmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    s->tex_mvec = make_tex2d(s->device, w, h, mvfmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    s->tex_out = make_tex2d(s->device, w, h, rgba, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    s->tex_out_real = make_tex2d(s->device, w, h, rgba, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    log_line("textures back=%p depth=%p mvec=%p out=%p outreal=%p", (void*)s->tex_back, (void*)s->tex_depth, (void*)s->tex_mvec, (void*)s->tex_out, (void*)s->tex_out_real);
    s->row_pitch = ((w * 4u) + 255u) & ~255u;
    const UINT64 buf_bytes = (UINT64)s->row_pitch * h;
    s->up_back = make_linear_buffer(s->device, buf_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    s->up_depth = make_linear_buffer(s->device, buf_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    s->up_mvec = make_linear_buffer(s->device, buf_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

    if (!s->tex_back || !s->tex_depth || !s->tex_mvec || !s->tex_out || !s->tex_out_real ||
        !s->up_back || !s->up_depth || !s->up_mvec) {
        if (tl_error.empty()) set_error("创建 D3D12 纹理/缓冲区失败");
        return false;
    }
    log_line("uploads back=%p depth=%p mvec=%p", (void*)s->up_back, (void*)s->up_depth, (void*)s->up_mvec);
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
    if (!map_one(s->up_back, &s->up_back_ptr, "back") ||
        !map_one(s->up_depth, &s->up_depth_ptr, "depth") ||
        !map_one(s->up_mvec, &s->up_mvec_ptr, "mvec")) {
        return false;
    }
    if (!ensure_readback_slots(s, 1)) return false;

    // Default depth = 0.5 everywhere, motion vectors = 0 (zero guidance).
    const float half = 0.5f;
    for (UINT y = 0; y < h; ++y) {
        float* row = (float*)(s->up_depth_ptr + (size_t)y * s->row_pitch);
        for (UINT x = 0; x < w; ++x) row[x] = half;
        memset(s->up_mvec_ptr + (size_t)y * s->row_pitch, 0, (size_t)w * 4);
    }
    return true;
}

void destroy_d3d(Session* s) {
    if (s->up_back_ptr) { s->up_back->Unmap(0, nullptr); s->up_back_ptr = nullptr; }
    if (s->up_depth_ptr) { s->up_depth->Unmap(0, nullptr); s->up_depth_ptr = nullptr; }
    if (s->up_mvec_ptr) { s->up_mvec->Unmap(0, nullptr); s->up_mvec_ptr = nullptr; }
    for (size_t i = 0; i < s->readbacks.size(); ++i) {
        if (i < s->readback_ptrs.size() && s->readback_ptrs[i]) {
            s->readbacks[i]->Unmap(0, nullptr);
            s->readback_ptrs[i] = nullptr;
        }
        safe_release(s->readbacks[i]);
    }
    s->readbacks.clear();
    s->readback_ptrs.clear();
    safe_release(s->tex_back);
    safe_release(s->tex_hudless);
    safe_release(s->tex_depth);
    safe_release(s->tex_mvec);
    safe_release(s->tex_out);
    safe_release(s->tex_out_real);
    safe_release(s->up_back);
    safe_release(s->up_depth);
    safe_release(s->up_mvec);
    safe_release(s->fence);
    safe_release(s->cmd);
    safe_release(s->alloc);
    safe_release(s->queue);
    safe_release(s->device);
    if (s->fence_event) { CloseHandle(s->fence_event); s->fence_event = nullptr; }
}

// ---- NGX ------------------------------------------------------------
void set_matrix(Session* s, const char* key, float* m) {
    s->params->Set(key, (void*)m);
}

void fill_identity(float* m) {
    for (int i = 0; i < 16; ++i) m[i] = (i % 5 == 0) ? 1.0f : 0.0f;
}

void fill_synthetic_camera(Session* s) {
    const float w = (float)s->width, h = (float)s->height;
    float* v2c = s->m_view_to_clip;
    float* c2v = s->m_clip_to_view;
    float* c2p = s->m_clip_to_prev_clip;
    float* p2c = s->m_prev_clip_to_clip;
    float* c2lens = s->m_clip_to_lens;
    fill_identity(v2c);
    fill_identity(c2v);
    fill_identity(c2p);
    fill_identity(p2c);
    fill_identity(c2lens);

    const float n = 0.1f, f = 1000.0f, aspect = w / h;
    const float sx = 1.0f / aspect, sy = 1.0f, a = f / (f - n), b = -n * f / (f - n);
    // Row-major, post-multiplication (matches the row-vector projection convention).
    v2c[0] = sx;
    v2c[5] = sy;
    v2c[10] = a;
    v2c[11] = 1.0f;
    v2c[14] = b;
    v2c[15] = 0.0f;
    c2v[0] = 1.0f / sx;
    c2v[5] = 1.0f / sy;
    c2v[10] = 0.0f;
    c2v[11] = 1.0f / b;
    c2v[14] = 1.0f;
    c2v[15] = -a / b;
    (void)c2p;
    (void)p2c;

    set_matrix(s, "DLSSG.CameraViewToClip", s->m_view_to_clip);
    set_matrix(s, "DLSSG.ClipToCameraView", s->m_clip_to_view);
    set_matrix(s, "DLSSG.ClipToLensClip", s->m_clip_to_lens);
    set_matrix(s, "DLSSG.ClipToPrevClip", s->m_clip_to_prev_clip);
    set_matrix(s, "DLSSG.PrevClipToClip", s->m_prev_clip_to_clip);
}

void set_subrect_full(Session* s, const char* prefix, bool full) {
    std::string base(prefix);
    s->params->Set((base + "BaseX").c_str(), (int)0);
    s->params->Set((base + "BaseY").c_str(), (int)0);
    s->params->Set((base + "Width").c_str(), full ? (int)s->width : 0);
    s->params->Set((base + "Height").c_str(), full ? (int)s->height : 0);
}

// Pushes the complete per-frame parameter set for DLSSG EvaluateFeature.
// Order and value types mirror a validated DLSSG call sequence: integers use
// Set(int) (vtable slot 4), floats use Set(float) (slot 6), resources use
// Set(ID3D12Resource*) (slot 1), matrices use Set(void*) (slot 0).
void push_eval_params(Session* s, bool prime, int multi_frame_count, int multi_frame_index) {
    const float w = (float)s->width, h = (float)s->height;
    // 每个参数只设置一次并取最终生效值（等效于原先对约 20 个键重复 2~3 次的调用序列）。
    s->params->Set("DLSSG.BackbufferFrameID", (unsigned long long)s->frame_id);
    s->params->Set("DLSSG.MultiFrameCount", (int)multi_frame_count);
    s->params->Set("DLSSG.MultiFrameIndex", (int)multi_frame_index);
    // Motion vectors are already in source pixels (current -> previous), so the
    // NGX scale factor is 1.0 (verified byte-identical against the TE bridge).
    s->params->Set("DLSSG.MvecScaleX", 1.0f);
    s->params->Set("DLSSG.MvecScaleY", 1.0f);
    // Depth is normalised inverse-relative depth (higher = closer), which is
    // what NGX calls "inverted" depth (lin_depth = 1 / depth).
    s->params->Set("DLSSG.DepthInverted", (int)1);
    s->params->Set("DLSSG.CameraMotionIncluded", (int)0);
    s->params->Set("DLSSG.Reset", (int)(prime ? 1 : 0));
    s->params->Set("DLSSG.MvecDilated", (int)0);
    s->params->Set("DLSSG.MenuDetectionEnabled", (int)0);

    s->params->Set("DLSSG.Backbuffer", s->tex_back);
    s->params->Set("DLSSG.MVecs", s->tex_mvec);
    s->params->Set("DLSSG.Depth", s->tex_depth);
    s->params->Set("DLSSG.HUDLess", (ID3D12Resource*)nullptr);
    s->params->Set("DLSSG.UI", (ID3D12Resource*)nullptr);
    s->params->Set("DLSSG.UIAlpha", (ID3D12Resource*)nullptr);
    s->params->Set("DLSSG.BidirectionalDistortionField", (ID3D12Resource*)nullptr);
    s->params->Set("DLSSG.OutputInterpolated", s->tex_out);
    s->params->Set("DLSSG.OutputReal", (ID3D12Resource*)nullptr);
    s->params->Set("DLSSG.OutputDisableInterpolation", (ID3D12Resource*)nullptr);

    set_matrix(s, "DLSSG.CameraViewToClip", s->m_view_to_clip);
    set_matrix(s, "DLSSG.ClipToCameraView", s->m_clip_to_view);
    set_matrix(s, "DLSSG.ClipToLensClip", s->m_clip_to_lens);
    set_matrix(s, "DLSSG.ClipToPrevClip", s->m_clip_to_prev_clip);
    set_matrix(s, "DLSSG.PrevClipToClip", s->m_prev_clip_to_clip);

    s->params->Set("DLSSG.JitterOffsetX", 0.0f);
    s->params->Set("DLSSG.JitterOffsetY", 0.0f);
    s->params->Set("DLSSG.CameraPinholeOffsetX", 0.0f);
    s->params->Set("DLSSG.CameraPinholeOffsetY", 0.0f);
    s->params->Set("DLSSG.CameraPosX", 0.0f);
    s->params->Set("DLSSG.CameraPosY", 0.0f);
    s->params->Set("DLSSG.CameraPosZ", 0.0f);
    s->params->Set("DLSSG.CameraUpX", 0.0f);
    s->params->Set("DLSSG.CameraUpY", 1.0f);
    s->params->Set("DLSSG.CameraUpZ", 0.0f);
    s->params->Set("DLSSG.CameraRightX", 1.0f);
    s->params->Set("DLSSG.CameraRightY", 0.0f);
    s->params->Set("DLSSG.CameraRightZ", 0.0f);
    s->params->Set("DLSSG.CameraFwdX", 0.0f);
    s->params->Set("DLSSG.CameraFwdY", 0.0f);
    s->params->Set("DLSSG.CameraFwdZ", 1.0f);
    s->params->Set("DLSSG.CameraNear", 0.1f);
    s->params->Set("DLSSG.CameraFar", 1000.0f);
    s->params->Set("DLSSG.CameraFOV", 1.5707963f);
    s->params->Set("DLSSG.CameraAspectRatio", w / h);

    s->params->Set("DLSSG.ColorBuffersHDR", (int)0);
    s->params->Set("DLSSG.AutomodeOverrideReset", (int)0);
    s->params->Set("DLSSG.NotRenderingGameFrames", (int)0);
    s->params->Set("DLSSG.OrthoProjection", (int)0);
    s->params->Set("DLSSG.MvecInvalidValue", 3.402823466e38f);

    set_subrect_full(s, "DLSSG.InputBackbufferSubrect", true);
    set_subrect_full(s, "DLSSG.MVecsSubrect", true);
    set_subrect_full(s, "DLSSG.DepthSubrect", true);
    set_subrect_full(s, "DLSSG.OutputInterpolatedSubrect", true);
    set_subrect_full(s, "DLSSG.OutputRealSubrect", false);
    set_subrect_full(s, "DLSSG.HUDLessSubrect", false);
    set_subrect_full(s, "DLSSG.UISubrect", false);
    set_subrect_full(s, "DLSSG.UIAlphaSubrect", false);
    set_subrect_full(s, "DLSSG.BidirectionalDistortionFieldSubrect", false);

    s->params->Set("DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", (int)0);
    s->params->Set("DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0f);
    s->params->Set("DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1.0f);
    s->params->Set("DLSSG.MinRelativeLinearDepthObjectSeparation", 0.01f);
}


// load_failure (when non-null) distinguishes "could not load NGX / feature
// module" (true) from "GPU resources / feature creation failed" (false), so the
// caller can report the TE-compatible error tokens LoadNvngxDlssg vs
// CreateGpuResources.
bool create_ngx(Session* s, const std::wstring& runtime_dir, bool* load_failure) {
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
    // Hold g_ngx_mu for the whole setup (Init -> GetCapabilityParameters ->
    // CreateFeature): the NGX core is a process-wide singleton and is not
    // thread safe, so Init/Shutdown must not interleave with other sessions.
    std::lock_guard<std::mutex> ngx_lk(g_ngx_mu);

    // Application data path for NGX logs.
    std::wstring app_data = L"C:\\Users\\Public\\QG-DLSS5\\ngx";
    wchar_t env_buf[MAX_PATH * 2];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", env_buf, (DWORD)(sizeof(env_buf) / sizeof(env_buf[0])));
    if (n > 0 && n < sizeof(env_buf) / sizeof(env_buf[0])) {
        app_data = std::wstring(env_buf, n) + L"\\QG-DLSS5\\ngx";
    }
    if (!make_dirs(app_data)) log_line("warning: 无法创建 NGX 数据目录 %s", narrow_ascii(app_data).c_str());

    // Initialise NGX. The frame-generation path requires Init_ProjectID (with a
    // FeatureCommonInfo whose PathListInfo contains the runtime directory); the
    // classic Init entry does not set up the state DLSSG needs. Note that the
    // driver implementation (_nvngx.dll, NGX 30.x) expects the arguments in the
    // order (projectId, engineType, engineVersion, dataPath, device, version,
    // featureInfo), i.e. version before the FeatureCommonInfo pointer.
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
    common.LoggingInfo.LoggingCallback = nullptr;
    common.LoggingInfo.MinimumLoggingLevel = 0;
    common.LoggingInfo.DisableOtherLoggingSinks = false;
    NVSDK_NGX_Result r = 0;
    if (fnInitPid) {
        // FnInitProjectId already uses the driver ABI argument order
        // (..., device, version, featureInfo), see qg_ngx_min.h.
        r = fnInitPid("6f1d3c2a-8b4e-4f7a-9c1d-2e5b7a9c0d13", QG_NGX_ENGINE_CUSTOM,
                      "QG-DLSS5-1.0", app_data.c_str(), s->device, QG_NGX_API_VERSION, &common);
        log_line("Init_ProjectID result=0x%08x", (unsigned)r);
    }
    if (qg_ngx_failed(r) && fnInit) {
        // Older drivers without a working Init_ProjectID: fall back to classic Init.
        r = fnInit(0x5147444CULL, app_data.c_str(), s->device, QG_NGX_API_VERSION);
        log_line("Init (classic fallback) result=0x%08x", (unsigned)r);
    }
    SetDllDirectoryW(prev_dir.empty() ? nullptr : prev_dir.c_str());
    log_line("Init result=0x%08x (runtimeDir=%s)", (unsigned)r, narrow_ascii(runtime_dir).c_str());
    if (qg_ngx_failed(r)) {
        set_error_r("NVSDK_NGX_D3D12_Init 失败", r);
        return false;
    }
    s->ngx_inited = true;  // Init succeeded: Shutdown is now paired and safe

    // Loading is done; everything below is GPU resource / feature creation.
    *load_failure = false;

    NVSDK_NGX_Parameter* caps = nullptr;
    r = fnGetCap(&caps);
    log_line("GetCapabilityParameters result=0x%08x ptr=%p", (unsigned)r, (void*)caps);
    if (qg_ngx_failed(r) || !caps) {
        set_error_r("NVSDK_NGX_D3D12_GetCapabilityParameters 失败", r);
        return false;
    }
    int available = -1, init_res = 0, needs_driver = -1, mfc_max = -1;
    NVSDK_NGX_Result rr;
    rr = caps->Get("FrameGeneration.Available", &available);
    log_line("FrameGeneration.Available get=0x%08x val=%d", (unsigned)rr, available);
    rr = caps->Get("FrameGeneration.FeatureInitResult", &init_res);
    log_line("FrameGeneration.FeatureInitResult get=0x%08x val=%d (0x%08x)", (unsigned)rr, init_res, (unsigned)init_res);
    rr = caps->Get("FrameGeneration.NeedsUpdatedDriver", &needs_driver);
    log_line("FrameGeneration.NeedsUpdatedDriver get=0x%08x val=%d", (unsigned)rr, needs_driver);
    rr = caps->Get("DLSSG.MultiFrameCountMax", &mfc_max);
    log_line("DLSSG.MultiFrameCountMax get=0x%08x val=%d", (unsigned)rr, mfc_max);
    // 采样保护：能力查询失败或返回非正值时按仅支持 2x（额外生成 1 帧）处理。
    s->multi_frame_max = (rr == QG_NGX_SUCCESS && mfc_max >= 1) ? mfc_max : 1;
    if (available != 1) {
        set_error("DLSS 帧生成不可用（FrameGeneration.Available=%d, FeatureInitResult=0x%08x）。"
                  "请确认显卡支持 DLSS 帧生成（RTX 40/50 系）且驱动较新，"
                  "且运行库目录中的 nvngx_dlssg.dll 为 NVIDIA 官方签名版本。",
                  available, (unsigned)init_res);
        return false;
    }

    // The capability parameters object is reused for CreateFeature/EvaluateFeature.
    s->params = caps;

    // Creation parameters (D3D12). Sequence mirrors a known-good DLSSG setup:
    // integer parameters are stored as int (slot 4).
    s->params->Set("CreationNodeMask", (int)1);
    s->params->Set("VisibilityNodeMask", (int)1);
    s->params->Set("DLSSG.ResourceNeverProvidedFlags", (int)33554616);
    s->params->Set("Width", (int)s->width);
    s->params->Set("Height", (int)s->height);
    s->params->Set("DLSSG.BackbufferFormat", (int)DXGI_FORMAT_R8G8B8A8_UNORM);
    s->params->Set("DLSSG.InternalWidth", (int)s->width);
    s->params->Set("DLSSG.InternalHeight", (int)s->height);
    s->params->Set("DLSSG.DynamicResolution", (int)0);
    // 显式关闭 FG Lite 候选融合（CreateFeature 前固化）：该开关在官方 nvngx_dlssg.dll
    // 中存在但未公开画质契约，启用会降低/改变生成帧质量；固定为 0 防止驱动或外部
    // 配置默认打开导致画质被压缩。不触碰 UserInterfaceRecompositionEnabled，保持基线。
    s->params->Set("DLSSG.LiteCandidateBlendingEnabled", (int)0);

    if (FAILED(s->alloc->Reset()) || FAILED(s->cmd->Reset(s->alloc, nullptr))) {
        set_error("重置命令列表失败（CreateFeature 前）");
        return false;
    }
    r = fnCreate(s->cmd, QG_NGX_FEATURE_FRAME_GENERATION, s->params, &s->ngx_handle);
    log_line("CreateFeature result=0x%08x handle=%p", (unsigned)r, (void*)s->ngx_handle);
    if (qg_ngx_failed(r) || !s->ngx_handle) {
        set_error_r("NVSDK_NGX_D3D12_CreateFeature(Feature 11) 失败", r);
        return false;
    }
    if (!execute_list(s)) {
        set_error("CreateFeature 后 GPU 执行命令列表超时或失败");
        return false;
    }

    fill_synthetic_camera(s);
    s->ngx_ready = true;
    // Contract fields mirror the TE bridge info string; the trailing runtime
    // path is an extra diagnostic field.
    s->info = "bridge=qg-dlssg-native-1, feature=11, init=ngx-core, size=" + std::to_string(s->width) + "x" +
              std::to_string(s->height) +
              ", multiplier=2x, multiFrameMax=" + std::to_string(s->multi_frame_max) +
              ", motion=estimated, depth=optional, "
              "motionContract=current-to-previous/source-pixels, runtime=" +
              narrow_ascii(runtime_dir);
    return true;
}

void destroy_ngx(Session* s) {
    if (!s->core) return;
    std::lock_guard<std::mutex> lk(g_ngx_mu);
    if (s->ngx_handle) {
        auto fnRelease = (FnReleaseFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_ReleaseFeature");
        if (fnRelease) fnRelease(s->ngx_handle);
        s->ngx_handle = nullptr;
    }
    s->params = nullptr;
    // Only shut the process-wide NGX core down if this session actually
    // initialised it; calling Shutdown after a failed/unstarted Init (e.g. when
    // D3D resource creation failed earlier) is unsafe.
    if (s->ngx_inited) {
        auto fnShutdown = (FnShutdown)GetProcAddress(s->core, "NVSDK_NGX_D3D12_Shutdown");
        if (fnShutdown) fnShutdown();
        s->ngx_inited = false;
    }
    s->ngx_ready = false;
}

// ------------------------------------------------------------------ process core
// Shared implementation for the single-frame (2x) and multi-frame (3x~6x)
// exports.  multi_frame_count is the number of frames generated between the
// previous real frame and this one (1 = 2x, ..., 5 = 6x).  The input is
// uploaded ONCE; then NGX EvaluateFeature is called once per MultiFrameIndex
// (1..multi_frame_count) on the same input textures, each result is read back
// from DLSSG.OutputInterpolated into the caller buffer.
int process_impl(Session* s, const void* src, const void* motion, const void* depth,
                 void* dst, unsigned int dst_size, unsigned int multi_frame_count,
                 unsigned int* generated) {
    const unsigned int frame_bytes = (unsigned int)s->frame_bytes;
    if (!src || !dst || !generated) {
        return 87;
    }
    if (multi_frame_count < 1 || multi_frame_count > (unsigned int)s->multi_frame_max) {
        log_line("[detail] multi_frame_count=%u 超出范围（max=%d）", multi_frame_count, s->multi_frame_max);
        return 87;
    }
    const uint64_t need = (uint64_t)frame_bytes * (uint64_t)multi_frame_count;
    if ((uint64_t)dst_size < need) {
        log_line("[detail] dst 缓冲 %u 字节不足：需要 %llu 字节（%u 帧）", dst_size,
                 (unsigned long long)need, multi_frame_count);
        return 87;
    }

    FnEvaluateFeature fnEval = (FnEvaluateFeature)GetProcAddress(s->core, "NVSDK_NGX_D3D12_EvaluateFeature");
    if (!fnEval || !s->ngx_handle || !s->params || !s->ngx_ready) {
        log_line("[detail] NGX 会话未就绪");
        return 21;
    }

    const UINT w = s->width, h = s->height;
    const bool prime = s->need_prime;
    const bool has_motion = motion != nullptr;
    const bool has_depth = depth != nullptr;

    // Upload input frame into the mapped upload buffer.
    const uint8_t* src_bytes = (const uint8_t*)src;
    for (UINT y = 0; y < h; ++y) {
        memcpy(s->up_back_ptr + (size_t)y * s->row_pitch, src_bytes + (size_t)y * w * 4, (size_t)w * 4);
    }
    if (has_motion) {
        const uint8_t* m = (const uint8_t*)motion;
        s->motion_custom = true;
        for (UINT y = 0; y < h; ++y)
            memcpy(s->up_mvec_ptr + (size_t)y * s->row_pitch, m + (size_t)y * w * 4, (size_t)w * 4);
    } else if (s->motion_custom) {
        // Back to zero guidance: clear stale motion vectors from an earlier frame.
        s->motion_custom = false;
        for (UINT y = 0; y < h; ++y)
            memset(s->up_mvec_ptr + (size_t)y * s->row_pitch, 0, (size_t)w * 4);
    }
    if (has_depth) {
        const uint8_t* d = (const uint8_t*)depth;
        s->depth_custom = true;
        for (UINT y = 0; y < h; ++y)
            memcpy(s->up_depth_ptr + (size_t)y * s->row_pitch, d + (size_t)y * w * 4, (size_t)w * 4);
    } else if (s->depth_custom) {
        // Back to default depth guidance: reset to 0.5 (the create-time default).
        s->depth_custom = false;
        const float half = 0.5f;
        for (UINT y = 0; y < h; ++y) {
            float* row = (float*)(s->up_depth_ptr + (size_t)y * s->row_pitch);
            for (UINT x = 0; x < w; ++x) row[x] = half;
        }
    }

    // Snapshot tracked resource states so a failed Evaluate (nothing executed on
    // the GPU) can restore them; otherwise later barriers would use wrong states.
    const D3D12_RESOURCE_STATES sv_back = s->st_back;
    const D3D12_RESOURCE_STATES sv_depth = s->st_depth;
    const D3D12_RESOURCE_STATES sv_mvec = s->st_mvec;
    const D3D12_RESOURCE_STATES sv_out = s->st_out;
    const D3D12_RESOURCE_STATES sv_out_real = s->st_out_real;

    std::lock_guard<std::mutex> ngx_lk(g_ngx_mu);
    if (FAILED(s->alloc->Reset()) || FAILED(s->cmd->Reset(s->alloc, nullptr))) {
        set_error("重置命令列表失败");
        return 31;
    }

    // Upload copies + transitions.
    transition(s, s->tex_back, s->st_back, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_upload_to_tex(s, s->up_back, s->tex_back, DXGI_FORMAT_R8G8B8A8_UNORM, w, h);
    transition(s, s->tex_back, s->st_back, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    transition(s, s->tex_mvec, s->st_mvec, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_upload_to_tex(s, s->up_mvec, s->tex_mvec, DXGI_FORMAT_R16G16_FLOAT, w, h);
    transition(s, s->tex_mvec, s->st_mvec, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    transition(s, s->tex_depth, s->st_depth, D3D12_RESOURCE_STATE_COPY_DEST);
    copy_upload_to_tex(s, s->up_depth, s->tex_depth, DXGI_FORMAT_R32_FLOAT, w, h);
    transition(s, s->tex_depth, s->st_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    transition(s, s->tex_out, s->st_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s->tex_out_real, s->st_out_real, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    if (prime) {
        // 首帧只建立时序历史，不生成中间帧；多帧模式同样只需一次 Evaluate。
        push_eval_params(s, true, (int)multi_frame_count, 1);
        NVSDK_NGX_Result r = fnEval(s->cmd, s->ngx_handle, s->params, nullptr);
        log_line("Evaluate frame=%llu prime=1 count=%u -> 0x%08x",
                 (unsigned long long)s->frame_id, multi_frame_count, (unsigned)r);
        if (qg_ngx_failed(r)) {
            s->cmd->Close();
            s->st_back = sv_back;
            s->st_depth = sv_depth;
            s->st_mvec = sv_mvec;
            s->st_out = sv_out;
            s->st_out_real = sv_out_real;
            set_error_r("NVSDK_NGX_D3D12_EvaluateFeature 失败", r);
            return 31;
        }
        if (!execute_list(s)) {
            s->ngx_ready = false;  // GPU state unknown: session can no longer be used safely
            set_error("GPU 等待超时或失败（预热帧提交）");
            return 31;
        }
        s->need_prime = false;
        s->frame_id += 1;
        *generated = 0;
        return 0;
    }

    // 多帧流水线：同一输入帧的 MultiFrameIndex=1..count 全部录进一个命令列表，
    // 各生成帧写入独立 readback 槽，只做一次 ExecuteCommandLists + GPU fence 等待。
    if (!ensure_readback_slots(s, multi_frame_count)) {
        return 31;
    }
    uint8_t* out = (uint8_t*)dst;
    for (unsigned int index = 1; index <= multi_frame_count; ++index) {
        if (index > 1) {
            transition(s, s->tex_out, s->st_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            transition(s, s->tex_out_real, s->st_out_real, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        push_eval_params(s, false, (int)multi_frame_count, (int)index);
        NVSDK_NGX_Result r = fnEval(s->cmd, s->ngx_handle, s->params, nullptr);
        log_line("Evaluate frame=%llu count=%u index=%u -> 0x%08x",
                 (unsigned long long)s->frame_id, multi_frame_count, index, (unsigned)r);
        if (qg_ngx_failed(r)) {
            // 命令列表尚未提交：关闭丢弃，恢复资源状态并禁用会话。
            s->cmd->Close();
            s->st_back = sv_back;
            s->st_depth = sv_depth;
            s->st_mvec = sv_mvec;
            s->st_out = sv_out;
            s->st_out_real = sv_out_real;
            s->ngx_ready = false;
            set_error("NVSDK_NGX_D3D12_EvaluateFeature 失败（MultiFrameIndex=%u/%u）(0x%08x)",
                      index, multi_frame_count, (unsigned)r);
            return 31;
        }
        transition(s, s->tex_out, s->st_out, D3D12_RESOURCE_STATE_COPY_SOURCE);
        copy_tex_to_readback(s, s->tex_out, DXGI_FORMAT_R8G8B8A8_UNORM, w, h, index - 1);
    }
    if (!execute_list(s)) {
        s->ngx_ready = false;  // GPU state unknown: session can no longer be used safely
        set_error("GPU 等待超时或失败（多帧生成读回）");
        return 31;
    }
    for (unsigned int index = 1; index <= multi_frame_count; ++index) {
        const uint8_t* rb = s->readback_ptrs[index - 1];
        uint8_t* slot = out + (size_t)(index - 1) * (size_t)frame_bytes;
        for (UINT y = 0; y < h; ++y) {
            memcpy(slot + (size_t)y * w * 4, rb + (size_t)y * s->row_pitch, (size_t)w * 4);
        }
    }
    s->frame_id += 1;
    *generated = multi_frame_count;
    return 0;
}

}  // namespace

// ------------------------------------------------------------------ exports
QG_EXPORT const char* qg_fg_last_error() { return tl_error.c_str(); }

QG_EXPORT const char* qg_fg_info(void* handle) {
    if (!handle) return "";
    Session* s = (Session*)handle;
    return s->info.c_str();
}

QG_EXPORT void qg_fg_reset(void* handle) {
    if (!handle) return;
    Session* s = (Session*)handle;
    std::lock_guard<std::mutex> lk(s->mu);
    s->need_prime = true;
    log_line("reset");
}

QG_EXPORT void qg_fg_destroy(void* handle) {
    if (!handle) return;
    Session* s = (Session*)handle;
    {
        // Hold the session lock across teardown so a concurrent process() call
        // cannot use D3D/NGX objects while they are being released.
        std::lock_guard<std::mutex> lk(s->mu);
        if (s->queue) (void)gpu_wait(s);
        cleanup_session(s);
    }
    delete s;
}

QG_EXPORT void* qg_fg_create(unsigned int width, unsigned int height, const char* settings_json) {
    tl_error.clear();
    tl_info.clear();
    // TE-compatible failure tokens (details go to the opt-in log file).
    const char* const ERR_ARGS = "invalid create arguments";
    const char* const ERR_LOAD = "LoadNvngxDlssg";
    const char* const ERR_GPU = "CreateGpuResources";
    if (!settings_json || width == 0 || height == 0) {
        set_error("%s", ERR_ARGS);
        return nullptr;
    }
    std::string json = settings_json;
    std::string runtime_dir_a = json_string(json, "runtimeDir");
    if (runtime_dir_a.empty()) {
        log_line("[detail] settings 缺少 runtimeDir（nvngx_dlssg.dll 所在目录）");
        set_error("%s", ERR_LOAD);
        return nullptr;
    }
    std::wstring runtime_dir = widen(runtime_dir_a);
    if (!file_exists(runtime_dir + L"\\nvngx_dlssg.dll")) {
        log_line("[detail] 运行时目录中缺少 nvngx_dlssg.dll：%s", runtime_dir_a.c_str());
        set_error("%s", ERR_LOAD);
        return nullptr;
    }

    Session* s = new Session();
    s->width = width;
    s->height = height;
    // Guards against uint64 overflow before any D3D call (D3D itself rejects
    // dimensions above 16384, which maps to CreateGpuResources like TE).
    const unsigned long long pixels = (unsigned long long)width * (unsigned long long)height;
    const bool size_ok = width <= 16384u && height <= 16384u && pixels <= 16384ull * 16384ull;
    log_line("create %ux%u (size_ok=%d) runtimeDir=%s", width, height, size_ok ? 1 : 0, runtime_dir_a.c_str());
    if (!size_ok) {
        log_line("[detail] 尺寸超出 D3D12 纹理上限（最大 16384x16384）：%ux%u", width, height);
        delete s;
        set_error("%s", ERR_GPU);
        return nullptr;
    }
    s->frame_bytes = (size_t)pixels * 4u;

    s->core = load_core_dll(runtime_dir);
    if (!s->core) {
        log_line("[detail] 未找到 NVIDIA NGX 核心库 nvngx.dll（已查注册表与驱动目录）");
        cleanup_session(s);
        delete s;
        set_error("%s", ERR_LOAD);
        return nullptr;
    }
    // Preload feature module so that all later diagnostics are deterministic.
    {
        std::wstring feat = runtime_dir + L"\\nvngx_dlssg.dll";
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
    if (!create_ngx(s, runtime_dir, &load_failure)) {
        log_line("[detail] %s", tl_error.c_str());
        cleanup_session(s);
        delete s;
        set_error("%s", load_failure ? ERR_LOAD : ERR_GPU);
        return nullptr;
    }
    log_line("session ready %ux%u", width, height);
    return s;
}

// Return codes: 0 = ok; 6 = ERROR_INVALID_HANDLE (NULL handle); 87 =
// ERROR_INVALID_PARAMETER (NULL src/dst/generated, wrong size or out-of-range
// multi_frame_count); 21 = session not ready; 31 = GPU / command-list failure.
// *generated is only written on success (0 = history priming, N = frames
// written) and never touched on failure.
QG_EXPORT int qg_fg_process_rgba_guided(void* handle, const void* src, const void* motion, const void* depth,
                                        void* dst, unsigned int size, unsigned int* generated) {
    tl_error.clear();
    if (!handle) {
        return 6;
    }
    Session* s = (Session*)handle;
    std::lock_guard<std::mutex> lk(s->mu);
    if (!src || !dst || !generated || size != (unsigned int)s->frame_bytes) {
        return 87;
    }
    return process_impl(s, src, motion, depth, dst, size, 1, generated);
}

QG_EXPORT int qg_fg_process_rgba_multi(void* handle, const void* src, const void* motion, const void* depth,
                                       void* dst, unsigned int size, unsigned int multi_frame_count,
                                       unsigned int* generated) {
    tl_error.clear();
    if (!handle) {
        return 6;
    }
    Session* s = (Session*)handle;
    std::lock_guard<std::mutex> lk(s->mu);
    if (!src || !dst || !generated) {
        return 87;
    }
    return process_impl(s, src, motion, depth, dst, size, multi_frame_count, generated);
}

QG_EXPORT int qg_fg_multi_frame_max(void* handle) {
    if (!handle) {
        return 0;
    }
    return ((Session*)handle)->multi_frame_max;
}
