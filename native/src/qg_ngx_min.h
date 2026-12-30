// Minimal NGX ABI declarations needed by qg_dlssg_native.dll and
// qg_dlss_sr_native.dll.
// Written from public NGX SDK 3.x documentation/headers (interoperability only);
// no NVIDIA SDK sources are redistributed with this project.
#pragma once

#include <cstddef>
#include <cstdint>

struct ID3D12Device;
struct ID3D12Resource;
struct ID3D11Resource;
struct ID3D12GraphicsCommandList;
struct ID3D12CommandQueue;
struct ID3D12CommandAllocator;

typedef uint32_t NVSDK_NGX_Result;
typedef uint32_t NVSDK_NGX_Version;
typedef uint32_t NVSDK_NGX_Feature;
typedef uint32_t NVSDK_NGX_EngineType;
typedef void* NVSDK_NGX_Handle;

static const NVSDK_NGX_Result QG_NGX_SUCCESS = 0x1u;
static const NVSDK_NGX_Feature QG_NGX_FEATURE_FRAME_GENERATION = 11u;
static const NVSDK_NGX_Feature QG_NGX_FEATURE_SUPER_SAMPLING = 1u;
static const NVSDK_NGX_Version QG_NGX_API_VERSION = 0x0000015u;
static const NVSDK_NGX_EngineType QG_NGX_ENGINE_CUSTOM = 0u;

// DLSS SR create-time flags ("DLSS.Feature.Create.Flags").
static const int QG_DLSS_FLAG_IS_HDR = 1 << 0;
static const int QG_DLSS_FLAG_MV_LOW_RES = 1 << 1;
static const int QG_DLSS_FLAG_MV_JITTERED = 1 << 2;
static const int QG_DLSS_FLAG_DEPTH_INVERTED = 1 << 3;
static const int QG_DLSS_FLAG_AUTO_EXPOSURE = 1 << 6;
static const int QG_DLSS_FLAG_ALPHA_UPSCALING = 1 << 7;

// "PerfQualityValue" enum values.
static const int QG_DLSS_PERF_MAX_PERF = 0;
static const int QG_DLSS_PERF_BALANCED = 1;
static const int QG_DLSS_PERF_MAX_QUALITY = 2;
static const int QG_DLSS_PERF_ULTRA_PERFORMANCE = 3;
static const int QG_DLSS_PERF_ULTRA_QUALITY = 4;
static const int QG_DLSS_PERF_DLAA = 5;

inline bool qg_ngx_failed(NVSDK_NGX_Result r) { return r != QG_NGX_SUCCESS; }

typedef void (*NVSDK_NGX_ProgressCallback)(void* user);

// Virtual interface returned by NVSDK_NGX_D3D12_*(Parameters). The slot order
// below matches the actual x64 vtable emitted by the NVIDIA runtime (_nvngx.dll,
// 17 slots), which differs from the declaration order in the public SDK headers.
// Verified by disassembling the runtime vtable:
//   slot 0  Set(const char*, void*)                 stores type tag 7
//   slot 1  Set(const char*, ID3D12Resource*)       stores type tag 6
//   slot 2  Set(const char*, ID3D11Resource*)       no-op in the runtime
//   slot 3  Set(const char*, unsigned int)          stores type tag 2
//   slot 4  Set(const char*, int)                   stores type tag 3
//   slot 5  Set(const char*, double)                stores type tag 5
//   slot 6  Set(const char*, float)                 stores type tag 4
//   slot 7  Set(const char*, unsigned long long)    stores type tag 1
//   slot 8  Get(const char*, void**)                only tags 6/7, else 0xBAD00010
//   slot 9  Get(const char*, ID3D12Resource**)      only tags 6/7, else 0xBAD00010
//   slot 10 Get(const char*, bool*)                 always 0xBAD00010
//   slot 11 Get(const char*, int*)                  numeric -> int32
//   slot 12 Get(const char*, unsigned int*)         numeric -> uint32
//   slot 13 Get(const char*, double*)               numeric -> double
//   slot 14 Get(const char*, float*)                numeric -> float
//   slot 15 Get(const char*, unsigned long long*)   numeric -> uint64
//   slot 16 Reset()                                 clears all entries
struct NVSDK_NGX_Parameter {
    virtual void Set(const char* name, void* value) = 0;
    virtual void Set(const char* name, ID3D12Resource* value) = 0;
    virtual void Set(const char* name, ID3D11Resource* value) = 0;
    virtual void Set(const char* name, unsigned int value) = 0;
    virtual void Set(const char* name, int value) = 0;
    virtual void Set(const char* name, double value) = 0;
    virtual void Set(const char* name, float value) = 0;
    virtual void Set(const char* name, unsigned long long value) = 0;

    virtual NVSDK_NGX_Result Get(const char* name, void** out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, ID3D12Resource** out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, bool* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, int* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, unsigned int* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, double* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, float* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, unsigned long long* out) const = 0;

    virtual void Reset() = 0;
};

struct NVSDK_NGX_PathListInfo {
    const wchar_t* const* Path;
    unsigned int Length;
};

struct NVSDK_NGX_AppLogCallbackDummy;

// Callback type used by NVSDK_NGX_LoggingInfo (kept as a plain function pointer; unused by us).
typedef void (*NVSDK_NGX_AppLogCallback)(const char* message, int level, uint32_t feature);

struct NVSDK_NGX_LoggingInfo {
    NVSDK_NGX_AppLogCallback LoggingCallback;
    int MinimumLoggingLevel;
    bool DisableOtherLoggingSinks;
};

struct NVSDK_NGX_FeatureCommonInfo {
    NVSDK_NGX_PathListInfo PathListInfo;
    void* InternalData;
    NVSDK_NGX_LoggingInfo LoggingInfo;
};

// Function pointer types (x64 calling convention is uniform).
typedef NVSDK_NGX_Result (*FnInit)(unsigned long long appId, const wchar_t* dataPath,
                                   ID3D12Device* device, NVSDK_NGX_Version version);
// Driver NGX 30.x ABI: version comes BEFORE the FeatureCommonInfo pointer
// (the public SDK header declares the opposite order; passing it the other way
// round crashes or makes Init_ProjectID return 0xBAD00005).
typedef NVSDK_NGX_Result (*FnInitProjectId)(const char* projectId, NVSDK_NGX_EngineType engineType,
                                            const char* engineVersion, const wchar_t* dataPath,
                                            ID3D12Device* device, NVSDK_NGX_Version version,
                                            const NVSDK_NGX_FeatureCommonInfo* info);
typedef NVSDK_NGX_Result (*FnInitExt)(const wchar_t* dataPath, ID3D12Device* device,
                                      const NVSDK_NGX_FeatureCommonInfo* info,
                                      NVSDK_NGX_Version version, const NVSDK_NGX_Parameter* params);
typedef NVSDK_NGX_Result (*FnGetCapabilityParameters)(NVSDK_NGX_Parameter** out);
typedef NVSDK_NGX_Result (*FnAllocateParameters)(NVSDK_NGX_Parameter** out);
typedef NVSDK_NGX_Result (*FnDestroyParameters)(NVSDK_NGX_Parameter* params);
typedef NVSDK_NGX_Result (*FnCreateFeature)(ID3D12GraphicsCommandList* cmd, NVSDK_NGX_Feature feature,
                                            NVSDK_NGX_Parameter* params, NVSDK_NGX_Handle** out);
typedef NVSDK_NGX_Result (*FnEvaluateFeature)(ID3D12GraphicsCommandList* cmd, const NVSDK_NGX_Handle* handle,
                                              NVSDK_NGX_Parameter* params, NVSDK_NGX_ProgressCallback cb);
typedef NVSDK_NGX_Result (*FnReleaseFeature)(NVSDK_NGX_Handle* handle);
typedef NVSDK_NGX_Result (*FnShutdown1)(ID3D12Device* device);
typedef NVSDK_NGX_Result (*FnShutdown)();
typedef NVSDK_NGX_Result (*FnGetScratchBufferSize)(NVSDK_NGX_Feature feature, const NVSDK_NGX_Parameter* params,
                                                   size_t* out_size);
