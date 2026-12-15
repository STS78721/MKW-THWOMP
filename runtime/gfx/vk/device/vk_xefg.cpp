// Intel XeSS Frame Generation (XeSS-FG 3.0 / MFG, libxess_fg.dll) & Intel Xe Low Latency (XeLL, libxell.dll)
// Vulkan -> DX12 interop bridge for MKW-THWOMP.
// Zero link-time dependencies on d3d12.lib, dxgi.lib, libxess_fg.lib, or libxell.lib.
#include "vk_xefg.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <vulkan/vulkan_win32.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "xell/xell.h"
#include "xell/xell_d3d12.h"
#include "xess_fg/xefg_swapchain.h"
#include "xess_fg/xefg_swapchain_d3d12.h"

extern "C" {
#include "cfg.h"
#include "host.h"
#include "temporal_mv_spv.h"
#include "vk.h"
#include "vk_engine_mv.h"
}

namespace {

static constexpr IID kIID_IDXGIAdapter1 = {
    0x29038f61, 0x3839, 0x4626, {0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05}};
static constexpr IID kIID_IDXGIFactory2 = {
    0x50c83a1c, 0xe072, 0x4c48, {0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0}};
static constexpr IID kIID_IDXGIFactory4 = {
    0x1bc6ea02, 0xef36, 0x464f, {0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a}};
static constexpr IID kIID_IDXGIFactory5 = {
    0x7632e1f5, 0xee65, 0x4dca, {0x87, 0xfd, 0x84, 0xcd, 0x75, 0xf8, 0x83, 0x8d}};
static constexpr IID kIID_IDXGISwapChain3 = {
    0x94d99bdb, 0xf1f8, 0x4ab0, {0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1}};
static constexpr IID kIID_ID3D12Device = {
    0x189819f1, 0x1db6, 0x4b57, {0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7}};
static constexpr IID kIID_ID3D12CommandQueue = {
    0x0ec870a6, 0x5d7e, 0x4c22, {0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed}};
static constexpr IID kIID_ID3D12CommandAllocator = {
    0x6102dee4, 0xaf59, 0x4b09, {0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24}};
static constexpr IID kIID_ID3D12GraphicsCommandList = {
    0x5b160d0f, 0xac1b, 0x4185, {0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55}};
static constexpr IID kIID_ID3D12Fence = {
    0x0a753dcf, 0xc4d8, 0x4b91, {0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76}};
static constexpr IID kIID_ID3D12Resource = {
    0x696442be, 0xa72e, 0x4059, {0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad}};

using PFN_CreateDXGIFactory2_t = HRESULT(WINAPI *)(UINT, REFIID, void **);
using PFN_D3D12CreateDevice_t = HRESULT(WINAPI *)(IUnknown *, D3D_FEATURE_LEVEL, REFIID, void **);

static constexpr uint32_t kSlots = 3;

struct SharedTex {
    ID3D12Resource *d3d = nullptr;
    VkImage vk_img = VK_NULL_HANDLE;
    VkDeviceMemory vk_mem = VK_NULL_HANDLE;
    VkImageView vk_view = VK_NULL_HANDLE;
    int released = 0;
};

struct XefgState {
    std::mutex mu;
    std::shared_mutex xell_mu;

    std::atomic<int> probe_done{0};
    std::atomic<int> dll_xell_present{0};
    std::atomic<int> dll_xefg_present{0};

    bool d3d_tried = false;
    bool d3d_ok = false;
    HMODULE h_dxgi = nullptr;
    HMODULE h_d3d12 = nullptr;
    IDXGIFactory4 *factory4 = nullptr;
    IDXGIFactory2 *factory2 = nullptr;
    IDXGIAdapter1 *adapter = nullptr;
    ID3D12Device *dev = nullptr;
    ID3D12CommandQueue *queue = nullptr;
    bool allow_tearing = false;
    char adapter_name[128] = {};

    bool xell_dll_tried = false;
    bool xell_dll_ok = false;
    bool xell_ctx_tried = false;
    bool xell_failed = false;
    HMODULE h_xell = nullptr;
    decltype(&xellGetVersion) fn_xell_version = nullptr;
    decltype(&xellD3D12CreateContext) fn_xell_create = nullptr;
    decltype(&xellDestroyContext) fn_xell_destroy = nullptr;
    decltype(&xellSetSleepMode) fn_xell_set_mode = nullptr;
    decltype(&xellGetSleepMode) fn_xell_get_mode = nullptr;
    decltype(&xellSleep) fn_xell_sleep = nullptr;
    decltype(&xellAddMarkerData) fn_xell_marker = nullptr;
    decltype(&xellSetLoggingCallback) fn_xell_log = nullptr;
    decltype(&xellGetFramesReports) fn_xell_reports = nullptr;
    xell_context_handle_t xell_ctx = nullptr;
    char xell_ver[32] = {};
    int xell_mode_en = -1;
    uint32_t xell_mode_us = 0;
    std::atomic<int> xell_active{0};
    std::atomic<uint32_t> xell_slept_fid{0};
    std::atomic<uint64_t> xell_sleep_calls{0};
    std::atomic<uint64_t> xell_sleep_ok{0};
    std::atomic<uint64_t> xell_sleep_err{0};
    std::atomic<uint64_t> xell_marker_calls{0};

    bool xefg_dll_tried = false;
    bool xefg_dll_ok = false;
    std::atomic<int> xefg_perm_fail{0};
    HMODULE h_xefg = nullptr;
    decltype(&xefgSwapChainGetVersion) fn_fg_version = nullptr;
    decltype(&xefgSwapChainD3D12CreateContext) fn_fg_create = nullptr;
    decltype(&xefgSwapChainGetProperties) fn_fg_props = nullptr;
    decltype(&xefgSwapChainSetLatencyReduction) fn_fg_set_xell = nullptr;
    decltype(&xefgSwapChainD3D12InitFromSwapChainDesc) fn_fg_init_desc = nullptr;
    decltype(&xefgSwapChainD3D12GetSwapChainPtr) fn_fg_get_sc = nullptr;
    decltype(&xefgSwapChainSetEnabled) fn_fg_set_enabled = nullptr;
    decltype(&xefgSwapChainSetNumInterpolatedFrames) fn_fg_set_num_interp = nullptr;
    decltype(&xefgSwapChainSetUiCompositionState) fn_fg_set_ui_state = nullptr;
    decltype(&xefgSwapChainD3D12TagFrameResource) fn_fg_tag_res = nullptr;
    decltype(&xefgSwapChainTagFrameConstants) fn_fg_tag_const = nullptr;
    decltype(&xefgSwapChainSetPresentId) fn_fg_set_pid = nullptr;
    decltype(&xefgSwapChainGetLastPresentStatus) fn_fg_last_status = nullptr;
    decltype(&xefgSwapChainSetLoggingCallback) fn_fg_log = nullptr;
    decltype(&xefgSwapChainDestroy) fn_fg_destroy = nullptr;
    char xefg_ver[32] = {};

    xefg_swapchain_handle_t xefg_ctx = nullptr;
    IDXGISwapChain3 *sc3 = nullptr;
    HWND hwnd = nullptr;
    uint32_t width = 0, height = 0;
    uint32_t max_interp = 0;
    uint32_t cur_interp = 1;
    std::atomic<int> active{0};
    std::atomic<int> active_mult{1};
    std::atomic<uint64_t> gen_frames{0};
    uint64_t presents = 0;
    uint32_t last_pid = 0;

    ID3D12Fence *vk_to_d3d_fence = nullptr;
    VkSemaphore vk_to_d3d_sem = VK_NULL_HANDLE;
    uint64_t vk_to_d3d_seq = 0;

    ID3D12Fence *d3d_to_vk_fence = nullptr;
    VkSemaphore d3d_to_vk_sem = VK_NULL_HANDLE;
    HANDLE d3d_fence_event = nullptr;
    uint64_t d3d_to_vk_seq = 0;

    uint64_t slot_d3d_done[kSlots] = {};
    uint32_t next_slot = 0;

    ID3D12CommandAllocator *cmd_alloc[kSlots] = {};
    ID3D12GraphicsCommandList *cmd_list[kSlots] = {};

    SharedTex color[kSlots] = {};
    SharedTex mv[kSlots] = {};
    SharedTex depth[kSlots] = {};
    int depth_cleared[kSlots] = {};
    float mv_scale_x[kSlots] = {1.0f, 1.0f, 1.0f};
    float mv_scale_y[kSlots] = {1.0f, 1.0f, 1.0f};
    bool emv_logged = false;

    bool mv_pipe_tried = false;
    bool mv_pipe_ok = false;
    PFN_vkCmdPushDescriptorSetKHR vk_push_desc = nullptr;
    PFN_vkGetMemoryWin32HandlePropertiesKHR vk_get_mem_props = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR vk_import_sem = nullptr;
    VkDescriptorSetLayout mv_dsl = VK_NULL_HANDLE;
    VkPipelineLayout mv_layout = VK_NULL_HANDLE;
    VkPipeline mv_pipe = VK_NULL_HANDLE;
    VkSampler mv_sampler = VK_NULL_HANDLE;
    VkImage hist[2] = {};
    VmaAllocation hist_alloc[2] = {};
    VkImageView hist_view[2] = {};
    uint32_t hist_w = 0, hist_h = 0;
    uint64_t hist_count = 0;
};

XefgState &S() {
    static XefgState *s = new XefgState();
    return *s;
}

const char *xell_err_str(xell_result_t r) {
    switch (r) {
    case XELL_RESULT_SUCCESS: return "SUCCESS";
    case XELL_RESULT_ERROR_UNSUPPORTED_DEVICE: return "UNSUPPORTED_DEVICE";
    case XELL_RESULT_ERROR_UNSUPPORTED_DRIVER: return "UNSUPPORTED_DRIVER";
    case XELL_RESULT_ERROR_UNINITIALIZED: return "UNINITIALIZED";
    case XELL_RESULT_ERROR_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
    case XELL_RESULT_ERROR_DEVICE: return "DEVICE";
    case XELL_RESULT_ERROR_NOT_IMPLEMENTED: return "NOT_IMPLEMENTED";
    case XELL_RESULT_ERROR_INVALID_CONTEXT: return "INVALID_CONTEXT";
    case XELL_RESULT_ERROR_UNSUPPORTED: return "UNSUPPORTED";
    default: return "UNKNOWN";
    }
}

const char *xefg_err_str(xefg_swapchain_result_t r) {
    switch (r) {
    case XEFG_SWAPCHAIN_RESULT_SUCCESS: return "SUCCESS";
    case XEFG_SWAPCHAIN_RESULT_WARNING_OLD_DRIVER: return "WARNING_OLD_DRIVER";
    case XEFG_SWAPCHAIN_RESULT_WARNING_TOO_FEW_FRAMES: return "WARNING_TOO_FEW_FRAMES";
    case XEFG_SWAPCHAIN_RESULT_WARNING_FRAMES_ID_MISMATCH: return "WARNING_FRAMES_ID_MISMATCH";
    case XEFG_SWAPCHAIN_RESULT_WARNING_MISSING_PRESENT_STATUS: return "WARNING_MISSING_PRESENT_STATUS";
    case XEFG_SWAPCHAIN_RESULT_WARNING_RESOURCE_SIZES_MISMATCH: return "WARNING_RESOURCE_SIZES_MISMATCH";
    case XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED_DEVICE: return "UNSUPPORTED_DEVICE";
    case XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED_DRIVER: return "UNSUPPORTED_DRIVER";
    case XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED: return "UNINITIALIZED";
    case XEFG_SWAPCHAIN_RESULT_ERROR_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
    case XEFG_SWAPCHAIN_RESULT_ERROR_DEVICE_OUT_OF_MEMORY: return "DEVICE_OUT_OF_MEMORY";
    case XEFG_SWAPCHAIN_RESULT_ERROR_DEVICE: return "DEVICE";
    case XEFG_SWAPCHAIN_RESULT_ERROR_NOT_IMPLEMENTED: return "NOT_IMPLEMENTED";
    case XEFG_SWAPCHAIN_RESULT_ERROR_INVALID_CONTEXT: return "INVALID_CONTEXT";
    case XEFG_SWAPCHAIN_RESULT_ERROR_OPERATION_IN_PROGRESS: return "OPERATION_IN_PROGRESS";
    case XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED: return "UNSUPPORTED";
    case XEFG_SWAPCHAIN_RESULT_ERROR_CANT_LOAD_LIBRARY: return "CANT_LOAD_LIBRARY";
    case XEFG_SWAPCHAIN_RESULT_ERROR_MISMATCH_INPUT_RESOURCES: return "MISMATCH_INPUT_RESOURCES";
    case XEFG_SWAPCHAIN_RESULT_ERROR_INCORRECT_OUTPUT_RESOURCES: return "INCORRECT_OUTPUT_RESOURCES";
    case XEFG_SWAPCHAIN_RESULT_ERROR_INCORRECT_INPUT_RESOURCES: return "INCORRECT_INPUT_RESOURCES";
    case XEFG_SWAPCHAIN_RESULT_ERROR_LATENCY_REDUCTION_UNSUPPORTED: return "LATENCY_REDUCTION_UNSUPPORTED";
    case XEFG_SWAPCHAIN_RESULT_ERROR_LATENCY_REDUCTION_FUNCTION_MISSING: return "LATENCY_REDUCTION_FUNCTION_MISSING";
    case XEFG_SWAPCHAIN_RESULT_ERROR_HRESULT_FAILURE: return "HRESULT_FAILURE";
    case XEFG_SWAPCHAIN_RESULT_ERROR_DXGI_INVALID_CALL: return "DXGI_INVALID_CALL";
    case XEFG_SWAPCHAIN_RESULT_ERROR_POINTER_STILL_IN_USE: return "POINTER_STILL_IN_USE";
    case XEFG_SWAPCHAIN_RESULT_ERROR_INVALID_DESCRIPTOR_HEAP: return "INVALID_DESCRIPTOR_HEAP";
    case XEFG_SWAPCHAIN_RESULT_ERROR_WRONG_CALL_ORDER: return "WRONG_CALL_ORDER";
    default: return "UNKNOWN";
    }
}

void on_xell_log(const char *msg, xell_logging_level_t lvl) {
    if (lvl >= XELL_LOGGING_LEVEL_ERROR)
        rt_log("xell: Intel error: %s", msg ? msg : "");
    else if (lvl >= XELL_LOGGING_LEVEL_WARNING)
        rt_log("xell: Intel warn: %s", msg ? msg : "");
}

void on_xefg_log(const char *msg, xefg_swapchain_logging_level_t lvl, void *user) {
    (void)user;
    if (lvl >= XEFG_SWAPCHAIN_LOGGING_LEVEL_ERROR)
        rt_log("xefg: Intel error: %s", msg ? msg : "");
    else if (lvl >= XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING)
        rt_log("xefg: Intel warn: %s", msg ? msg : "");
}

std::wstring exe_dir_w() {
    wchar_t path[MAX_PATH * 2] = {};
    DWORD n = GetModuleFileNameW(nullptr, path, (DWORD)(sizeof path / sizeof path[0]));
    while (n && path[n - 1] != L'\\' && path[n - 1] != L'/') n--;
    if (n > 0) path[n - 1] = 0;
    return std::wstring(path);
}

std::vector<std::wstring> search_dirs_w() {
    std::vector<std::wstring> dirs;
    auto push_env = [&](const wchar_t *name) {
        wchar_t buf[MAX_PATH * 2] = {};
        DWORD n = GetEnvironmentVariableW(name, buf, (DWORD)(sizeof buf / sizeof buf[0]));
        if (n > 0 && n < (sizeof buf / sizeof buf[0])) dirs.emplace_back(buf);
    };
    push_env(L"MKW_XESS_DIR");
    std::wstring ex = exe_dir_w();
    if (!ex.empty()) {
        dirs.push_back(ex);
        dirs.push_back(ex + L"\\bin");
    }
    return dirs;
}

std::string wide_to_utf8(const wchar_t *ws) {
    if (!ws || !*ws) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out((size_t)(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
}

bool find_dll_w(const wchar_t *dll_name, std::wstring *out_path) {
    for (const std::wstring &d : search_dirs_w()) {
        std::wstring p = d + L"\\" + dll_name;
        DWORD attr = GetFileAttributesW(p.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
            if (out_path) *out_path = p;
            return true;
        }
    }
    return false;
}

void probe_dlls_once() {
    XefgState &s = S();
    if (s.probe_done.load(std::memory_order_acquire)) return;
    s.dll_xell_present.store(find_dll_w(L"libxell.dll", nullptr) ? 1 : 0, std::memory_order_relaxed);
    s.dll_xefg_present.store(find_dll_w(L"libxess_fg.dll", nullptr) ? 1 : 0, std::memory_order_relaxed);
    s.probe_done.store(1, std::memory_order_release);
}

HMODULE load_sdk_dll(const wchar_t *dll_name, const char *tag) {
    std::wstring path;
    if (!find_dll_w(dll_name, &path)) {
        rt_log("%s: %s not found next to executable or in bin/", tag, wide_to_utf8(dll_name).c_str());
        return nullptr;
    }
    HMODULE h = LoadLibraryExW(path.c_str(), nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!h) {
        rt_log("%s: LoadLibraryExW(%s) failed (win32 err %lu)", tag, wide_to_utf8(path.c_str()).c_str(),
               (unsigned long)GetLastError());
        return nullptr;
    }
    rt_log("%s: loaded %s", tag, wide_to_utf8(path.c_str()).c_str());
    return h;
}

bool ensure_d3d12_locked(XefgState &s, const VkCtx *c) {
    if (s.d3d_tried) return s.d3d_ok;
    s.d3d_tried = true;
    if (!c) return false;

    s.h_dxgi = LoadLibraryW(L"dxgi.dll");
    s.h_d3d12 = LoadLibraryW(L"d3d12.dll");
    if (!s.h_dxgi || !s.h_d3d12) {
        rt_log("xefg: failed to load dxgi.dll / d3d12.dll (err %lu)", (unsigned long)GetLastError());
        return false;
    }
    auto fn_factory2 = reinterpret_cast<PFN_CreateDXGIFactory2_t>(GetProcAddress(s.h_dxgi, "CreateDXGIFactory2"));
    auto fn_d3d12_dev = reinterpret_cast<PFN_D3D12CreateDevice_t>(GetProcAddress(s.h_d3d12, "D3D12CreateDevice"));
    if (!fn_factory2 || !fn_d3d12_dev) {
        rt_log("xefg: missing CreateDXGIFactory2 or D3D12CreateDevice");
        return false;
    }

    HRESULT hr = fn_factory2(0, kIID_IDXGIFactory4, reinterpret_cast<void **>(&s.factory4));
    if (FAILED(hr) || !s.factory4) {
        rt_log("xefg: CreateDXGIFactory2(IDXGIFactory4) failed (hr=0x%08lx)", (unsigned long)hr);
        return false;
    }
    hr = s.factory4->QueryInterface(kIID_IDXGIFactory2, reinterpret_cast<void **>(&s.factory2));
    if (FAILED(hr) || !s.factory2) {
        rt_log("xefg: QueryInterface(IDXGIFactory2) failed (hr=0x%08lx)", (unsigned long)hr);
        return false;
    }

    IDXGIFactory5 *factory5 = nullptr;
    if (SUCCEEDED(s.factory4->QueryInterface(kIID_IDXGIFactory5, reinterpret_cast<void **>(&factory5))) && factory5) {
        BOOL tearing = FALSE;
        if (SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing))))
            s.allow_tearing = (tearing != FALSE);
        factory5->Release();
    }

    if (c->device_luid_valid) {
        LUID luid{};
        static_assert(sizeof(LUID) == 8, "LUID must be 8 bytes");
        std::memcpy(&luid, c->device_luid, 8);
        hr = s.factory4->EnumAdapterByLuid(luid, kIID_IDXGIAdapter1, reinterpret_cast<void **>(&s.adapter));
        if (FAILED(hr) || !s.adapter) {
            rt_log("xefg: EnumAdapterByLuid(%08lx:%08lx) failed (hr=0x%08lx)",
                   (unsigned long)luid.HighPart, (unsigned long)luid.LowPart, (unsigned long)hr);
            return false;
        }
    } else {
        hr = s.factory4->EnumAdapters1(0, &s.adapter);
        if (FAILED(hr) || !s.adapter) {
            rt_log("xefg: EnumAdapters1(0) failed (hr=0x%08lx)", (unsigned long)hr);
            return false;
        }
    }

    DXGI_ADAPTER_DESC1 ad{};
    if (SUCCEEDED(s.adapter->GetDesc1(&ad))) {
        std::string nm = wide_to_utf8(ad.Description);
        std::snprintf(s.adapter_name, sizeof s.adapter_name, "%s", nm.c_str());
    }

    hr = fn_d3d12_dev(s.adapter, D3D_FEATURE_LEVEL_12_0, kIID_ID3D12Device, reinterpret_cast<void **>(&s.dev));
    if (FAILED(hr) || !s.dev)
        hr = fn_d3d12_dev(s.adapter, D3D_FEATURE_LEVEL_11_0, kIID_ID3D12Device, reinterpret_cast<void **>(&s.dev));
    if (FAILED(hr) || !s.dev) {
        rt_log("xefg: D3D12CreateDevice on '%s' failed (hr=0x%08lx)", s.adapter_name, (unsigned long)hr);
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    qd.NodeMask = 0;
    hr = s.dev->CreateCommandQueue(&qd, kIID_ID3D12CommandQueue, reinterpret_cast<void **>(&s.queue));
    if (FAILED(hr) || !s.queue) {
        rt_log("xefg: CreateCommandQueue failed (hr=0x%08lx)", (unsigned long)hr);
        return false;
    }

    rt_log("xefg: D3D12 interop device ready on '%s' (LUID=%08lx:%08lx, tearing=%d)",
           s.adapter_name, (unsigned long)ad.AdapterLuid.HighPart, (unsigned long)ad.AdapterLuid.LowPart,
           s.allow_tearing ? 1 : 0);
    s.d3d_ok = true;
    return true;
}

bool load_xell_dll_locked(XefgState &s) {
    if (s.xell_dll_tried) return s.xell_dll_ok;
    s.xell_dll_tried = true;
    s.h_xell = load_sdk_dll(L"libxell.dll", "xell");
    if (!s.h_xell) return false;

    auto sym = [&](const char *n) { return reinterpret_cast<void *>(GetProcAddress(s.h_xell, n)); };
    s.fn_xell_version = (decltype(s.fn_xell_version))sym("xellGetVersion");
    s.fn_xell_create = (decltype(s.fn_xell_create))sym("xellD3D12CreateContext");
    s.fn_xell_destroy = (decltype(s.fn_xell_destroy))sym("xellDestroyContext");
    s.fn_xell_set_mode = (decltype(s.fn_xell_set_mode))sym("xellSetSleepMode");
    s.fn_xell_get_mode = (decltype(s.fn_xell_get_mode))sym("xellGetSleepMode");
    s.fn_xell_sleep = (decltype(s.fn_xell_sleep))sym("xellSleep");
    s.fn_xell_marker = (decltype(s.fn_xell_marker))sym("xellAddMarkerData");
    s.fn_xell_log = (decltype(s.fn_xell_log))sym("xellSetLoggingCallback");
    s.fn_xell_reports = (decltype(s.fn_xell_reports))sym("xellGetFramesReports");

    if (!s.fn_xell_version || !s.fn_xell_create || !s.fn_xell_destroy || !s.fn_xell_set_mode ||
        !s.fn_xell_sleep || !s.fn_xell_marker) {
        rt_log("xell: libxell.dll missing required entry points");
        return false;
    }

    xell_version_t v{};
    xell_result_t vr = s.fn_xell_version(&v);
    if (vr == XELL_RESULT_SUCCESS) {
        std::snprintf(s.xell_ver, sizeof s.xell_ver, "%u.%u.%u", v.major, v.minor, v.patch);
        rt_log("xell: xellGetVersion -> %d (%s), Intel XeLL v%s (reserved=%u)",
               (int)vr, xell_err_str(vr), s.xell_ver, (unsigned)v.reserved);
    } else {
        rt_log("xell: xellGetVersion -> %d (%s)", (int)vr, xell_err_str(vr));
    }
    s.xell_dll_ok = true;
    return true;
}

bool ensure_xell_ctx_locked(XefgState &s, const VkCtx *c) {
    if (s.xell_ctx) return true;
    if (s.xell_ctx_tried) return false;
    s.xell_ctx_tried = true;

    if (!load_xell_dll_locked(s) || !ensure_d3d12_locked(s, c)) {
        s.xell_failed = true;
        return false;
    }

    xell_context_handle_t ctx = nullptr;
    xell_result_t r = s.fn_xell_create(s.dev, &ctx);
    rt_log("xell: xellD3D12CreateContext -> %d (%s) on '%s'", (int)r, xell_err_str(r), s.adapter_name);
    if (r != XELL_RESULT_SUCCESS || !ctx) {
        s.xell_failed = true;
        return false;
    }
    if (s.fn_xell_log) s.fn_xell_log(ctx, XELL_LOGGING_LEVEL_WARNING, &on_xell_log);

    std::unique_lock<std::shared_mutex> xlk(s.xell_mu);
    s.xell_ctx = ctx;
    return true;
}

bool load_xefg_dll_locked(XefgState &s) {
    if (s.xefg_dll_tried) return s.xefg_dll_ok;
    s.xefg_dll_tried = true;
    s.h_xefg = load_sdk_dll(L"libxess_fg.dll", "xefg");
    if (!s.h_xefg) return false;

    auto sym = [&](const char *n) { return reinterpret_cast<void *>(GetProcAddress(s.h_xefg, n)); };
    s.fn_fg_version = (decltype(s.fn_fg_version))sym("xefgSwapChainGetVersion");
    s.fn_fg_create = (decltype(s.fn_fg_create))sym("xefgSwapChainD3D12CreateContext");
    s.fn_fg_props = (decltype(s.fn_fg_props))sym("xefgSwapChainGetProperties");
    s.fn_fg_set_xell = (decltype(s.fn_fg_set_xell))sym("xefgSwapChainSetLatencyReduction");
    s.fn_fg_init_desc = (decltype(s.fn_fg_init_desc))sym("xefgSwapChainD3D12InitFromSwapChainDesc");
    s.fn_fg_get_sc = (decltype(s.fn_fg_get_sc))sym("xefgSwapChainD3D12GetSwapChainPtr");
    s.fn_fg_set_enabled = (decltype(s.fn_fg_set_enabled))sym("xefgSwapChainSetEnabled");
    s.fn_fg_set_num_interp = (decltype(s.fn_fg_set_num_interp))sym("xefgSwapChainSetNumInterpolatedFrames");
    s.fn_fg_set_ui_state = (decltype(s.fn_fg_set_ui_state))sym("xefgSwapChainSetUiCompositionState");
    s.fn_fg_tag_res = (decltype(s.fn_fg_tag_res))sym("xefgSwapChainD3D12TagFrameResource");
    s.fn_fg_tag_const = (decltype(s.fn_fg_tag_const))sym("xefgSwapChainTagFrameConstants");
    s.fn_fg_set_pid = (decltype(s.fn_fg_set_pid))sym("xefgSwapChainSetPresentId");
    s.fn_fg_last_status = (decltype(s.fn_fg_last_status))sym("xefgSwapChainGetLastPresentStatus");
    s.fn_fg_log = (decltype(s.fn_fg_log))sym("xefgSwapChainSetLoggingCallback");
    s.fn_fg_destroy = (decltype(s.fn_fg_destroy))sym("xefgSwapChainDestroy");

    if (!s.fn_fg_version || !s.fn_fg_create || !s.fn_fg_props || !s.fn_fg_set_xell || !s.fn_fg_init_desc ||
        !s.fn_fg_get_sc || !s.fn_fg_set_enabled || !s.fn_fg_tag_res || !s.fn_fg_tag_const || !s.fn_fg_set_pid ||
        !s.fn_fg_last_status || !s.fn_fg_destroy) {
        rt_log("xefg: libxess_fg.dll missing required entry points");
        return false;
    }

    xefg_swapchain_version_t v{};
    xefg_swapchain_result_t vr = s.fn_fg_version(&v);
    if (vr == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
        std::snprintf(s.xefg_ver, sizeof s.xefg_ver, "%u.%u.%u", v.major, v.minor, v.patch);
        rt_log("xefg: xefgSwapChainGetVersion -> %d (%s), Intel XeSS-FG v%s (reserved=%u)",
               (int)vr, xefg_err_str(vr), s.xefg_ver, (unsigned)v.reserved);
    } else {
        rt_log("xefg: xefgSwapChainGetVersion -> %d (%s)", (int)vr, xefg_err_str(vr));
    }
    s.xefg_dll_ok = true;
    return true;
}

void d3d_wait_value_locked(XefgState &s, uint64_t val) {
    if (!s.d3d_to_vk_fence || !val) return;
    if (s.d3d_to_vk_fence->GetCompletedValue() >= val) return;
    if (!s.d3d_fence_event) s.d3d_fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (s.d3d_fence_event) {
        s.d3d_to_vk_fence->SetEventOnCompletion(val, s.d3d_fence_event);
        WaitForSingleObject(s.d3d_fence_event, 2000);
    }
}

void d3d_wait_idle_locked(XefgState &s) {
    if (!s.queue || !s.d3d_to_vk_fence) return;
    uint64_t val = ++s.d3d_to_vk_seq;
    if (SUCCEEDED(s.queue->Signal(s.d3d_to_vk_fence, val))) d3d_wait_value_locked(s, val);
}

void free_shared_tex(const VkCtx *c, SharedTex &t) {
    if (c && c->device) {
        if (t.vk_view) vkDestroyImageView(c->device, t.vk_view, nullptr);
        if (t.vk_img) vkDestroyImage(c->device, t.vk_img, nullptr);
        if (t.vk_mem) vkFreeMemory(c->device, t.vk_mem, nullptr);
    }
    if (t.d3d) t.d3d->Release();
    t = {};
}

uint32_t find_mem_type(const VkCtx *c, uint32_t bits) {
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (c->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return i;
    }
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; i++) {
        if (bits & (1u << i)) return i;
    }
    return UINT32_MAX;
}

bool create_shared_tex_locked(XefgState &s, const VkCtx *c, uint32_t w, uint32_t h,
                              DXGI_FORMAT dxgi_fmt, D3D12_RESOURCE_FLAGS d3d_flags,
                              VkFormat vk_fmt, VkImageUsageFlags vk_usage, SharedTex &out) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Alignment = 0;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = dxgi_fmt;
    rd.SampleDesc.Count = 1;
    rd.SampleDesc.Quality = 0;
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = d3d_flags | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;

    HRESULT hr = s.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                nullptr, kIID_ID3D12Resource, reinterpret_cast<void **>(&out.d3d));
    if (FAILED(hr) || !out.d3d) {
        rt_log("xefg: CreateCommittedResource(%ux%u dxgi=%d flags=%#x) failed (hr=0x%08lx)",
               w, h, (int)dxgi_fmt, (unsigned)rd.Flags, (unsigned long)hr);
        return false;
    }

    HANDLE nt_handle = nullptr;
    hr = s.dev->CreateSharedHandle(out.d3d, nullptr, GENERIC_ALL, nullptr, &nt_handle);
    if (FAILED(hr) || !nt_handle) {
        rt_log("xefg: CreateSharedHandle(resource) failed (hr=0x%08lx)", (unsigned long)hr);
        free_shared_tex(c, out);
        return false;
    }

    VkExternalMemoryImageCreateInfo emi{};
    emi.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.pNext = &emi;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = vk_fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = vk_usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult vr = vkCreateImage(c->device, &ici, nullptr, &out.vk_img);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkCreateImage(shared fmt=%d) failed (%d)", (int)vk_fmt, (int)vr);
        CloseHandle(nt_handle);
        free_shared_tex(c, out);
        return false;
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(c->device, out.vk_img, &req);

    VkMemoryWin32HandlePropertiesKHR hprops{};
    hprops.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR;
    vr = s.vk_get_mem_props(c->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, nt_handle, &hprops);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkGetMemoryWin32HandlePropertiesKHR(D3D12_RESOURCE) failed (%d)", (int)vr);
        CloseHandle(nt_handle);
        free_shared_tex(c, out);
        return false;
    }

    uint32_t mtype = find_mem_type(c, req.memoryTypeBits & hprops.memoryTypeBits);
    if (mtype == UINT32_MAX) mtype = find_mem_type(c, hprops.memoryTypeBits);
    if (mtype == UINT32_MAX) {
        rt_log("xefg: no compatible memory type for shared texture (req=%#x handle=%#x)",
               req.memoryTypeBits, hprops.memoryTypeBits);
        CloseHandle(nt_handle);
        free_shared_tex(c, out);
        return false;
    }

    VkMemoryDedicatedAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dai.image = out.vk_img;

    VkImportMemoryWin32HandleInfoKHR imi{};
    imi.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
    imi.pNext = &dai;
    imi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
    imi.handle = nt_handle;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imi;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mtype;

    vr = vkAllocateMemory(c->device, &mai, nullptr, &out.vk_mem);
    CloseHandle(nt_handle);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkAllocateMemory(import D3D12_RESOURCE) failed (%d)", (int)vr);
        free_shared_tex(c, out);
        return false;
    }

    vr = vkBindImageMemory(c->device, out.vk_img, out.vk_mem, 0);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkBindImageMemory(shared) failed (%d)", (int)vr);
        free_shared_tex(c, out);
        return false;
    }

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out.vk_img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = vk_fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vr = vkCreateImageView(c->device, &vi, nullptr, &out.vk_view);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkCreateImageView(shared) failed (%d)", (int)vr);
        free_shared_tex(c, out);
        return false;
    }
    out.released = 0;
    return true;
}

bool ensure_mv_pipeline_locked(XefgState &s, const VkCtx *c) {
    if (s.mv_pipe_tried) return s.mv_pipe_ok;
    s.mv_pipe_tried = true;
    s.vk_push_desc = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    s.vk_get_mem_props =
        (PFN_vkGetMemoryWin32HandlePropertiesKHR)vkGetDeviceProcAddr(c->device, "vkGetMemoryWin32HandlePropertiesKHR");
    s.vk_import_sem =
        (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(c->device, "vkImportSemaphoreWin32HandleKHR");
    if (!s.vk_push_desc || !s.vk_get_mem_props || !s.vk_import_sem) {
        rt_log("xefg: missing Vulkan Win32 interop / push_descriptor entry points");
        return false;
    }

    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    dci.bindingCount = 3;
    dci.pBindings = b;

    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    li.setLayoutCount = 1;
    li.pSetLayouts = &s.mv_dsl;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;

    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_LINEAR;
    si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    VkShaderModuleCreateInfo mi{};
    mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize = sizeof temporal_mv_spv;
    mi.pCode = temporal_mv_spv;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, nullptr, &s.mv_dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, nullptr, &s.mv_layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, nullptr, &s.mv_sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, nullptr, &mod) != VK_SUCCESS) {
        if (mod) vkDestroyShaderModule(c->device, mod, nullptr);
        rt_log("xefg: optical-flow MV compute pipeline setup failed");
        return false;
    }

    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = s.mv_layout;
    VkResult vr = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &s.mv_pipe);
    vkDestroyShaderModule(c->device, mod, nullptr);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: optical-flow MV pipeline creation failed (%d)", (int)vr);
        return false;
    }
    s.mv_pipe_ok = true;
    return true;
}

void free_hist_locked(XefgState &s, const VkCtx *c) {
    if (c && c->device) {
        for (int i = 0; i < 2; i++) {
            if (s.hist_view[i]) vkDestroyImageView(c->device, s.hist_view[i], nullptr);
            if (s.hist[i] && c->vma) vmaDestroyImage(c->vma, s.hist[i], s.hist_alloc[i]);
            s.hist_view[i] = VK_NULL_HANDLE;
            s.hist[i] = VK_NULL_HANDLE;
            s.hist_alloc[i] = nullptr;
        }
    }
    s.hist_w = s.hist_h = 0;
    s.hist_count = 0;
}

bool ensure_hist_locked(XefgState &s, const VkCtx *c, uint32_t w, uint32_t h) {
    if (s.hist[0] && s.hist_w == w && s.hist_h == h) return true;
    free_hist_locked(s, c);
    for (int i = 0; i < 2; i++) {
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {w, h, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(c->vma, &ci, &ai, &s.hist[i], &s.hist_alloc[i], nullptr) != VK_SUCCESS) {
            free_hist_locked(s, c);
            return false;
        }
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = s.hist[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(c->device, &vi, nullptr, &s.hist_view[i]) != VK_SUCCESS) {
            free_hist_locked(s, c);
            return false;
        }
    }
    s.hist_w = w;
    s.hist_h = h;
    s.hist_count = 0;
    return true;
}

void destroy_swapchain_locked(XefgState &s, const VkCtx *c) {
    s.active.store(0, std::memory_order_release);
    s.active_mult.store(1, std::memory_order_release);

    if (c && c->device) {
        vk_queue_lock();
        vk_wait_device_idle(c->device);
        vk_queue_unlock();
    }
    d3d_wait_idle_locked(s);

    if (s.sc3) {
        s.sc3->Release();
        s.sc3 = nullptr;
    }
    if (s.xefg_ctx && s.fn_fg_destroy) {
        s.fn_fg_destroy(s.xefg_ctx);
        s.xefg_ctx = nullptr;
    }

    for (uint32_t i = 0; i < kSlots; i++) {
        free_shared_tex(c, s.color[i]);
        free_shared_tex(c, s.mv[i]);
        free_shared_tex(c, s.depth[i]);
        s.depth_cleared[i] = 0;
        s.mv_scale_x[i] = 1.0f;
        s.mv_scale_y[i] = 1.0f;
        if (s.cmd_list[i]) { s.cmd_list[i]->Release(); s.cmd_list[i] = nullptr; }
        if (s.cmd_alloc[i]) { s.cmd_alloc[i]->Release(); s.cmd_alloc[i] = nullptr; }
        s.slot_d3d_done[i] = 0;
    }
    free_hist_locked(s, c);

    if (c && c->device) {
        if (s.vk_to_d3d_sem) { vkDestroySemaphore(c->device, s.vk_to_d3d_sem, nullptr); s.vk_to_d3d_sem = VK_NULL_HANDLE; }
        if (s.d3d_to_vk_sem) { vkDestroySemaphore(c->device, s.d3d_to_vk_sem, nullptr); s.d3d_to_vk_sem = VK_NULL_HANDLE; }
    }
    if (s.vk_to_d3d_fence) { s.vk_to_d3d_fence->Release(); s.vk_to_d3d_fence = nullptr; }
    if (s.d3d_to_vk_fence) { s.d3d_to_vk_fence->Release(); s.d3d_to_vk_fence = nullptr; }
    if (s.d3d_fence_event) { CloseHandle(s.d3d_fence_event); s.d3d_fence_event = nullptr; }
    s.vk_to_d3d_seq = 0;
    s.d3d_to_vk_seq = 0;
    s.next_slot = 0;
    s.emv_logged = false;
    s.width = s.height = 0;
    s.hwnd = nullptr;
}

void vk_img_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                    VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da,
                    uint32_t src_qf = VK_QUEUE_FAMILY_IGNORED, uint32_t dst_qf = VK_QUEUE_FAMILY_IGNORED) {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = ss;
    b.srcAccessMask = sa;
    b.dstStageMask = ds;
    b.dstAccessMask = da;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = src_qf;
    b.dstQueueFamilyIndex = dst_qf;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &dep);
}

bool create_one_shared_fence_locked(XefgState &s, const VkCtx *c, ID3D12Fence **out_fence, VkSemaphore *out_sem) {
    HRESULT hr = s.dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, kIID_ID3D12Fence,
                                    reinterpret_cast<void **>(out_fence));
    if (FAILED(hr) || !*out_fence) {
        rt_log("xefg: CreateFence(SHARED) failed (hr=0x%08lx)", (unsigned long)hr);
        return false;
    }
    HANDLE fh = nullptr;
    hr = s.dev->CreateSharedHandle(*out_fence, nullptr, GENERIC_ALL, nullptr, &fh);
    if (FAILED(hr) || !fh) {
        rt_log("xefg: CreateSharedHandle(fence) failed (hr=0x%08lx)", (unsigned long)hr);
        return false;
    }

    VkSemaphoreTypeCreateInfo st{};
    st.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    st.initialValue = 0;

    VkSemaphoreCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    si.pNext = &st;

    VkResult vr = vkCreateSemaphore(c->device, &si, nullptr, out_sem);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkCreateSemaphore(timeline) failed (%d)", (int)vr);
        CloseHandle(fh);
        return false;
    }

    VkImportSemaphoreWin32HandleInfoKHR ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR;
    ii.semaphore = *out_sem;
    ii.flags = 0;
    ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
    ii.handle = fh;
    vr = s.vk_import_sem(c->device, &ii);
    CloseHandle(fh);
    if (vr != VK_SUCCESS) {
        rt_log("xefg: vkImportSemaphoreWin32HandleKHR(D3D12_FENCE) failed (%d)", (int)vr);
        return false;
    }
    return true;
}

bool create_shared_fences_locked(XefgState &s, const VkCtx *c) {
    s.vk_to_d3d_seq = 0;
    s.d3d_to_vk_seq = 0;
    return create_one_shared_fence_locked(s, c, &s.vk_to_d3d_fence, &s.vk_to_d3d_sem) &&
           create_one_shared_fence_locked(s, c, &s.d3d_to_vk_fence, &s.d3d_to_vk_sem);
}

}  // namespace

extern "C" {

// ---- Part A: Intel XeLL ----

int vk_xell_available(void) {
    probe_dlls_once();
    XefgState &s = S();
    return s.dll_xell_present.load(std::memory_order_relaxed) && !s.xell_failed ? 1 : 0;
}

int vk_xell_active(void) {
    return S().xell_active.load(std::memory_order_acquire) != 0 ? 1 : 0;
}

const char *vk_xell_version_str(void) {
    XefgState &s = S();
    return s.xell_ver[0] ? s.xell_ver : "";
}

void vk_xell_update(const VkCtx *c, int enable, uint32_t min_interval_us) {
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);

    const int en = enable ? 1 : 0;
    if (!en && !s.xell_ctx) {
        s.xell_active.store(0, std::memory_order_release);
        return;
    }
    if (en && !ensure_xell_ctx_locked(s, c)) {
        s.xell_active.store(0, std::memory_order_release);
        return;
    }
    if (!s.xell_ctx) return;
    if (en == s.xell_mode_en && min_interval_us == s.xell_mode_us) return;

    xell_sleep_params_t sp{};
    sp.minimumIntervalUs = min_interval_us;
    sp.bLowLatencyMode = en ? 1u : 0u;
    sp.bLowLatencyBoost = 0u;
    xell_result_t r = s.fn_xell_set_mode(s.xell_ctx, &sp);
    rt_log("xell: Intel XeLL -> %s (minInterval=%u us, xellSetSleepMode=%d %s)",
           en ? "ON" : "OFF", (unsigned)min_interval_us, (int)r, xell_err_str(r));
    if (r == XELL_RESULT_SUCCESS) {
        s.xell_mode_en = en;
        s.xell_mode_us = min_interval_us;
        s.xell_active.store(en, std::memory_order_release);
    } else if (!en) {
        s.xell_mode_en = 0;
        s.xell_active.store(0, std::memory_order_release);
    }
}

void vk_xell_sleep(uint32_t frame_id) {
    XefgState &s = S();
    if (!s.xell_active.load(std::memory_order_acquire) || !frame_id) return;
    if (frame_id <= s.xell_slept_fid.load(std::memory_order_acquire)) return;
    std::shared_lock<std::shared_mutex> xlk(s.xell_mu);
    if (!s.xell_ctx || !s.fn_xell_sleep) return;

    xell_result_t r = s.fn_xell_sleep(s.xell_ctx, frame_id);
    s.xell_slept_fid.store(frame_id, std::memory_order_release);
    uint64_t n = s.xell_sleep_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (r == XELL_RESULT_SUCCESS) {
        uint64_t ok = s.xell_sleep_ok.fetch_add(1, std::memory_order_relaxed) + 1;
        if (ok == 1 || (ok % 300) == 0) {
            rt_log("xell: xellSleep active (frame_id=%u, calls=%llu, ok=%llu, err=%llu, markers=%llu)",
                   frame_id, (unsigned long long)n, (unsigned long long)ok,
                   (unsigned long long)s.xell_sleep_err.load(std::memory_order_relaxed),
                   (unsigned long long)s.xell_marker_calls.load(std::memory_order_relaxed));
        }
    } else {
        uint64_t err = s.xell_sleep_err.fetch_add(1, std::memory_order_relaxed) + 1;
        if (err <= 4)
            rt_log("xell: xellSleep(frame_id=%u) -> %d (%s)", frame_id, (int)r, xell_err_str(r));
    }
}

void vk_xell_marker(uint32_t frame_id, int marker_type) {
    XefgState &s = S();
    if (!s.xell_active.load(std::memory_order_acquire) || !frame_id) return;
    if (marker_type < 0 || marker_type >= (int)XELL_MARKER_COUNT) return;
    uint32_t slept = s.xell_slept_fid.load(std::memory_order_acquire);
    if (!slept || frame_id > slept) return;
    std::shared_lock<std::shared_mutex> xlk(s.xell_mu);
    if (!s.xell_ctx || !s.fn_xell_marker) return;
    s.fn_xell_marker(s.xell_ctx, frame_id, (xell_latency_marker_type_t)marker_type);
    s.xell_marker_calls.fetch_add(1, std::memory_order_relaxed);
}

// ---- Part B: Intel XeSS-FG / MFG ----

int vk_xefg_cfg_mult(void) {
    const char *f = cfg_value("MKW_FRAMEGEN");
    if (!f || !std::strcmp(f, "off")) return 1;
    if (!std::strcmp(f, "auto")) return 2;
    int m = std::atoi(f);
    return m >= 2 ? (m > 4 ? 4 : m) : 2;
}

int vk_xefg_wanted(void) {
    if (S().xefg_perm_fail.load(std::memory_order_acquire)) return 0;
    const char *t = cfg_value("MKW_FRAMEGEN_TYPE");
    const char *f = cfg_value("MKW_FRAMEGEN");
    if (!t || std::strcmp(t, "xess") != 0 || !f || !std::strcmp(f, "off")) return 0;
    VkCtx *c = vk_ctx();
    if (c && (!c->has_ext_mem_win32 || !c->has_ext_sem_win32)) return 0;
    return 1;
}

int vk_xefg_available(void) {
    probe_dlls_once();
    XefgState &s = S();
    if (s.xefg_perm_fail.load(std::memory_order_acquire)) return 0;
    VkCtx *c = vk_ctx();
    if (c && (!c->has_ext_mem_win32 || !c->has_ext_sem_win32)) return 0;
    return (s.dll_xefg_present.load(std::memory_order_relaxed) &&
            s.dll_xell_present.load(std::memory_order_relaxed))
               ? 1
               : 0;
}

int vk_xefg_active(void) { return S().active.load(std::memory_order_acquire) != 0 ? 1 : 0; }
int vk_xefg_active_multiplier(void) { return S().active_mult.load(std::memory_order_acquire); }
uint32_t vk_xefg_max_interpolations(void) { return S().max_interp; }
const char *vk_xefg_version_str(void) { return S().xefg_ver[0] ? S().xefg_ver : ""; }
uint64_t vk_xefg_generated_frames(void) { return S().gen_frames.load(std::memory_order_relaxed); }
VkFormat vk_xefg_format(void) { return VK_FORMAT_B8G8R8A8_UNORM; }

int vk_xefg_ensure(const VkCtx *c, void *hwnd_ptr, uint32_t w, uint32_t h, int mult, int vsync_fifo) {
    (void)vsync_fifo;
    XefgState &s = S();
    if (s.xefg_perm_fail.load(std::memory_order_acquire)) return 0;
    if (!c || !c->device || !hwnd_ptr || !w || !h) return 0;
    if (!c->has_ext_mem_win32 || !c->has_ext_sem_win32) {
        if (!s.xefg_perm_fail.exchange(1, std::memory_order_acq_rel)) {
            rt_log("xefg: disabled (missing VK_KHR_external_memory_win32=%d / VK_KHR_external_semaphore_win32=%d); "
                   "falling back to standard Vulkan swapchain",
                   c->has_ext_mem_win32, c->has_ext_sem_win32);
        }
        return 0;
    }

    HWND hwnd = reinterpret_cast<HWND>(hwnd_ptr);
    std::lock_guard<std::mutex> lk(s.mu);

    if (s.sc3 && s.xefg_ctx && s.hwnd == hwnd && s.width == w && s.height == h) {
        uint32_t want_interp = (mult > 1) ? (uint32_t)(mult - 1) : 1u;
        if (s.max_interp && want_interp > s.max_interp) want_interp = s.max_interp;
        if (want_interp != s.cur_interp && s.fn_fg_set_num_interp) {
            xefg_swapchain_result_t sr = s.fn_fg_set_num_interp(s.xefg_ctx, want_interp);
            rt_log("xefg: xefgSwapChainSetNumInterpolatedFrames(%u) -> %d (%s)",
                   want_interp, (int)sr, xefg_err_str(sr));
            if (sr == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
                s.cur_interp = want_interp;
                s.active_mult.store((int)(want_interp + 1), std::memory_order_release);
            }
        }
        return 1;
    }

    destroy_swapchain_locked(s, c);

    if (!load_xefg_dll_locked(s) || !ensure_d3d12_locked(s, c) || !ensure_mv_pipeline_locked(s, c)) {
        s.xefg_perm_fail.store(1, std::memory_order_release);
        rt_log("xefg: falling back cleanly to standard Vulkan swapchain");
        return 0;
    }
    if (!ensure_xell_ctx_locked(s, c)) {
        s.xefg_perm_fail.store(1, std::memory_order_release);
        rt_log("xefg: XeLL context unavailable (required for XeSS-FG); falling back to standard Vulkan swapchain");
        return 0;
    }
    if (s.xell_mode_en != 1) {
        xell_sleep_params_t sp{};
        sp.minimumIntervalUs = s.xell_mode_us;
        sp.bLowLatencyMode = 1u;
        sp.bLowLatencyBoost = 0u;
        xell_result_t xr = s.fn_xell_set_mode(s.xell_ctx, &sp);
        rt_log("xell: auto-engaged for XeSS-FG (minInterval=%u us, xellSetSleepMode=%d %s)",
               (unsigned)s.xell_mode_us, (int)xr, xell_err_str(xr));
        if (xr == XELL_RESULT_SUCCESS) {
            s.xell_mode_en = 1;
            s.xell_active.store(1, std::memory_order_release);
        }
    }

    xefg_swapchain_result_t r = s.fn_fg_create(s.dev, &s.xefg_ctx);
    rt_log("xefg: xefgSwapChainD3D12CreateContext -> %d (%s) on '%s'", (int)r, xefg_err_str(r), s.adapter_name);
    if (r != XEFG_SWAPCHAIN_RESULT_SUCCESS || !s.xefg_ctx) {
        s.xefg_ctx = nullptr;
        s.xefg_perm_fail.store(1, std::memory_order_release);
        rt_log("xefg: unsupported on this GPU/driver (code=%d %s); falling back to standard Vulkan swapchain",
               (int)r, xefg_err_str(r));
        return 0;
    }
    if (s.fn_fg_log) s.fn_fg_log(s.xefg_ctx, XEFG_SWAPCHAIN_LOGGING_LEVEL_WARNING, &on_xefg_log, nullptr);

    xefg_swapchain_properties_t props{};
    xefg_swapchain_result_t pr = s.fn_fg_props(s.xefg_ctx, &props);
    s.max_interp = (pr == XEFG_SWAPCHAIN_RESULT_SUCCESS && props.maxSupportedInterpolations >= 1)
                       ? props.maxSupportedInterpolations
                       : 1u;
    rt_log("xefg: xefgSwapChainGetProperties -> %d (%s), maxSupportedInterpolations=%u (up to %ux)",
           (int)pr, xefg_err_str(pr), s.max_interp, s.max_interp + 1);

    r = s.fn_fg_set_xell(s.xefg_ctx, s.xell_ctx);
    rt_log("xefg: xefgSwapChainSetLatencyReduction -> %d (%s)", (int)r, xefg_err_str(r));
    if (r != XEFG_SWAPCHAIN_RESULT_SUCCESS) {
        destroy_swapchain_locked(s, c);
        s.xefg_perm_fail.store(1, std::memory_order_release);
        rt_log("xefg: latency reduction binding failed (code=%d %s); falling back to standard Vulkan swapchain",
               (int)r, xefg_err_str(r));
        return 0;
    }

    s.factory2->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    DXGI_SWAP_CHAIN_DESC1 sc_desc{};
    sc_desc.Width = w;
    sc_desc.Height = h;
    sc_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sc_desc.Stereo = FALSE;
    sc_desc.SampleDesc.Count = 1;
    sc_desc.SampleDesc.Quality = 0;
    sc_desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sc_desc.BufferCount = 3;
    sc_desc.Scaling = DXGI_SCALING_STRETCH;
    sc_desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sc_desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    sc_desc.Flags = s.allow_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

    xefg_swapchain_d3d12_init_params_t ip{};
    ip.pApplicationSwapChain = nullptr;
    ip.initFlags = XEFG_SWAPCHAIN_INIT_FLAG_INVERTED_DEPTH;
    ip.maxInterpolatedFrames = s.max_interp;
    ip.creationNodeMask = 1;
    ip.visibleNodeMask = 1;
    ip.uiMode = XEFG_SWAPCHAIN_UI_MODE_NONE;

    r = s.fn_fg_init_desc(s.xefg_ctx, hwnd, &sc_desc, nullptr, s.queue, s.factory2, &ip);
    rt_log("xefg: xefgSwapChainD3D12InitFromSwapChainDesc(%ux%u, maxInterp=%u) -> %d (%s)",
           w, h, ip.maxInterpolatedFrames, (int)r, xefg_err_str(r));
    if (r != XEFG_SWAPCHAIN_RESULT_SUCCESS && r != XEFG_SWAPCHAIN_RESULT_WARNING_OLD_DRIVER) {
        destroy_swapchain_locked(s, c);
        if (r == XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED_DEVICE ||
            r == XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED_DRIVER ||
            r == XEFG_SWAPCHAIN_RESULT_ERROR_UNSUPPORTED ||
            r == XEFG_SWAPCHAIN_RESULT_ERROR_LATENCY_REDUCTION_UNSUPPORTED) {
            s.xefg_perm_fail.store(1, std::memory_order_release);
        }
        rt_log("xefg: swapchain init failed (code=%d %s); falling back cleanly to standard Vulkan swapchain",
               (int)r, xefg_err_str(r));
        return 0;
    }

    r = s.fn_fg_get_sc(s.xefg_ctx, kIID_IDXGISwapChain3, reinterpret_cast<void **>(&s.sc3));
    if (r != XEFG_SWAPCHAIN_RESULT_SUCCESS || !s.sc3) {
        rt_log("xefg: xefgSwapChainD3D12GetSwapChainPtr -> %d (%s)", (int)r, xefg_err_str(r));
        destroy_swapchain_locked(s, c);
        s.xefg_perm_fail.store(1, std::memory_order_release);
        return 0;
    }

    if (s.fn_fg_set_ui_state)
        s.fn_fg_set_ui_state(s.xefg_ctx, XEFG_SWAPCHAIN_UI_COMPOSITION_STATE_DISABLED);

    uint32_t want_interp = (mult > 1) ? (uint32_t)(mult - 1) : 1u;
    if (want_interp > s.max_interp) {
        rt_log("xefg: requested %dx clamped to maxSupportedInterpolations=%u (%ux)",
               mult, s.max_interp, s.max_interp + 1);
        want_interp = s.max_interp;
    }
    if (s.fn_fg_set_num_interp) {
        xefg_swapchain_result_t nr = s.fn_fg_set_num_interp(s.xefg_ctx, want_interp);
        rt_log("xefg: xefgSwapChainSetNumInterpolatedFrames(%u) -> %d (%s)",
               want_interp, (int)nr, xefg_err_str(nr));
    }
    xefg_swapchain_result_t er = s.fn_fg_set_enabled(s.xefg_ctx, 1u);
    rt_log("xefg: xefgSwapChainSetEnabled(1) -> %d (%s)", (int)er, xefg_err_str(er));

    if (!create_shared_fences_locked(s, c) || !ensure_hist_locked(s, c, w, h)) {
        destroy_swapchain_locked(s, c);
        s.xefg_perm_fail.store(1, std::memory_order_release);
        return 0;
    }

    for (uint32_t i = 0; i < kSlots; i++) {
        HRESULT hr = s.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, kIID_ID3D12CommandAllocator,
                                                   reinterpret_cast<void **>(&s.cmd_alloc[i]));
        if (FAILED(hr) || !s.cmd_alloc[i]) {
            destroy_swapchain_locked(s, c);
            return 0;
        }
        hr = s.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s.cmd_alloc[i], nullptr,
                                      kIID_ID3D12GraphicsCommandList, reinterpret_cast<void **>(&s.cmd_list[i]));
        if (FAILED(hr) || !s.cmd_list[i]) {
            destroy_swapchain_locked(s, c);
            return 0;
        }
        s.cmd_list[i]->Close();

        if (!create_shared_tex_locked(
                s, c, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                VK_FORMAT_B8G8R8A8_UNORM,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                s.color[i]) ||
            !create_shared_tex_locked(
                s, c, w, h, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VK_FORMAT_R16G16_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                s.mv[i]) ||
            !create_shared_tex_locked(
                s, c, w, h, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                VK_FORMAT_R32_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                s.depth[i])) {
            destroy_swapchain_locked(s, c);
            s.xefg_perm_fail.store(1, std::memory_order_release);
            return 0;
        }
        s.depth_cleared[i] = 0;
        s.mv_scale_x[i] = 1.0f;
        s.mv_scale_y[i] = 1.0f;
        s.slot_d3d_done[i] = 0;
    }

    s.hwnd = hwnd;
    s.width = w;
    s.height = h;
    s.cur_interp = want_interp;
    s.last_pid = 0;
    s.emv_logged = false;
    s.active_mult.store((int)(want_interp + 1), std::memory_order_release);
    s.active.store(1, std::memory_order_release);

    rt_log("xefg: Intel XeSS-FG v%s Vulkan->DX12 bridge ACTIVE (%ux%u, %ux = %u interp / max %u, tearing=%d)",
           s.xefg_ver, w, h, want_interp + 1, want_interp, s.max_interp, s.allow_tearing ? 1 : 0);
    return 1;
}

void vk_xefg_set_mult(int mult) {
    XefgState &s = S();
    if (!s.active.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.xefg_ctx || !s.fn_fg_set_num_interp) return;
    uint32_t want = (mult > 1) ? (uint32_t)(mult - 1) : 1u;
    if (s.max_interp && want > s.max_interp) want = s.max_interp;
    if (want == s.cur_interp) return;
    xefg_swapchain_result_t r = s.fn_fg_set_num_interp(s.xefg_ctx, want);
    rt_log("xefg: live multiplier update -> %ux (interp=%u, rc=%d %s)", want + 1, want, (int)r, xefg_err_str(r));
    if (r == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
        s.cur_interp = want;
        s.active_mult.store((int)(want + 1), std::memory_order_release);
    }
}

int vk_xefg_begin_frame(const VkCtx *c, uint32_t *out_slot, VkImage *out_img, VkImageView *out_view,
                        VkSemaphore *out_wait_sem, uint64_t *out_wait_val,
                        VkSemaphore *out_sig_sem, uint64_t *out_sig_val, int *out_was_released) {
    (void)c;
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.active.load(std::memory_order_acquire) || !s.vk_to_d3d_sem || !s.d3d_to_vk_sem) return 0;

    uint32_t slot = s.next_slot % kSlots;
    s.next_slot++;
    uint64_t sig_val = ++s.vk_to_d3d_seq;

    if (out_slot) *out_slot = slot;
    if (out_img) *out_img = s.color[slot].vk_img;
    if (out_view) *out_view = s.color[slot].vk_view;
    if (out_wait_sem) *out_wait_sem = s.d3d_to_vk_sem;
    if (out_wait_val) *out_wait_val = s.slot_d3d_done[slot];
    if (out_sig_sem) *out_sig_sem = s.vk_to_d3d_sem;
    if (out_sig_val) *out_sig_val = sig_val;
    if (out_was_released) *out_was_released = s.color[slot].released;
    return 1;
}

void vk_xefg_record_mv(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write,
                       uint32_t slot, uint32_t w, uint32_t h, uint64_t frame, int *out_reset) {
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.active.load(std::memory_order_acquire) || slot >= kSlots || w != s.width || h != s.height) {
        if (out_reset) *out_reset = 1;
        return;
    }

    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    const VkPipelineStageFlags2 XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    if (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        vk_img_barrier(cb, dst, dst_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst_stage, dst_write, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    } else if (dst_write) {
        vk_img_barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst_stage, dst_write, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    }

    // Tier 1 Native Engine Motion Vectors + Real Reverse-Z Depth (vk_engine_mv.c).
    VkEngineMvFrame emv{};
    if (frame > 0 && vk_engine_mv_prepare(cb, frame, 0, &emv) && emv.w >= 32 && emv.h >= 32) {
        vk_img_barrier(cb, emv.depth_r32, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       ALL, RW, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
        vk_img_barrier(cb, s.depth[slot].vk_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       ALL, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       s.depth[slot].released ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED,
                       s.depth[slot].released ? c->gfx_family : VK_QUEUE_FAMILY_IGNORED);
        VkImageBlit dbl{};
        dbl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        dbl.srcOffsets[1] = {(int32_t)emv.w, (int32_t)emv.h, 1};
        dbl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        dbl.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
        vkCmdBlitImage(cb, emv.depth_r32, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       s.depth[slot].vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dbl, VK_FILTER_NEAREST);
        vk_img_barrier(cb, emv.depth_r32, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
        vk_img_barrier(cb, s.depth[slot].vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                       XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                       c->gfx_family, VK_QUEUE_FAMILY_EXTERNAL);
        s.depth[slot].released = 1;
        s.depth_cleared[slot] = 0;

        vk_img_barrier(cb, emv.mv, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       ALL, RW, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
        vk_img_barrier(cb, s.mv[slot].vk_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       ALL, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       s.mv[slot].released ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED,
                       s.mv[slot].released ? c->gfx_family : VK_QUEUE_FAMILY_IGNORED);
        VkImageBlit mbl{};
        mbl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        mbl.srcOffsets[1] = {(int32_t)emv.w, (int32_t)emv.h, 1};
        mbl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        mbl.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
        VkFilter mf = (emv.w == w && emv.h == h) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        vkCmdBlitImage(cb, emv.mv, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       s.mv[slot].vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &mbl, mf);
        vk_img_barrier(cb, emv.mv, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                       XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
        vk_img_barrier(cb, s.mv[slot].vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                       XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                       c->gfx_family, VK_QUEUE_FAMILY_EXTERNAL);
        s.mv[slot].released = 1;

        s.mv_scale_x[slot] = (float)w / (float)emv.w;
        s.mv_scale_y[slot] = (float)h / (float)emv.h;
        if (!s.emv_logged) {
            s.emv_logged = true;
            rt_log("xefg: Tier 1 Native Engine MVs + Real Depth active (%ux%u -> %ux%u, mvs=(%.2f,%.2f))",
                   emv.w, emv.h, w, h, s.mv_scale_x[slot], s.mv_scale_y[slot]);
        }
        if (out_reset) *out_reset = emv.reset;
        return;
    }

    if (!s.mv_pipe_ok) {
        if (out_reset) *out_reset = 1;
        return;
    }

    if (!s.depth_cleared[slot] && s.depth[slot].vk_img) {
        vk_img_barrier(cb, s.depth[slot].vk_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       ALL, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       s.depth[slot].released ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED,
                       s.depth[slot].released ? c->gfx_family : VK_QUEUE_FAMILY_IGNORED);
        VkClearColorValue cv{};
        cv.float32[0] = 0.5f;
        VkImageSubresourceRange sr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, s.depth[slot].vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &sr);
        vk_img_barrier(cb, s.depth[slot].vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                       XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                       c->gfx_family, VK_QUEUE_FAMILY_EXTERNAL);
        s.depth_cleared[slot] = 1;
        s.depth[slot].released = 1;
    }
    s.mv_scale_x[slot] = 1.0f;
    s.mv_scale_y[slot] = 1.0f;

    int cur = (int)(s.hist_count & 1u);
    int prev = cur ^ 1;
    int reset = (s.hist_count == 0) ? 1 : 0;

    vk_img_barrier(cb, s.hist[cur], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit bl{};
    bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bl.srcOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bl.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    vkCmdBlitImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   s.hist[cur], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);
    vk_img_barrier(cb, s.hist[cur], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                   XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    vk_img_barrier(cb, s.mv[slot].vk_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                   ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   s.mv[slot].released ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED,
                   s.mv[slot].released ? c->gfx_family : VK_QUEUE_FAMILY_IGNORED);

    VkDescriptorImageInfo pi = {s.mv_sampler, reset ? s.hist_view[cur] : s.hist_view[prev],
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ci = {s.mv_sampler, s.hist_view[cur], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo mi = {VK_NULL_HANDLE, s.mv[slot].vk_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {};
    wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[0].dstBinding = 0;
    wr[0].descriptorCount = 1;
    wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wr[0].pImageInfo = &pi;
    wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[1].dstBinding = 1;
    wr[1].descriptorCount = 1;
    wr[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wr[1].pImageInfo = &ci;
    wr[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[2].dstBinding = 2;
    wr[2].descriptorCount = 1;
    wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    wr[2].pImageInfo = &mi;

    struct {
        uint32_t w, h, reset;
        float flow_scale;
    } pc = {w, h, (uint32_t)reset, 1.0f};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.mv_pipe);
    s.vk_push_desc(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.mv_layout, 0, 3, wr);
    vkCmdPushConstants(cb, s.mv_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 15u) / 16u, (h + 15u) / 16u, 1);

    vk_img_barrier(cb, s.mv[slot].vk_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                   CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0,
                   c->gfx_family, VK_QUEUE_FAMILY_EXTERNAL);
    s.mv[slot].released = 1;
    s.hist_count++;
    if (out_reset) *out_reset = reset;
}

void vk_xefg_record_release(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write, uint32_t slot) {
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.active.load(std::memory_order_acquire) || slot >= kSlots) return;
    vk_img_barrier(cb, dst, dst_layout, VK_IMAGE_LAYOUT_GENERAL,
                   dst_stage, dst_write, VK_PIPELINE_STAGE_2_NONE, 0,
                   c->gfx_family, VK_QUEUE_FAMILY_EXTERNAL);
    s.color[slot].released = 1;
}

int vk_xefg_present(const VkCtx *c, uint32_t slot, uint64_t vk_sig_val, uint32_t frame_id,
                    float dt_ms, int reset, int vsync_fifo) {
    (void)c;
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.active.load(std::memory_order_acquire) || !s.sc3 || !s.xefg_ctx || slot >= kSlots) return 0;

    if (s.slot_d3d_done[slot]) d3d_wait_value_locked(s, s.slot_d3d_done[slot]);

    UINT bb_idx = s.sc3->GetCurrentBackBufferIndex();
    ID3D12Resource *bb = nullptr;
    HRESULT hr = s.sc3->GetBuffer(bb_idx, kIID_ID3D12Resource, reinterpret_cast<void **>(&bb));
    if (FAILED(hr) || !bb) {
        rt_log("xefg: IDXGISwapChain3::GetBuffer(%u) failed (hr=0x%08lx)", bb_idx, (unsigned long)hr);
        return 0;
    }

    ID3D12CommandAllocator *ca = s.cmd_alloc[slot];
    ID3D12GraphicsCommandList *cl = s.cmd_list[slot];
    ca->Reset();
    cl->Reset(ca, nullptr);

    D3D12_RESOURCE_BARRIER pre[2] = {};
    pre[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre[0].Transition.pResource = bb;
    pre[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    pre[0].Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    pre[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    pre[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre[1].Transition.pResource = s.color[slot].d3d;
    pre[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    pre[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    pre[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cl->ResourceBarrier(2, pre);

    cl->CopyResource(bb, s.color[slot].d3d);

    D3D12_RESOURCE_BARRIER post[2] = {};
    post[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    post[0].Transition.pResource = bb;
    post[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    post[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    post[0].Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    post[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    post[1].Transition.pResource = s.color[slot].d3d;
    post[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    post[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    post[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    cl->ResourceBarrier(2, post);
    cl->Close();

    s.queue->Wait(s.vk_to_d3d_fence, vk_sig_val);
    ID3D12CommandList *lists[1] = {cl};
    s.queue->ExecuteCommandLists(1, lists);

    uint32_t pid = frame_id ? frame_id : (uint32_t)(s.presents + 1);
    if (pid <= s.last_pid) pid = s.last_pid + 1;
    s.last_pid = pid;

    xefg_swapchain_d3d12_resource_data_t rd_depth{};
    rd_depth.type = XEFG_SWAPCHAIN_RES_DEPTH;
    rd_depth.validity = XEFG_SWAPCHAIN_RV_UNTIL_NEXT_PRESENT;
    rd_depth.resourceBase = {0, 0};
    rd_depth.resourceSize = {s.width, s.height};
    rd_depth.pResource = s.depth[slot].d3d;
    rd_depth.incomingState = D3D12_RESOURCE_STATE_COMMON;

    xefg_swapchain_d3d12_resource_data_t rd_mv{};
    rd_mv.type = XEFG_SWAPCHAIN_RES_MOTION_VECTOR;
    rd_mv.validity = XEFG_SWAPCHAIN_RV_UNTIL_NEXT_PRESENT;
    rd_mv.resourceBase = {0, 0};
    rd_mv.resourceSize = {s.width, s.height};
    rd_mv.pResource = s.mv[slot].d3d;
    rd_mv.incomingState = D3D12_RESOURCE_STATE_COMMON;

    xefg_swapchain_result_t tr_d = s.fn_fg_tag_res(s.xefg_ctx, nullptr, pid, &rd_depth);
    xefg_swapchain_result_t tr_m = s.fn_fg_tag_res(s.xefg_ctx, nullptr, pid, &rd_mv);

    xefg_swapchain_frame_constant_data_t fc{};
    fc.viewMatrix[0] = fc.viewMatrix[5] = fc.viewMatrix[10] = fc.viewMatrix[15] = 1.0f;
    fc.projectionMatrix[0] = fc.projectionMatrix[5] = fc.projectionMatrix[10] = fc.projectionMatrix[15] = 1.0f;
    fc.jitterOffsetX = 0.0f;
    fc.jitterOffsetY = 0.0f;
    fc.motionVectorScaleX = s.mv_scale_x[slot] > 0.0f ? s.mv_scale_x[slot] : 1.0f;
    fc.motionVectorScaleY = s.mv_scale_y[slot] > 0.0f ? s.mv_scale_y[slot] : 1.0f;
    fc.resetHistory = reset ? 1u : 0u;
    fc.frameRenderTime = (dt_ms >= 0.5f && dt_ms <= 250.0f) ? dt_ms : 16.67f;
    xefg_swapchain_result_t tr_c = s.fn_fg_tag_const(s.xefg_ctx, pid, &fc);
    xefg_swapchain_result_t tr_p = s.fn_fg_set_pid(s.xefg_ctx, pid);

    if (s.presents < 3 && (tr_d != XEFG_SWAPCHAIN_RESULT_SUCCESS || tr_m != XEFG_SWAPCHAIN_RESULT_SUCCESS ||
                           tr_c != XEFG_SWAPCHAIN_RESULT_SUCCESS || tr_p != XEFG_SWAPCHAIN_RESULT_SUCCESS)) {
        rt_log("xefg: tag rc (depth=%d %s, mv=%d %s, const=%d %s, pid=%d %s)",
               (int)tr_d, xefg_err_str(tr_d), (int)tr_m, xefg_err_str(tr_m),
               (int)tr_c, xefg_err_str(tr_c), (int)tr_p, xefg_err_str(tr_p));
    }

    vk_xell_marker(pid, XELL_PRESENT_START);
    UINT sync_interval = vsync_fifo ? 1u : 0u;
    UINT pflags = (!vsync_fifo && s.allow_tearing) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    hr = s.sc3->Present(sync_interval, pflags);
    vk_xell_marker(pid, XELL_PRESENT_END);

    xefg_swapchain_present_status_t st{};
    xefg_swapchain_result_t sr = s.fn_fg_last_status(s.xefg_ctx, &st);
    s.presents++;
    if (sr == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
        if (st.framesPresented > 1)
            s.gen_frames.fetch_add(st.framesPresented - 1, std::memory_order_relaxed);
        if (s.presents <= 5 || (s.presents % 300) == 0) {
            rt_log("xefg: present #%llu (pid=%u, hr=0x%08lx): framesPresented=%u, frameGenResult=%d (%s), enabled=%u, totalGen=%llu",
                   (unsigned long long)s.presents, pid, (unsigned long)hr,
                   st.framesPresented, (int)st.frameGenResult, xefg_err_str(st.frameGenResult),
                   st.isFrameGenEnabled, (unsigned long long)s.gen_frames.load(std::memory_order_relaxed));
        }
    } else if (s.presents <= 5) {
        rt_log("xefg: xefgSwapChainGetLastPresentStatus -> %d (%s), Present hr=0x%08lx",
               (int)sr, xefg_err_str(sr), (unsigned long)hr);
    }

    uint64_t done_val = ++s.d3d_to_vk_seq;
    s.queue->Signal(s.d3d_to_vk_fence, done_val);
    s.slot_d3d_done[slot] = done_val;

    bb->Release();
    return SUCCEEDED(hr) ? 1 : 0;
}

void vk_xefg_destroy_swapchain(const VkCtx *c) {
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    destroy_swapchain_locked(s, c);
}

void vk_xefg_shutdown(const VkCtx *c) {
    XefgState &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    destroy_swapchain_locked(s, c);

    if (c && c->device) {
        if (s.mv_pipe) { vkDestroyPipeline(c->device, s.mv_pipe, nullptr); s.mv_pipe = VK_NULL_HANDLE; }
        if (s.mv_layout) { vkDestroyPipelineLayout(c->device, s.mv_layout, nullptr); s.mv_layout = VK_NULL_HANDLE; }
        if (s.mv_dsl) { vkDestroyDescriptorSetLayout(c->device, s.mv_dsl, nullptr); s.mv_dsl = VK_NULL_HANDLE; }
        if (s.mv_sampler) { vkDestroySampler(c->device, s.mv_sampler, nullptr); s.mv_sampler = VK_NULL_HANDLE; }
    }
    s.mv_pipe_tried = false;
    s.mv_pipe_ok = false;

    s.xell_active.store(0, std::memory_order_release);
    s.xell_slept_fid.store(0, std::memory_order_release);
    if (s.presents > 0) {
        rt_log("xefg: shutdown summary (presents=%llu, totalGen=%llu)",
               (unsigned long long)s.presents, (unsigned long long)s.gen_frames.load(std::memory_order_relaxed));
    }
    if (s.xell_sleep_calls.load(std::memory_order_relaxed) > 0) {
        rt_log("xell: shutdown summary (calls=%llu, ok=%llu, err=%llu, markers=%llu)",
               (unsigned long long)s.xell_sleep_calls.load(std::memory_order_relaxed),
               (unsigned long long)s.xell_sleep_ok.load(std::memory_order_relaxed),
               (unsigned long long)s.xell_sleep_err.load(std::memory_order_relaxed),
               (unsigned long long)s.xell_marker_calls.load(std::memory_order_relaxed));
    }
    {
        std::unique_lock<std::shared_mutex> xlk(s.xell_mu);
        if (s.xell_ctx && s.fn_xell_destroy) {
            s.fn_xell_destroy(s.xell_ctx);
            s.xell_ctx = nullptr;
        }
    }
    s.xell_ctx_tried = false;
    s.xell_mode_en = -1;

    if (s.queue) { s.queue->Release(); s.queue = nullptr; }
    if (s.dev) { s.dev->Release(); s.dev = nullptr; }
    if (s.adapter) { s.adapter->Release(); s.adapter = nullptr; }
    if (s.factory2) { s.factory2->Release(); s.factory2 = nullptr; }
    if (s.factory4) { s.factory4->Release(); s.factory4 = nullptr; }
    s.d3d_tried = false;
    s.d3d_ok = false;
}

}  // extern "C"

#else  // Non-Windows: clean no-op stubs

extern "C" {
int vk_xell_available(void) { return 0; }
int vk_xell_active(void) { return 0; }
const char *vk_xell_version_str(void) { return ""; }
void vk_xell_update(const VkCtx *c, int enable, uint32_t min_interval_us) {
    (void)c; (void)enable; (void)min_interval_us;
}
void vk_xell_sleep(uint32_t frame_id) { (void)frame_id; }
void vk_xell_marker(uint32_t frame_id, int marker_type) { (void)frame_id; (void)marker_type; }

int vk_xefg_cfg_mult(void) { return 1; }
int vk_xefg_wanted(void) { return 0; }
int vk_xefg_available(void) { return 0; }
int vk_xefg_active(void) { return 0; }
int vk_xefg_active_multiplier(void) { return 1; }
uint32_t vk_xefg_max_interpolations(void) { return 0; }
const char *vk_xefg_version_str(void) { return ""; }
uint64_t vk_xefg_generated_frames(void) { return 0; }
VkFormat vk_xefg_format(void) { return VK_FORMAT_B8G8R8A8_UNORM; }
int vk_xefg_ensure(const VkCtx *c, void *hwnd, uint32_t w, uint32_t h, int mult, int vsync_fifo) {
    (void)c; (void)hwnd; (void)w; (void)h; (void)mult; (void)vsync_fifo;
    return 0;
}
void vk_xefg_set_mult(int mult) { (void)mult; }
int vk_xefg_begin_frame(const VkCtx *c, uint32_t *out_slot, VkImage *out_img, VkImageView *out_view,
                        VkSemaphore *out_wait_sem, uint64_t *out_wait_val,
                        VkSemaphore *out_sig_sem, uint64_t *out_sig_val, int *out_was_released) {
    (void)c; (void)out_slot; (void)out_img; (void)out_view;
    (void)out_wait_sem; (void)out_wait_val; (void)out_sig_sem; (void)out_sig_val; (void)out_was_released;
    return 0;
}
void vk_xefg_record_mv(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write,
                       uint32_t slot, uint32_t w, uint32_t h, uint64_t frame, int *out_reset) {
    (void)cb; (void)c; (void)dst; (void)dst_layout; (void)dst_stage; (void)dst_write;
    (void)slot; (void)w; (void)h; (void)frame; (void)out_reset;
}
void vk_xefg_record_release(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write, uint32_t slot) {
    (void)cb; (void)c; (void)dst; (void)dst_layout; (void)dst_stage; (void)dst_write; (void)slot;
}
int vk_xefg_present(const VkCtx *c, uint32_t slot, uint64_t vk_sig_val, uint32_t frame_id,
                    float dt_ms, int reset, int vsync_fifo) {
    (void)c; (void)slot; (void)vk_sig_val; (void)frame_id; (void)dt_ms; (void)reset; (void)vsync_fifo;
    return 0;
}
void vk_xefg_destroy_swapchain(const VkCtx *c) { (void)c; }
void vk_xefg_shutdown(const VkCtx *c) { (void)c; }
}

#endif
