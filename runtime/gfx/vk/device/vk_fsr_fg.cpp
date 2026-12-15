// SteelTemple AMD Native Vulkan FSR Frame Generation (FidelityFX SDK 2.4.0: FSR 4.0.2 ML FG / FSR 3.1.x FG)
// for MKW-THWOMP.
#include "vk_fsr_fg.h"

#include <cstring>

extern "C" {
#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "vk_engine_mv.h"
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "api/include/ffx_api.h"
#include "api/include/ffx_api_types.h"
#include "api/include/vk/ffx_api_vk.h"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#include "framegeneration/include/ffx_framegeneration.h"
#pragma clang diagnostic pop
#include "framegeneration/include/vk/ffx_api_framegeneration_vk.h"
#include "temporal_mv_spv.h"

namespace {

struct FsrFgState {
    std::mutex mu;
    bool tried = false;
    bool ok = false;
    bool failed = false;

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;

    HMODULE fg_dll = nullptr;
    HMODULE loader_dll = nullptr;
    PfnFfxCreateContext fn_create = nullptr;
    PfnFfxDestroyContext fn_destroy = nullptr;
    PfnFfxConfigure fn_configure = nullptr;
    PfnFfxQuery fn_query = nullptr;
    PfnFfxDispatch fn_dispatch = nullptr;

    uint64_t fg4_id = 0;
    uint64_t fg3_id = 0;
    char fg4_ver[32] = {};
    char fg3_ver[32] = {};
    char active_ver[48] = {};

    ffxContext sc_ctx = nullptr;
    ffxContext fg_ctx = nullptr;
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    uint32_t sc_w = 0, sc_h = 0;
    VkFormat sc_fmt = VK_FORMAT_UNDEFINED;
    bool fg_ctx_inv_z = true;
    std::atomic<bool> active{false};

    PFN_vkCreateSwapchainFFXAPI fn_create_sc = nullptr;
    PFN_vkDestroySwapchainFFXAPI fn_destroy_sc = nullptr;
    PFN_vkGetSwapchainImagesKHR fn_get_imgs = nullptr;
    PFN_vkAcquireNextImageKHR fn_acquire = nullptr;
    PFN_vkQueuePresentKHR fn_present = nullptr;
    PFN_getLastPresentCountFFXAPI fn_last_present_count = nullptr;

    VkQueue game_queue = VK_NULL_HANDLE;

    // Present-stage GPU optical-flow MV + D32F depth proxy pipeline (Tier 3 fallback for 2D menus / cutscenes)
    bool mv_tried = false;
    bool mv_ok = false;
    PFN_vkCmdPushDescriptorSetKHR push_desc = nullptr;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;

    VkImage hist[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation hist_alloc[2] = {nullptr, nullptr};
    VkImageView hist_view[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImage mv = VK_NULL_HANDLE;
    VmaAllocation mv_alloc = nullptr;
    VkImageView mv_view = VK_NULL_HANDLE;
    VkImage depth = VK_NULL_HANDLE;
    VmaAllocation depth_alloc = nullptr;
    VkImageView depth_view = VK_NULL_HANDLE;
    uint32_t res_w = 0, res_h = 0;
    bool depth_init = false;
    uint64_t hist_count = 0;

    // Pre-HUD HUDLessColor image (same size/format as swapchain)
    VkImage hudless = VK_NULL_HANDLE;
    VmaAllocation hudless_alloc = nullptr;
    uint32_t hudless_w = 0, hudless_h = 0;
    VkFormat hudless_fmt = VK_FORMAT_UNDEFINED;

    bool was_menu_open = false;
    bool last_used_emv = false;
    bool emv_mode_logged = false;

    uint64_t frame_id = 0;
    uint64_t prep_frames = 0;
    std::atomic<uint64_t> tier1_frames{0};
    std::atomic<uint64_t> tier3_frames{0};
    std::atomic<uint64_t> reset_frames{0};
    std::atomic<bool> last_reset{true};
    std::atomic<uint64_t> game_presents{0};
    std::atomic<uint64_t> dispatch_cb_count{0};
    std::atomic<int> dispatch_cb_errors{0};
    std::atomic<uint64_t> generated_frames{0};
    std::chrono::steady_clock::time_point last_prep_tp{};
};

FsrFgState &F() {
    static FsrFgState *s = new FsrFgState();
    return *s;
}

std::wstring utf8_to_wide(const char *s) {
    if (!s || !*s) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring out((size_t)(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), n);
    return out;
}

std::string wide_to_utf8(const wchar_t *w) {
    if (!w || !*w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out((size_t)(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), n, nullptr, nullptr);
    return out;
}

std::wstring exe_dir_wide() {
    wchar_t path[MAX_PATH * 2] = {};
    DWORD n = GetModuleFileNameW(nullptr, path, (DWORD)(sizeof path / sizeof path[0]));
    while (n && path[n - 1] != L'\\' && path[n - 1] != L'/') n--;
    if (n > 0) path[n - 1] = 0;
    return std::wstring(path);
}

bool file_exists_wide(const std::wstring &p) {
    DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::vector<std::wstring> candidate_dirs_wide() {
    std::vector<std::wstring> out;
    auto push_unique = [&](const std::wstring &d) {
        if (d.empty()) return;
        for (const auto &x : out)
            if (x == d) return;
        out.push_back(d);
    };
    if (const char *e = cfg_get("MKW_FSR_DIR"); e && *e) push_unique(utf8_to_wide(e));
    if (const char *e = std::getenv("MKW_FSR_DIR"); e && *e) push_unique(utf8_to_wide(e));
    const std::wstring ex = exe_dir_wide();
    if (!ex.empty()) {
        push_unique(ex);
        push_unique(ex + L"\\fsr4");
        push_unique(ex + L"\\bin");
    }
    return out;
}

void on_ffx_fg_message(uint32_t type, const wchar_t *msg) {
    std::string s = wide_to_utf8(msg);
    if (type == FFX_API_MESSAGE_TYPE_ERROR)
        rt_log("fsr_fg: AMD error: %s", s.c_str());
    else if (std::getenv("MKW_FSR_FG_DEBUG") || std::getenv("MKW_FSR_DEBUG"))
        rt_log("fsr_fg: AMD warn: %s", s.c_str());
}

VkResult fsr_fg_game_queue_submit(uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence) {
    VkQueue q = F().game_queue;
    if (!q) return VK_ERROR_INITIALIZATION_FAILED;
    vk_queue_lock();
    VkResult r = vkQueueSubmit(q, submitCount, pSubmits, fence);
    vk_queue_unlock();
    return r;
}

void query_fg_providers(FsrFgState &s, VkDeviceContext &dctx, std::string &listed_out) {
    listed_out.clear();
    s.fg4_id = 0;
    s.fg3_id = 0;
    s.fg4_ver[0] = 0;
    s.fg3_ver[0] = 0;

    ffxQueryDescGetVersions q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    q.device = &dctx;
    uint64_t count = 0;
    q.outputCount = &count;
    if (s.fn_query(nullptr, &q.header) != FFX_API_RETURN_OK || count == 0 || count > 256) return;

    std::vector<uint64_t> ids(count, 0);
    std::vector<const char *> names(count, nullptr);
    q.versionIds = ids.data();
    q.versionNames = names.data();
    if (s.fn_query(nullptr, &q.header) != FFX_API_RETURN_OK) return;

    unsigned best4[3] = {0, 0, 0};
    unsigned best3[3] = {0, 0, 0};
    for (uint64_t i = 0; i < count; i++) {
        const char *name = names[i] ? names[i] : "";
        if (!listed_out.empty()) listed_out += ", ";
        listed_out += name;
        unsigned v[3] = {0, 0, 0};
        std::sscanf(name, "%u.%u.%u", &v[0], &v[1], &v[2]);
        if (v[0] == 4) {
            if (!s.fg4_id || v[1] > best4[1] || (v[1] == best4[1] && v[2] > best4[2])) {
                std::memcpy(best4, v, sizeof best4);
                s.fg4_id = ids[i];
                std::snprintf(s.fg4_ver, sizeof s.fg4_ver, "%u.%u.%u", v[0], v[1], v[2]);
            }
        } else if (v[0] == 3) {
            if (!s.fg3_id || v[1] > best3[1] || (v[1] == best3[1] && v[2] > best3[2])) {
                std::memcpy(best3, v, sizeof best3);
                s.fg3_id = ids[i];
                std::snprintf(s.fg3_ver, sizeof s.fg3_ver, "%u.%u.%u", v[0], v[1], v[2]);
            }
        }
    }
}

bool load_locked(FsrFgState &s, VkPhysicalDevice phys, VkDevice dev) {
    if (s.tried) return s.ok;
    if (!phys || !dev) return false;
    s.tried = true;
    s.phys = phys;
    s.dev = dev;

    const std::vector<std::wstring> dirs = candidate_dirs_wide();
    std::wstring fg_path, loader_path;
    std::string searched;
    for (const std::wstring &dir : dirs) {
        if (!searched.empty()) searched += ", ";
        searched += wide_to_utf8(dir.c_str());
        const std::wstring cand_fg = dir + L"\\amd_fidelityfx_framegeneration_vk.dll";
        const std::wstring cand_ld = dir + L"\\amd_fidelityfx_loader_vk.dll";
        if (fg_path.empty() && file_exists_wide(cand_fg)) fg_path = cand_fg;
        if (loader_path.empty() && file_exists_wide(cand_ld)) loader_path = cand_ld;
    }

    if (fg_path.empty() || loader_path.empty()) {
        rt_log("fsr_fg: AMD FSR FG DLLs not found (fg=%d, loader=%d) in [%s]",
               (int)!fg_path.empty(), (int)!loader_path.empty(), searched.c_str());
        s.failed = true;
        return false;
    }

    constexpr DWORD kLoadFlags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    s.fg_dll = LoadLibraryExW(fg_path.c_str(), nullptr, kLoadFlags);
    if (!s.fg_dll) {
        rt_log("fsr_fg: failed to load %s (win32 err %lu)", wide_to_utf8(fg_path.c_str()).c_str(),
               (unsigned long)GetLastError());
        s.failed = true;
        return false;
    }
    s.loader_dll = LoadLibraryExW(loader_path.c_str(), nullptr, kLoadFlags);
    if (!s.loader_dll) {
        rt_log("fsr_fg: failed to load %s (win32 err %lu)", wide_to_utf8(loader_path.c_str()).c_str(),
               (unsigned long)GetLastError());
        s.failed = true;
        return false;
    }

    s.fn_create = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(s.loader_dll, "ffxCreateContext"));
    s.fn_destroy = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(s.loader_dll, "ffxDestroyContext"));
    s.fn_configure = reinterpret_cast<PfnFfxConfigure>(GetProcAddress(s.loader_dll, "ffxConfigure"));
    s.fn_query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(s.loader_dll, "ffxQuery"));
    s.fn_dispatch = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(s.loader_dll, "ffxDispatch"));

    if (!s.fn_create || !s.fn_destroy || !s.fn_configure || !s.fn_query || !s.fn_dispatch) {
        rt_log("fsr_fg: amd_fidelityfx_loader_vk.dll missing core FFX API entry points");
        s.failed = true;
        return false;
    }

    const uint32_t dbg_lvl = (std::getenv("MKW_FSR_FG_DEBUG") || std::getenv("MKW_FSR_DEBUG"))
                                 ? FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_WARNINGS
                                 : FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_ERRORS;
    for (uint64_t eff : {uint64_t(FFX_API_EFFECT_ID_FRAMEGENERATION),
                         uint64_t(FFX_API_EFFECT_ID_FRAMEGENERATIONSWAPCHAIN_VK)}) {
        ffxConfigureDescGlobalDebug dbg{};
        dbg.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
        dbg.effectId = eff;
        dbg.fpMessage = &on_ffx_fg_message;
        dbg.debugLevel = dbg_lvl;
        s.fn_configure(nullptr, &dbg.header);
    }

    VkDeviceContext dctx = {s.dev, s.phys, vkGetDeviceProcAddr};
    std::string listed;
    query_fg_providers(s, dctx, listed);
    if (!s.fg4_id && !s.fg3_id && listed.empty()) {
        rt_log("fsr_fg: no compatible AMD FSR Frame Generation provider reported for this GPU");
        s.failed = true;
        return false;
    }

    rt_log("fsr_fg: loaded %s + %s (providers=[%s])", wide_to_utf8(fg_path.c_str()).c_str(),
           wide_to_utf8(loader_path.c_str()).c_str(), listed.c_str());
    s.ok = true;
    return true;
}

void img_barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags asp, VkImageLayout from, VkImageLayout to,
                 VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = ss;
    b.srcAccessMask = sa;
    b.dstStageMask = ds;
    b.dstAccessMask = da;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {asp, 0, 1, 0, 1};
    VkDependencyInfo d{};
    d.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    d.imageMemoryBarrierCount = 1;
    d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &d);
}

FfxApiResource make_ffx_res(VkImage img, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                            uint32_t state, bool is_uav) {
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t add_usage = is_uav ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
    return ffxApiGetResourceVK(reinterpret_cast<void *>(img), ffxApiGetImageResourceDescriptionVK(img, ci, add_usage), state);
}

bool init_mv_pipeline_locked(FsrFgState &s, const VkCtx *c) {
    if (s.mv_tried) return s.mv_ok;
    s.mv_tried = true;
    s.push_desc = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
        vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR"));
    if (!s.push_desc) {
        rt_log("fsr_fg: MV compute pipeline disabled (no VK_KHR_push_descriptor)");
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

    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    li.setLayoutCount = 1;
    li.pSetLayouts = &s.dsl;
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
    si.maxLod = 0.0f;

    VkShaderModuleCreateInfo mi{};
    mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize = sizeof temporal_mv_spv;
    mi.pCode = temporal_mv_spv;
    VkShaderModule mod = VK_NULL_HANDLE;

    if (vkCreateDescriptorSetLayout(c->device, &dci, nullptr, &s.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, nullptr, &s.pipe_layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, nullptr, &s.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, nullptr, &mod) != VK_SUCCESS) {
        if (mod) vkDestroyShaderModule(c->device, mod, nullptr);
        rt_log("fsr_fg: MV compute pipeline setup failed");
        return false;
    }

    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = s.pipe_layout;
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &s.pipe);
    vkDestroyShaderModule(c->device, mod, nullptr);
    if (r != VK_SUCCESS) {
        rt_log("fsr_fg: MV compute pipeline creation failed (%d)", (int)r);
        return false;
    }
    s.mv_ok = true;
    return true;
}

void free_hudless_locked(FsrFgState &s, const VkCtx *c) {
    if (c && c->vma && s.hudless) {
        vmaDestroyImage(c->vma, s.hudless, s.hudless_alloc);
    }
    s.hudless = VK_NULL_HANDLE;
    s.hudless_alloc = nullptr;
    s.hudless_w = s.hudless_h = 0;
    s.hudless_fmt = VK_FORMAT_UNDEFINED;
}

bool ensure_hudless_locked(FsrFgState &s, const VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt) {
    if (s.hudless && s.hudless_w == w && s.hudless_h == h && s.hudless_fmt == fmt) return true;
    if (s.hudless) {
        vk_queue_lock();
        vk_wait_device_idle(c->device);
        vk_queue_unlock();
        free_hudless_locked(s, c);
    }
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c->vma, &ci, &ai, &s.hudless, &s.hudless_alloc, nullptr) != VK_SUCCESS) return false;
    s.hudless_w = w;
    s.hudless_h = h;
    s.hudless_fmt = fmt;
    return true;
}

void free_mv_images_locked(FsrFgState &s, const VkCtx *c) {
    if (!c || !c->device) return;
    free_hudless_locked(s, c);
    for (int i = 0; i < 2; i++) {
        if (s.hist_view[i]) vkDestroyImageView(c->device, s.hist_view[i], nullptr);
        if (s.hist[i] && c->vma) vmaDestroyImage(c->vma, s.hist[i], s.hist_alloc[i]);
        s.hist_view[i] = VK_NULL_HANDLE;
        s.hist[i] = VK_NULL_HANDLE;
        s.hist_alloc[i] = nullptr;
    }
    if (s.mv_view) vkDestroyImageView(c->device, s.mv_view, nullptr);
    if (s.mv && c->vma) vmaDestroyImage(c->vma, s.mv, s.mv_alloc);
    s.mv_view = VK_NULL_HANDLE;
    s.mv = VK_NULL_HANDLE;
    s.mv_alloc = nullptr;

    if (s.depth_view) vkDestroyImageView(c->device, s.depth_view, nullptr);
    if (s.depth && c->vma) vmaDestroyImage(c->vma, s.depth, s.depth_alloc);
    s.depth_view = VK_NULL_HANDLE;
    s.depth = VK_NULL_HANDLE;
    s.depth_alloc = nullptr;

    s.res_w = s.res_h = 0;
    s.depth_init = false;
    s.hist_count = 0;
}

bool make_img(const VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags asp,
              VkImage *img, VmaAllocation *alloc, VkImageView *view) {
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c->vma, &ci, &ai, img, alloc, nullptr) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = *img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {asp, 0, 1, 0, 1};
    return vkCreateImageView(c->device, &vi, nullptr, view) == VK_SUCCESS;
}

bool ensure_mv_images_locked(FsrFgState &s, const VkCtx *c, uint32_t w, uint32_t h) {
    if (s.mv && s.depth && s.hist[0] && s.hist[1] && s.res_w == w && s.res_h == h) return true;
    if (s.mv || s.depth || s.hist[0]) {
        vk_queue_lock();
        vk_wait_device_idle(c->device);
        vk_queue_unlock();
        free_mv_images_locked(s, c);
    }
    const VkImageUsageFlags hu = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags mu = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags du =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < 2; i++) {
        if (!make_img(c, w, h, VK_FORMAT_R8G8B8A8_UNORM, hu, VK_IMAGE_ASPECT_COLOR_BIT,
                      &s.hist[i], &s.hist_alloc[i], &s.hist_view[i])) {
            free_mv_images_locked(s, c);
            return false;
        }
    }
    if (!make_img(c, w, h, VK_FORMAT_R16G16_SFLOAT, mu, VK_IMAGE_ASPECT_COLOR_BIT, &s.mv, &s.mv_alloc, &s.mv_view) ||
        !make_img(c, w, h, VK_FORMAT_D32_SFLOAT, du, VK_IMAGE_ASPECT_DEPTH_BIT, &s.depth, &s.depth_alloc, &s.depth_view)) {
        free_mv_images_locked(s, c);
        return false;
    }
    s.res_w = w;
    s.res_h = h;
    s.depth_init = false;
    s.hist_count = 0;
    return true;
}

ffxReturnCode_t fsr_fg_dispatch_cb(ffxDispatchDescFrameGeneration *params, void *pUserCtx) {
    if (!params || !pUserCtx) return FFX_API_RETURN_ERROR_PARAMETER;
    auto *s = static_cast<FsrFgState *>(pUserCtx);
    if (!s->fg_ctx || !s->fn_dispatch) return FFX_API_RETURN_ERROR;

    if (params->header.type == 0) params->header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION;
    params->reset = s->last_reset.load(std::memory_order_relaxed);
    params->backbufferTransferFunction = FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
    params->minMaxLuminance[0] = 0.0f;
    params->minMaxLuminance[1] = 1000.0f;
    if (params->generationRect.width <= 0 || params->generationRect.height <= 0) {
        params->generationRect = {0, 0, (int32_t)s->sc_w, (int32_t)s->sc_h};
    }

    ffxReturnCode_t rc = s->fn_dispatch(&s->fg_ctx, &params->header);
    if (rc == FFX_API_RETURN_OK) {
        uint32_t ng = params->numGeneratedFrames ? params->numGeneratedFrames : 1u;
        s->dispatch_cb_count.fetch_add(ng, std::memory_order_relaxed);
    } else {
        int errs = s->dispatch_cb_errors.fetch_add(1, std::memory_order_relaxed);
        if (errs < 5) {
            rt_log("fsr_fg: dispatch callback ffxDispatch failed (rc=%d, frameID=%llu, numGen=%u)",
                   (int)rc, (unsigned long long)params->frameID, (unsigned)params->numGeneratedFrames);
        }
    }
    return rc;
}

bool create_fg_ctx_locked(FsrFgState &s, const VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt, uint64_t override_id,
                          bool depth_inverted) {
    ffxCreateContextDescFrameGenerationVersion ver_fg{};
    ver_fg.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    ver_fg.header.pNext = nullptr;
    ver_fg.version = FFX_FRAMEGENERATION_VERSION;

    ffxOverrideVersion ov{};
    ov.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    ov.header.pNext = &ver_fg.header;
    ov.versionId = override_id;

    ffxCreateBackendVKDesc backend_fg{};
    backend_fg.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backend_fg.header.pNext = override_id ? &ov.header : &ver_fg.header;
    backend_fg.deviceContext = {c->device, c->phys, vkGetDeviceProcAddr};

    ffxCreateContextDescFrameGeneration fg_desc{};
    fg_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    fg_desc.header.pNext = &backend_fg.header;
    fg_desc.flags = depth_inverted ? (uint32_t)FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED : 0u;
    if (std::getenv("MKW_FSR_FG_DEBUG")) fg_desc.flags |= FFX_FRAMEGENERATION_ENABLE_DEBUG_CHECKING;
    fg_desc.displaySize = {w, h};
    fg_desc.maxRenderSize = {w, h};
    fg_desc.backBufferFormat = ffxApiGetSurfaceFormatVK(fmt);

    ffxReturnCode_t rc = s.fn_create(&s.fg_ctx, &fg_desc.header, nullptr);
    if (rc != FFX_API_RETURN_OK || !s.fg_ctx) {
        if (s.fg_ctx) {
            s.fn_destroy(&s.fg_ctx, nullptr);
            s.fg_ctx = nullptr;
        }
        rt_log("fsr_fg: FG context create failed (rc=%d, override=%#llx, %ux%u, invZ=%d, ffx_fmt=%u)",
               (int)rc, (unsigned long long)override_id, w, h, (int)depth_inverted, (unsigned)fg_desc.backBufferFormat);
        return false;
    }
    s.fg_ctx_inv_z = depth_inverted;
    return true;
}

bool create_best_fg_ctx_locked(FsrFgState &s, const VkCtx *c, uint32_t w, uint32_t h, VkFormat fmt,
                               bool depth_inverted) {
    if (s.fg4_id && create_fg_ctx_locked(s, c, w, h, fmt, s.fg4_id, depth_inverted)) return true;
    if (s.fg3_id && create_fg_ctx_locked(s, c, w, h, fmt, s.fg3_id, depth_inverted)) return true;
    return create_fg_ctx_locked(s, c, w, h, fmt, 0, depth_inverted);
}

void destroy_swapchain_locked(FsrFgState &s, const VkCtx *c, VkSwapchainKHR sc) {
    VkSwapchainKHR target = sc ? sc : s.sc;
    if (!target && !s.sc_ctx && !s.fg_ctx) return;

    const uint64_t gp = s.game_presents.load(std::memory_order_relaxed);
    const uint64_t cb_n = s.dispatch_cb_count.load(std::memory_order_relaxed);
    uint64_t pc = (s.fn_last_present_count && target) ? s.fn_last_present_count(target) : 0;
    if (gp > 0) {
        rt_log("fsr_fg: teardown summary (v%s): presented=%llu, game=%llu (%.2fx), dispatch_cb=%llu, errors=%d",
               s.active_ver[0] ? s.active_ver : "?", (unsigned long long)pc, (unsigned long long)gp,
               (double)pc / (double)gp, (unsigned long long)cb_n, s.dispatch_cb_errors.load());
    }

    s.active.store(false, std::memory_order_release);

    if (s.sc_ctx && s.fn_dispatch) {
        ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK wait_d{};
        wait_d.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
        s.fn_dispatch(&s.sc_ctx, &wait_d.header);
    }

    if (s.fg_ctx && s.fn_configure && target) {
        ffxConfigureDescFrameGeneration cfg{};
        cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        cfg.swapChain = reinterpret_cast<void *>(target);
        cfg.frameGenerationEnabled = false;
        cfg.frameGenerationCallback = nullptr;
        cfg.presentCallback = nullptr;
        cfg.frameID = s.frame_id;
        s.fn_configure(&s.fg_ctx, &cfg.header);
    }

    if (c && c->device) {
        vk_queue_lock();
        vk_wait_device_idle(c->device);
        vk_queue_unlock();
    }

    if (s.fg_ctx && s.fn_destroy) {
        s.fn_destroy(&s.fg_ctx, nullptr);
        s.fg_ctx = nullptr;
    }
    if (s.sc_ctx && s.fn_destroy) {
        s.fn_destroy(&s.sc_ctx, nullptr);
        s.sc_ctx = nullptr;
    }
    if (target && c && c->device) {
        if (s.fn_destroy_sc)
            s.fn_destroy_sc(c->device, target, nullptr, reinterpret_cast<void *>(target));
        else
            vkDestroySwapchainKHR(c->device, target, nullptr);
    }

    s.sc = VK_NULL_HANDLE;
    s.sc_w = s.sc_h = 0;
    s.sc_fmt = VK_FORMAT_UNDEFINED;
    s.fn_create_sc = nullptr;
    s.fn_destroy_sc = nullptr;
    s.fn_get_imgs = nullptr;
    s.fn_acquire = nullptr;
    s.fn_present = nullptr;
    s.fn_last_present_count = nullptr;
    s.frame_id = 0;
    s.prep_frames = 0;
    s.hist_count = 0;
    s.last_used_emv = false;
    s.emv_mode_logged = false;
    s.was_menu_open = false;
    s.tier1_frames.store(0, std::memory_order_relaxed);
    s.tier3_frames.store(0, std::memory_order_relaxed);
    s.reset_frames.store(0, std::memory_order_relaxed);
    s.game_presents.store(0, std::memory_order_relaxed);
    s.dispatch_cb_count.store(0, std::memory_order_relaxed);
    s.dispatch_cb_errors.store(0, std::memory_order_relaxed);
    s.generated_frames.store(0, std::memory_order_relaxed);
}

}  // namespace

extern "C" {

int vk_fsr_fg_wanted(void) {
    const char *t = cfg_value("MKW_FRAMEGEN_TYPE");
    const char *f = cfg_value("MKW_FRAMEGEN");
    return t && !std::strcmp(t, "fsr") && f && std::strcmp(f, "off") != 0;
}

int vk_fsr_fg_available(void) {
    FsrFgState &s = F();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.failed) return 0;
    if (s.ok) return 1;
    VkCtx *c = vk_ctx();
    if (!c || !c->phys || !c->device) return 0;
    return load_locked(s, c->phys, c->device) ? 1 : 0;
}

int vk_fsr_fg_active(void) {
    return F().active.load(std::memory_order_acquire) ? 1 : 0;
}

const char *vk_fsr_fg_version_str(void) {
    FsrFgState &s = F();
    return s.active.load(std::memory_order_acquire) && s.active_ver[0] ? s.active_ver : "";
}

uint64_t vk_fsr_fg_generated_frames(void) {
    return F().generated_frames.load(std::memory_order_relaxed);
}

void vk_fsr_fg_post_device(VkPhysicalDevice phys, VkDevice dev) {
    FsrFgState &s = F();
    std::lock_guard<std::mutex> lk(s.mu);
    s.phys = phys;
    s.dev = dev;
    if (vk_fsr_fg_wanted()) load_locked(s, phys, dev);
}

int vk_fsr_fg_create_swapchain(const VkCtx *c, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *io_sc,
                               uint32_t *out_img_count, VkImage *out_imgs, uint32_t max_imgs) {
    if (!c || !c->phys || !c->device || !ci || !io_sc || !out_img_count || !out_imgs || !max_imgs) return 0;

    FsrFgState &s = F();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!load_locked(s, c->phys, c->device)) return 0;

    if (s.sc || s.sc_ctx || s.fg_ctx) destroy_swapchain_locked(s, c, s.sc);

    const auto t0 = std::chrono::steady_clock::now();

    VkSwapchainCreateInfoKHR sc_ci = *ci;
    sc_ci.pNext = nullptr;
    sc_ci.oldSwapchain = VK_NULL_HANDLE;
    if (sc_ci.minImageCount > 6) sc_ci.minImageCount = 6;
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c->phys, sc_ci.surface, &caps) == VK_SUCCESS) {
        if (sc_ci.minImageCount < caps.minImageCount) sc_ci.minImageCount = caps.minImageCount;
        if (caps.maxImageCount && sc_ci.minImageCount > caps.maxImageCount) sc_ci.minImageCount = caps.maxImageCount;
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_SAMPLED_BIT) sc_ci.imageUsage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }

    s.game_queue = c->gfx_queue;
    VkQueueInfoFFXAPI q_game = {c->gfx_queue, c->gfx_family, &fsr_fg_game_queue_submit};

    VkQueueInfoFFXAPI q_present = q_game;
    bool dedicated_present = false;
    if (c->present_queue && c->present_queue != c->gfx_queue) {
        VkBool32 sup = VK_FALSE;
        if (c->present_family == c->gfx_family ||
            (vkGetPhysicalDeviceSurfaceSupportKHR(c->phys, c->present_family, sc_ci.surface, &sup) == VK_SUCCESS && sup)) {
            q_present = {c->present_queue, c->present_family, nullptr};
            dedicated_present = true;
        }
    }

    VkQueueInfoFFXAPI q_compute = q_game;
    if (c->compute_queue && c->compute_queue != c->gfx_queue && c->compute_queue != q_present.queue) {
        q_compute = {c->compute_queue, c->compute_family, nullptr};
    }

    VkQueueInfoFFXAPI q_acquire = q_game;
    if (c->acquire_queue && c->acquire_queue != c->gfx_queue && c->acquire_queue != q_present.queue &&
        c->acquire_queue != q_compute.queue) {
        q_acquire = {c->acquire_queue, c->acquire_family, nullptr};
    }

    VkSwapchainKHR sc = VK_NULL_HANDLE;
    ffxCreateContextDescFrameGenerationSwapChainVersionVK ver_sc{};
    ver_sc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
    ver_sc.header.pNext = nullptr;
    ver_sc.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;

    ffxCreateContextDescFrameGenerationSwapChainVK sc_desc{};
    sc_desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
    sc_desc.header.pNext = &ver_sc.header;
    sc_desc.physicalDevice = c->phys;
    sc_desc.device = c->device;
    sc_desc.swapchain = &sc;
    sc_desc.allocator = nullptr;
    sc_desc.createInfo = sc_ci;
    sc_desc.gameQueue = q_game;
    sc_desc.asyncComputeQueue = q_compute;
    sc_desc.presentQueue = q_present;
    sc_desc.imageAcquireQueue = q_acquire;

    ffxReturnCode_t rc = s.fn_create(&s.sc_ctx, &sc_desc.header, nullptr);
    if (rc != FFX_API_RETURN_OK || !s.sc_ctx || !sc) {
        rt_log("fsr_fg: ffxCreateContext(FGSWAPCHAIN_VK) failed (rc=%d, sc=%p)", (int)rc, (void *)sc);
        if (s.sc_ctx) {
            s.fn_destroy(&s.sc_ctx, nullptr);
            s.sc_ctx = nullptr;
        }
        return 0;
    }

    ffxQueryDescSwapchainReplacementFunctionsVK qfns{};
    qfns.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
    rc = s.fn_query(&s.sc_ctx, &qfns.header);
    if (rc != FFX_API_RETURN_OK || !qfns.pOutGetSwapchainImagesKHR || !qfns.pOutAcquireNextImageKHR ||
        !qfns.pOutQueuePresentKHR || !qfns.pOutDestroySwapchainFFXAPI) {
        rt_log("fsr_fg: failed to query swapchain replacement functions (rc=%d)", (int)rc);
        s.sc = sc;
        s.fn_destroy_sc = qfns.pOutDestroySwapchainFFXAPI;
        destroy_swapchain_locked(s, c, sc);
        return 0;
    }

    s.sc = sc;
    s.fn_create_sc = qfns.pOutCreateSwapchainFFXAPI;
    s.fn_destroy_sc = qfns.pOutDestroySwapchainFFXAPI;
    s.fn_get_imgs = qfns.pOutGetSwapchainImagesKHR;
    s.fn_acquire = qfns.pOutAcquireNextImageKHR;
    s.fn_present = qfns.pOutQueuePresentKHR;
    s.fn_last_present_count = qfns.pOutGetLastPresentCountFFXAPI;

    uint32_t img_n = 0;
    VkResult vr = s.fn_get_imgs(c->device, sc, &img_n, nullptr);
    if (vr != VK_SUCCESS || img_n == 0) {
        rt_log("fsr_fg: pOutGetSwapchainImagesKHR count failed (%d, n=%u)", (int)vr, img_n);
        destroy_swapchain_locked(s, c, sc);
        return 0;
    }
    if (img_n > max_imgs) img_n = max_imgs;
    vr = s.fn_get_imgs(c->device, sc, &img_n, out_imgs);
    if (vr != VK_SUCCESS && vr != VK_INCOMPLETE) {
        rt_log("fsr_fg: pOutGetSwapchainImagesKHR images failed (%d)", (int)vr);
        destroy_swapchain_locked(s, c, sc);
        return 0;
    }

    const uint32_t w = sc_ci.imageExtent.width;
    const uint32_t h = sc_ci.imageExtent.height;
    // emv.depth_r32 is Reverse-Z (1.0 near, 0.0 far), so create FG context with depth_inverted = true.
    if (!create_best_fg_ctx_locked(s, c, w, h, sc_ci.imageFormat, true)) {
        destroy_swapchain_locked(s, c, sc);
        return 0;
    }

    ffxQueryGetProviderVersion pv{};
    pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    if (s.fn_query(&s.fg_ctx, &pv.header) == FFX_API_RETURN_OK && pv.versionName && pv.versionName[0]) {
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s", pv.versionName);
    } else if (s.fg4_ver[0]) {
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s", s.fg4_ver);
    } else if (s.fg3_ver[0]) {
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s", s.fg3_ver);
    } else {
        std::snprintf(s.active_ver, sizeof s.active_ver, "3.1/4.0");
    }

    FfxApiEffectMemoryUsage fg_mem{}, sc_mem{};
    ffxQueryDescFrameGenerationGetGPUMemoryUsage fmq{};
    fmq.header.type = FFX_API_QUERY_DESC_TYPE_FRAMEGENERATION_GPU_MEMORY_USAGE;
    fmq.gpuMemoryUsageFrameGeneration = &fg_mem;
    uint64_t fg_mb = (s.fn_query(&s.fg_ctx, &fmq.header) == FFX_API_RETURN_OK) ? (fg_mem.totalUsageInBytes >> 20) : 0;

    ffxQueryFrameGenerationSwapChainGetGPUMemoryUsageVK smq{};
    smq.header.type = FFX_API_QUERY_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_GPU_MEMORY_USAGE_VK;
    smq.gpuMemoryUsageFrameGenerationSwapchain = &sc_mem;
    uint64_t sc_mb = (s.fn_query(&s.sc_ctx, &smq.header) == FFX_API_RETURN_OK) ? (sc_mem.totalUsageInBytes >> 20) : 0;

    s.sc_w = w;
    s.sc_h = h;
    s.sc_fmt = sc_ci.imageFormat;
    s.frame_id = 0;
    s.prep_frames = 0;
    s.hist_count = 0;
    s.last_used_emv = false;
    s.emv_mode_logged = false;
    s.was_menu_open = false;
    s.tier1_frames.store(0, std::memory_order_relaxed);
    s.tier3_frames.store(0, std::memory_order_relaxed);
    s.reset_frames.store(0, std::memory_order_relaxed);
    s.last_reset.store(true, std::memory_order_relaxed);
    s.game_presents.store(0, std::memory_order_relaxed);
    s.dispatch_cb_count.store(0, std::memory_order_relaxed);
    s.dispatch_cb_errors.store(0, std::memory_order_relaxed);
    s.generated_frames.store(0, std::memory_order_relaxed);
    s.last_prep_tp = std::chrono::steady_clock::now();
    s.active.store(true, std::memory_order_release);

    *io_sc = sc;
    *out_img_count = img_n;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rt_log("fsr_fg: AMD FSR Frame Generation active (v%s, %ux%u, fmt=%d, imgs=%u, %.1f ms, %llu+%llu MiB VRAM, "
           "presentQ=%s fam=%u)",
           s.active_ver, w, h, (int)sc_ci.imageFormat, img_n, ms, (unsigned long long)fg_mb, (unsigned long long)sc_mb,
           dedicated_present ? "dedicated" : "shared", q_present.familyIndex);
    return 1;
}

void vk_fsr_fg_destroy_swapchain(const VkCtx *c, VkSwapchainKHR sc) {
    FsrFgState &s = F();
    std::lock_guard<std::mutex> lk(s.mu);
    destroy_swapchain_locked(s, c, sc);
}

VkResult vk_fsr_fg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem,
                                      VkFence fence, uint32_t *idx) {
    FsrFgState &s = F();
    if (!s.active.load(std::memory_order_acquire) || !s.fn_acquire)
        return vkAcquireNextImageKHR(dev, sc, timeout, sem, fence, idx);
    return s.fn_acquire(dev, sc, timeout, sem, fence, idx);
}

int vk_fsr_fg_record_prepare(const VkCtx *c, VkCommandBuffer cb, VkImage present_color, VkImageLayout color_layout,
                             VkFormat present_fmt, uint32_t w, uint32_t h, const int dst_rect[4], uint64_t frame,
                             int has_overlay, int menu_open, float dt_ms, int reset) {
    (void)present_fmt;
    FsrFgState &s = F();
    if (!s.active.load(std::memory_order_acquire) || !c || !cb || !present_color || w < 32 || h < 32) return 0;

    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.fg_ctx || !s.sc || !s.fn_configure || !s.fn_dispatch) return 0;

    if (menu_open) {
        const uint64_t fid = ++s.frame_id;
        s.was_menu_open = true;
        s.last_reset.store(true, std::memory_order_relaxed);
        ffxConfigureDescFrameGeneration cfg{};
        cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        cfg.swapChain = reinterpret_cast<void *>(s.sc);
        cfg.frameGenerationEnabled = false;
        cfg.frameGenerationCallback = nullptr;
        cfg.presentCallback = nullptr;
        cfg.frameID = fid;
        s.fn_configure(&s.fg_ctx, &cfg.header);
        return 1;
    }

    VkEngineMvFrame emv{};
    bool use_emv = false;
    if (frame > 0 && vk_engine_mv_prepare(cb, frame, 0, &emv) && emv.w >= 32 && emv.h >= 32 && emv.w <= w && emv.h <= h) {
        use_emv = true;
    }
    bool do_reset = (reset != 0) || (s.prep_frames == 0) || (use_emv != s.last_used_emv) || s.was_menu_open;
    s.was_menu_open = false;

    int gx = 0, gy = 0, gw = (int)w, gh = (int)h;
    if (use_emv && dst_rect && dst_rect[2] >= 32 && dst_rect[3] >= 32 &&
        dst_rect[0] >= 0 && dst_rect[1] >= 0 &&
        dst_rect[0] + dst_rect[2] <= (int)w && dst_rect[1] + dst_rect[3] <= (int)h) {
        gx = dst_rect[0];
        gy = dst_rect[1];
        gw = dst_rect[2];
        gh = dst_rect[3];
    }

    constexpr VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    constexpr VkPipelineStageFlags2 XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    constexpr VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr VkAccessFlags2 RW = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

    bool use_hudless = false;
    bool emv_upscaled_hl = false;
    if (use_emv && ensure_hudless_locked(s, c, w, h, s.sc_fmt)) {
        VkImage up_img = VK_NULL_HANDLE;
        VkImageView up_v = VK_NULL_HANDLE;
        uint32_t up_w = 0, up_h = 0;
        const bool has_up = vk_engine_mv_get_upscaled_hudless(frame, &up_img, &up_v, &up_w, &up_h) != 0;
        if (has_up && up_img) {
            emv_upscaled_hl = true;
            img_barrier(cb, s.hudless, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            if (gx != 0 || gy != 0 || gw != (int)w || gh != (int)h) {
                VkClearColorValue black = {{0.0f, 0.0f, 0.0f, 1.0f}};
                VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cb, s.hudless, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rng);
                img_barrier(cb, s.hudless, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            }
            img_barrier(cb, up_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ALL, RW, XF, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkImageBlit hb{};
            hb.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            hb.srcOffsets[0] = {0, 0, 0};
            hb.srcOffsets[1] = {(int32_t)up_w, (int32_t)up_h, 1};
            hb.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            hb.dstOffsets[0] = {gx, gy, 0};
            hb.dstOffsets[1] = {gx + gw, gy + gh, 1};
            VkFilter hf = (up_w == (uint32_t)gw && up_h == (uint32_t)gh) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
            vkCmdBlitImage(cb, up_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.hudless,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &hb, hf);
            img_barrier(cb, up_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_IMAGE_LAYOUT_GENERAL, XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
            img_barrier(cb, s.hudless, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            use_hudless = true;
        }
    }
    if (!use_hudless && has_overlay && ensure_hudless_locked(s, c, w, h, s.sc_fmt)) {
        if (color_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            img_barrier(cb, present_color, VK_IMAGE_ASPECT_COLOR_BIT, color_layout,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
                        VK_ACCESS_2_TRANSFER_READ_BIT);
        } else {
            img_barrier(cb, present_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
                        VK_ACCESS_2_TRANSFER_READ_BIT);
        }
        img_barrier(cb, s.hudless, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy hc{};
        hc.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        hc.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        hc.extent = {w, h, 1};
        vkCmdCopyImage(cb, present_color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.hudless,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &hc);
        img_barrier(cb, s.hudless, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        if (color_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            img_barrier(cb, present_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        color_layout, XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
        }
        use_hudless = true;
    }

    if (use_emv) {
        if (emv.reset) do_reset = true;
        img_barrier(cb, emv.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ALL, RW, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        if (!s.emv_mode_logged) {
            s.emv_mode_logged = true;
            rt_log("fsr_fg: Tier 1 Native Engine MVs + HUDLessColor active (%ux%u -> rect %d,%d %dx%d on %ux%u, hudless=%d, upscaled_hl=%d)",
                   emv.w, emv.h, gx, gy, gw, gh, w, h, (int)use_hudless, (int)emv_upscaled_hl);
        }
        s.tier1_frames.fetch_add(1, std::memory_order_relaxed);
    } else {
        s.tier3_frames.fetch_add(1, std::memory_order_relaxed);
        if (!init_mv_pipeline_locked(s, c) || !ensure_mv_images_locked(s, c, w, h)) return 0;

        if (!s.depth_init) {
            img_barrier(cb, s.depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ALL, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkClearDepthStencilValue zv{0.5f, 0};
            VkImageSubresourceRange dr{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            vkCmdClearDepthStencilImage(cb, s.depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zv, 1, &dr);
            img_barrier(cb, s.depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            s.depth_init = true;
        }

        const int cur = (int)(s.hist_count & 1u);
        const int prev = cur ^ 1;
        if (s.hist_count == 0) do_reset = true;

        if (color_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            img_barrier(cb, present_color, VK_IMAGE_ASPECT_COLOR_BIT, color_layout,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
                        VK_ACCESS_2_TRANSFER_READ_BIT);
        } else {
            img_barrier(cb, present_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
                        VK_ACCESS_2_TRANSFER_READ_BIT);
        }
        img_barrier(cb, s.hist[cur], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ALL, RW, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkImageBlit bl{};
        bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bl.srcOffsets[0] = {0, 0, 0};
        bl.srcOffsets[1] = {(int32_t)w, (int32_t)h, 1};
        bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bl.dstOffsets[0] = {0, 0, 0};
        bl.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
        vkCmdBlitImage(cb, present_color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.hist[cur],
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);

        if (color_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            img_barrier(cb, present_color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        color_layout, XF, VK_ACCESS_2_TRANSFER_READ_BIT, ALL, RW);
        }
        img_barrier(cb, s.hist[cur], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        img_barrier(cb, s.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ALL, RW,
                    CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        VkDescriptorImageInfo pi = {s.sampler, do_reset ? s.hist_view[cur] : s.hist_view[prev],
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo ci_img = {s.sampler, s.hist_view[cur], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo mi = {VK_NULL_HANDLE, s.mv_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wr[3]{};
        wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[0].dstBinding = 0;
        wr[0].descriptorCount = 1;
        wr[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr[0].pImageInfo = &pi;
        wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[1].dstBinding = 1;
        wr[1].descriptorCount = 1;
        wr[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wr[1].pImageInfo = &ci_img;
        wr[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[2].dstBinding = 2;
        wr[2].descriptorCount = 1;
        wr[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        wr[2].pImageInfo = &mi;

        struct {
            uint32_t width, height, reset;
            float flow_scale;
        } pc = {w, h, do_reset ? 1u : 0u, 1.0f};

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe);
        s.push_desc(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe_layout, 0, 3, wr);
        vkCmdPushConstants(cb, s.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, (w + 15u) / 16u, (h + 15u) / 16u, 1);

        img_barrier(cb, s.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        s.hist_count++;
    }
    s.last_used_emv = use_emv;
    if (do_reset) s.reset_frames.fetch_add(1, std::memory_order_relaxed);

    const auto now = std::chrono::steady_clock::now();
    if (!(dt_ms > 0.1f && dt_ms < 250.0f)) {
        double el = std::chrono::duration<double, std::milli>(now - s.last_prep_tp).count();
        dt_ms = (el >= 1.0 && el <= 250.0) ? (float)el : 16.67f;
    }
    s.last_prep_tp = now;

    const uint64_t fid = ++s.frame_id;
    s.last_reset.store(do_reset, std::memory_order_relaxed);

    ffxConfigureDescFrameGeneration cfg{};
    cfg.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
    cfg.swapChain = reinterpret_cast<void *>(s.sc);
    cfg.presentCallback = nullptr;
    cfg.presentCallbackUserContext = nullptr;
    cfg.frameGenerationCallback = &fsr_fg_dispatch_cb;
    cfg.frameGenerationCallbackUserContext = &s;
    cfg.frameGenerationEnabled = true;
    cfg.allowAsyncWorkloads = false;
    cfg.HUDLessColor = use_hudless
                           ? make_ffx_res(s.hudless, s.sc_fmt, w, h,
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                              VK_IMAGE_USAGE_SAMPLED_BIT,
                                          FFX_API_RESOURCE_STATE_COMPUTE_READ, false)
                           : FfxApiResource{};
    cfg.flags = 0;
    cfg.onlyPresentGenerated = false;
    cfg.generationRect = {gx, gy, gw, gh};
    cfg.frameID = fid;

    ffxReturnCode_t rc = s.fn_configure(&s.fg_ctx, &cfg.header);
    if (rc != FFX_API_RETURN_OK) {
        static int cfg_errs = 0;
        if (cfg_errs++ < 5) rt_log("fsr_fg: ffxConfigure(FG) failed (rc=%d, frameID=%llu)", (int)rc, (unsigned long long)fid);
        if (use_emv)
            img_barrier(cb, emv.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ALL, RW);
        return 0;
    }

    const VkImageUsageFlags du =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags su = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    ffxDispatchDescFrameGenerationPrepareV2 prep{};
    prep.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
    prep.frameID = fid;
    prep.flags = 0;
    prep.commandList = cb;
    prep.cameraNear = 0.1f;
    prep.cameraFovAngleVertical = 0.8726646f;
    prep.viewSpaceToMetersFactor = 1.0f;
    prep.cameraPosition[0] = 0.0f;
    prep.cameraPosition[1] = 0.0f;
    prep.cameraPosition[2] = 0.0f;
    prep.cameraUp[0] = 0.0f;
    prep.cameraUp[1] = 1.0f;
    prep.cameraUp[2] = 0.0f;
    prep.cameraRight[0] = 1.0f;
    prep.cameraRight[1] = 0.0f;
    prep.cameraRight[2] = 0.0f;
    prep.cameraForward[0] = 0.0f;
    prep.cameraForward[1] = 0.0f;
    prep.cameraForward[2] = 1.0f;

    if (use_emv) {
        const VkImageUsageFlags emv_u =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        prep.renderSize = {emv.w, emv.h};
        prep.jitterOffset = {0.0f, 0.0f};
        prep.motionVectorScale = {1.0f, 1.0f};
        prep.depth = make_ffx_res(emv.depth_r32, VK_FORMAT_R32_SFLOAT, emv.w, emv.h, emv_u,
                                  FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
        prep.motionVectors = make_ffx_res(emv.mv, VK_FORMAT_R16G16_SFLOAT, emv.w, emv.h, emv_u,
                                          FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
        prep.cameraNear = emv.near_plane > 1e-4f ? emv.near_plane : 0.1f;
        prep.cameraFar = emv.far_plane > prep.cameraNear ? emv.far_plane : FLT_MAX;
        prep.cameraFovAngleVertical = emv.fov > 0.05f ? emv.fov : 0.8726646f;
        prep.cameraPosition[0] = emv.cam_pos[0];
        prep.cameraPosition[1] = emv.cam_pos[1];
        prep.cameraPosition[2] = emv.cam_pos[2];
        prep.cameraUp[0] = emv.cam_up[0];
        prep.cameraUp[1] = emv.cam_up[1];
        prep.cameraUp[2] = emv.cam_up[2];
        prep.cameraRight[0] = emv.cam_right[0];
        prep.cameraRight[1] = emv.cam_right[1];
        prep.cameraRight[2] = emv.cam_right[2];
        prep.cameraForward[0] = emv.cam_fwd[0];
        prep.cameraForward[1] = emv.cam_fwd[1];
        prep.cameraForward[2] = emv.cam_fwd[2];
    } else {
        prep.renderSize = {w, h};
        prep.jitterOffset = {0.0f, 0.0f};
        prep.motionVectorScale = {1.0f, 1.0f};
        prep.cameraFar = 10000.0f;
        prep.depth = make_ffx_res(s.depth, VK_FORMAT_D32_SFLOAT, w, h, du, FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
        prep.motionVectors = make_ffx_res(s.mv, VK_FORMAT_R16G16_SFLOAT, w, h, su, FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
    }
    prep.frameTimeDelta = dt_ms;
    prep.reset = do_reset;

    rc = s.fn_dispatch(&s.fg_ctx, &prep.header);
    if (use_emv) {
        img_barrier(cb, emv.mv, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, ALL, RW);
    }
    s.prep_frames++;
    if (rc != FFX_API_RETURN_OK) {
        static int prep_errs = 0;
        if (prep_errs++ < 5)
            rt_log("fsr_fg: ffxDispatch(PrepareV2) failed (rc=%d, frameID=%llu)", (int)rc, (unsigned long long)fid);
        return 0;
    }
    return 1;
}

VkResult vk_fsr_fg_queue_present(VkQueue queue, const VkPresentInfoKHR *pi) {
    FsrFgState &s = F();
    if (!s.active.load(std::memory_order_acquire) || !s.fn_present || !pi) {
        vk_queue_lock();
        VkResult r = vkQueuePresentKHR(queue, pi);
        vk_queue_unlock();
        return r;
    }

    VkResult r = s.fn_present(queue, pi);
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
        const uint64_t gp = s.game_presents.fetch_add(1, std::memory_order_relaxed) + 1;
        const uint64_t cb_n = s.dispatch_cb_count.load(std::memory_order_relaxed);
        const uint64_t pc = (s.fn_last_present_count && s.sc) ? s.fn_last_present_count(s.sc) : 0;
        const uint64_t gen = (pc > gp) ? (pc - gp) : cb_n;
        s.generated_frames.store(gen, std::memory_order_relaxed);

        if (gp == 1 || gp == 15 || gp == 30 || gp == 60 || gp == 120 || (gp % 180) == 0) {
            rt_log("fsr_fg: AMD FSR FG v%s live: presented=%llu, game=%llu (%.2fx), dispatch_cb=%llu, tier1=%llu, tier3=%llu, resets=%llu, errors=%d",
                   s.active_ver, (unsigned long long)pc, (unsigned long long)gp, gp ? (double)pc / (double)gp : 0.0,
                   (unsigned long long)cb_n, (unsigned long long)s.tier1_frames.load(std::memory_order_relaxed),
                   (unsigned long long)s.tier3_frames.load(std::memory_order_relaxed),
                   (unsigned long long)s.reset_frames.load(std::memory_order_relaxed), s.dispatch_cb_errors.load());
        }
    }
    return r;
}

void vk_fsr_fg_release(void) {
    FsrFgState &s = F();
    std::lock_guard<std::mutex> lk(s.mu);
    VkCtx *c = vk_ctx();
    if (s.sc || s.sc_ctx || s.fg_ctx) destroy_swapchain_locked(s, c, s.sc);
    if (c && c->device) {
        free_mv_images_locked(s, c);
        if (s.pipe) vkDestroyPipeline(c->device, s.pipe, nullptr);
        if (s.pipe_layout) vkDestroyPipelineLayout(c->device, s.pipe_layout, nullptr);
        if (s.dsl) vkDestroyDescriptorSetLayout(c->device, s.dsl, nullptr);
        if (s.sampler) vkDestroySampler(c->device, s.sampler, nullptr);
        s.pipe = VK_NULL_HANDLE;
        s.pipe_layout = VK_NULL_HANDLE;
        s.dsl = VK_NULL_HANDLE;
        s.sampler = VK_NULL_HANDLE;
        s.mv_tried = false;
        s.mv_ok = false;
    }
    s.phys = VK_NULL_HANDLE;
    s.dev = VK_NULL_HANDLE;
}

}  // extern "C"

#else  // !_WIN32

extern "C" {

int vk_fsr_fg_wanted(void) {
    const char *t = cfg_value("MKW_FRAMEGEN_TYPE");
    const char *f = cfg_value("MKW_FRAMEGEN");
    return t && !std::strcmp(t, "fsr") && f && std::strcmp(f, "off") != 0;
}
int vk_fsr_fg_available(void) { return 0; }
int vk_fsr_fg_active(void) { return 0; }
const char *vk_fsr_fg_version_str(void) { return ""; }
uint64_t vk_fsr_fg_generated_frames(void) { return 0; }
void vk_fsr_fg_post_device(VkPhysicalDevice, VkDevice) {}
int vk_fsr_fg_create_swapchain(const VkCtx *, const VkSwapchainCreateInfoKHR *, VkSwapchainKHR *,
                               uint32_t *, VkImage *, uint32_t) { return 0; }
void vk_fsr_fg_destroy_swapchain(const VkCtx *, VkSwapchainKHR) {}
VkResult vk_fsr_fg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem,
                                      VkFence fence, uint32_t *idx) {
    return vkAcquireNextImageKHR(dev, sc, timeout, sem, fence, idx);
}
int vk_fsr_fg_record_prepare(const VkCtx *, VkCommandBuffer, VkImage, VkImageLayout, VkFormat,
                             uint32_t, uint32_t, const int[4], uint64_t, int, int, float, int) { return 0; }
VkResult vk_fsr_fg_queue_present(VkQueue queue, const VkPresentInfoKHR *pi) {
    vk_queue_lock();
    VkResult r = vkQueuePresentKHR(queue, pi);
    vk_queue_unlock();
    return r;
}
void vk_fsr_fg_release(void) {}

}  // extern "C"

#endif
