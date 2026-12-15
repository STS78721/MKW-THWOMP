// SteelTemple Intel XeSS 2 / 3 (libxess.dll) Vulkan Super Resolution integration for MKW-THWOMP.
// Driven by vk_dlss.c using MKW's Tier-1 native engine depth + camera/object motion vectors + jitter.
#include "vk_xess.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "xess/xess.h"
#include "xess/xess_vk.h"

extern "C" {
#include "cfg.h"
#include "host.h"
#include "vk.h"
}

namespace {

struct XessState {
    std::mutex mu;
    bool tried = false;
    bool ok = false;
    bool inst_ok = false;
    bool dev_ext_ok = false;
    bool dev_feat_ok = false;
    bool failed = false;

    HMODULE lib = nullptr;
    decltype(&xessGetVersion) fn_version = nullptr;
    decltype(&xessVKGetRequiredInstanceExtensions) fn_inst_ext = nullptr;
    decltype(&xessVKGetRequiredDeviceExtensions) fn_dev_ext = nullptr;
    decltype(&xessVKGetRequiredDeviceFeatures) fn_dev_feat = nullptr;
    decltype(&xessVKCreateContext) fn_create = nullptr;
    decltype(&xessVKInit) fn_init = nullptr;
    decltype(&xessVKExecute) fn_exec = nullptr;
    decltype(&xessDestroyContext) fn_destroy = nullptr;
    decltype(&xessSetVelocityScale) fn_vel_scale = nullptr;
    decltype(&xessSetJitterScale) fn_jit_scale = nullptr;
    decltype(&xessSetLoggingCallback) fn_log = nullptr;
    decltype(&xessGetIntelXeFXVersion) fn_xefx = nullptr;

    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;

    xess_context_handle_t ctx = nullptr;
    uint32_t ctx_ow = 0, ctx_oh = 0;
    xess_quality_settings_t ctx_qual = XESS_QUALITY_SETTING_QUALITY;
    bool ctx_hdr = false;
    bool ctx_depth_inv = false;
    char ver_str[32] = {};

    uint64_t eval_frames = 0;
};

XessState &X() {
    static XessState *s = new XessState();
    return *s;
}

bool is_intel_gpu() {
    VkCtx *c = vk_ctx();
    return c && c->props.vendorID == 0x8086;
}

const char *xess_err(xess_result_t r) {
    switch (r) {
    case XESS_RESULT_SUCCESS: return "success";
    case XESS_RESULT_WARNING_OLD_DRIVER: return "old driver";
    case XESS_RESULT_ERROR_UNSUPPORTED_DEVICE: return "unsupported device";
    case XESS_RESULT_ERROR_UNSUPPORTED_DRIVER: return "unsupported driver";
    case XESS_RESULT_ERROR_INVALID_ARGUMENT: return "invalid argument";
    case XESS_RESULT_ERROR_DEVICE_OUT_OF_MEMORY: return "out of VRAM";
    case XESS_RESULT_ERROR_DEVICE: return "device error";
    case XESS_RESULT_ERROR_UNSUPPORTED: return "unsupported";
    default: return "error";
    }
}

void on_xess_log(const char *msg, xess_logging_level_t lvl) {
    if (lvl >= XESS_LOGGING_LEVEL_ERROR)
        rt_log("xess: Intel error: %s", msg ? msg : "");
    else if (std::getenv("MKW_XESS_DEBUG"))
        rt_log("xess: Intel warn: %s", msg ? msg : "");
}

std::string exe_dir_str() {
    char path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
    while (n && path[n - 1] != '\\' && path[n - 1] != '/') n--;
    if (n > 0) path[n - 1] = 0;
    return std::string(path);
}

bool load_locked(XessState &x) {
    if (x.tried) return x.ok;
    x.tried = true;

    std::vector<std::string> dirs;
    if (const char *e = cfg_get("MKW_XESS_DIR"); e && *e) dirs.emplace_back(e);
    if (const char *e = std::getenv("MKW_XESS_DIR"); e && *e) dirs.emplace_back(e);
    const std::string ex = exe_dir_str();
    if (!ex.empty()) {
        dirs.push_back(ex);
        dirs.push_back(ex + "\\bin");
    }

    std::string searched;
    for (const std::string &d : dirs) {
        if (!searched.empty()) searched += ", ";
        searched += d;
        const std::string p = d + "\\libxess.dll";
        if (GetFileAttributesA(p.c_str()) == INVALID_FILE_ATTRIBUTES) continue;
        x.lib = LoadLibraryExA(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!x.lib) {
            rt_log("xess: failed to load %s (win32 err %lu)", p.c_str(), (unsigned long)GetLastError());
            continue;
        }
        rt_log("xess: loaded %s", p.c_str());
        break;
    }
    if (!x.lib) {
        rt_log("xess: libxess.dll not found in [%s]", searched.c_str());
        return false;
    }

    auto sym = [&](const char *n) { return reinterpret_cast<void *>(GetProcAddress(x.lib, n)); };
    x.fn_version = (decltype(x.fn_version))sym("xessGetVersion");
    x.fn_inst_ext = (decltype(x.fn_inst_ext))sym("xessVKGetRequiredInstanceExtensions");
    x.fn_dev_ext = (decltype(x.fn_dev_ext))sym("xessVKGetRequiredDeviceExtensions");
    x.fn_dev_feat = (decltype(x.fn_dev_feat))sym("xessVKGetRequiredDeviceFeatures");
    x.fn_create = (decltype(x.fn_create))sym("xessVKCreateContext");
    x.fn_init = (decltype(x.fn_init))sym("xessVKInit");
    x.fn_exec = (decltype(x.fn_exec))sym("xessVKExecute");
    x.fn_destroy = (decltype(x.fn_destroy))sym("xessDestroyContext");
    x.fn_vel_scale = (decltype(x.fn_vel_scale))sym("xessSetVelocityScale");
    x.fn_jit_scale = (decltype(x.fn_jit_scale))sym("xessSetJitterScale");
    x.fn_log = (decltype(x.fn_log))sym("xessSetLoggingCallback");
    x.fn_xefx = (decltype(x.fn_xefx))sym("xessGetIntelXeFXVersion");

    if (!x.fn_version || !x.fn_inst_ext || !x.fn_dev_ext || !x.fn_dev_feat || !x.fn_create || !x.fn_init ||
        !x.fn_exec || !x.fn_destroy || !x.fn_vel_scale || !x.fn_jit_scale) {
        rt_log("xess: libxess.dll missing Vulkan entry points (need XeSS 1.3+/2.0+)");
        return false;
    }
    xess_version_t v{};
    if (x.fn_version(&v) == XESS_RESULT_SUCCESS) {
        std::snprintf(x.ver_str, sizeof x.ver_str, "%u.%u.%u", v.major, v.minor, v.patch);
        rt_log("xess: Intel XeSS %s ready", x.ver_str);
    }
    x.ok = true;
    return true;
}

int promoted_to(VkStructureType t) {
    switch (t) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES: return 1;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: return 2;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: return 3;
    default: return 0;
    }
}

xess_quality_settings_t xess_quality_from_cfg() {
    const char *pre = cfg_value("MKW_DLSS_QUALITY");
    if (!pre || !*pre) return XESS_QUALITY_SETTING_QUALITY;
    if (!std::strcmp(pre, "dlaa") || !std::strcmp(pre, "native")) return XESS_QUALITY_SETTING_AA;
    if (!std::strcmp(pre, "ultra_quality")) return XESS_QUALITY_SETTING_ULTRA_QUALITY;
    if (!std::strcmp(pre, "quality")) return XESS_QUALITY_SETTING_QUALITY;
    if (!std::strcmp(pre, "balanced")) return XESS_QUALITY_SETTING_BALANCED;
    if (!std::strcmp(pre, "performance")) return XESS_QUALITY_SETTING_PERFORMANCE;
    if (!std::strcmp(pre, "ultra") || !std::strcmp(pre, "ultra_performance")) return XESS_QUALITY_SETTING_ULTRA_PERFORMANCE;
    return XESS_QUALITY_SETTING_QUALITY;
}

void destroy_ctx_locked(XessState &x) {
    if (!x.ctx) return;
    if (x.dev) {
        vk_queue_lock();
        vk_wait_device_idle(x.dev);
        vk_queue_unlock();
    }
    x.fn_destroy(x.ctx);
    x.ctx = nullptr;
    x.ctx_ow = x.ctx_oh = 0;
}

VkImageMemoryBarrier2 img_barrier(VkImage img, VkImageAspectFlags asp, VkAccessFlags2 src, VkAccessFlags2 dst,
                                  VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {asp, 0, 1, 0, 1};
    return b;
}

bool ensure_ctx_locked(XessState &x, uint32_t ow, uint32_t oh, bool hdr, bool depth_inv) {
    xess_quality_settings_t qual = xess_quality_from_cfg();
    if (x.ctx && x.ctx_ow == ow && x.ctx_oh == oh && x.ctx_qual == qual && x.ctx_hdr == hdr && x.ctx_depth_inv == depth_inv)
        return true;
    destroy_ctx_locked(x);

    const auto t0 = std::chrono::steady_clock::now();
    xess_result_t r = x.fn_create(x.inst, x.phys, x.dev, &x.ctx);
    if (r != XESS_RESULT_SUCCESS || !x.ctx) {
        rt_log("xess: xessVKCreateContext failed (%d: %s)", (int)r, xess_err(r));
        x.ctx = nullptr;
        x.failed = true;
        return false;
    }
    if (x.fn_log) x.fn_log(x.ctx, XESS_LOGGING_LEVEL_WARNING, &on_xess_log);

    xess_vk_init_params_t ip{};
    ip.outputResolution = {ow, oh};
    ip.qualitySetting = qual;
    ip.initFlags = (uint32_t)(depth_inv ? XESS_INIT_FLAG_INVERTED_DEPTH : 0u) |
                   (uint32_t)(hdr ? XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE : XESS_INIT_FLAG_LDR_INPUT_COLOR);
    r = x.fn_init(x.ctx, &ip);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (r != XESS_RESULT_SUCCESS) {
        rt_log("xess: xessVKInit failed (%d: %s, %ux%u, qual=%d, hdr=%d)", (int)r, xess_err(r), ow, oh, (int)qual,
               (int)hdr);
        x.fn_destroy(x.ctx);
        x.ctx = nullptr;
        x.failed = true;
        return false;
    }
    x.fn_vel_scale(x.ctx, 1.0f, 1.0f);
    x.fn_jit_scale(x.ctx, 1.0f, 1.0f);
    x.ctx_ow = ow;
    x.ctx_oh = oh;
    x.ctx_qual = qual;
    x.ctx_hdr = hdr;
    x.ctx_depth_inv = depth_inv;

    if (x.fn_xefx) {
        xess_version_t fx{};
        if (x.fn_xefx(x.ctx, &fx) == XESS_RESULT_SUCCESS && (fx.major || fx.minor || fx.patch))
            rt_log("xess: Intel XeFX %u.%u.%u (XMX hardware path)", fx.major, fx.minor, fx.patch);
    }
    rt_log("xess: Intel XeSS %s context ready (%ux%u, qual=%d, hdr=%d, invZ=%d, %.1f ms)", x.ver_str, ow, oh,
           (int)qual, (int)hdr, (int)depth_inv, ms);
    return true;
}

}  // namespace

extern "C" {

int vk_xess_wanted(void) {
    const char *up = cfg_value("MKW_UPSCALER");
    return up && !std::strcmp(up, "xess");
}

int vk_xess_available(void) {
    XessState &x = X();
    return (x.ok && x.inst_ok && x.dev_ext_ok && x.dev_feat_ok && !x.failed) ? 1 : 0;
}

const char *vk_xess_version_str(void) {
    XessState &x = X();
    return (vk_xess_available() && x.ver_str[0]) ? x.ver_str : "";
}

void vk_xess_pre_instance(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                          uint32_t cap, uint32_t api_version) {
    if (!vk_xess_wanted() || !avail || !ext || !n_ext) return;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!load_locked(x)) return;
    uint32_t n = 0, min_api = 0;
    const char *const *names = nullptr;
    xess_result_t r = x.fn_inst_ext(&n, &names, &min_api);
    if (r != XESS_RESULT_SUCCESS) {
        rt_log("xess: xessVKGetRequiredInstanceExtensions failed (%d: %s)", (int)r, xess_err(r));
        return;
    }
    if (min_api > api_version) {
        rt_log("xess: requires Vulkan %u.%u, instance is %u.%u", VK_API_VERSION_MAJOR(min_api),
               VK_API_VERSION_MINOR(min_api), VK_API_VERSION_MAJOR(api_version), VK_API_VERSION_MINOR(api_version));
        return;
    }
    for (uint32_t i = 0; i < n && names; i++) {
        if (!names[i]) continue;
        bool sup = false, have = false;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !std::strcmp(avail[a].extensionName, names[i]);
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !std::strcmp(ext[k], names[i]);
        if (!sup) {
            rt_log("xess: missing required instance extension %s", names[i]);
            return;
        }
        if (!have && *n_ext < cap) {
            ext[(*n_ext)++] = names[i];
            rt_log("xess: instance extension %s", names[i]);
        }
    }
    x.inst_ok = true;
}

void vk_xess_pre_device(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *avail, uint32_t n_avail,
                        const char **ext, uint32_t *n_ext, uint32_t cap) {
    if (!vk_xess_wanted() || !inst || !phys || !avail || !ext || !n_ext) return;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok) return;
    uint32_t n = 0;
    const char *const *names = nullptr;
    xess_result_t r = x.fn_dev_ext(inst, phys, &n, &names);
    if (r != XESS_RESULT_SUCCESS) {
        rt_log("xess: xessVKGetRequiredDeviceExtensions failed (%d: %s)", (int)r, xess_err(r));
        return;
    }
    for (uint32_t i = 0; i < n && names; i++) {
        if (!names[i]) continue;
        bool sup = false, have = false;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !std::strcmp(avail[a].extensionName, names[i]);
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !std::strcmp(ext[k], names[i]);
        if (!sup) {
            rt_log("xess: GPU lacks required device extension %s", names[i]);
            return;
        }
        if (!have && *n_ext < cap) {
            ext[(*n_ext)++] = names[i];
            rt_log("xess: device extension %s", names[i]);
        }
    }
    x.dev_ext_ok = true;
}

void vk_xess_device_features(VkInstance inst, VkPhysicalDevice phys, void **first_pnext) {
    if (!vk_xess_wanted() || !inst || !phys || !first_pnext || !*first_pnext) return;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok || !x.dev_ext_ok) return;
    void *chain = *first_pnext;
    xess_result_t r = x.fn_dev_feat(inst, phys, &chain);
    if (r != XESS_RESULT_SUCCESS || !chain) {
        rt_log("xess: xessVKGetRequiredDeviceFeatures failed (%d: %s)", (int)r, xess_err(r));
        return;
    }
    bool core[4] = {};
    VkPhysicalDeviceVulkan12Features *v12 = nullptr;
    VkPhysicalDeviceVulkan13Features *v13 = nullptr;
    for (auto *b = (VkBaseOutStructure *)chain; b; b = b->pNext) {
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) core[1] = true;
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES && !v12)
            v12 = (VkPhysicalDeviceVulkan12Features *)b;
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES && !v13)
            v13 = (VkPhysicalDeviceVulkan13Features *)b;
    }
    core[2] = v12 != nullptr;
    core[3] = v13 != nullptr;
    std::vector<VkStructureType> seen;
    VkBaseOutStructure *prev = nullptr;
    for (auto *b = (VkBaseOutStructure *)chain; b;) {
        VkBaseOutStructure *next = b->pNext;
        bool drop = std::find(seen.begin(), seen.end(), b->sType) != seen.end() || core[promoted_to(b->sType)];
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES && v12) {
            const auto *f = (const VkPhysicalDeviceShaderFloat16Int8Features *)b;
            v12->shaderFloat16 |= f->shaderFloat16;
            v12->shaderInt8 |= f->shaderInt8;
        }
        if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES && v13) {
            v13->shaderIntegerDotProduct |=
                ((const VkPhysicalDeviceShaderIntegerDotProductFeatures *)b)->shaderIntegerDotProduct;
        }
        if (drop) {
            if (prev) prev->pNext = next;
            else chain = next;
        } else {
            seen.push_back(b->sType);
            prev = b;
        }
        b = next;
    }
    *first_pnext = chain;
    x.dev_feat_ok = true;
}

void vk_xess_post_device(VkInstance inst, VkPhysicalDevice phys, VkDevice dev) {
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    x.inst = inst;
    x.phys = phys;
    x.dev = dev;
}

void vk_xess_shutdown(VkCtx *c) {
    (void)c;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    destroy_ctx_locked(x);
    x.inst = VK_NULL_HANDLE;
    x.phys = VK_NULL_HANDLE;
    x.dev = VK_NULL_HANDLE;
}

int vk_xess_is_xmx(void) { return is_intel_gpu() ? 1 : 0; }
uint64_t vk_xess_dispatches(void) { return X().eval_frames; }
const char *vk_xess_model_name(void) {
    if (!vk_xess_available())
        return is_intel_gpu() ? "Intel XeSS 2 (XMX - restart to activate)" : "Intel XeSS 2 (DP4a - restart to activate)";
    return is_intel_gpu() ? "Intel XeSS 2 (Hardware XMX Matrix)" : "Intel XeSS 2 (Universal DP4a)";
}

int vk_xess_eval_scene(VkCommandBuffer cb,
                       VkImage color_img, VkImageView color_view, VkFormat color_fmt, uint32_t color_w, uint32_t color_h,
                       VkImage depth_img, VkImageView depth_view, VkFormat depth_fmt, uint32_t depth_w, uint32_t depth_h,
                       VkImageAspectFlags depth_aspect,
                       VkImage mv_img, VkImageView mv_view, VkFormat mv_fmt, uint32_t mv_w, uint32_t mv_h,
                       VkImage out_img, VkImageView out_view, VkFormat out_fmt, uint32_t out_w, uint32_t out_h,
                       uint32_t in_w, uint32_t in_h, float jx, float jy, int reset, int depth_inverted) {
    if (!vk_xess_wanted() || !cb || !color_img || !color_view || !depth_img || !depth_view || !mv_img || !mv_view || !out_img || !out_view)
        return 0;
    XessState &x = X();
    std::lock_guard<std::mutex> lk(x.mu);
    if (!x.ok || !x.inst_ok || !x.dev_ext_ok || !x.dev_feat_ok || x.failed || !x.dev) return 0;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;

    bool hdr = (color_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || color_fmt == VK_FORMAT_R16G16B16A16_SFLOAT);
    if (!ensure_ctx_locked(x, out_w, out_h, hdr, depth_inverted != 0)) return 0;

    x.fn_vel_scale(x.ctx, 1.0f, 1.0f);

    VkImageAspectFlags dep_asp = depth_aspect ? depth_aspect : VK_IMAGE_ASPECT_DEPTH_BIT;
    constexpr VkAccessFlags2 kAny = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkImageMemoryBarrier2 pre[4] = {
        img_barrier(color_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(depth_img, dep_asp, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(mv_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        img_barrier(out_img, VK_IMAGE_ASPECT_COLOR_BIT, kAny, kAny,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    pre_dep.imageMemoryBarrierCount = 4;
    pre_dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cb, &pre_dep);

    xess_vk_execute_params_t ep{};
    ep.colorTexture = {color_view, color_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, color_fmt, color_w, color_h};
    ep.velocityTexture = {mv_view, mv_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, mv_fmt, mv_w, mv_h};
    ep.depthTexture = {depth_view, depth_img, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}, depth_fmt, depth_w, depth_h};
    ep.outputTexture = {out_view, out_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, out_fmt, out_w, out_h};
    ep.jitterOffsetX = jx;
    ep.jitterOffsetY = jy;
    ep.exposureScale = 1.0f;
    ep.resetHistory = (reset || x.eval_frames == 0) ? 1u : 0u;
    ep.inputWidth = in_w;
    ep.inputHeight = in_h;

    xess_result_t r = x.fn_exec(x.ctx, cb, &ep);

    VkImageMemoryBarrier2 post[4] = {
        img_barrier(color_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(depth_img, dep_asp, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(mv_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_SHADER_READ_BIT, kAny,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        img_barrier(out_img, VK_IMAGE_ASPECT_COLOR_BIT, kAny, kAny,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.imageMemoryBarrierCount = 4;
    post_dep.pImageMemoryBarriers = post;
    vkCmdPipelineBarrier2(cb, &post_dep);

    if (r != XESS_RESULT_SUCCESS) {
        static int errs = 0;
        if (errs++ < 5) rt_log("xess: xessVKExecute failed (%d: %s)", (int)r, xess_err(r));
        return 0;
    }

    x.eval_frames++;
    if (x.eval_frames == 1 || (x.eval_frames % 600) == 0) {
        rt_log("xess: Intel XeSS %s active (%ux%u -> %ux%u, fmt=%d, dep_fmt=%d, frames=%llu)", x.ver_str,
               in_w, in_h, out_w, out_h, (int)color_fmt, (int)depth_fmt, (unsigned long long)x.eval_frames);
    }
    return 1;
}

}  // extern "C"

#else  // Non-Windows: Intel publishes no Linux XeSS binary

extern "C" {
int vk_xess_wanted(void) { return 0; }
int vk_xess_available(void) { return 0; }
int vk_xess_is_xmx(void) { return 0; }
const char *vk_xess_model_name(void) { return "Intel XeSS 2 (Windows only)"; }
const char *vk_xess_version_str(void) { return ""; }
uint64_t vk_xess_dispatches(void) { return 0; }
void vk_xess_pre_instance(const VkExtensionProperties *a, uint32_t na, const char **e, uint32_t *ne, uint32_t c, uint32_t v) {
    (void)a; (void)na; (void)e; (void)ne; (void)c; (void)v;
}
void vk_xess_pre_device(VkInstance i, VkPhysicalDevice p, const VkExtensionProperties *a, uint32_t na, const char **e,
                        uint32_t *ne, uint32_t c) {
    (void)i; (void)p; (void)a; (void)na; (void)e; (void)ne; (void)c;
}
void vk_xess_device_features(VkInstance i, VkPhysicalDevice p, void **f) { (void)i; (void)p; (void)f; }
void vk_xess_post_device(VkInstance i, VkPhysicalDevice p, VkDevice d) { (void)i; (void)p; (void)d; }
void vk_xess_shutdown(VkCtx *c) { (void)c; }
int vk_xess_eval_scene(VkCommandBuffer cb,
                       VkImage ci, VkImageView cv, VkFormat cf, uint32_t cw, uint32_t ch,
                       VkImage di, VkImageView dv, VkFormat df, uint32_t dw, uint32_t dh, VkImageAspectFlags da,
                       VkImage mi, VkImageView mv, VkFormat mf, uint32_t mw, uint32_t mh,
                       VkImage oi, VkImageView ov, VkFormat of, uint32_t ow, uint32_t oh,
                       uint32_t iw, uint32_t ih, float jx, float jy, int rs, int inv) {
    (void)cb; (void)ci; (void)cv; (void)cf; (void)cw; (void)ch; (void)di; (void)dv; (void)df; (void)dw; (void)dh; (void)da;
    (void)mi; (void)mv; (void)mf; (void)mw; (void)mh; (void)oi; (void)ov; (void)of; (void)ow; (void)oh; (void)iw; (void)ih;
    (void)jx; (void)jy; (void)rs; (void)inv;
    return 0;
}
}

#endif
