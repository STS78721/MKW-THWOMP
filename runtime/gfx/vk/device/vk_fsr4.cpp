// SteelTemple AMD FidelityFX Super Resolution 4.1.2 & 3.1.6 Vulkan integration (Windows + Linux / Steam Deck)
// for MKW-THWOMP. Driven by vk_dlss.c using MKW's Tier-1 native engine depth + camera/object motion vectors + jitter.
//
// Windows: loads amd_fidelityfx_loader_vk.dll + amd_fidelityfx_upscaler_vk.dll (FidelityFX SDK 2.4.0, 4.1.2.4555).
// Linux / Steam Deck: loads native amd_fidelityfx_upscaler_vk.so or libffx_vk_linux.so + SDK 2.4.0 DLLs in fsr4/.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "api/include/ffx_api.h"
#include "api/include/ffx_api_types.h"
#include "api/include/vk/ffx_api_vk.h"
#include "upscalers/include/ffx_upscale.h"

#include "fsr4_models.h"
#include "vk_fsr4.h"

extern "C" {
#include "cfg.h"
#include "host.h"
#include "vk.h"
}

namespace {

using FfxvkLoadFn = int (*)(const char *);
using FfxvkErrorFn = const char *(*)();
using FfxvkModelFn = int (*)(const char *);

struct Fsr4State {
    std::mutex mu;
    bool tried = false;
    bool ok = false;
    bool want_fsr3 = false;
    bool using_native_linux_so = false;
    bool using_ffx_vk_linux = false;
    bool lite_standin = false;
    bool lite_active = false;
    bool failed = false;

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;

#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void *lib = nullptr;
#endif
    PfnFfxCreateContext fn_create = nullptr;
    PfnFfxDestroyContext fn_destroy = nullptr;
    PfnFfxQuery fn_query = nullptr;
    PfnFfxDispatch fn_dispatch = nullptr;
    FfxvkModelFn fn_linux_model = nullptr;

    uint64_t fsr4_id = 0;
    uint64_t fsr3_id = 0;
    uint64_t active_id = 0;
    char fsr4_ver[32] = {};
    char fsr3_ver[32] = {};
    char active_ver[48] = {};

    ffxContext ctx = nullptr;
    ffxCreateContextDescUpscale desc_upscale{};
    ffxCreateBackendVKDesc desc_backend{};
    ffxCreateContextDescUpscaleVersion desc_ver{};
    ffxOverrideVersion desc_override{};
#ifndef _WIN32
    ffxCreateBackendVKDesc_DEPRECATED desc_legacy_backend{};
    VkImage unit_exp_img = VK_NULL_HANDLE;
    VmaAllocation unit_exp_alloc = nullptr;
#endif
    uint32_t ctx_max_rw = 0, ctx_max_rh = 0;
    uint32_t ctx_ow = 0, ctx_oh = 0;
    int ctx_color_mode = -1; // 0 = linear LDR (RGBA8_SRGB), 1 = linear HDR (RGBA16F), 2 = non-linear sRGB UNORM
    bool ctx_want_lite = false;
    bool ctx_want_fsr3 = false;
    bool ctx_depth_inv = false;

    uint64_t eval_frames = 0;
};

Fsr4State &S() {
    static Fsr4State *s = new Fsr4State();
    return *s;
}

std::string exe_dir_str() {
#ifdef _WIN32
    char path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
    while (n && path[n - 1] != '\\' && path[n - 1] != '/') n--;
    if (n > 0) path[n - 1] = 0;
    return std::string(path);
#else
    char path[4096] = {};
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (n <= 0) return ".";
    path[n] = 0;
    char *sl = std::strrchr(path, '/');
    if (sl) *sl = 0;
    return std::string(path);
#endif
}

std::vector<std::string> candidate_dirs() {
    std::vector<std::string> out;
    auto push_unique = [&](const std::string &d) {
        if (d.empty()) return;
        for (const auto &x : out)
            if (x == d) return;
        out.push_back(d);
    };
    if (const char *e = cfg_get("MKW_FSR_DIR"); e && *e) push_unique(e);
    if (const char *e = std::getenv("MKW_FSR_DIR"); e && *e) push_unique(e);
    const std::string ex = exe_dir_str();
#ifdef _WIN32
    push_unique(ex);
    push_unique(ex + "\\fsr4");
    push_unique(ex + "\\bin");
#else
    push_unique(ex);
    push_unique(ex + "/fsr4");
    push_unique(ex + "/bin/fsr4");
    if (const char *appdir = std::getenv("APPDIR"); appdir && *appdir) {
        push_unique(std::string(appdir) + "/bin/fsr4");
        push_unique(std::string(appdir) + "/bin");
    }
#endif
    return out;
}

void *sym(const char *name) {
#ifdef _WIN32
    return reinterpret_cast<void *>(GetProcAddress(S().lib, name));
#else
    return dlsym(S().lib, name);
#endif
}

void on_ffx_message(uint32_t type, const wchar_t *msg) {
    char buf[512] = {};
#ifdef _WIN32
    if (msg) WideCharToMultiByte(CP_UTF8, 0, msg, -1, buf, (int)sizeof(buf) - 1, nullptr, nullptr);
#else
    if (msg) std::wcstombs(buf, msg, sizeof(buf) - 1);
#endif
    if (type == FFX_API_MESSAGE_TYPE_ERROR)
        rt_log("fsr4: AMD error: %s", buf);
    else if (std::getenv("MKW_FSR_DEBUG"))
        rt_log("fsr4: AMD warn: %s", buf);
}

void query_providers(Fsr4State &s, VkDeviceContext &dctx, std::string &listed_out) {
    listed_out.clear();
    s.fsr4_id = 0;
    s.fsr3_id = 0;
    s.fsr4_ver[0] = 0;
    s.fsr3_ver[0] = 0;

    ffxQueryDescGetVersions q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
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
            if (!s.fsr4_id || v[1] > best4[1] || (v[1] == best4[1] && v[2] > best4[2])) {
                std::memcpy(best4, v, sizeof best4);
                s.fsr4_id = ids[i];
                std::snprintf(s.fsr4_ver, sizeof s.fsr4_ver, "%u.%u.%u", v[0], v[1], v[2]);
            }
        } else if (v[0] == 3) {
            if (!s.fsr3_id || v[1] > best3[1] || (v[1] == best3[1] && v[2] > best3[2])) {
                std::memcpy(best3, v, sizeof best3);
                s.fsr3_id = ids[i];
                std::snprintf(s.fsr3_ver, sizeof s.fsr3_ver, "%u.%u.%u", v[0], v[1], v[2]);
            }
        }
    }
}

bool want_lite_model_cfg() {
    const char *m = cfg_value("MKW_FSR4_MODEL");
    return m && (!std::strcmp(m, "lite") || !std::strcmp(m, "int8_lite"));
}

bool load_locked(Fsr4State &s) {
    if (s.tried) return s.ok;
    s.tried = true;
    if (!s.dev || !s.phys) return false;

    const char *up = cfg_value("MKW_UPSCALER");
    s.want_fsr3 = (up && !std::strcmp(up, "fsr3"));
    const std::vector<std::string> dirs = candidate_dirs();
    std::string searched;

#ifdef _WIN32
    for (const std::string &dir : dirs) {
        if (!searched.empty()) searched += ", ";
        searched += dir;
        const std::string path = dir + "\\amd_fidelityfx_loader_vk.dll";
        if (GetFileAttributesA(path.c_str()) == INVALID_FILE_ATTRIBUTES) continue;
        const st_fsr4::KnownModule known = st_fsr4::load_known(dir);
        bool hooked = false;
        if (known.library && !known.result.providers.empty()) {
            hooked = st_fsr4::install(known.base, known.result, known.library);
            rt_log("fsr4: %s (%zu providers, lite=%d, hooked=%d)", known.note.c_str(),
                   known.result.providers.size(), (int)known.result.lite_present, (int)hooked);
        } else if (!known.note.empty()) {
            rt_log("fsr4: %s", known.note.c_str());
        }
        s.lib = LoadLibraryExA(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!s.lib) {
            rt_log("fsr4: failed to load %s (win32 err %lu)", path.c_str(), (unsigned long)GetLastError());
            continue;
        }
        rt_log("fsr4: loaded %s", path.c_str());
        (void)hooked;
        break;
    }
    if (!s.lib) {
        rt_log("fsr4: amd_fidelityfx_loader_vk.dll not found in [%s]", searched.c_str());
        return false;
    }
#else
    for (const std::string &dir : dirs) {
        if (!searched.empty()) searched += ", ";
        searched += dir;
        const std::string native_so = dir + "/amd_fidelityfx_upscaler_vk.so";
        if (access(native_so.c_str(), R_OK) == 0) {
            s.lib = dlopen(native_so.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (s.lib) {
                s.using_native_linux_so = true;
                rt_log("fsr4: loaded native Linux %s", native_so.c_str());
                break;
            }
            rt_log("fsr4: failed to dlopen %s: %s", native_so.c_str(), dlerror());
        }
    }
    if (!s.lib) {
        for (const std::string &dir : dirs) {
            const std::string bridge_so = dir + "/libffx_vk_linux.so";
            if (access(bridge_so.c_str(), R_OK) != 0) continue;
            s.lib = dlopen(bridge_so.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!s.lib) {
                rt_log("fsr4: failed to dlopen %s: %s", bridge_so.c_str(), dlerror());
                continue;
            }
            auto fn_load = reinterpret_cast<FfxvkLoadFn>(sym("ffxvkLoad"));
            auto fn_err = reinterpret_cast<FfxvkErrorFn>(sym("ffxvkError"));
            s.fn_linux_model = reinterpret_cast<FfxvkModelFn>(sym("ffxvkFsr4Model"));
            if (!fn_load) {
                rt_log("fsr4: %s missing ffxvkLoad symbol", bridge_so.c_str());
                dlclose(s.lib);
                s.lib = nullptr;
                continue;
            }
            std::string dll_dir = dir;
            for (const std::string &cand : dirs) {
                if (access((cand + "/amd_fidelityfx_loader_vk.dll").c_str(), R_OK) == 0 ||
                    access((cand + "/amd_fidelityfx_upscaler_vk.dll").c_str(), R_OK) == 0) {
                    dll_dir = cand;
                    break;
                }
            }
            if (fn_load(dll_dir.c_str()) != 0) {
                rt_log("fsr4: ffxvkLoad(%s) failed: %s", dll_dir.c_str(), fn_err ? fn_err() : "unknown");
                dlclose(s.lib);
                s.lib = nullptr;
                continue;
            }
            s.using_ffx_vk_linux = true;
            rt_log("fsr4: loaded AMD FidelityFX SDK 2.4.0 via %s (dlls=%s)", bridge_so.c_str(), dll_dir.c_str());
            break;
        }
    }
    if (!s.lib) {
        rt_log("fsr4: neither amd_fidelityfx_upscaler_vk.so nor libffx_vk_linux.so found in [%s]", searched.c_str());
        return false;
    }
#endif

    s.fn_create = reinterpret_cast<PfnFfxCreateContext>(sym("ffxCreateContext"));
    s.fn_destroy = reinterpret_cast<PfnFfxDestroyContext>(sym("ffxDestroyContext"));
    s.fn_query = reinterpret_cast<PfnFfxQuery>(sym("ffxQuery"));
    s.fn_dispatch = reinterpret_cast<PfnFfxDispatch>(sym("ffxDispatch"));
    if (!s.fn_create || !s.fn_destroy || !s.fn_query || !s.fn_dispatch) {
        rt_log("fsr4: library missing core FFX API entry points");
        return false;
    }

    VkDeviceContext dctx = {s.dev, s.phys, vkGetDeviceProcAddr};
    std::string listed;
    query_providers(s, dctx, listed);

    if (!s.want_fsr3 && !s.fsr4_id) {
#ifdef _WIN32
        if (st_fsr4::hook_installed() && st_fsr4::has_model(st_fsr4::MODEL_LITE)) {
            st_fsr4::set_model(st_fsr4::SELECT_LITE);
            std::string listed_lite;
            query_providers(s, dctx, listed_lite);
            if (s.fsr4_id) {
                s.lite_standin = true;
                s.lite_active = true;
                rt_log("fsr4: AMD native list [%s] had no FSR 4 for this GPU -> INT8 Lite stand-in active (%s)",
                       listed.c_str(), s.fsr4_ver);
                listed = listed_lite;
            } else {
                st_fsr4::set_model(st_fsr4::SELECT_AUTO);
            }
        }
#else
        if (s.using_ffx_vk_linux && s.fn_linux_model) {
            if (s.fn_linux_model("lite") == 0) {
                std::string listed_lite;
                query_providers(s, dctx, listed_lite);
                if (s.fsr4_id) {
                    s.lite_standin = true;
                    s.lite_active = true;
                    rt_log("fsr4: Steam Deck / Linux GPU [%s] -> FSR 4 INT8 Lite active (%s via ffx-vk-linux)",
                           listed.c_str(), s.fsr4_ver);
                    listed = listed_lite;
                } else {
                    s.fn_linux_model(nullptr);
                }
            }
        }
#endif
    }

    if (s.want_fsr3) {
        if (s.fsr3_id) {
            s.active_id = s.fsr3_id;
            std::snprintf(s.active_ver, sizeof s.active_ver, "%s", s.fsr3_ver);
        } else {
            rt_log("fsr4: FSR 3.1 requested but no 3.x provider available (listed: %s)", listed.c_str());
            return false;
        }
    } else if (s.fsr4_id) {
        s.active_id = s.fsr4_id;
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s%s", s.fsr4_ver, s.lite_active ? " Lite" : "");
    } else if (s.fsr3_id) {
        s.active_id = s.fsr3_id;
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s", s.fsr3_ver);
        rt_log("fsr4: no FSR 4 provider for this GPU; cleanly falling back to AMD FSR %s", s.fsr3_ver);
    } else {
        rt_log("fsr4: no compatible FSR 4 or FSR 3.1 provider listed (listed: %s)", listed.c_str());
        return false;
    }

    rt_log("fsr4: providers [%s] -> selected AMD FSR %s (id=%#llx)", listed.c_str(), s.active_ver,
           (unsigned long long)s.active_id);
    s.ok = true;
    return true;
}

void destroy_ctx_locked(Fsr4State &s) {
    if (!s.ctx) return;
    if (s.dev) {
        vk_queue_lock();
        vk_wait_device_idle(s.dev);
        vk_queue_unlock();
    }
    s.fn_destroy(&s.ctx, nullptr);
    s.ctx = nullptr;
    s.ctx_max_rw = s.ctx_max_rh = s.ctx_ow = s.ctx_oh = 0;
}

bool create_ctx_with_id_locked(Fsr4State &s, uint64_t version_id, uint32_t max_rw, uint32_t max_rh,
                               uint32_t ow, uint32_t oh, int color_mode, bool want_lite, bool depth_inv) {
    destroy_ctx_locked(s);

#ifdef _WIN32
    if (version_id == s.fsr4_id && st_fsr4::hook_installed() && st_fsr4::has_model(st_fsr4::MODEL_LITE)) {
        bool use_lite = s.lite_standin || want_lite;
        st_fsr4::set_model(use_lite ? st_fsr4::SELECT_LITE : st_fsr4::SELECT_AUTO);
        s.lite_active = use_lite;
    }
#else
    if (version_id == s.fsr4_id && s.using_ffx_vk_linux && s.fn_linux_model) {
        bool use_lite = s.lite_standin || want_lite;
        if (s.fn_linux_model(use_lite ? "lite" : nullptr) == 0) s.lite_active = use_lite;
    }
#endif

    std::memset(&s.desc_ver, 0, sizeof s.desc_ver);
    s.desc_ver.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    s.desc_ver.version = FFX_UPSCALER_VERSION;

    std::memset(&s.desc_override, 0, sizeof s.desc_override);
    s.desc_override.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    s.desc_override.header.pNext = &s.desc_ver.header;
    s.desc_override.versionId = version_id;

#ifndef _WIN32
    if (s.using_native_linux_so) {
        std::memset(&s.desc_legacy_backend, 0, sizeof s.desc_legacy_backend);
        s.desc_legacy_backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED;
        s.desc_legacy_backend.vkDevice = s.dev;
        s.desc_legacy_backend.vkPhysicalDevice = s.phys;
        s.desc_legacy_backend.vkDeviceProcAddr = vkGetDeviceProcAddr;
        s.desc_ver.header.pNext = &s.desc_legacy_backend.header;
    }
#endif

    std::memset(&s.desc_backend, 0, sizeof s.desc_backend);
    s.desc_backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    s.desc_backend.header.pNext = &s.desc_override.header;
    s.desc_backend.deviceContext = {s.dev, s.phys, vkGetDeviceProcAddr};

    std::memset(&s.desc_upscale, 0, sizeof s.desc_upscale);
    s.desc_upscale.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    s.desc_upscale.header.pNext = &s.desc_backend.header;
    s.desc_upscale.flags = FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION |
                           (depth_inv ? (FFX_UPSCALE_ENABLE_DEPTH_INVERTED | FFX_UPSCALE_ENABLE_DEPTH_INFINITE) : 0u);
    if (color_mode == 1)
        s.desc_upscale.flags |= FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    else if (color_mode == 2)
        s.desc_upscale.flags |= FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
    // color_mode == 0 (VK_FORMAT_R8G8B8A8_SRGB): hardware sRGB decode supplies linear [0,1] light to FFX.
    s.desc_upscale.maxRenderSize = {max_rw, max_rh};
    s.desc_upscale.maxUpscaleSize = {ow, oh};
    s.desc_upscale.fpMessage = &on_ffx_message;

    const auto t0 = std::chrono::steady_clock::now();
    ffxReturnCode_t rc = s.fn_create(&s.ctx, &s.desc_upscale.header, nullptr);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != FFX_API_RETURN_OK || !s.ctx) {
        if (s.ctx) {
            s.fn_destroy(&s.ctx, nullptr);
            s.ctx = nullptr;
        }
        rt_log("fsr4: ffxCreateContext failed (rc=%d, id=%#llx, %ux%u -> %ux%u, cm=%d)", (int)rc,
               (unsigned long long)version_id, max_rw, max_rh, ow, oh, color_mode);
        return false;
    }

    s.active_id = version_id;
    s.ctx_max_rw = max_rw;
    s.ctx_max_rh = max_rh;
    s.ctx_ow = ow;
    s.ctx_oh = oh;
    s.ctx_color_mode = color_mode;
    s.ctx_want_lite = want_lite;
    s.ctx_want_fsr3 = (version_id == s.fsr3_id && s.want_fsr3);
    s.ctx_depth_inv = depth_inv;

    ffxQueryGetProviderVersion pv{};
    pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    const char *pver = (s.fn_query(&s.ctx, &pv.header) == FFX_API_RETURN_OK && pv.versionName) ? pv.versionName : nullptr;
    if (pver) {
        bool is4 = (pver[0] == '4' && pver[1] == '.');
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s%s", pver, (is4 && s.lite_active) ? " Lite" : "");
    } else if (version_id == s.fsr4_id) {
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s%s", s.fsr4_ver, s.lite_active ? " Lite" : "");
    } else {
        std::snprintf(s.active_ver, sizeof s.active_ver, "%s", s.fsr3_ver);
    }

    FfxApiEffectMemoryUsage mem{};
    ffxQueryDescUpscaleGetGPUMemoryUsage mq{};
    mq.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE;
    mq.gpuMemoryUsageUpscaler = &mem;
    uint64_t mb = (s.fn_query(&s.ctx, &mq.header) == FFX_API_RETURN_OK) ? (mem.totalUsageInBytes >> 20) : 0;
    rt_log("fsr4: AMD FSR %s context ready (%ux%u -> %ux%u, cm=%d, invZ=%d, %.1f ms, %llu MiB VRAM)", s.active_ver,
           max_rw, max_rh, ow, oh, color_mode, (int)depth_inv, ms, (unsigned long long)mb);
    return true;
}

bool ensure_ctx_locked(Fsr4State &s, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, int color_mode, bool depth_inv) {
    bool want_lite = want_lite_model_cfg();
    bool want_fsr3 = vk_fsr4_is_fsr3_mode() != 0;
    s.want_fsr3 = want_fsr3;
    uint64_t want_id = want_fsr3 ? (s.fsr3_id ? s.fsr3_id : s.fsr4_id) : (s.fsr4_id ? s.fsr4_id : s.fsr3_id);
    if (!want_id) return false;
    if (s.ctx && s.ctx_ow == ow && s.ctx_oh == oh && s.ctx_color_mode == color_mode && s.ctx_depth_inv == depth_inv &&
        s.ctx_want_fsr3 == want_fsr3 && rw <= s.ctx_max_rw && rh <= s.ctx_max_rh &&
        (want_fsr3 || s.lite_standin || s.ctx_want_lite == want_lite))
        return true;

    uint32_t max_rw = std::max(rw, ow);
    uint32_t max_rh = std::max(rh, oh);
    if (create_ctx_with_id_locked(s, want_id, max_rw, max_rh, ow, oh, color_mode, want_lite, depth_inv)) return true;

    if (want_id != s.fsr3_id && s.fsr3_id) {
        rt_log("fsr4: FSR 4 context failed on this GPU/driver -> falling back to AMD FSR %s", s.fsr3_ver);
        s.lite_active = false;
        if (create_ctx_with_id_locked(s, s.fsr3_id, max_rw, max_rh, ow, oh, color_mode, false, depth_inv)) return true;
    }

    s.failed = true;
    return false;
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

#ifndef _WIN32
bool ensure_unit_exposure_locked(Fsr4State &s, VkCtx *c, VkCommandBuffer cb) {
    if (s.unit_exp_img) return true;
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R32_SFLOAT;
    ci.extent = {1, 1, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c->vma, &ci, &ai, &s.unit_exp_img, &s.unit_exp_alloc, nullptr) != VK_SUCCESS) return false;
    VkImageMemoryBarrier2 b0 = img_barrier(s.unit_exp_img, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkDependencyInfo d0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d0.imageMemoryBarrierCount = 1;
    d0.pImageMemoryBarriers = &b0;
    vkCmdPipelineBarrier2(cb, &d0);
    VkClearColorValue one{{1.0f, 0.0f, 0.0f, 0.0f}};
    VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, s.unit_exp_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &one, 1, &rng);
    VkImageMemoryBarrier2 b1 = img_barrier(s.unit_exp_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    d0.pImageMemoryBarriers = &b1;
    vkCmdPipelineBarrier2(cb, &d0);
    return true;
}
#endif

}  // namespace

extern "C" {

int vk_fsr4_wanted(void) {
    const char *up = cfg_value("MKW_UPSCALER");
    return up && (!std::strcmp(up, "fsr4") || !std::strcmp(up, "fsr3"));
}

int vk_fsr4_is_fsr3_mode(void) {
    const char *up = cfg_value("MKW_UPSCALER");
    return up && !std::strcmp(up, "fsr3");
}

void vk_fsr4_pre_device(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                        uint32_t cap) {
    if (!avail || !ext || !n_ext) return;
    static const char *const wanted[] = {
        "VK_KHR_compute_shader_derivatives",
        "VK_NV_compute_shader_derivatives",
        "VK_KHR_cooperative_matrix",
        "VK_AMD_device_coherent_memory",
    };
    for (const char *name : wanted) {
        bool sup = false;
        for (uint32_t a = 0; a < n_avail && !sup; a++) sup = !std::strcmp(avail[a].extensionName, name);
        if (!sup) continue;
        bool have = false;
        for (uint32_t k = 0; k < *n_ext && !have; k++) have = !std::strcmp(ext[k], name);
        if (!have && *n_ext < cap) {
            ext[(*n_ext)++] = name;
            rt_log("fsr4: enabled device extension %s", name);
        }
    }
}

void vk_fsr4_post_device(VkPhysicalDevice phys, VkDevice dev) {
    Fsr4State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    s.phys = phys;
    s.dev = dev;
    if (vk_fsr4_wanted()) load_locked(s);
}

void vk_fsr4_shutdown(VkCtx *c) {
    Fsr4State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    destroy_ctx_locked(s);
#ifndef _WIN32
    if (c && c->vma && s.unit_exp_img) {
        vmaDestroyImage(c->vma, s.unit_exp_img, s.unit_exp_alloc);
        s.unit_exp_img = VK_NULL_HANDLE;
        s.unit_exp_alloc = nullptr;
    }
#else
    (void)c;
#endif
    s.phys = VK_NULL_HANDLE;
    s.dev = VK_NULL_HANDLE;
}

int vk_fsr4_available(void) {
    Fsr4State &s = S();
    return (s.ok && !s.failed) ? 1 : 0;
}

int vk_fsr4_is_lite_standin(void) {
    return S().lite_standin ? 1 : 0;
}

const char *vk_fsr4_version_str(void) {
    Fsr4State &s = S();
    return (s.ok && !s.failed && s.active_ver[0]) ? s.active_ver : "";
}

int vk_fsr4_eval_scene(VkCommandBuffer cb,
                       VkImage color_img, VkFormat color_fmt, uint32_t color_w, uint32_t color_h, uint32_t color_usage,
                       VkImage depth_img, VkFormat depth_fmt, uint32_t depth_w, uint32_t depth_h, uint32_t depth_usage,
                       VkImageAspectFlags depth_aspect,
                       VkImage mv_img, VkFormat mv_fmt, uint32_t mv_w, uint32_t mv_h,
                       VkImage out_img, VkFormat out_fmt, uint32_t out_w, uint32_t out_h,
                       uint32_t in_w, uint32_t in_h, float jx, float jy, int reset, int depth_inverted, float dt_ms) {
    if (!vk_fsr4_wanted() || !cb || !color_img || !depth_img || !mv_img || !out_img) return 0;
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return 0;

    Fsr4State &s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.failed) return 0;
    if (!s.tried) {
        s.phys = c->phys;
        s.dev = c->device;
        if (!load_locked(s)) return 0;
    }
    if (!s.ok) return 0;
    if (in_w < 32 || in_h < 32 || out_w < 32 || out_h < 32) return 0;

    // VK_FORMAT_R8G8B8A8_SRGB supplies hardware-decoded linear [0,1] light (color_mode = 0).
    // Floating-point HDR formats use HDR + auto-exposure (color_mode = 1).
    // Plain UNORM sRGB uses NON_LINEAR_COLORSPACE (color_mode = 2).
    int color_mode = (color_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || color_fmt == VK_FORMAT_R16G16B16A16_SFLOAT)
                         ? 1
                     : (color_fmt == VK_FORMAT_R8G8B8A8_SRGB || color_fmt == VK_FORMAT_B8G8R8A8_SRGB)
                         ? 0
                         : 2;
    if (!ensure_ctx_locked(s, in_w, in_h, out_w, out_h, color_mode, depth_inverted != 0)) return 0;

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

    if (!(dt_ms > 0.1f && dt_ms < 250.0f)) dt_ms = 16.67f;
    int sharp_cfg = cfg_int("MKW_SHARPNESS");
    float sharp = (sharp_cfg > 0) ? std::min(1.0f, (float)sharp_cfg / 100.0f) : 0.0f;

    uint32_t out_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    uint32_t mv_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    ffxDispatchDescUpscale d{};
    d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    d.commandList = cb;
    d.color = make_ffx_res(color_img, color_fmt, color_w, color_h, color_usage,
                           FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
    d.depth = make_ffx_res(depth_img, depth_fmt, depth_w, depth_h, depth_usage,
                           FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
    d.motionVectors = make_ffx_res(mv_img, mv_fmt, mv_w, mv_h, mv_usage,
                                   FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
    d.output = make_ffx_res(out_img, out_fmt, out_w, out_h, out_usage,
                            FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, true);
#ifndef _WIN32
    if (s.using_native_linux_so && color_mode != 1 && ensure_unit_exposure_locked(s, c, cb)) {
        d.exposure = make_ffx_res(s.unit_exp_img, VK_FORMAT_R32_SFLOAT, 1, 1,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  FFX_API_RESOURCE_STATE_COMPUTE_READ, false);
    }
#endif
    d.jitterOffset = {jx, jy};
    d.motionVectorScale = {1.0f, 1.0f};
    d.renderSize = {in_w, in_h};
    d.upscaleSize = {out_w, out_h};
    d.enableSharpening = (sharp > 0.0f);
    d.sharpness = sharp;
    d.frameTimeDelta = dt_ms;
    d.preExposure = 1.0f;
    d.reset = (reset != 0) || (s.eval_frames == 0);
    d.cameraNear = 0.1f;
    d.cameraFar = depth_inverted ? FLT_MAX : 10000.0f;
    d.cameraFovAngleVertical = 0.8726646f;
    d.viewSpaceToMetersFactor = 1.0f;
    d.flags = (color_mode == 2) ? (uint32_t)FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB : 0u;

    ffxReturnCode_t rc = s.fn_dispatch(&s.ctx, &d.header);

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

    if (rc != FFX_API_RETURN_OK) {
        static int errs = 0;
        if (errs++ < 5) rt_log("fsr4: ffxDispatch failed (rc=%d)", (int)rc);
        return 0;
    }

    s.eval_frames++;
    if (s.eval_frames == 1 || (s.eval_frames % 600) == 0) {
        rt_log("fsr4: AMD FSR %s active (%ux%u -> %ux%u, fmt=%d, dep_fmt=%d, frames=%llu)", s.active_ver,
               in_w, in_h, out_w, out_h, (int)color_fmt, (int)depth_fmt, (unsigned long long)s.eval_frames);
    }
    return 1;
}

}  // extern "C"
