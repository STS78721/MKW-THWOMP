// The settings pages: the tab bar (L / R or Q / E switch tabs) and the rows of each tab over the cfg settings (core/base/cfg.h),
// shared by the in-game menu (ui/menu/menu.cpp) and the start screen (ui/launcher/launcher.cpp). Split from menu.cpp, whose look
// follows SavageWindRecomp's runtime/ui/menu.mm (MIT); the rows are option_rows.cpp's.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "ui/menu/binds_page.h"
#include "ui/menu/option_rows.h"
#include "ui/glyphs/glyphs.h"
#include "ui/menu/settings_tabs.h"

extern "C" {
#include "cfg.h"
#include "fs.h"
#include "input.h"
#include "input_map.h"
#include "platform/platform.h"
#include "sysinfo.h"
#include "ui/menu/menu.h"
#include "ui_text.h"
#include "vk_dlssnr.h"
#include "vk_fsr4.h"
#include "vk_fsr_fg.h"
#include "vk_xefg.h"
#include "vk_xess.h"
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
}

// ---- the lists the Screen and Game tabs build
enum { MAX_GPUS = 8 };
static char g_gpu_names[MAX_GPUS][VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
static int g_gpu_n = -1;   // -1: not listed yet
static bool g_gpu_nvidia[MAX_GPUS];   // THWOMP: vendor 0x10de (the start screen gates Reflex on it)
extern "C" struct VkCtx *vk_ctx(void);
extern "C" int vk_reflex_supported(void);
extern "C" int vk_antilag2_supported(void);
extern "C" int vk_dlss_active(void);
extern "C" int vk_upscaler_temporal_active(void);
extern "C" const char *vk_ctx_device_name(struct VkCtx *c);
extern "C" int vk_dlssg_loaded(void);   // THWOMP: DLSS frame generation (gfx/vk/device/vk_dlss.c)
extern "C" uint32_t vk_dlssg_max(void);
extern "C" uint32_t vk_dlssg_frames(void);
extern "C" uint32_t vk_dlssg_running(void);
extern "C" int vk_dlssg_preset_driver(int *own);
extern "C" int vk_dlssg_preset_write(int preset);
extern "C" uint32_t vk_dlssg_driver_mult(void);
extern "C" int gfx_window_lines(void);

static bool file_beside_exe(const char *name) {
    char exe[1024];
    if (!plat_exe_path(exe, sizeof exe)) return false;
    char *s = strrchr(exe, '\\'), *t = strrchr(exe, '/');
    if (t > s) s = t;
    if (!s || (size_t)(s - exe) + strlen(name) + 2 >= sizeof exe) return false;
    strcpy(s + 1, name);
    return plat_file_exists(exe) != 0;
}

// The Vulkan devices in vkEnumeratePhysicalDevices order, which MKW_GPU_INDEX counts in (vk_device.c pick_device).
void settings_list_gpus(VkInstance inst) {
    if (g_gpu_n >= 0) return;
    VkPhysicalDevice pd[MAX_GPUS];
    uint32_t n = MAX_GPUS;
    if (vkEnumeratePhysicalDevices(inst, &n, pd) < 0) n = 0;   // VK_INCOMPLETE keeps the first MAX_GPUS
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd[i], &p);
        snprintf(g_gpu_names[i], sizeof g_gpu_names[i], "%s", p.deviceName);
        g_gpu_nvidia[i] = p.vendorID == 0x10de;
    }
    g_gpu_n = (int)n;
}

// Window sizes: the common 16:9 sizes that fit the monitor, the 1920x1080 default and the current size.
static const int kSizes[][2] = {{1280, 720}, {1366, 768}, {1600, 900}, {1920, 1080}, {2560, 1440}, {3200, 1800},
                                {3840, 2160}};
enum { MAX_SIZES = sizeof kSizes / sizeof *kSizes + 1 };

static void row_window_size(void) {
    int sz[MAX_SIZES][2], n = 0, mw = 0, mh = 0, cw = 0, ch = 0;
    int have = gfx_window_monitor_size(&mw, &mh);
    int cur_ok = sscanf(cfg_value("MKW_WINDOW_SIZE"), "%dx%d", &cw, &ch) == 2;
    bool listed = false;
    for (size_t i = 0; i < sizeof kSizes / sizeof *kSizes; i++) {
        int w = kSizes[i][0], h = kSizes[i][1];
        bool cur = cur_ok && w == cw && h == ch;
        if (have && (w > mw || h > mh) && !cur && !(w == 1920 && h == 1080)) continue;
        listed |= cur;
        sz[n][0] = w, sz[n][1] = h, n++;
    }
    if (cur_ok && !listed) {   // the current size where its area puts it
        int at = n;
        while (at > 0 && (long)sz[at - 1][0] * sz[at - 1][1] > (long)cw * ch) at--;
        memmove(sz[at + 1], sz[at], sizeof sz[0] * (n - at));
        sz[at][0] = cw, sz[at][1] = ch, n++;
    }
    char vals[MAX_SIZES][24], shown[MAX_SIZES][32];
    const char *pv[MAX_SIZES], *pn[MAX_SIZES];
    for (int i = 0; i < n; i++) {
        snprintf(vals[i], sizeof vals[i], "%dx%d", sz[i][0], sz[i][1]);
        snprintf(shown[i], sizeof shown[i], "%d × %d", sz[i][0], sz[i][1]);   // U+00D7, the multiplication sign
        pv[i] = vals[i];
        pn[i] = shown[i];
    }
    opt_choice_list("MKW_WINDOW_SIZE", UI_MENU_WINDOW_SIZE, pv, pn, n, UI_MENU_WINDOW_SIZE_DESC);
}

static void row_gpu(void) {
    const char *vals[MAX_GPUS + 1], *names[MAX_GPUS + 1];
    char idx[MAX_GPUS][4];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GPU_AUTO);
    for (int i = 0; i < g_gpu_n; i++) {
        snprintf(idx[i], sizeof idx[i], "%d", i);
        vals[i + 1] = idx[i];
        names[i + 1] = g_gpu_names[i];
    }
    opt_choice_list("MKW_GPU_INDEX", UI_MENU_GPU, vals, names, g_gpu_n + 1, UI_MENU_GPU_DESC);
}

// The game language: one entry per language MKW ships (romfs/Mals: a Switch code that names it), each under its
// own name.
static void row_game_lang(void) {
    static const struct { const char *code; UiTextId name; } langs[] = {
        {"en-US", UI_MENU_LANGNAME_EN}, {"ja", UI_MENU_LANGNAME_JA}, {"fr", UI_MENU_LANGNAME_FR},
        {"de", UI_MENU_LANGNAME_DE}, {"it", UI_MENU_LANGNAME_IT}, {"es", UI_MENU_LANGNAME_ES},
        {"nl", UI_MENU_LANGNAME_NL}, {"pt", UI_MENU_LANGNAME_PT}, {"pt-BR", UI_MENU_LANGNAME_PT_BR},
        {"ru", UI_MENU_LANGNAME_RU},
        {"zh-CN", UI_MENU_LANGNAME_ZH_HANS}, {"zh-TW", UI_MENU_LANGNAME_ZH_HANT}, {"ko", UI_MENU_LANGNAME_KO},
        // ours, rebuilt over the game's Spanish (tools/i18n/game_texts.py)
        {"ca", UI_MENU_LANGNAME_CA}, {"gl", UI_MENU_LANGNAME_GL}, {"eu", UI_MENU_LANGNAME_EU},
        // added by updates (Polish 1.5.0, Thai 1.7.0): listed only when this copy of the game ships them
        {"pl", UI_MENU_LANGNAME_PL}, {"th", UI_MENU_LANGNAME_TH},
    };
    int n_langs = 0;
    for (const auto &l : langs)
        if ((strcmp(l.code, "pl") && strcmp(l.code, "th")) || romfs_has_language(l.code)) n_langs++;
    const int N = n_langs + 1;
    const char *vals[sizeof langs / sizeof *langs + 1], *names[sizeof langs / sizeof *langs + 1];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GAME_LANG_AUTO);
    const char *now = cfg_value("MKW_LANG");
    int cur = *now ? -1 : 0;
    // Prefer a dedicated row over a shared UI catalog. Aliases such as en-GB still show their language.
    int i = 1;
    for (const auto &l : langs) {
        if ((!strcmp(l.code, "pl") || !strcmp(l.code, "th")) && !romfs_has_language(l.code)) continue;
        vals[i] = l.code;
        names[i] = menu_text(l.name);
        if (!strcmp(now, vals[i])) cur = i;
        else if (cur < 0 && !strcmp(ui_text_lang(now), ui_text_lang(vals[i]))) cur = i;
        i++;
    }
    opt_choice_list("MKW_LANG", UI_MENU_GAME_LANG, vals, names, N, UI_MENU_GAME_LANG_DESC, cur);
}

// The menu's name of a MKW_VK_PRESENT mode (gfx_window_present_mode); NULL for another.
const char *settings_present_name(const char *mode) {
    static const struct { const char *mode; UiTextId name; } names[] = {
        {"mailbox", UI_MENU_PRESENT_MAILBOX}, {"fifo", UI_MENU_PRESENT_VSYNC}, {"immediate", UI_MENU_PRESENT_IMMEDIATE},
    };
    for (const auto &n : names)
        if (!strcmp(n.mode, mode)) return menu_text(n.name);
    return nullptr;
}

// "in use: VSync" under the Presentation value when the swapchain got another mode than the setting (a driver without
// mailbox gets fifo); NULL when they agree or before the first swapchain.
static const char *present_note(void) {
    const char *got = gfx_window_present_mode(), *name = settings_present_name(got);
    if (!*got || !strcmp(got, cfg_value("MKW_VK_PRESENT")) || !name) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PRESENT_IN_USE), name);
    return note;
}

// ---- the tabs
// THWOMP: Reflex shows only where it can work: in the game the driver has VK_NV_low_latency2; on the start screen
// (no device yet) the GPU the game will use is an NVIDIA one.
static bool reflex_available(void) {
    if (vk_ctx()) return vk_reflex_supported() != 0;
    int i = atoi(cfg_value("MKW_GPU_INDEX"));
    if (i < 0 || i >= g_gpu_n) i = 0;
    return g_gpu_n > 0 && g_gpu_nvidia[i];
}

static void tab_screen(float scale) {
    opt_begin("##screen", scale);
    static const UiTextId fs_modes[] = {UI_MENU_FULLSCREEN_WINDOWED, UI_MENU_FULLSCREEN_FULL,
                                        UI_MENU_FULLSCREEN_BORDERLESS};
    opt_choice("MKW_FULLSCREEN", UI_MENU_FULLSCREEN, fs_modes, 3, UI_MENU_FULLSCREEN_DESC);
#ifdef _WIN32
    static const UiTextId dwm[] = {UI_MENU_AUTO, UI_MENU_OFF, UI_MENU_ON};
    opt_choice("MKW_DWM_SAFE_FULLSCREEN", UI_MENU_DWM_SAFE, dwm, 3, UI_MENU_DWM_SAFE_DESC);
#endif
    row_window_size();
    static const UiTextId present[] = {UI_MENU_PRESENT_VSYNC, UI_MENU_PRESENT_MAILBOX, UI_MENU_PRESENT_IMMEDIATE};
    opt_choice("MKW_VK_PRESENT", UI_MENU_PRESENT, present, 3, UI_MENU_PRESENT_DESC, present_note());
    row_gpu();
    static const UiTextId perf[] = {UI_MENU_PERF_OFF, UI_MENU_PERF_FPS, UI_MENU_PERF_FULL};
    opt_choice("MKW_PERF_OVERLAY", UI_MENU_PERF_OVERLAY, perf, 3, UI_MENU_PERF_OVERLAY_DESC);
    {   // the game's present interval (core/boot/game.c), live
        static const char *const vals[] = {"auto", "30", "60"};
        const char *names[3] = {menu_text(UI_MENU_FPS_AUTO), "30", "60"};
        opt_choice_list("MKW_FPS", UI_MENU_FPS, vals, names, 3, UI_MENU_FPS_DESC);
    }
    opt_group(UI_MENU_GRAPHICS);
    static const UiTextId fit[] = {UI_MENU_PICTURE_FIT_KEEP, UI_MENU_PICTURE_FIT_STRETCH};
    opt_choice("MKW_PICTURE_FIT", UI_MENU_PICTURE_FIT, fit, 2, UI_MENU_PICTURE_FIT_DESC);
    {   // the game's own HDR picture on an HDR display (gfx/nvn/host/gfx_hdr.c), live
        static const char *const vals[] = {"auto", "off"};
        const char *names[2] = {menu_text(UI_MENU_FPS_AUTO), menu_text(UI_MENU_PERF_OFF)};
        opt_choice_list("MKW_HDR", UI_MENU_HDR, vals, names, 2, UI_MENU_HDR_DESC);
    }
    opt_end();
}

// The Quality presets: the values each one gives the four rows below it, in the order
// of kQualityKeys. Console is every row's default. The others are a first guess until each row's cost is measured on
// the Radeon 660M and the GTX 1050 Ti (its PLAN).
static const char *const kQualityKeys[] = {"MKW_ANISO", "MKW_TEX_QUALITY", "MKW_DETAIL_DISTANCE", "MKW_SHADOW_SIZE"};
static const struct { const char *name; const char *v[4]; } kPresets[] = {
    {"low", {"game", "quarter", "1", "1024"}},     {"medium", {"game", "half", "1.5", "2048"}},
    {"console", {"game", "full", "2", "console"}}, {"high", {"8", "full", "3", "4096"}},
    {"ultra", {"16", "full", "4", "4096"}},
};
enum { NPRESETS = sizeof kPresets / sizeof *kPresets };

// The preset whose values the four rows hold now; NPRESETS (Custom) when none.
static int quality_now(void) {
    for (int p = 0; p < NPRESETS; p++) {
        int k = 0;
        while (k < 4 && !strcmp(cfg_value(kQualityKeys[k]), kPresets[p].v[k])) k++;
        if (k == 4) return p;
    }
    return NPRESETS;
}

static void row_quality(void) {
    const char *vals[NPRESETS + 1], *names[NPRESETS + 1];
    static const UiTextId shown[] = {UI_MENU_DETAIL_LOW, UI_MENU_DETAIL_MEDIUM, UI_MENU_DETAIL_CONSOLE,
                                     UI_MENU_DETAIL_HIGH, UI_MENU_DETAIL_ULTRA};
    for (int p = 0; p < NPRESETS; p++) vals[p] = kPresets[p].name, names[p] = menu_text(shown[p]);
    vals[NPRESETS] = "custom", names[NPRESETS] = menu_text(UI_MENU_QUALITY_CUSTOM);
    if (!opt_choice_list("MKW_QUALITY", UI_MENU_QUALITY, vals, names, NPRESETS + 1, UI_MENU_QUALITY_DESC,
                         quality_now()))
        return;
    const char *picked = cfg_value("MKW_QUALITY");
    for (int p = 0; p < NPRESETS; p++)
        if (!strcmp(picked, kPresets[p].name))
            for (int k = 0; k < 4; k++) cfg_set(kQualityKeys[k], kPresets[p].v[k]);
}

// What the graphics card draws and how much: each row defaults to the console's.
// THWOMP colour profiles (gfx/vk/device/vk_color.c), as in STS78721's DKB build: a profile writes the four values;
// moving one of them makes the profile Custom.
static void rows_color(void) {
    static const struct { const char *name, *b, *c, *s, *g; } presets[] = {
        {"default", "0", "100", "100", "1"}, {"vivid", "0", "115", "135", "0.95"}, {"clarity", "2", "110", "115", "1"}};
    static const UiTextId names[] = {UI_MENU_COLOR_DEFAULT, UI_MENU_COLOR_VIVID, UI_MENU_COLOR_CLARITY,
                                     UI_MENU_COLOR_CUSTOM};
    opt_group(UI_MENU_COLOR);
    if (opt_choice("MKW_COLOR_PRESET", UI_MENU_COLOR_PRESET, names, 4, UI_MENU_COLOR_PRESET_DESC)) {
        const char *p = cfg_value("MKW_COLOR_PRESET");
        for (const auto &e : presets)
            if (!strcmp(p, e.name)) {
                cfg_set("MKW_COLOR_BRIGHTNESS", e.b), cfg_set("MKW_COLOR_CONTRAST", e.c);
                cfg_set("MKW_COLOR_SATURATION", e.s), cfg_set("MKW_COLOR_GAMMA", e.g);
                cfg_save();
            }
    }
    bool moved = opt_slider("MKW_COLOR_BRIGHTNESS", UI_MENU_COLOR_BRIGHTNESS, -30, 30, UI_MENU_COLOR_BRIGHTNESS_DESC, 1,
                            "%+.0f %%");
    moved |= opt_slider("MKW_COLOR_CONTRAST", UI_MENU_COLOR_CONTRAST, 70, 150, UI_MENU_COLOR_CONTRAST_DESC, 5, "%.0f %%");
    moved |= opt_slider("MKW_COLOR_SATURATION", UI_MENU_COLOR_SATURATION, 50, 200, UI_MENU_COLOR_SATURATION_DESC, 5,
                        "%.0f %%");
    moved |= opt_slider("MKW_COLOR_GAMMA", UI_MENU_COLOR_GAMMA, 0.8f, 1.2f, UI_MENU_COLOR_GAMMA_DESC, 0.02f, "%.2f");
    if (moved && strcmp(cfg_value("MKW_COLOR_PRESET"), "custom")) {
        cfg_set("MKW_COLOR_PRESET", "custom");
        cfg_save();
    }
}

// THWOMP: Multi-vendor upscaling stack (no artificial hiding): NVIDIA DLSS 4/4.5, AMD FSR 4.1.2 & FSR 3.1.6,
// Intel XeSS 2/3, AMD FSR 1.0, NVIDIA NIS, MAKO Spatial, Bilinear, and Native Off.
static bool dlss_offered(void) {
    static int have = -1;
    if (have < 0) have = file_beside_exe("sl.interposer.dll") ? 1 : 0;
    if (!have) return false;
    const char *name = nullptr;
    if (struct VkCtx *c = vk_ctx()) name = vk_ctx_device_name(c);
    else {
        int i = atoi(cfg_value("MKW_GPU_INDEX"));
        if (i < 0 || i >= g_gpu_n) i = 0;
        if (g_gpu_n > 0 && g_gpu_nvidia[i]) name = g_gpu_names[i];
    }
    return name && strstr(name, "RTX");
}

static bool fsr4_offered(void) {
    if (vk_ctx()) return vk_fsr4_available() != 0;
#ifdef _WIN32
    return file_beside_exe("amd_fidelityfx_loader_vk.dll") || file_beside_exe("amd_fidelityfx_upscaler_vk.dll");
#else
    return file_beside_exe("amd_fidelityfx_upscaler_vk.so") || file_beside_exe("bin/fsr4/libffx_vk_linux.so");
#endif
}

static bool xess_offered(void) {
#ifdef _WIN32
    if (vk_ctx()) return vk_xess_available() != 0;
    return file_beside_exe("libxess.dll");
#else
    return false;
#endif
}

static bool fsr_fg_offered(void) {
#ifdef _WIN32
    if (vk_ctx()) return vk_fsr_fg_available() != 0;
    return file_beside_exe("amd_fidelityfx_framegeneration_vk.dll");
#else
    return false;
#endif
}

static bool xefg_offered(void) {
#ifdef _WIN32
    if (vk_ctx()) return vk_xefg_available() != 0;
    return file_beside_exe("libxess_fg.dll");
#else
    return false;
#endif
}

static bool xell_offered(void) {
#ifdef _WIN32
    if (vk_ctx()) return vk_xell_available() != 0;
    return file_beside_exe("libxell.dll");
#else
    return false;
#endif
}

static bool dlssnr_file_present(void) {
    if (vk_ctx()) return vk_dlssnr_state() != DLSSNR_NO_FILE;
    return file_beside_exe("nvngx_dlssnr.dll");
}

static bool is_temporal_name(const char *u) {
    return u && (!strcmp(u, "dlss") || !strcmp(u, "fsr4") || !strcmp(u, "fsr3") || !strcmp(u, "xess"));
}

static bool temporal_sets_resolution(void) {
    const char *u = cfg_value("MKW_UPSCALER");
    if (!strcmp(u, "dlss")) return dlss_offered();
    if (!strcmp(u, "fsr4") || !strcmp(u, "fsr3")) return fsr4_offered();
    if (!strcmp(u, "xess")) return xess_offered();
    return false;
}

static void rows_upscaler(void) {
    bool dlss = dlss_offered(), fsr4 = fsr4_offered(), xess = xess_offered();
    const char *up = cfg_value("MKW_UPSCALER");
    const char *vals[10], *names[10];
    int n = 0;
    vals[n] = "fsr";      names[n++] = menu_text(UI_MENU_UPSCALER_FSR);
    if (fsr4 || !strcmp(up, "fsr4")) { vals[n] = "fsr4"; names[n++] = menu_text(UI_MENU_UPSCALER_FSR4); }
    if (fsr4 || !strcmp(up, "fsr3")) { vals[n] = "fsr3"; names[n++] = menu_text(UI_MENU_UPSCALER_FSR3); }
    if (xess || !strcmp(up, "xess")) { vals[n] = "xess"; names[n++] = menu_text(UI_MENU_UPSCALER_XESS); }
    if (dlss || !strcmp(up, "dlss")) { vals[n] = "dlss"; names[n++] = menu_text(UI_MENU_UPSCALER_DLSS); }
    vals[n] = "nis";      names[n++] = menu_text(UI_MENU_UPSCALER_NIS);
    vals[n] = "mako";     names[n++] = menu_text(UI_MENU_UPSCALER_MAKO);
    vals[n] = "bilinear"; names[n++] = menu_text(UI_MENU_UPSCALER_BILINEAR);
    vals[n] = "off";      names[n++] = menu_text(UI_MENU_UPSCALER_OFF);

    // chosen in the game but not running: Streamline / temporal MV captures start with the game
    const char *note = nullptr;
    if (dlss && !strcmp(up, "dlss") && vk_ctx() && !vk_dlss_active()) note = menu_text(UI_MENU_DLSS_RESTART);
    opt_choice_list("MKW_UPSCALER", UI_MENU_UPSCALER, vals, names, n, UI_MENU_UPSCALER_DESC, -1, note);

    if (!strcmp(up, "fsr") || !strcmp(up, "fsr4") || !strcmp(up, "fsr3") || !strcmp(up, "nis") || !strcmp(up, "mako"))
        opt_slider("MKW_SHARPNESS", UI_MENU_SHARPNESS, 0, 100, UI_MENU_SHARPNESS_DESC, 5, "%.0f %%");

    if (dlss && !strcmp(up, "dlss")) {
        static const UiTextId models[] = {UI_MENU_DLSS_TRANSFORMER, UI_MENU_DLSS_TRANSFORMER2, UI_MENU_DLSS_CNN};
        opt_choice("MKW_DLSS_MODEL", UI_MENU_DLSS_MODEL, models, 3, UI_MENU_DLSS_MODEL_DESC);
    } else if (fsr4 && !strcmp(up, "fsr4")) {
        static const UiTextId fmodels[] = {UI_MENU_FSR4_AUTO, UI_MENU_FSR4_LITE};
        opt_choice("MKW_FSR4_MODEL", UI_MENU_FSR4_MODEL, fmodels, 2, UI_MENU_FSR4_MODEL_DESC);
    }

    if (temporal_sets_resolution()) {
        // Unified 6-preset temporal scaling (Golden Rule §10): sets internal render resolution on restart
        static const UiTextId qn[] = {UI_MENU_DLSS_DLAA, UI_MENU_DLSS_ULTRA_Q, UI_MENU_DLSS_Q,
                                      UI_MENU_DLSS_BALANCED, UI_MENU_DLSS_PERF, UI_MENU_DLSS_ULTRA};
        static char size[32];
        int lines = romfs_dlss_lines(cfg_value("MKW_DLSS_QUALITY"));
        if (lines > 0) snprintf(size, sizeof size, menu_text(UI_MENU_OV_FMT_SIZE), (unsigned)(lines * 16 / 9), (unsigned)lines);
        opt_choice("MKW_DLSS_QUALITY", UI_MENU_DLSS_QUALITY, qn, 6, UI_MENU_DLSS_QUALITY_DESC, lines > 0 ? size : nullptr);
    }
}

// THWOMP: NVIDIA DLSS frame generation (gfx/vk/device/vk_dlss.c). Its plugin loads at start: once the game runs, what it
// reports (loaded, the most frames); before that, or with the other type chosen, the GPU's name: an RTX 40 makes 2x, an
// RTX 50 more (4x shown until the plugin says).
static int gpu_rtx_series(void) {
    const char *name = nullptr;
    if (struct VkCtx *c = vk_ctx()) name = vk_ctx_device_name(c);
    else {
        int i = atoi(cfg_value("MKW_GPU_INDEX"));
        if (i < 0 || i >= g_gpu_n) i = 0;
        if (g_gpu_n > 0 && g_gpu_nvidia[i]) name = g_gpu_names[i];
    }
    const char *r = name ? strstr(name, "RTX ") : nullptr;
    if (!r) return 0;
    int n = atoi(r + 4);   // "RTX 4070" -> 4070, "RTX 5070 Ti" -> 5070, "RTX PRO 6000 Blackwell": 0
    if (n >= 1000) return n / 100 / 10 * 10;   // 40, 50, 60
    return name && strstr(name, "Blackwell") ? 50 : name && strstr(name, " Ada") ? 40 : 0;
}
static bool dlssg_offered(void) {
    if (!dlss_offered()) return false;
    if (vk_ctx() && vk_dlssg_loaded()) return true;
    return gpu_rtx_series() >= 40;
}
static unsigned dlssg_max(void) {
    if (vk_ctx() && vk_dlssg_loaded() && vk_dlssg_max()) return vk_dlssg_max();
    return gpu_rtx_series() >= 50 ? 4 : 2;
}
static const char *const dlssg_preset_vals[] = {"default", "a", "b", "c"};
static const UiTextId dlssg_preset_names[] = {UI_MENU_DLSSG_PRESET_DEFAULT, UI_MENU_DLSSG_PRESET_A, UI_MENU_DLSSG_PRESET_B,
                                              UI_MENU_DLSSG_PRESET_C};
static int dlssg_preset_index(const char *v) {
    for (int i = 0; i < 4; i++)
        if (!strcmp(v, dlssg_preset_vals[i])) return i;
    return 0;
}

// The Frame generation group: THWOMP Optical Flow, NVIDIA DLSS-G (including cross-vendor SR!), AMD FSR-FG, Intel XeSS-FG
static void rows_framegen(void) {
    bool offered_dlss = dlssg_offered(), offered_fsr = fsr_fg_offered(), offered_xess = xefg_offered();
    const char *ft = cfg_value("MKW_FRAMEGEN_TYPE");
    bool dlss_type = !strcmp(ft, "dlss"), fsr_type = !strcmp(ft, "fsr"), xess_type = !strcmp(ft, "xess");
    {
        const char *vals[4], *names[4];
        int n = 0;
        vals[n] = "thwomp"; names[n++] = menu_text(UI_MENU_FG_TYPE_THWOMP);
        if (offered_dlss || dlss_type) { vals[n] = "dlss"; names[n++] = menu_text(UI_MENU_FG_TYPE_DLSS); }
        if (offered_fsr || fsr_type)   { vals[n] = "fsr";  names[n++] = menu_text(UI_MENU_FG_TYPE_FSR); }
        if (offered_xess || xess_type) { vals[n] = "xess"; names[n++] = menu_text(UI_MENU_FG_TYPE_XESS); }
        const char *note = dlss_type && offered_dlss && vk_ctx() && !vk_dlssg_loaded() ? menu_text(UI_MENU_DLSSG_RESTART) : nullptr;
        opt_choice_list("MKW_FRAMEGEN_TYPE", UI_MENU_FG_TYPE, vals, names, n, UI_MENU_FG_TYPE_DESC, -1, note);
    }
    if (dlss_type && offered_dlss) {
        static const char *const vals[] = {"off", "2", "3", "4", "5", "6"};
        const char *names[6] = {menu_text(UI_MENU_PERF_OFF), "2x", "3x", "4x", "5x", "6x"};
        unsigned mx = dlssg_max();
        int n = mx >= 6 ? 6 : mx >= 5 ? 5 : mx >= 4 ? 4 : mx >= 3 ? 3 : 2;
        unsigned shown_max = mx >= 2 ? mx : 2;
        static char note[96];
        uint32_t drv = vk_dlssg_driver_mult();
        if (drv) snprintf(note, sizeof note, menu_text(UI_MENU_DLSSG_BY_DRIVER), (unsigned)drv);
        else snprintf(note, sizeof note, menu_text(UI_MENU_DLSSG_MAX), shown_max);
        opt_choice_list("MKW_DLSSG", UI_MENU_DLSSG, vals, names, n, UI_MENU_DLSSG_DESC, -1, note);
        {
            const char *pnames[4];
            for (int i = 0; i < 4; i++) pnames[i] = menu_text(dlssg_preset_names[i]);
            static char pnote[96];
            int own = 0, drv_p = vk_dlssg_preset_driver(&own);
            if (drv_p >= 0 && drv_p < 4) snprintf(pnote, sizeof pnote, menu_text(UI_MENU_DLSSG_PRESET_DRIVER), pnames[drv_p]);
            if (opt_choice_list("MKW_DLSSG_PRESET", UI_MENU_DLSSG_PRESET, dlssg_preset_vals, pnames, 4, UI_MENU_DLSSG_PRESET_DESC,
                                -1, drv_p >= 0 && drv_p < 4 ? pnote : nullptr))
                vk_dlssg_preset_write(dlssg_preset_index(cfg_value("MKW_DLSSG_PRESET")));
        }
        opt_text(UI_MENU_FG_DLSS_ABOUT);
        return;
    }
    if (fsr_type && offered_fsr) {
        static const char *const vals[] = {"off", "2"};
        const char *names[2] = {menu_text(UI_MENU_PERF_OFF), "2x"};
        const char *cur_v = cfg_value("MKW_FRAMEGEN");
        int cur = !strcmp(cur_v, "off") ? 0 : 1;
        opt_choice_list("MKW_FRAMEGEN", UI_MENU_FRAMEGEN, vals, names, 2, UI_MENU_FRAMEGEN_DESC, cur);
        opt_text(UI_MENU_FG_FSR_ABOUT);
        return;
    }
    if (xess_type && offered_xess) {
        static const char *const vals[] = {"off", "2", "3", "4"};
        const char *names[4] = {menu_text(UI_MENU_PERF_OFF), "2x", "3x", "4x"};
        uint32_t max_i = vk_ctx() ? vk_xefg_max_interpolations() : 3;
        int n = max_i >= 3 ? 4 : max_i >= 2 ? 3 : 2;
        const char *cur_v = cfg_value("MKW_FRAMEGEN");
        int cur = !strcmp(cur_v, "off") ? 0 : !strcmp(cur_v, "4") ? 3 : !strcmp(cur_v, "3") ? 2 : 1;
        if (cur >= n) cur = n - 1;
        opt_choice_list("MKW_FRAMEGEN", UI_MENU_FRAMEGEN, vals, names, n, UI_MENU_FRAMEGEN_DESC, cur);
        opt_text(UI_MENU_FG_XESS_ABOUT);
        return;
    }
    // THWOMP optical-flow frame generation (any GPU), live
    static const char *const vals[] = {"off", "auto", "2", "3", "4"};
    const char *names[5] = {menu_text(UI_MENU_PERF_OFF), menu_text(UI_MENU_FPS_AUTO), "2x", "3x", "4x"};
    opt_choice_list("MKW_FRAMEGEN", UI_MENU_FRAMEGEN, vals, names, 5, UI_MENU_FRAMEGEN_DESC);
    opt_text(UI_MENU_FG_THWOMP);
}

static void rows_dlss5(void) {
    bool is_rtx = dlss_offered() || !strcmp(cfg_value("MKW_DLSS5"), "on");
    if (!is_rtx) return;
    opt_group(UI_MENU_GROUP_DLSS5);
    bool have_dll = dlssnr_file_present();
    bool on = !strcmp(cfg_value("MKW_DLSS5"), "on");
    static const UiTextId yn[] = {UI_MENU_OFF, UI_MENU_ON};
    if (!have_dll && !on) opt_disable_next(UI_MENU_DLSS5_MISSING);
    opt_choice("MKW_DLSS5", UI_MENU_DLSS5, yn, 2, UI_MENU_DLSS5_DESC);
    if (!on) return;
    {
        static const char *const vals[] = {"auto", "1", "2", "3"};
        const char *names[4] = {menu_text(UI_MENU_AUTO), "1", "2", "3"};
        opt_choice_list("MKW_DLSS5_PRESET", UI_MENU_DLSS5_PRESET, vals, names, 4, UI_MENU_DLSS5_PRESET_DESC);
    }
    static const UiTextId styles[] = {UI_MENU_DLSS5_STYLE_DEFAULT, UI_MENU_DLSS5_STYLE_NATURAL,
                                      UI_MENU_DLSS5_STYLE_CINEMATIC};
    opt_choice("MKW_DLSS5_STYLE", UI_MENU_DLSS5_STYLE, styles, 3, UI_MENU_DLSS5_STYLE_DESC);
    opt_slider("MKW_DLSS5_INTENSITY", UI_MENU_DLSS5_INTENSITY, 0, 200, UI_MENU_DLSS5_INTENSITY_DESC, 5, "%.0f %%");
    opt_slider("MKW_DLSS5_STRUCTURE", UI_MENU_DLSS5_STRUCTURE, 0, 200, UI_MENU_DLSS5_STRUCTURE_DESC, 5, "%.0f %%");
    opt_slider("MKW_DLSS5_TONE", UI_MENU_DLSS5_TONE, 0, 200, UI_MENU_DLSS5_TONE_DESC, 5, "%.0f %%");
}

static void tab_graphics(float scale) {
    opt_begin("##graphics", scale);
    {   // the game's internal render resolution (sdk/fs/romfs_res.c), read at start
        static const char *const vals[] = {"original", "540", "720", "900", "1080", "1440", "2160"};   // 2160: issue #55
        const char *names[7] = {menu_text(UI_MENU_RESOLUTION_ORIGINAL), "540p", "720p", "900p", "1080p", "1440p", "2160p"};
        if (temporal_sets_resolution()) opt_disable_next(UI_MENU_RESOLUTION_BY_DLSS);   // THWOMP: temporal upscaler sets it
        opt_choice_list("MKW_RESOLUTION", UI_MENU_RESOLUTION, vals, names, 7, UI_MENU_RESOLUTION_DESC);
    }
    {   // the cameras' aspect and the output's width (core/boot/patches.c, set aspect), read at start
        static const char *const vals[] = {"16:9", "window", "21:9", "32:9", "48:9"};   // 48:9: three screens, #264
        const char *names[5] = {"16:9", menu_text(UI_MENU_ASPECT_WINDOW), "21:9", "32:9", "48:9"};
        opt_choice_list("MKW_ASPECT", UI_MENU_ASPECT, vals, names, 5, UI_MENU_ASPECT_DESC);
    }
    row_quality();
    {   // a floor on anisotropic filtering (gfx/vk/tex/vk_tex_slots.c make_sampler)
        static const char *const vals[] = {"game", "2", "4", "8", "16"};
        const char *names[5] = {menu_text(UI_MENU_ANISO_GAME), "2x", "4x", "8x", "16x"};
        opt_choice_list("MKW_ANISO", UI_MENU_ANISO, vals, names, 5, UI_MENU_ANISO_DESC);
    }
    static const UiTextId texq[] = {UI_MENU_TEX_QUALITY_FULL, UI_MENU_TEX_QUALITY_HALF, UI_MENU_TEX_QUALITY_QUARTER};
    opt_choice("MKW_TEX_QUALITY", UI_MENU_TEX_QUALITY, texq, 3, UI_MENU_TEX_QUALITY_DESC);
    {   // the game's LODDistanceRatio (sdk/fs/romfs_res.c), 2 on the console
        static const char *const vals[] = {"1", "1.5", "2", "3", "4"};
        const char *names[5] = {menu_text(UI_MENU_DETAIL_LOW), menu_text(UI_MENU_DETAIL_MEDIUM),
                                menu_text(UI_MENU_DETAIL_CONSOLE), menu_text(UI_MENU_DETAIL_HIGH),
                                menu_text(UI_MENU_DETAIL_ULTRA)};
        opt_choice_list("MKW_DETAIL_DISTANCE", UI_MENU_DETAIL, vals, names, 5, UI_MENU_DETAIL_DESC);
    }
    {   // the cascaded shadow map size (core/boot/patches.c, set shadow)
        static const char *const vals[] = {"console", "1024", "2048", "3072", "4096"};
        const char *names[5] = {menu_text(UI_MENU_DETAIL_CONSOLE), "1024", "2048", "3072", "4096"};
        opt_choice_list("MKW_SHADOW_SIZE", UI_MENU_SHADOW, vals, names, 5, UI_MENU_SHADOW_DESC);
    }
    static const UiTextId mode[] = {UI_MENU_MODE_DOCKED, UI_MENU_MODE_HANDHELD};
    opt_choice("MKW_OPERATION_MODE", UI_MENU_OPERATION_MODE, mode, 2, UI_MENU_OPERATION_MODE_DESC);
    opt_end();
}

// THWOMP: the Advanced graphics tab: what the port adds to the game's picture (upscalers, frame generation, Reflex,
// colour profiles), with a line on top saying what runs now (a choice that waits for a restart says so)
static void advg_status(void) {
    static const UiTextId qn[] = {UI_MENU_DLSS_DLAA, UI_MENU_DLSS_ULTRA_Q, UI_MENU_DLSS_Q,
                                  UI_MENU_DLSS_BALANCED, UI_MENU_DLSS_PERF, UI_MENU_DLSS_ULTRA};
    static const char *const qv[] = {"dlaa", "ultra_quality", "quality", "balanced", "performance", "ultra"};
    char up[160], fg[160], all[440];
    const char *u = cfg_value("MKW_UPSCALER");
    int q = 2;
    for (int i = 0; i < 6; i++)
        if (!strcmp(cfg_value("MKW_DLSS_QUALITY"), qv[i])) q = i;
    int lines = romfs_render_lines(), wl = gfx_window_lines();
    if (!strcmp(u, "dlss") && vk_ctx() && vk_dlss_active()) {
        snprintf(up, sizeof up, menu_text(UI_MENU_ADVG_DLSS), menu_text(qn[q]), (unsigned)(lines * 16 / 9),
                 (unsigned)lines, (unsigned)(wl * 16 / 9), (unsigned)wl);
    } else if (!strcmp(u, "dlss")) {
        snprintf(up, sizeof up, "%s", menu_text(UI_MENU_ADVG_DLSS_RESTART));
    } else if ((!strcmp(u, "fsr4") || !strcmp(u, "fsr3")) && vk_ctx() && vk_fsr4_available()) {
        const char *ver = vk_fsr4_version_str();
        char label[64];
        snprintf(label, sizeof label, "AMD FSR %s", (ver && *ver) ? ver : (!strcmp(u, "fsr3") ? "3.1" : "4"));
        snprintf(up, sizeof up, menu_text(UI_MENU_ADVG_TEMPORAL), label, menu_text(qn[q]),
                 (unsigned)(lines * 16 / 9), (unsigned)lines, (unsigned)(wl * 16 / 9), (unsigned)wl);
    } else if (!strcmp(u, "xess") && vk_ctx() && vk_xess_available()) {
        snprintf(up, sizeof up, menu_text(UI_MENU_ADVG_TEMPORAL), "Intel XeSS", menu_text(qn[q]),
                 (unsigned)(lines * 16 / 9), (unsigned)lines, (unsigned)(wl * 16 / 9), (unsigned)wl);
    } else if (!strcmp(u, "nis")) {
        snprintf(up, sizeof up, "%s", menu_text(UI_MENU_ADVG_NIS));
    } else if (!strcmp(u, "mako")) {
        snprintf(up, sizeof up, "%s", menu_text(UI_MENU_ADVG_MAKO));
    } else if (!strcmp(u, "off")) {
        snprintf(up, sizeof up, "%s", menu_text(UI_MENU_ADVG_OFF));
    } else {
        snprintf(up, sizeof up, "%s", menu_text(!strcmp(u, "bilinear") ? UI_MENU_ADVG_BILINEAR : UI_MENU_ADVG_FSR));
    }
    const char *f = cfg_value("MKW_FRAMEGEN");
    const char *ft = cfg_value("MKW_FRAMEGEN_TYPE");
    if (!strcmp(ft, "dlss") && dlssg_offered()) {
        uint32_t frames = vk_ctx() && vk_dlssg_loaded() ? vk_dlssg_frames() : 0;
        int drv = vk_dlssg_preset_driver(nullptr);
        int p = drv >= 0 && drv < 4 ? drv : dlssg_preset_index(cfg_value("MKW_DLSSG_PRESET"));
        char m[64];
        uint32_t dm = vk_dlssg_driver_mult();
        if (dm && dm != frames + 1) snprintf(m, sizeof m, menu_text(UI_MENU_DLSSG_BY_DRIVER), (unsigned)dm);
        else snprintf(m, sizeof m, "%ux", (unsigned)frames + 1);
        if (!vk_ctx() || !vk_dlssg_loaded()) snprintf(fg, sizeof fg, "%s", menu_text(UI_MENU_ADVG_DLSSG_RESTART));
        else if (!frames) snprintf(fg, sizeof fg, "%s", menu_text(UI_MENU_ADVG_FG_OFF));
        else if (vk_dlssg_running()) snprintf(fg, sizeof fg, menu_text(UI_MENU_ADVG_DLSSG), m, menu_text(dlssg_preset_names[p]));
        else snprintf(fg, sizeof fg, menu_text(UI_MENU_ADVG_DLSSG_PAUSED), m, menu_text(dlssg_preset_names[p]));
    } else if (!strcmp(ft, "fsr") && fsr_fg_offered()) {
        if (!strcmp(f, "off")) snprintf(fg, sizeof fg, "%s", menu_text(UI_MENU_ADVG_FG_OFF));
        else snprintf(fg, sizeof fg, "%s", menu_text(UI_MENU_ADVG_FSR_FG));
    } else if (!strcmp(ft, "xess") && xefg_offered()) {
        if (!strcmp(f, "off")) snprintf(fg, sizeof fg, "%s", menu_text(UI_MENU_ADVG_FG_OFF));
        else snprintf(fg, sizeof fg, menu_text(UI_MENU_ADVG_XESS_FG), vk_xefg_cfg_mult());
    } else if (!strcmp(f, "off")) snprintf(fg, sizeof fg, "%s", menu_text(UI_MENU_ADVG_FG_OFF));
    else {
        char m[32];
        if (!strcmp(f, "auto")) snprintf(m, sizeof m, "%s", menu_text(UI_MENU_FPS_AUTO));
        else snprintf(m, sizeof m, "%sx", f);
        snprintf(fg, sizeof fg, menu_text(UI_MENU_ADVG_FG), m);
    }
    int n = snprintf(all, sizeof all, "%s  |  %s", up, fg);
    if (reflex_available() && n > 0 && n < (int)sizeof all) {
        const char *r = cfg_value("MKW_REFLEX");
        const char *rn = !strcmp(r, "off") ? menu_text(UI_MENU_PERF_OFF)
                       : !strcmp(r, "boost") ? menu_text(UI_MENU_REFLEX_BOOST) : menu_text(UI_MENU_REFLEX_ON);
        char rs[64];
        snprintf(rs, sizeof rs, menu_text(UI_MENU_ADVG_REFLEX), rn);
        snprintf(all + n, sizeof all - n, "  |  %s", rs);
    }
    char line[512];
    snprintf(line, sizeof line, menu_text(UI_MENU_ADVG_NOW), all);
    opt_text_str(line);
}

static void tab_adv_graphics(float scale) {
    opt_begin("##advgraphics", scale);
    advg_status();
    opt_group(UI_MENU_GROUP_UPSCALING);
    rows_upscaler();
    opt_group(UI_MENU_FRAMEGEN);
    rows_framegen();
    rows_dlss5();
    opt_group(UI_MENU_GROUP_LATENCY);
    if (reflex_available()) {
        static const UiTextId reflex[] = {UI_MENU_PERF_OFF, UI_MENU_REFLEX_ON, UI_MENU_REFLEX_BOOST};
        const char *note = vk_ctx() && vk_dlssg_frames() ? menu_text(UI_MENU_DLSSG_REFLEX_ON) : nullptr;
        opt_choice("MKW_REFLEX", UI_MENU_REFLEX, reflex, 3, UI_MENU_REFLEX_DESC, note);
    }
    if (vk_ctx() && vk_antilag2_supported()) {
        static const UiTextId yn[] = {UI_MENU_OFF, UI_MENU_ON};
        opt_choice("MKW_ANTILAG2", UI_MENU_ANTILAG2, yn, 2, UI_MENU_ANTILAG2_DESC);
    }
    if (xell_offered()) {
        static const UiTextId yn[] = {UI_MENU_OFF, UI_MENU_ON};
        opt_choice("MKW_XELL", UI_MENU_XELL, yn, 2, UI_MENU_XELL_DESC);
    }
    opt_toggle("MKW_FRAMEWARP", UI_MENU_FRAMEWARP, UI_MENU_FRAMEWARP_DESC);
    rows_color();
    opt_end();
}

static void tab_game(float scale) {
    opt_begin("##game", scale);
    row_game_lang();
    opt_toggle("MKW_LAN", UI_MENU_LAN, UI_MENU_LAN_DESC);   // sdk/ov/ov_socket.c, the lan set of recomp/patches-mkw.txt
    opt_end();
}

static void tab_sound(float scale) {
    opt_begin("##sound", scale);
    opt_slider("MKW_VOLUME", UI_MENU_VOLUME, 0, 100, UI_MENU_VOLUME_DESC, 5, "%.0f %%");
    {   // the game's 5.1 mix on a 6-channel output (audio/audio_mixer.c audio_output_channels), at the next start
        static const char *const vals[] = {"auto", "2", "6"};
        const char *names[3] = {menu_text(UI_MENU_FPS_AUTO), menu_text(UI_MENU_SPEAKERS_STEREO),
                                menu_text(UI_MENU_SPEAKERS_51)};
        opt_choice_list("MKW_AUDIO_CHANNELS", UI_MENU_SPEAKERS, vals, names, 3, UI_MENU_SPEAKERS_DESC);
    }
    opt_toggle("MKW_BACKGROUND_MUTE", UI_MENU_BACKGROUND_MUTE, UI_MENU_BACKGROUND_MUTE_DESC);   // audio/audio_mixer.c
    opt_end();
}

// "in use: Xbox" under the layout when it is Automatic and a gamepad is connected; NULL otherwise.
static const char *pad_layout_note(void) {
    int got = input_pad_layout();
    if (got < 0 || strcmp(cfg_value("MKW_PAD_LAYOUT"), "auto")) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PAD_LAYOUT_IN_USE),
             menu_text(got == PAD_LAYOUT_XBOX ? UI_MENU_PAD_LAYOUT_XBOX : UI_MENU_PAD_LAYOUT_NINTENDO));
    return note;
}

// "in use: Xbox" under the icons when they are Automatic; NULL otherwise.
static const char *button_icons_note(void) {
    if (strcmp(cfg_value("MKW_BUTTON_ICONS"), "auto")) return nullptr;
    static const UiTextId names[] = {UI_MENU_ICONS_NINTENDO, UI_MENU_ICONS_XBOX, UI_MENU_ICONS_PLAYSTATION,
                                     UI_MENU_ICONS_KEYBOARD};
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_ICONS_IN_USE), menu_text(names[glyphs_kind()]));
    return note;
}

static void tab_controls(float scale) {
    opt_begin("##controls", scale);
    static const UiTextId layout[] = {UI_MENU_PAD_LAYOUT_AUTO, UI_MENU_PAD_LAYOUT_NINTENDO, UI_MENU_PAD_LAYOUT_XBOX};
    opt_choice("MKW_PAD_LAYOUT", UI_MENU_PAD_LAYOUT, layout, 3, UI_MENU_PAD_LAYOUT_DESC, pad_layout_note());
    static const UiTextId icons[] = {UI_MENU_AUTO, UI_MENU_ICONS_NINTENDO, UI_MENU_ICONS_XBOX, UI_MENU_ICONS_PLAYSTATION,
                                     UI_MENU_ICONS_KEYBOARD};
    opt_choice("MKW_BUTTON_ICONS", UI_MENU_BUTTON_ICONS, icons, 5, UI_MENU_BUTTON_ICONS_DESC, button_icons_note());
    opt_toggle("MKW_MOTION", UI_MENU_MOTION, UI_MENU_MOTION_DESC);
    opt_toggle("MKW_KEYBOARD", UI_MENU_KEYBOARD, UI_MENU_KEYBOARD_DESC);
    opt_slider("MKW_RUMBLE_STRENGTH", UI_MENU_RUMBLE_STRENGTH, 0, 300, UI_MENU_RUMBLE_STRENGTH_DESC, 10, "%.0f %%");
    opt_slider("MKW_RUMBLE_CURVE", UI_MENU_RUMBLE_CURVE, 0.2f, 1.5f, UI_MENU_RUMBLE_CURVE_DESC, 0.05f, "%.2f");
    opt_toggle("MKW_RUMBLE_TRIGGERS", UI_MENU_RUMBLE_TRIGGERS, UI_MENU_RUMBLE_TRIGGERS_DESC);
    static const UiTextId backend[] = {UI_MENU_PAD_BACKEND_AUTO, UI_MENU_PAD_BACKEND_XINPUT, UI_MENU_PAD_BACKEND_ALL};
    opt_choice("MKW_PAD_BACKEND", UI_MENU_PAD_BACKEND, backend, 3, UI_MENU_PAD_BACKEND_DESC);
    opt_toggle("MKW_SWITCH2", UI_MENU_SWITCH2, UI_MENU_SWITCH2_DESC);   // input/switch2.c, at the next start
    opt_slider("MKW_STICK_DEADZONE", UI_MENU_STICK_DEADZONE, 0, 40, UI_MENU_STICK_DEADZONE_DESC, 1, "%.0f %%");   // input.c
    opt_slider("MKW_MOUSE_SENS", UI_MENU_MOUSE_SENS, 0, 10, UI_MENU_MOUSE_SENS_DESC, 0.1f, "%.1f");
    binds_rows(scale);
    opt_end();
    binds_after_page();
}

static void tab_menu(float scale) {
    opt_begin("##menu", scale);
    // the order of cfg.c's MENU_LANG values, after Automatic
    static const UiTextId langs[] = {
        UI_MENU_MENU_LANG_AUTO, UI_MENU_LANGNAME_EN, UI_MENU_LANGNAME_JA, UI_MENU_LANGNAME_FR,
        UI_MENU_LANGNAME_DE, UI_MENU_LANGNAME_IT, UI_MENU_LANGNAME_ES, UI_MENU_LANGNAME_NL,
        UI_MENU_LANGNAME_PT, UI_MENU_LANGNAME_PT_BR, UI_MENU_LANGNAME_RU, UI_MENU_LANGNAME_ZH_HANS,
        UI_MENU_LANGNAME_ZH_HANT, UI_MENU_LANGNAME_KO, UI_MENU_LANGNAME_ES_419, UI_MENU_LANGNAME_CA,
        UI_MENU_LANGNAME_GL, UI_MENU_LANGNAME_EU, UI_MENU_LANGNAME_PL, UI_MENU_LANGNAME_TR, UI_MENU_LANGNAME_UK,
        UI_MENU_LANGNAME_TH,
    };
    opt_choice("MKW_MENU_LANG", UI_MENU_MENU_LANG, langs, sizeof langs / sizeof *langs, UI_MENU_MENU_LANG_DESC);
    static const UiTextId themes[] = {UI_MENU_THEME_DARK, UI_MENU_THEME_LIGHT, UI_MENU_THEME_STEELTEMPLE};   // cfg.c order
    opt_choice("MKW_MENU_THEME", UI_MENU_THEME, themes, 3, UI_MENU_THEME_DESC);
    opt_toggle("MKW_UPDATE_CHECK", UI_MENU_UPDATE_CHECK, UI_MENU_UPDATE_CHECK_DESC);   // ui/launcher/launcher_update.cpp
    opt_toggle("MKW_SHOW_LAUNCHER", UI_MENU_SHOW_LAUNCHER, UI_MENU_SHOW_LAUNCHER_DESC);   // core/boot/main.c want_launcher
    opt_end();
}

// ---- Advanced: the testing and troubleshooting keys, the bug report helpers and the reset of every setting
static bool g_modal;   // the reset confirmation is open: B and Esc close it, not the menu; L / R stay on the page

// A free-text key shown as Off (unset) / On (value set): On writes on_value, any set value reads as On.
static void row_set_or_not(const char *key, UiTextId label, UiTextId desc, const char *on_value) {
    const char *vals[] = {"", on_value}, *names[] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_ON)};
    opt_choice_list(key, label, vals, names, 2, desc, *cfg_value(key) ? 1 : 0);
}

static bool validation_layer_present(void) {
    static int have = -1;
    if (have < 0) {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        VkLayerProperties *l = (VkLayerProperties *)calloc(n ? n : 1, sizeof *l);
        if (l && vkEnumerateInstanceLayerProperties(&n, l) >= 0)
            for (uint32_t i = 0; i < n && have <= 0; i++) have = !strcmp(l[i].layerName, "VK_LAYER_KHRONOS_validation");
        free(l);
        if (have < 0) have = 0;
    }
    return have != 0;
}

// Every setting the menu shows back to its default (the environment's keys stay), written to mkw.ini. The Mods page's
// keys have rows too but are the player's choices, not settings: a reset left every mod disabled.
static void reset_all(void) {
    static const char *const keep[] = {"MODS", "MODS_ACK", "MODS_PLAYED"};
    const char *keys[256];
    int n = 0;
    for (int i = 0; n < 256 && cfg_meta_at(i); i++) {
        const char *k = cfg_meta_at(i)->key;
        bool kept = false;
        for (const char *x : keep) kept |= !strcmp(k, x);
        if (!kept) keys[n++] = k;
    }
    int done = cfg_reset(keys, n);
    opt_save_soon();
    rt_log("menu: reset %d settings to their defaults", done);
}

// A button's result shown in its value for a few seconds: 1 done (done_text), -1 failed.
struct ActionNote { uint64_t until; int result; };

static const char *action_value(const ActionNote &a, UiTextId done_text) {
    if (!a.result || plat_now_ns() > a.until) return "";
    return menu_text(a.result > 0 ? done_text : UI_MENU_ACTION_FAILED);
}

static void action_done(ActionNote &a, bool ok) { a = {plat_now_ns() + 3000000000ull, ok ? 1 : -1}; }

static void tab_advanced(float scale) {
    static ActionNote copy_note, log_note;
    opt_begin("##advanced", scale);
    opt_text(UI_MENU_ADV_WARNING, true);

    opt_group(UI_MENU_GROUP_SCHED);
    static const UiTextId preempt[] = {UI_MENU_PREEMPT_OFF, UI_MENU_PREEMPT_ON, UI_MENU_PREEMPT_INHERIT};   // 0|1|2
    opt_choice("MKW_ASYNC_PREEMPT", UI_MENU_ASYNC_PREEMPT, preempt, 3, UI_MENU_ASYNC_PREEMPT_DESC);
    opt_toggle("MKW_REPLAY_ASYNC", UI_MENU_REPLAY_ASYNC, UI_MENU_REPLAY_ASYNC_DESC);
    opt_toggle("MKW_FREE_CORES", UI_MENU_FREE_CORES, UI_MENU_FREE_CORES_DESC);
    opt_toggle("MKW_TIMER_1MS", UI_MENU_TIMER_1MS, UI_MENU_TIMER_1MS_DESC);

    opt_group(UI_MENU_GROUP_SHADERS);
    static const UiTextId wait[] = {UI_MENU_PIPE_WAIT_DEFAULT, UI_MENU_PIPE_WAIT_DRAW};
    opt_choice("MKW_PIPE_WAIT", UI_MENU_PIPE_WAIT, wait, 2, UI_MENU_PIPE_WAIT_DESC);
    static const UiTextId skip[] = {UI_MENU_PIPE_SKIP_STRICT, UI_MENU_PIPE_SKIP_ANY, UI_MENU_PIPE_SKIP_FULLSCREEN};
    opt_choice("MKW_PIPE_SKIP", UI_MENU_PIPE_SKIP, skip, 3, UI_MENU_PIPE_SKIP_DESC);
    opt_toggle("MKW_PIPE_PREBUILD", UI_MENU_PIPE_PREBUILD, UI_MENU_PIPE_PREBUILD_DESC);
    opt_toggle("MKW_GPL", UI_MENU_GPL, UI_MENU_GPL_DESC);

    opt_group(UI_MENU_GROUP_TEXMEM);
    static const UiTextId astc[] = {UI_MENU_ASTC_AUTO, UI_MENU_ASTC_GPU, UI_MENU_ASTC_NATIVE, UI_MENU_ASTC_CPU};
    opt_choice("MKW_ASTC", UI_MENU_ASTC, astc, 4, UI_MENU_ASTC_DESC);
    static const UiTextId mem[] = {UI_MENU_MEMORY_AUTO, UI_MENU_MEMORY_IMPORT, UI_MENU_MEMORY_MIRROR,
                                   UI_MENU_MEMORY_VERIFY};
    opt_choice("MKW_MEMORY", UI_MENU_MEMORY, mem, 4, UI_MENU_MEMORY_DESC);
    opt_toggle("MKW_TEX_ALIAS", UI_MENU_TEX_ALIAS, UI_MENU_TEX_ALIAS_DESC);

    opt_group(UI_MENU_GROUP_FIXES);
    opt_toggle("MKW_FIX_C0", UI_MENU_FIX_C0, UI_MENU_FIX_C0_DESC);
    opt_toggle("MKW_FIX_ZERO", UI_MENU_FIX_ZERO, UI_MENU_FIX_ZERO_DESC);
    opt_toggle("MKW_BIND_SKIP", UI_MENU_BIND_SKIP, UI_MENU_BIND_SKIP_DESC);
    opt_toggle("MKW_SHADER_MEMO", UI_MENU_SHADER_MEMO, UI_MENU_SHADER_MEMO_DESC);
    opt_toggle("MKW_PIPE_MEMO", UI_MENU_PIPE_MEMO, UI_MENU_PIPE_MEMO_DESC);
    opt_toggle("MKW_TEX_MEMO", UI_MENU_TEX_MEMO, UI_MENU_TEX_MEMO_DESC);
    opt_toggle("MKW_DESC_TEMPLATE", UI_MENU_DESC_TEMPLATE, UI_MENU_DESC_TEMPLATE_DESC);
    opt_toggle("MKW_PUSH_SKIP", UI_MENU_PUSH_SKIP, UI_MENU_PUSH_SKIP_DESC);
    opt_slider("MKW_SPLIT_DRAWS", UI_MENU_SPLIT_DRAWS, 0, 1000, UI_MENU_SPLIT_DRAWS_DESC, 8, "%.0f");

    opt_group(UI_MENU_GROUP_VULKAN);
    if (!validation_layer_present() && !cfg_bool("MKW_VK_VALIDATION")) opt_disable_next(UI_MENU_VK_VALIDATION_MISSING);
    opt_toggle("MKW_VK_VALIDATION", UI_MENU_VK_VALIDATION, UI_MENU_VK_VALIDATION_DESC);
    static const UiTextId dyn[] = {UI_MENU_AUTO, UI_MENU_OFF, UI_MENU_ON};   // unset, 0, 1
    opt_choice("MKW_VK_DYN_VERTEX", UI_MENU_VK_DYN_VERTEX, dyn, 3, UI_MENU_VK_DYN_VERTEX_DESC);
    opt_toggle("MKW_VK_SUBGROUP_PIN", UI_MENU_VK_SUBGROUP_PIN, UI_MENU_VK_SUBGROUP_PIN_DESC);

    opt_group(UI_MENU_GROUP_DIAG);
    row_set_or_not("MKW_TRACE", UI_MENU_TRACE, UI_MENU_TRACE_DESC, "perf");
    opt_toggle("MKW_FLIGHT", UI_MENU_FLIGHT, UI_MENU_FLIGHT_DESC);
    opt_slider("MKW_FLIGHT_SPIKE_MS", UI_MENU_FLIGHT_SPIKE_MS, 20, 1000, UI_MENU_FLIGHT_SPIKE_MS_DESC, 10, "%.0f");
    static char rec_path[PLAT_PATH_MAX * 3 + 32];   // the recording goes beside the log
    if (!rec_path[0]) {
        char dir[PLAT_PATH_MAX * 3];
        snprintf(rec_path, sizeof rec_path, "%s/input-record.txt", sysinfo_log_folder(dir, sizeof dir) ? dir : ".");
    }
    row_set_or_not("MKW_INPUT_RECORD", UI_MENU_INPUT_RECORD, UI_MENU_INPUT_RECORD_DESC, rec_path);
    if (opt_button("##open_log", UI_MENU_OPEN_LOG, UI_MENU_OPEN_LOG_DESC, action_value(log_note, UI_MENU_OPEN_LOG))) {
        char dir[PLAT_PATH_MAX * 3];
        bool ok = sysinfo_log_folder(dir, sizeof dir) && plat_open_folder(dir);
        if (!ok) action_done(log_note, false);   // success shows as the opened folder
    }
    if (opt_button("##copy_info", UI_MENU_COPY_INFO, UI_MENU_COPY_INFO_DESC,
                   action_value(copy_note, UI_MENU_COPY_INFO_DONE))) {
        static char text[16384];
        action_done(copy_note, sysinfo_text(text, sizeof text) > 0 && plat_clipboard_set(text));
    }
    bool ask = opt_button("##reset", UI_MENU_RESET, UI_MENU_RESET_DESC);
    opt_end();
    if (ask) ImGui::OpenPopup("##reset_confirm");   // at the level BeginPopupModal looks it up

    // the confirmation, over the menu; Cancel has the cursor first
    g_modal = false;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("##reset_confirm", nullptr,
                               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize)) {
        g_modal = true;
        ImGui::TextUnformatted(menu_text(UI_MENU_RESET_CONFIRM));
        ImGui::Spacing();
        const char *yes = menu_text(UI_MENU_RESET_YES), *no = menu_text(UI_MENU_RESET_NO);
        const ImGuiStyle &st = ImGui::GetStyle();
        float bw = fmaxf(ImGui::CalcTextSize(yes).x, ImGui::CalcTextSize(no).x) + st.FramePadding.x * 4;
        bool close = false;
        if (ImGui::Button(no, ImVec2(bw, 0))) close = true;
        if (ImGui::IsWindowAppearing()) ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button(yes, ImVec2(bw, 0))) {
            reset_all();
            close = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false))
            close = true;
        if (close) {
            ImGui::CloseCurrentPopup();
            opt_focus_key("##reset");   // back on the row it came from
        }
        ImGui::EndPopup();
    }
}

// Shortcuts the console does not have (core/hacks/): all off by default, marked experimental.
static void tab_hacks(float scale) {
    opt_begin("##hacks", scale);
    opt_text(UI_MENU_HACKS_WARNING, true);
    // the first four values; "until" is the run scripts' (core/hacks/turbo.c)
    static const UiTextId turbo[] = {UI_MENU_OFF, UI_MENU_TURBO_HOLD, UI_MENU_TURBO_TOGGLE, UI_MENU_ON};
    opt_choice("MKW_TURBO", UI_MENU_TURBO, turbo, 4, UI_MENU_TURBO_DESC);
    opt_slider("MKW_TURBO_SPEED", UI_MENU_TURBO_SPEED, 2, 8, UI_MENU_TURBO_SPEED_DESC, 1, "x%.0f");
    opt_toggle("MKW_SKIP_MOVIES", UI_MENU_SKIP_MOVIES, UI_MENU_SKIP_MOVIES_DESC);
    row_set_or_not("MKW_SEED", UI_MENU_SEED, UI_MENU_SEED_DESC, "1");
    opt_toggle("MKW_UNLOCK_ALL", UI_MENU_UNLOCK_ALL, UI_MENU_UNLOCK_ALL_DESC);
    static const UiTextId quick[] = {UI_MENU_OFF, UI_MENU_QUICK_RACE_TT, UI_MENU_QUICK_RACE_FREE};
    opt_choice("MKW_QUICK_RACE", UI_MENU_QUICK_RACE, quick, 3, UI_MENU_QUICK_RACE_DESC);
    opt_toggle("MKW_FREEZE_KEYS", UI_MENU_FREEZE_KEYS, UI_MENU_FREEZE_KEYS_DESC);
    opt_end();
}

static const UiTextId kTabNames[TAB_COUNT] = {UI_MENU_TAB_SCREEN, UI_MENU_TAB_GRAPHICS, UI_MENU_TAB_ADV_GRAPHICS,
                                              UI_MENU_TAB_GAME,
                                              UI_MENU_TAB_SOUND, UI_MENU_TAB_CONTROLS, UI_MENU_TAB_MENU,
                                              UI_MENU_TAB_ADVANCED, UI_MENU_TAB_HACKS};
static int g_tab;               // the tab shown
static int g_tab_request = -1;  // select this tab at the next layout; -1 none
static int g_focus_page = -1;   // this tab's first row takes the cursor once it is shown; -1 none

void settings_select(int tab) { g_tab_request = tab; }

void settings_opened(void) {
    g_focus_page = g_tab_request >= 0 ? g_tab_request : g_tab;   // the first row has the cursor
    g_modal = false;
}

bool settings_modal(void) { return g_modal || binds_modal(); }

void settings_tabs(float scale, float bottom) {
    int step = settings_modal()                                                                          ? 0
             : ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) || ImGui::IsKeyPressed(ImGuiKey_E, false) ? 1
             : ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) || ImGui::IsKeyPressed(ImGuiKey_Q, false) ? -1
                                                                                                         : 0;
    if (step) g_tab_request = (g_tab + step + TAB_COUNT) % TAB_COUNT;
    if (g_tab_request >= 0) g_focus_page = g_tab_request;   // the new page's first row takes the cursor

    if (ImGui::BeginTabBar("##tabs", ImGuiTabBarFlags_NoTabListScrollingButtons)) {
        for (int k = 0; k < TAB_COUNT; k++) {
            char label[128];
            snprintf(label, sizeof label, "  %s  ###tab%d", menu_text(kTabNames[k]), k);   // the id stays per language
            if (!ImGui::BeginTabItem(label, nullptr, g_tab_request == k ? ImGuiTabItemFlags_SetSelected : 0)) continue;
            g_tab = k;
            if (g_focus_page == k) {
                opt_focus_first();
                g_focus_page = -1;
            }
            ImGui::Spacing();
            // the page's rows are a NavFlattened child of this window itself: ImGui clips the items of a direct child
            // only, so behind a second child level the rows scrolled out above the tabs won D-pad moves from the
            // buttons and the tabs (up from "Continue" went to the tabs, down from the tabs to "Continue")
            opt_reserve_bottom(bottom);
            switch (k) {
            case TAB_SCREEN: tab_screen(scale); break;
            case TAB_GRAPHICS: tab_graphics(scale); break;
            case TAB_GAME: tab_game(scale); break;
            case TAB_SOUND: tab_sound(scale); break;
            case TAB_CONTROLS: tab_controls(scale); break;
            case TAB_MENU: tab_menu(scale); break;
            case TAB_ADVANCED: tab_advanced(scale); break;
            case TAB_HACKS: tab_hacks(scale); break;
            }
            ImGui::EndTabItem();
        }
        g_tab_request = -1;
        ImGui::EndTabBar();
    }
}

const char *settings_tab_label(int tab) { return menu_text(kTabNames[tab]); }
int settings_tab_shown(void) { return g_tab_request >= 0 ? g_tab_request : g_tab; }

void settings_page(float scale, float bottom) {
    int step = settings_modal()                                                                          ? 0
             : ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) || ImGui::IsKeyPressed(ImGuiKey_E, false) ? 1
             : ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) || ImGui::IsKeyPressed(ImGuiKey_Q, false) ? -1
                                                                                                         : 0;
    if (step) g_tab_request = (g_tab + step + TAB_COUNT) % TAB_COUNT;
    if (g_tab_request >= 0) {
        g_tab = g_tab_request;
        g_focus_page = g_tab_request;   // the new page's first row takes the cursor
        g_tab_request = -1;
    }
    if (g_focus_page == g_tab) {
        opt_focus_first();
        g_focus_page = -1;
    }
    opt_reserve_bottom(bottom);
    switch (g_tab) {
    case TAB_SCREEN: tab_screen(scale); break;
    case TAB_GRAPHICS: tab_graphics(scale); break;
    case TAB_ADV_GRAPHICS: tab_adv_graphics(scale); break;
    case TAB_GAME: tab_game(scale); break;
    case TAB_SOUND: tab_sound(scale); break;
    case TAB_CONTROLS: tab_controls(scale); break;
    case TAB_MENU: tab_menu(scale); break;
    case TAB_ADVANCED: tab_advanced(scale); break;
    case TAB_HACKS: tab_hacks(scale); break;
    }
}

void settings_tabs_done(void) {
    if (g_tab != TAB_ADVANCED) g_modal = false;
}
