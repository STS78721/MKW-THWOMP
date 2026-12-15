// The SDL3 back end of the window (gfx_wsys.h), for hosts without Win32: the window on a thread of its own that also
// runs SDL's event loop, F11 fullscreen (borderless, the desktop's mode), the settings MKW_WINDOW_SIZE and
// MKW_FULLSCREEN, the display's refresh rate, focus, the Vulkan surface. The swapchain and the present are
// gfx_present.c's. Keyboard and mouse events go to input_sdl.c and to the menu (ui/menu/menu_sdl.cpp).
//
// SDL wants its video calls on the thread that initialised video, so this thread does them all: the others hand it
// work through run_on_window (a user event and a wait) or post a user event. Video is initialised before the window
// exists: the Vulkan instance asks for SDL's surface extensions first (gfx_window_vk_extensions), the window comes with
// gfx_window_start (wsys_open).
//
// MKW_WINDOW_SIZE is in pixels. On a display that scales windows (Wayland, HiDPI) the window asks for its pixels in
// the display's units (SDL_GetWindowDisplayScale), and SDL reports mouse positions in those units: input_sdl.c and the
// menu scale them back (gfx_window_sdl_density).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wctype.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>   // VkWin32SurfaceCreateInfoKHR (THWOMP: the surface through Streamline)
#endif
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include "cfg.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "input.h"
#include "input_sdl.h"
#include "ui/menu/menu.h"
#include "vk.h"
#include "platform/platform.h"

static SDL_Window *g_win;
static uint32_t g_ev_base;               // SDL_RegisterEvents: the user events below
enum { EV_RUN, EV_SETTINGS, EV_CLOSE, EV_COUNT };
static PlatEvent g_video_ready;          // manual-reset: SDL video is up (or failed)
static int g_video_ok;
static PlatOnce g_thread_once = PLAT_ONCE_INIT;
static uint32_t g_window_tid;            // the window thread, which runs the video calls
static volatile int32_t g_density_milli = 1000;   // pixels per window unit, x1000

// ---- work on the window thread
typedef struct {
    void (*fn)(void *arg);
    void *arg;
    PlatEvent done;
} RunReq;

static void run_on_window(void (*fn)(void *arg), void *arg) {
    if (plat_thread_id() == g_window_tid) {
        fn(arg);
        return;
    }
    RunReq r = {fn, arg};
    plat_event_init(&r.done, 1, 0);
    SDL_Event e = {.user = {.type = g_ev_base + EV_RUN, .data1 = &r}};
    if (!SDL_PushEvent(&e)) rt_fatal("gfx: cannot reach the window thread (%s)", SDL_GetError());
    plat_event_wait(&r.done);
}

static void post(int ev) {
    SDL_Event e = {.user = {.type = g_ev_base + (uint32_t)ev}};
    SDL_PushEvent(&e);
}

double gfx_window_sdl_density(void) { return __atomic_load_n(&g_density_milli, __ATOMIC_RELAXED) / 1000.0; }

SDL_Window *gfx_window_sdl(void) { return g_win; }

// ---- settings: size and fullscreen (0 windowed, 1 fullscreen, 2 borderless DWM-safe)
static char g_applied_size[32];
static int g_applied_fs;
static int g_fs_mode;
static int g_last_fs_mode = 1;

static void note_applied(void) {
    snprintf(g_applied_size, sizeof g_applied_size, "%s", cfg_value("MKW_WINDOW_SIZE"));
    g_applied_fs = gfx_cfg_fullscreen();
}

static int is_fullscreen(void) { return (SDL_GetWindowFlags(g_win) & SDL_WINDOW_FULLSCREEN) != 0; }

void *wsys_hwnd(void) {
#ifdef _WIN32
    return g_win ? SDL_GetPointerProperty(SDL_GetWindowProperties(g_win), SDL_PROP_WINDOW_WIN32_HWND_POINTER, NULL) : NULL;
#else
    return NULL;
#endif
}

#ifdef _WIN32
static int wcs_contains_ci(const wchar_t *hay, const wchar_t *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nlen = wcslen(needle);
    for (const wchar_t *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && towlower(p[i]) == towlower(needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

// Detects indirect / virtual displays (ParsecVDA, IddCx, Virtual Display Driver, Spacedesk, etc.) where Windows 11
// DirectFlip/MPO promotion on a cross-adapter fullscreen window triggers dwmcore.dll 0x889800d3 focus crash loops.
static int monitor_is_virtual_idd(HMONITOR mon, wchar_t *desc_out, size_t desc_cap) {
    static const wchar_t *const pats[] = {
        L"parsec", L"iddcx", L"virtual display", L"indirect display", L"vdd",
        L"sudomaker", L"iddsample", L"spacedesk", L"virtualdesktop", L"usbmmidd", L"mttvdd",
    };
    MONITORINFOEXW mi = {.cbSize = sizeof mi};
    if (!mon || !GetMonitorInfoW(mon, (MONITORINFO *)&mi)) return 0;
    DISPLAY_DEVICEW dd = {.cb = sizeof dd};
    for (DWORD i = 0; EnumDisplayDevicesW(NULL, i, &dd, 0); i++) {
        if (wcscmp(dd.DeviceName, mi.szDevice) != 0) continue;
        for (size_t k = 0; k < sizeof pats / sizeof *pats; k++) {
            if (wcs_contains_ci(dd.DeviceString, pats[k]) || wcs_contains_ci(dd.DeviceID, pats[k])) {
                if (desc_out && desc_cap) swprintf(desc_out, desc_cap, L"%ls", dd.DeviceString);
                return 1;
            }
        }
        DISPLAY_DEVICEW mon_dev = {.cb = sizeof mon_dev};
        if (EnumDisplayDevicesW(dd.DeviceName, 0, &mon_dev, 0)) {
            for (size_t k = 0; k < sizeof pats / sizeof *pats; k++) {
                if (wcs_contains_ci(mon_dev.DeviceString, pats[k]) || wcs_contains_ci(mon_dev.DeviceID, pats[k])) {
                    if (desc_out && desc_cap) swprintf(desc_out, desc_cap, L"%ls", mon_dev.DeviceString);
                    return 1;
                }
            }
        }
        break;
    }
    return 0;
}

static int want_dwm_safe_borderless(HMONITOR mon, int fs_mode) {
    if (fs_mode <= 0) return 0;
    const char *e = cfg_value("MKW_DWM_SAFE_FULLSCREEN");
    if (e && !strcmp(e, "1")) return 1;
    if (fs_mode == 2) return 1;
    if (e && !strcmp(e, "0")) return 0;
    wchar_t vdesc[128] = {0};
    if (monitor_is_virtual_idd(mon, vdesc, sizeof vdesc / sizeof *vdesc)) {
        static int logged_idd;
        if (!logged_idd) {
            logged_idd = 1;
            rt_log("gfx: indirect/virtual display detected (%ls); using DWM-safe borderless fullscreen to avoid "
                   "dwmcore DirectFlip/MPO crashes (MKW_DWM_SAFE_FULLSCREEN=0 overrides)", vdesc);
        }
        return 1;
    }
    return 0;
}

// WS_EX_LAYERED with LWA_ALPHA=255 keeps client/swapchain dimensions pixel-exact while keeping the window in DWM
// composition so dwmcore.dll never attempts cross-adapter DirectFlip/MPO promotion on virtual displays.
static void apply_dwm_layered(HWND h, int layered) {
    if (!h) return;
    LONG_PTR ex = GetWindowLongPtrW(h, GWL_EXSTYLE);
    int has = (ex & WS_EX_LAYERED) != 0;
    if (layered && !has) {
        SetWindowLongPtrW(h, GWL_EXSTYLE, ex | WS_EX_LAYERED);
        SetLayeredWindowAttributes(h, 0, 255, LWA_ALPHA);
    } else if (!layered && has) {
        SetWindowLongPtrW(h, GWL_EXSTYLE, ex & ~WS_EX_LAYERED);
    }
}
#endif

// The window's size in its units for w x h pixels.
static void set_pixel_size(int w, int h) {
    float scale = SDL_GetWindowDisplayScale(g_win);
    if (!(scale > 0)) scale = 1;
    SDL_SetWindowSize(g_win, (int)(w / scale + 0.5f), (int)(h / scale + 0.5f));
}

static void set_fullscreen(int mode) {
    input_cursor_suspend(1);
#ifdef _WIN32
    HWND h = (HWND)wsys_hwnd();
    int dwm_safe = 0;
    if (h) {
        HMONITOR mon = MonitorFromWindow(h, MONITOR_DEFAULTTOPRIMARY);
        dwm_safe = mode > 0 ? want_dwm_safe_borderless(mon, mode) : 0;
        // Apply WS_EX_LAYERED BEFORE entering borderless fullscreen so DWM never sees a transient promotable frame.
        apply_dwm_layered(h, dwm_safe);
    }
#endif
    int was_fs = is_fullscreen();
    if ((mode > 0) != was_fs) {
        SDL_SetWindowFullscreen(g_win, mode > 0);   // the desktop's mode: borderless over the display
        SDL_SyncWindow(g_win);
    } else if (mode > 0) {
#ifdef _WIN32
        if (h) {
            SetWindowPos(h, NULL, 0, 0, 0, 0,
                         SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        }
#endif
        gfx_window_mark_dirty();
    }
    g_fs_mode = mode > 0 ? mode : 0;
    if (mode > 0) g_last_fs_mode = mode;
#ifdef _WIN32
    rt_log("gfx: display mode -> %s%s", mode == 2 ? "borderless" : mode == 1 ? "fullscreen" : "windowed",
           dwm_safe ? " (DWM-safe)" : "");
#endif
    input_cursor_suspend(0);
}

// Window thread: the window takes the size and fullscreen state of the settings when they changed. A window resized by
// hand keeps its size when another setting changes.
static void apply_settings(void) {
    static char applied_dwm[16];
    const char *dwm = cfg_value("MKW_DWM_SAFE_FULLSCREEN");
    int dwm_changed = strcmp(dwm, applied_dwm) != 0;
    snprintf(applied_dwm, sizeof applied_dwm, "%s", dwm);
    int size_changed = strcmp(cfg_value("MKW_WINDOW_SIZE"), g_applied_size) != 0, fs = gfx_cfg_fullscreen();
    int fs_changed = fs != g_applied_fs;
    note_applied();
    if (size_changed) {
        int w, h;
        gfx_cfg_window_size(&w, &h);
        if (is_fullscreen()) SDL_SetWindowFullscreen(g_win, false);
        set_pixel_size(w, h);
        if (fs > 0 && !fs_changed) set_fullscreen(fs);
    }
    if (fs_changed || (dwm_changed && fs > 0)) {
        if (fs != g_fs_mode || (fs > 0) != is_fullscreen() || dwm_changed) set_fullscreen(fs);
    }
}

void gfx_window_apply_settings(void) {
    if (g_win) post(EV_SETTINGS);
}

void gfx_window_request_close(void) {
    if (g_win) post(EV_CLOSE);
}

// ---- the display's refresh rate and size
static void refresh_rate_update(void) {
    const SDL_DisplayMode *m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_win));
    double hz = 0;
    if (m && m->refresh_rate_denominator) hz = (double)m->refresh_rate_numerator / m->refresh_rate_denominator;
    else if (m) hz = m->refresh_rate;
    gfx_window_set_refresh(hz);
}

int gfx_window_monitor_size(int *w, int *h) {
    if (!g_win) return 0;
    const SDL_DisplayMode *m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_win));
    if (!m) return 0;
    *w = (int)(m->w * m->pixel_density + 0.5f);
    *h = (int)(m->h * m->pixel_density + 0.5f);
    return 1;
}

static int video_up(void);

// The lines of the picture the window will show, for the game's output size before the window exists
// (patches.c): the monitor's in fullscreen (its desktop mode, in pixels), else MKW_WINDOW_SIZE's. 0 when unknown.
int gfx_window_shape(int *w, int *h) {
    if (!gfx_cfg_fullscreen()) {
        gfx_cfg_window_size(w, h);
        return *h > 0;
    }
    if (!video_up()) return 0;
    const SDL_DisplayMode *m = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
    if (!m) return 0;
    *w = (int)(m->w * m->pixel_density + 0.5f), *h = (int)(m->h * m->pixel_density + 0.5f);
    return 1;
}

int gfx_window_lines(void) {
    int w, h;
    return gfx_window_shape(&w, &h) ? h : 0;
}

static void density_update(void) {
    float d = SDL_GetWindowPixelDensity(g_win);
    __atomic_store_n(&g_density_milli, (int32_t)((d > 0 ? d : 1) * 1000 + 0.5f), __ATOMIC_RELAXED);
}

// ---- the window thread
static void handle(const SDL_Event *e) {
    if (e->type == g_ev_base + EV_RUN) {
        RunReq *r = e->user.data1;
        r->fn(r->arg);
        plat_event_set(&r->done);
        return;
    }
    if (e->type == g_ev_base + EV_SETTINGS) {
        if (g_win) apply_settings();
        return;
    }
    if (e->type == g_ev_base + EV_CLOSE) gfx_window_closed();
    if (!g_win) return;
    input_sdl_event(e);
    menu_sdl_event(e);
    switch (e->type) {
    case SDL_EVENT_KEY_DOWN:
        if (e->key.scancode == SDL_SCANCODE_F11 && !e->key.repeat) {
            int next = is_fullscreen() ? 0 : (g_last_fs_mode == 2 ? 2 : 1);
            set_fullscreen(next);
            cfg_set("MKW_FULLSCREEN", next == 2 ? "2" : next == 1 ? "1" : "0");   // the menu shows it; the next start keeps it
            cfg_save();
            note_applied();
        }
        break;
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_RESIZED:
    case SDL_EVENT_WINDOW_RESTORED:
        density_update();
        gfx_window_mark_dirty();
        break;
    case SDL_EVENT_WINDOW_HDR_STATE_CHANGED:   // the system turned HDR on or off: the swapchain follows (gfx_hdr.c)
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
    case SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED:
        density_update();
        refresh_rate_update();
        gfx_window_mark_dirty();
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        gfx_window_focus_changed(e->type == SDL_EVENT_WINDOW_FOCUS_GAINED);
        break;
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        gfx_window_closed();
        break;
    }
}

void app_icon_set(SDL_Window *w);   // build/obj/rt/app_icon.c, drawn by tools/build/icon.py

static void window_main(void *arg) {
    (void)arg;
    g_window_tid = plat_thread_id();
    // Wayland's app id: the desktop file and the taskbar match it. Our background runs take another one, so a
    // compositor rule can keep them from taking the focus without touching the player's window (KWin ignores
    // NOT_FOCUSABLE on a new window: tools/run/kwin-rule.sh).
    const char *bg = cfg_get("MKW_BACKGROUND_WINDOW");
    SDL_SetHint(SDL_HINT_APP_ID, bg && strcmp(bg, "0") ? "mkw-recomp-run" : "mkw-recomp");
    SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "0");
    g_video_ok = SDL_Init(SDL_INIT_VIDEO);
    if (!g_video_ok) rt_log("gfx: SDL video init failed (%s)", SDL_GetError());
    // SDL's Vulkan queries need its Vulkan loader, which a window would load at creation: the instance and the device
    // are made before the window.
    else if (!SDL_Vulkan_LoadLibrary(NULL)) {
        rt_log("gfx: SDL cannot load Vulkan (%s)", SDL_GetError());
        g_video_ok = 0;
    } else {
        g_ev_base = SDL_RegisterEvents(EV_COUNT);
        rt_log("gfx: SDL %d.%d.%d, video driver %s", SDL_VERSIONNUM_MAJOR(SDL_GetVersion()),
               SDL_VERSIONNUM_MINOR(SDL_GetVersion()), SDL_VERSIONNUM_MICRO(SDL_GetVersion()), SDL_GetCurrentVideoDriver());
    }
    plat_event_set(&g_video_ready);
    if (!g_video_ok) return;
    for (;;) {
        SDL_Event e;
        if (SDL_WaitEventTimeout(&e, 100)) handle(&e);
        else input_sdl_idle();   // a cursor change requested from another thread meanwhile
    }
}

static void video_start(void *arg) {
    (void)arg;
    plat_event_init(&g_video_ready, 1, 0);
    if (!plat_thread_spawn(window_main, NULL, "window", 0)) rt_fatal("gfx: cannot start the window thread");
    plat_event_wait(&g_video_ready);
}

static int video_up(void) {
    plat_once(&g_thread_once, video_start, NULL);
    return g_video_ok;
}

int gfx_window_vk_extensions(const char **out, int max) {
    if (!video_up()) return 0;
    Uint32 n = 0;
    const char *const *ext = SDL_Vulkan_GetInstanceExtensions(&n);
    if (!ext) {
        rt_log("gfx: SDL_Vulkan_GetInstanceExtensions failed (%s)", SDL_GetError());
        return 0;
    }
    int k = 0;
    for (Uint32 i = 0; i < n && k < max; i++) out[k++] = ext[i];
    return k;
}

int gfx_window_vk_presentable(VkInstance inst, VkPhysicalDevice pd, uint32_t family) {
    return video_up() && SDL_Vulkan_GetPresentationSupport(inst, pd, family);
}

// ---- gfx_wsys.h
static int open_ok;

static void open_window(void *arg) {
    (void)arg;
    int w, h;
    gfx_cfg_window_size(&w, &h);
    // MKW_BACKGROUND_WINDOW=1 (our runs and replays, never the player's default): the window opens without taking the
    // focus or coming to the front, so a run started by an agent does not interrupt whoever is at the desktop (Adrià,
    // 07/11/2026). The game would pause without focus: the run scripts pin it with MKW_ASSUME_FOCUS.
    // =hidden (mkw --replay): no window on screen at all; the presents are read back from their textures.
    // =offscreen: a real window that presents (DLSS and the other present-time passes run), placed far outside every
    // display, for unattended agent runs that must not show anything.
    const char *bg = cfg_get("MKW_BACKGROUND_WINDOW");
    int background = bg && strcmp(bg, "0"), hidden = bg && !strcmp(bg, "hidden"), offscreen = bg && !strcmp(bg, "offscreen");
    if (background) SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    g_win = SDL_CreateWindow("Mario Kart World", w, h,
                             SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY |
                                 (background ? SDL_WINDOW_NOT_FOCUSABLE : 0) | (hidden ? SDL_WINDOW_HIDDEN : 0));
    if (!g_win) {
        rt_log("gfx: SDL_CreateWindow failed (%s)", SDL_GetError());
        return;
    }
    if (offscreen) SDL_SetWindowPosition(g_win, -30000, -30000);
    app_icon_set(g_win);
    if (offscreen) SDL_SetWindowSize(g_win, w, h);   // no display there: units are pixels
    else set_pixel_size(w, h);   // w x h were window units; the setting is in pixels
    density_update();
    note_applied();
    refresh_rate_update();
    if (background) rt_log("gfx: window opened in the background, not focusable (MKW_BACKGROUND_WINDOW)");
    int fs = gfx_cfg_fullscreen();
    if (fs > 0 && !background) set_fullscreen(fs);
    else SDL_SyncWindow(g_win);
    input_sdl_window(g_win);
    open_ok = 1;
}

int wsys_open(void) {
    if (!video_up()) return 0;
    if (!g_win) run_on_window(open_window, NULL);
    return open_ok;
}

typedef struct { VkInstance inst; VkSurfaceKHR surface; } SurfaceReq;

static void make_surface(void *arg) {
    SurfaceReq *r = arg;
#ifdef _WIN32
    // THWOMP DLSS frame generation (vk_dlss.c): the surface through Streamline's proxy, which is how its plugin learns
    // the window it presents to ("Could not find a window corresponding to this application" otherwise)
    PFN_vkCreateWin32SurfaceKHR sl_create = (PFN_vkCreateWin32SurfaceKHR)vk_dlss_instance_proc(r->inst, "vkCreateWin32SurfaceKHR");
    void *hwnd = SDL_GetPointerProperty(SDL_GetWindowProperties(g_win), SDL_PROP_WINDOW_WIN32_HWND_POINTER, NULL);
    if (sl_create && hwnd) {
        VkWin32SurfaceCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                                          .hinstance = GetModuleHandleW(NULL), .hwnd = hwnd};
        VkResult vr = sl_create(r->inst, &ci, NULL, &r->surface);
        rt_log("gfx: window surface through NVIDIA Streamline (%d)", (int)vr);
        if (vr == VK_SUCCESS) return;
        r->surface = VK_NULL_HANDLE;
    }
#endif
    if (!SDL_Vulkan_CreateSurface(g_win, r->inst, NULL, &r->surface)) {
        rt_log("gfx: SDL_Vulkan_CreateSurface failed (%s)", SDL_GetError());
        r->surface = VK_NULL_HANDLE;
    }
}

VkSurfaceKHR wsys_surface(VkInstance inst) {
    SurfaceReq r = {inst, VK_NULL_HANDLE};
    run_on_window(make_surface, &r);
    return r.surface;
}

void wsys_client_size(int *w, int *h) {
    *w = *h = 0;
    if (g_win) SDL_GetWindowSizeInPixels(g_win, w, h);
}

int wsys_hdr(float *sdr_white, float *headroom) {
    *sdr_white = *headroom = 0;
    if (!g_win) return -1;
    SDL_PropertiesID p = SDL_GetWindowProperties(g_win);
    if (!p || !SDL_HasProperty(p, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN)) return -1;
    // SDL's X11 driver sets the property but never to true (it cannot know). Inside gamescope (its Xwayland: Steam
    // Deck's game mode) that is unknown, so the surface's formats decide (gfx_hdr.c: HDR10 only with its HDR on); hdr5,
    // 12/11/2026, was "not in HDR" there. Elsewhere on X11 it stays SDR: a driver may list HDR10 on an SDR screen.
    const char *drv = SDL_GetCurrentVideoDriver();
    int gamescope = drv && !strcmp(drv, "x11") && SDL_getenv("GAMESCOPE_WAYLAND_DISPLAY");
    if (!SDL_GetBooleanProperty(p, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false)) return gamescope ? -1 : 0;
    *sdr_white = SDL_GetFloatProperty(p, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0f);
    *headroom = SDL_GetFloatProperty(p, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 0.0f);
    return 1;
}

int wsys_minimized(void) { return g_win && (SDL_GetWindowFlags(g_win) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)); }

static void resize_window(void *arg) {
    const int *wh = arg;
    set_pixel_size(wh[0], wh[1]);
    SDL_SyncWindow(g_win);
}

void wsys_resize(int w, int h) {
    int wh[2] = {w, h};
    run_on_window(resize_window, wh);
}

// ---- --probe-window: synthetic events through the event handler, on the window thread
static void probe_event(void *arg) { handle(arg); }

void wsys_probe_focus(int in) {
    SDL_Event e = {.window = {.type = in ? SDL_EVENT_WINDOW_FOCUS_GAINED : SDL_EVENT_WINDOW_FOCUS_LOST,
                              .windowID = SDL_GetWindowID(g_win)}};
    run_on_window(probe_event, &e);
}

void wsys_probe_escape(void) {
    SDL_Event e = {.key = {.type = SDL_EVENT_KEY_DOWN, .scancode = SDL_SCANCODE_ESCAPE, .key = SDLK_ESCAPE, .down = true,
                           .windowID = SDL_GetWindowID(g_win)}};
    run_on_window(probe_event, &e);
    e.key.type = SDL_EVENT_KEY_UP, e.key.down = false;
    run_on_window(probe_event, &e);
}

// SDL reports no activation by a title bar click: only the client click exists.
int wsys_probe_click(int where) {
    if (where == 2) return 0;
    SDL_Event e = {.button = {.type = SDL_EVENT_MOUSE_BUTTON_DOWN, .button = SDL_BUTTON_LEFT, .down = true,
                              .windowID = SDL_GetWindowID(g_win)}};
    run_on_window(probe_event, &e);
    e.button.type = SDL_EVENT_MOUSE_BUTTON_UP, e.button.down = false;
    run_on_window(probe_event, &e);
    return 1;
}
