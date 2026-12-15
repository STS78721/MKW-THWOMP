// Vulkan surface and swapchain, present blit, 60 Hz vsync thread, focus: the window-system-free half of the window
// (the other half: gfx_window_sdl.c, through gfx_wsys.h).
// Swapchain set-up ported from LAS Recomp, runtime/nvn/vulkan/device.c:254-330 (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai). Focus and vsync behaviour from
// MacNativeGames, games/totk/runtime/frontend.m:88-97, 175-176, 350-352 (https://github.com/ly05010419/MacNativeGames @
// b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026 MacNativeGames contributors).
//
// Threads: the window thread (the back end's) owns the window and never runs guest code. The vsync thread signals the
// bound system events. Presents come from any host thread (the back end's present worker) and take g_pl; every queue
// submission takes the recursive queue lock (vk_queue_lock). The swapchain is rebuilt lazily: a resize only marks it
// dirty (gfx_window_mark_dirty), the next present (or gfx_window_resize) rebuilds it.
//
// The in-game menu (ui/menu/menu.h) draws over the game image in the present's command buffer, after the blit. The window's
// size and fullscreen state are the settings MKW_WINDOW_SIZE and MKW_FULLSCREEN, which the back end applies at start
// and whenever a cfg_set changes them (window_settings_live -> gfx_window_apply_settings).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "flight.h"
#include "fs.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "hacks.h"
#include "host.h"
#include "nvn_api.h"
#include "ui/menu/menu.h"
#include "sl_shim.h"
#include "vk.h"
#include "vk_fsr_fg.h"
#include "vk_xefg.h"
#include "platform/platform.h"

#define FRAMES (2 * VK_FG_MAX)   // slots made: frame generation blits VK_FG_MAX at once, and reusing a slot waits for
                                 // its fence (the present thread holding the replay's drain)
#define MAX_IMAGES 16
#define VSYNC_NS 1000000000ull
#define VSYNC_HZ 60

// ---- queue lock
// Taking it sends the parts waiting for the submit thread first (vk_sync.c, MKW_SUBMIT_THREAD): what the taker submits
// comes after them in queue order.
static PlatRMutex g_ql;
void vk_queue_lock(void) {
    plat_rmutex_lock(&g_ql);
    vk_sync_parts_flush();
}
void vk_queue_unlock(void) { plat_rmutex_unlock(&g_ql); }

// ---- window state shared with the back end
static VkSurfaceKHR g_surface;
static volatile int32_t g_dirty;               // the window was resized; swapchain stale
static volatile int32_t g_focused = 1;
static volatile int32_t g_focus_msgs;
static PlatRMutex g_start_lock;       // gfx_window_start / vsync start
static int g_started;

void gfx_window_mark_dirty(void) { plat_xchg32(&g_dirty, 1); }

// The window gained or lost the focus: the game hears it as nn::oe's focus state and a notification message, from
// its startup logo's end on (ov_system.c oe_set_focus).
void gfx_window_focus_changed(int in) {
    plat_xchg32(&g_focused, in);
    oe_set_focus(in);                          // pinned to 1 by MKW_ASSUME_FOCUS inside
    plat_inc32(&g_focus_msgs);
}

// The window was closed: the process ends with it, as in MNG, once a save Commit still running in the background is
// done.
void gfx_window_closed(void) {
    rt_log("gfx: window closed; exiting");
    fs_save_flush();
    vk_pipeline_save();
    prof_write();   // plat_exit runs no atexit handlers
    plat_exit(0);
}

// MKW_FULLSCREEN: 0 = windowed, 1 = fullscreen, 2 = borderless (DWM-safe). MKW_WINDOW_SIZE=<w>x<h>: client area.
int gfx_cfg_fullscreen(void) {
    const char *v = cfg_value("MKW_FULLSCREEN");
    if (!v || !*v) return 0;
    if (!strcmp(v, "2") || !strcmp(v, "borderless")) return 2;
    if (!strcmp(v, "1") || !strcmp(v, "true") || !strcmp(v, "on") || !strcmp(v, "yes")) return 1;
    return 0;
}

void gfx_cfg_window_size(int *w, int *h) {
    int x = 0, y = 0;
    if (sscanf(cfg_value("MKW_WINDOW_SIZE"), "%dx%d", &x, &y) != 2 || x < 640 || y < 360 || x > 7680 || y > 4320)
        sscanf(cfg_meta("WINDOW_SIZE")->def, "%dx%d", &x, &y);   // unparsable or out of range: the default
    *w = x;
    *h = y;
}

// The refresh rate of the window's monitor, measured by the back end's window thread when the window opens, lands on
// another monitor or the display mode changes; logged when it changes.
static volatile int32_t g_rate_mhz;   // millihertz, 0 unknown

void gfx_window_set_refresh(double hz) {
    int32_t mhz = (int32_t)(hz * 1000 + 0.5);
    if (plat_xchg32(&g_rate_mhz, mhz) != mhz) rt_log("gfx: monitor refresh rate %.3f Hz", hz);
}

double vk_present_refresh_hz(void) { return __atomic_load_n(&g_rate_mhz, __ATOMIC_RELAXED) / 1000.0; }

// ---- swapchain and present state (g_pl)
static PlatRMutex g_pl;
static VkSwapchainKHR g_sc;
static VkFormat g_sc_fmt;
static int g_sc_hdr;   // HDR10 (gfx_hdr.c): the game's PQ picture; the menu, captures and thumbnails convert
static VkExtent2D g_sc_ext;
// The part of the swapchain image the window shows: all of it, except when the driver's surface is larger than the
// window (#140, ROG Ally on Windows at 1280x720 with a 1920x1080 panel: AMD's driver gave a 1920x1080 surface for the
// 1280x720 window and Windows showed its top-left 1280x720, so the picture fitted to 1920x1080 was cut off).
static VkExtent2D g_sc_vis;
static int g_scaler;                        // the last present: 0 1:1, 1 bilinear, 2 FSR 1, 3 NIS, 4 MAKO
static uint32_t g_sc_n;
static VkImage g_sc_img[MAX_IMAGES];
static VkImageView g_sc_view[MAX_IMAGES];   // colour attachment views for the menu overlay
static VkSemaphore g_render_done[MAX_IMAGES];
static VkCommandPool g_pool;
static VkCommandBuffer g_cb[FRAMES];
static VkFence g_fence[FRAMES];
static VkSemaphore g_acquire[FRAMES];
static unsigned g_frame;
static volatile uint64_t g_present_frame;   // game frame number set by vk_backend.c before present
static int g_capture;
static VkBuffer g_cap_buf;
static VmaAllocation g_cap_alloc;
static uint8_t *g_cap_ptr;
static VkDeviceSize g_cap_size;
static int g_cap_w, g_cap_h, g_cap_valid;
typedef struct {
    uint32_t idx;
    int xefg_mode;
    uint32_t xefg_slot;
    uint64_t xefg_sig_val;
    int xefg_reset;
    float xefg_dt_ms;
} PendingFlip;
// The swapchain images whose blit was submitted and whose present waits, oldest first: vk_present_flip presents the
// oldest. More than one only with frame generation (vk_present_blit_ahead).
static PendingFlip g_flip_q[MAX_IMAGES];
static uint64_t g_flip_id;   // THWOMP: the present id of the next flip (vk_present_flip_id), 0 none
static int g_flip_n;
static int g_sc_dlssg;       // 1 when g_sc was created with Streamline DLSS-G loaded
static int g_sc_is_fsr_fg;   // 1 when g_sc is an AMD FidelityFX FrameInterpolationSwapChainVK
static int g_xefg_mode;      // 1 when Intel XeSS-FG DXGI swapchain owns HWND (g_sc == VK_NULL_HANDLE)
static uint64_t g_xefg_last_ns;
static VkExtent2D g_sc_max_ext;
static int g_sc_built_cw, g_sc_built_ch, g_sc_mismatch_tries;
static float g_aspect;           // gfx_aspect_set: the ultrawide output's aspect (MKW_ASPECT), 0 at 16:9
void gfx_aspect_set(float a) { g_aspect = a; }
void vk_present_set_frame(uint64_t frame) { __atomic_store_n(&g_present_frame, frame, __ATOMIC_RELAXED); }
static int g_frames = 2;         // slots in use (create_swapchain): 2, FRAMES with frame generation
static int g_ahead = 1;          // presents that may wait at once: the swapchain's images past its minimum

// ---- MKW_FLIGHT thumbnails (flight.c; g_pl): each present also blits the swapchain image down into slot frame % g_th_n
// of a host-visible ring. A slot's tag names the frame it holds complete; recording a new frame clears the tag first,
// and the tag is set once the fence of that present has signalled.
#define TH_BYTES ((VkDeviceSize)FLIGHT_THUMB_W * FLIGHT_THUMB_H * 4)
static int g_th_n, g_th_failed;
static uint64_t g_th_frame;                // frame of the next vk_present_image call (vk_thumbs_frame)
static uint64_t *g_th_tag;                 // per ring slot
static uint64_t g_th_pending[FRAMES];      // per fence slot: the frame whose thumbnail its submission writes
static VkImage g_th_img;
static VmaAllocation g_th_img_alloc;
static VkFormat g_th_fmt;
static VkBuffer g_th_buf;
static VmaAllocation g_th_alloc;
static uint8_t *g_th_ptr;

// ---- vsync
static PlatMutex g_vs_lock = PLAT_MUTEX_INIT;
static uint64_t g_vs_ev[16];
static int g_vs_nev;
static volatile int32_t *g_vs_ctr[4];
static int g_vs_nctr;
static volatile int64_t g_ticks;
static int g_vs_started;

// The ticks go `turbo_speed` times faster while the turbo is on (core/hacks/turbo.c): each one is due one period after
// the previous one's due time, so the rate changes at once without a step.
static void vsync_main(void *arg) {
    (void)arg;
    plat_thread_priority(PLAT_PRIO_HIGHEST);
    uint64_t n = 0, due = kern_now_ns();
    for (;;) {
        due += VSYNC_NS / VSYNC_HZ / (uint64_t)turbo_speed();
        uint64_t now = kern_now_ns();
        if (now > due + 100000000ull) {                  // the process stalled: restart the schedule, no catch-up burst
            due = now;
        } else if (due > now) {
            plat_wait_ns(due - now);
        }
        n++;
        plat_xchg64(&g_ticks, (int64_t)n);
        uint64_t ev[16];
        volatile int32_t *ctr[4];
        int ne, nc;
        plat_mutex_lock_shared(&g_vs_lock);
        ne = g_vs_nev;
        nc = g_vs_nctr;
        memcpy(ev, g_vs_ev, sizeof ev);
        memcpy(ctr, g_vs_ctr, sizeof ctr);
        plat_mutex_unlock_shared(&g_vs_lock);
        for (int i = 0; i < nc; i++) plat_inc32(ctr[i]);
        for (int i = 0; i < ne; i++) kern_signal_system_event(ev[i]);
    }
    return;
}

static void vsync_ensure(void) {
    plat_rmutex_lock(&g_start_lock);
    if (!g_vs_started) {
        g_vs_started = 1;
        if (!plat_thread_spawn(vsync_main, NULL, "vsync", 0)) rt_fatal("gfx: cannot start the vsync thread");
    }
    plat_rmutex_unlock(&g_start_lock);
}

void gfx_vsync_bind(uint64_t system_event) {
    plat_mutex_lock(&g_vs_lock);
    int have = 0;
    for (int i = 0; i < g_vs_nev; i++) have |= g_vs_ev[i] == system_event;
    if (!have) {
        if (g_vs_nev == 16) rt_fatal("gfx: more than 16 vsync events");
        g_vs_ev[g_vs_nev++] = system_event;
    }
    plat_mutex_unlock(&g_vs_lock);
    vsync_ensure();
}

void gfx_vsync_bind_counter(volatile int32_t *counter) {
    plat_mutex_lock(&g_vs_lock);
    if (g_vs_nctr == 4) rt_fatal("gfx: more than 4 vsync counters");
    g_vs_ctr[g_vs_nctr++] = counter;
    plat_mutex_unlock(&g_vs_lock);
    vsync_ensure();
}

// ---- focus
int gfx_window_focused(void) { return g_focused; }
unsigned gfx_window_focus_messages(void) { return (unsigned)g_focus_msgs; }

// Present path (g_pl held): a settings change (cfg_version) reaches the window thread, which applies a changed size or
// fullscreen; a changed MKW_VK_PRESENT, or frame generation turned on or off (its spare images), rebuilds the
// swapchain at this present.
static void window_settings_live(void) {
    static unsigned seen;
    static int started, fg, dlssg, fsrfg, xefg;
    static char present[16];   // the MKW_VK_PRESENT the swapchain was made with
    unsigned v = cfg_version();
    if (started && v == seen) return;
    seen = v;
    const char *e = cfg_value("MKW_VK_PRESENT");
    // THWOMP: swapchain owner switches (THWOMP spare images / DLSS-G proxy / AMD FSR-FG / Intel XeSS-FG DXGI)
    int dg = vk_dlssg_frames() > 0;
    int ffg = !dg && vk_fsr_fg_wanted() && vk_fsr_fg_available();
    int xfg = !dg && vk_xefg_wanted() && vk_xefg_available();
    if (!started || strncmp(e, present, sizeof present - 1) || fg != vk_fg_wanted() || dg != dlssg || ffg != fsrfg ||
        xfg != xefg) {
        snprintf(present, sizeof present, "%s", e);
        fg = vk_fg_wanted();
        dlssg = dg;
        fsrfg = ffg;
        xefg = xfg;
        if (started) plat_xchg32(&g_dirty, 1);
    }
    if (g_xefg_mode) vk_xefg_set_mult(vk_xefg_cfg_mult());
    if (started) gfx_window_apply_settings();
    started = 1;
}

// ---- swapchain
static const char *g_present_got = "";   // the MKW_VK_PRESENT value of the mode the swapchain got; "" before one

static VkPresentModeKHR pick_present_mode(VkPhysicalDevice pd) {
    const char *e = cfg_value("MKW_VK_PRESENT");
    int dlssg = vk_dlssg_frames() > 0;
    int fsr_fg = !dlssg && vk_fsr_fg_wanted() && vk_fsr_fg_available();
    VkPresentModeKHR want = !strcmp(e, "mailbox") ? VK_PRESENT_MODE_MAILBOX_KHR
                            : !strcmp(e, "immediate") ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_FIFO_KHR;
    // Notebook §8.4: under Streamline DLSS-G or AMD Native Vulkan FSR-FG, MAILBOX paces generated frames unevenly
    // and tears once output crosses the monitor refresh ceiling; promote mailbox -> tear-free fifo, honoring
    // immediate only when the player explicitly selects Immediate.
    if ((dlssg || fsr_fg) && want == VK_PRESENT_MODE_MAILBOX_KHR) want = VK_PRESENT_MODE_FIFO_KHR;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, g_surface, &n, NULL);
    VkPresentModeKHR m[16];
    if (n > 16) n = 16;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, g_surface, &n, m);
    VkPresentModeKHR got = VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t i = 0; i < n; i++) if (m[i] == want) got = want;
    // Mailbox missing (several AMD drivers): stay on plain FIFO (tear-free). Do not use FIFO_RELAXED — that shows a
    // late frame immediately and tears (map pan especially). Mailbox and Immediate remain selectable when offered.
    if (got != want && want == VK_PRESENT_MODE_MAILBOX_KHR)
        rt_log("gfx: mailbox not offered; using VSync (fifo)");
    const char *name = got == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : got == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : "fifo";
    __atomic_store_n(&g_present_got, name, __ATOMIC_RELEASE);
    static int logged = -1;   // the mode last logged: a change from the menu shows in the log
    if ((int)got != logged) {
        logged = (int)got;
        rt_log("gfx: present mode %s (MKW_VK_PRESENT=%s)", name, e);
    }
    return got;
}

const char *gfx_window_present_mode(void) { return __atomic_load_n(&g_present_got, __ATOMIC_ACQUIRE); }

// THWOMP: the swapchain calls, through NVIDIA Streamline's proxies when DLSS is on (vk_dlss.c: its frame-end work
// runs in the present), else Vulkan's own.
typedef struct {
    PFN_vkCreateSwapchainKHR create;
    PFN_vkDestroySwapchainKHR destroy;
    PFN_vkGetSwapchainImagesKHR images;
    PFN_vkAcquireNextImageKHR acquire;
    PFN_vkQueuePresentKHR present;
} ScFns;
static const ScFns *sc_fns(void) {
    static ScFns f;
    static int done;
    if (!done) {
        f = (ScFns){vkCreateSwapchainKHR, vkDestroySwapchainKHR, vkGetSwapchainImagesKHR, vkAcquireNextImageKHR,
                    vkQueuePresentKHR};
        PFN_vkVoidFunction p;
        if ((p = vk_dlss_proc("vkCreateSwapchainKHR"))) f.create = (PFN_vkCreateSwapchainKHR)p;
        if ((p = vk_dlss_proc("vkDestroySwapchainKHR"))) f.destroy = (PFN_vkDestroySwapchainKHR)p;
        if ((p = vk_dlss_proc("vkGetSwapchainImagesKHR"))) f.images = (PFN_vkGetSwapchainImagesKHR)p;
        if ((p = vk_dlss_proc("vkAcquireNextImageKHR"))) f.acquire = (PFN_vkAcquireNextImageKHR)p;
        if ((p = vk_dlss_proc("vkQueuePresentKHR"))) f.present = (PFN_vkQueuePresentKHR)p;
        if (f.present != vkQueuePresentKHR) rt_log("gfx: swapchain calls through NVIDIA Streamline (DLSS)");
        done = 1;
    }
    return &f;
}

// Queues the oldest present a blit left waiting (g_pl held).
static void flip_one_locked(void) {
    if (!g_flip_n) return;
    PendingFlip pf = g_flip_q[0];
    g_flip_n--;
    memmove(g_flip_q, g_flip_q + 1, (size_t)g_flip_n * sizeof *g_flip_q);
    uint64_t id = g_flip_id;
    g_flip_id = 0;
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (pf.xefg_mode) {
        if (!g_xefg_mode) return;
        const char *pe = cfg_value("MKW_VK_PRESENT");
        int vsync_fifo = !strcmp(pe, "fifo") ? 1 : 0;
        uint32_t fid = (uint32_t)(id ? id : (g_present_frame ? g_present_frame : g_frame));
        if (id) vk_reflex_present(id, 0);
        // Notify NVIDIA Streamline sl.common presentCommon() so DLSS SR + Intel XeSS-FG runs cleanly.
        vk_dlss_notify_external_present(c->gfx_queue, VK_NULL_HANDLE, 0);
        int ok = vk_xefg_present(c, pf.xefg_slot, pf.xefg_sig_val, fid, pf.xefg_dt_ms, pf.xefg_reset, vsync_fifo);
        vk_dlss_notify_external_present(c->gfx_queue, VK_NULL_HANDLE, 1);
        if (id) vk_reflex_present(id, 1);
        if (!ok) plat_xchg32(&g_dirty, 1);
        return;
    }
    if (!g_sc) return;
    uint32_t idx = pf.idx;
    if (g_sc_is_fsr_fg) {
        VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1,
                               .pWaitSemaphores = &g_render_done[idx], .swapchainCount = 1, .pSwapchains = &g_sc,
                               .pImageIndices = &idx};
        if (id) vk_reflex_present(id, 0);
        // MUST NOT hold vk_queue_lock across vk_fsr_fg_queue_present: FFX worker submits via our lock-wrapped callback.
        vk_dlss_notify_external_present(c->gfx_queue, VK_NULL_HANDLE, 0);
        VkResult r = vk_fsr_fg_queue_present(c->gfx_queue, &pi);
        vk_dlss_notify_external_present(c->gfx_queue, VK_NULL_HANDLE, 1);
        if (id) vk_reflex_present(id, 1);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
        return;
    }
    VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1,
                           .pWaitSemaphores = &g_render_done[idx], .swapchainCount = 1, .pSwapchains = &g_sc,
                           .pImageIndices = &idx};
    // THWOMP Reflex (vk_reflex.c): the game frame's present carries its id, between the present markers; through
    // Streamline (DLSS frame generation) the markers always, and Streamline gives the present its id
    VkPresentIdKHR pid = {.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR, .swapchainCount = 1, .pPresentIds = &id};
    int reflex = id && (vk_reflex_on() || vk_dlssg_reflex());
    if (reflex && !vk_dlssg_reflex()) pi.pNext = &pid;
    if (id) vk_reflex_present(id, 0);
    vk_queue_lock();
    VkResult r = sc_fns()->present(c->gfx_queue, &pi);
    vk_queue_unlock();
    if (id) vk_reflex_present(id, 1);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
}

// Queues every waiting present (g_pl held). A swapchain rebuild and the next blit (not an ahead one) flush them first;
// the device release drops them.
static void flip_locked(void) {
    while (g_flip_n) flip_one_locked();
}

static void free_capture(void) {
    VkCtx *c = vk_ctx();
    if (g_cap_buf && c) vmaDestroyBuffer(c->vma, g_cap_buf, g_cap_alloc);
    g_cap_buf = VK_NULL_HANDLE;
    g_cap_ptr = NULL;
    g_cap_size = 0;
    g_cap_valid = 0;
}

static void destroy_vk_swapchain_locked(VkCtx *c) {
    if (!c || !c->device) return;
    if (!g_sc && !g_sc_n) return;
    vk_queue_lock();
    vk_wait_device_idle(c->device);
    vk_queue_unlock();
    vk_reflex_swapchain(VK_NULL_HANDLE);
    for (uint32_t i = 0; i < g_sc_n; i++) {
        vkDestroySemaphore(c->device, g_render_done[i], NULL);
        if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
        g_sc_view[i] = VK_NULL_HANDLE;
    }
    g_sc_n = 0;
    if (g_sc) {
        if (g_sc_is_fsr_fg) {
            vk_fsr_fg_destroy_swapchain(c, g_sc);
            g_sc_is_fsr_fg = 0;
        } else {
            vk_queue_lock();
            sc_fns()->destroy(c->device, g_sc, NULL);
            vk_queue_unlock();
            g_sc_dlssg = 0;
        }
        g_sc = VK_NULL_HANDLE;
    }
}

// Returns 1 with a usable swapchain (Vulkan, Streamline DLSS-G, AMD FSR-FG, or Intel XeSS-FG DXGI), 0 when minimised.
// Called with g_pl held.
static int create_swapchain(void) {
    flip_locked();   // the acquired image goes out before its swapchain is replaced
    // Notebook §8.4.5: clear g_dirty BEFORE querying client/surface size so any resize arriving mid-build is kept.
    plat_xchg32(&g_dirty, 0);
    VkCtx *c = vk_ctx();
    int cw = 0, ch = 0;
    wsys_client_size(&cw, &ch);
    g_sc_built_cw = cw;
    g_sc_built_ch = ch;

    uint32_t dg = vk_dlssg_frames();
    int dlssg = dg > 0;
    // 1. Intel XeSS-FG Vulkan->DX12 bridge: DXGI owns HWND cleanly (destroy any VkSwapchainKHR first).
    if (!dlssg && vk_xefg_wanted() && vk_xefg_available()) {
        if (cw <= 0 || ch <= 0) return 0;
        destroy_vk_swapchain_locked(c);
        void *hwnd = wsys_hwnd();
        int want_mult = vk_xefg_cfg_mult();
        const char *pe = cfg_value("MKW_VK_PRESENT");
        int vsync_fifo = !strcmp(pe, "fifo") ? 1 : 0;
        if (hwnd && vk_xefg_ensure(c, hwnd, (uint32_t)cw, (uint32_t)ch, want_mult, vsync_fifo)) {
            g_xefg_mode = 1;
            g_sc_fmt = vk_xefg_format();
            g_sc_hdr = 0;
            g_sc_ext = g_sc_vis = (VkExtent2D){(uint32_t)cw, (uint32_t)ch};
            g_sc_max_ext = (VkExtent2D){UINT32_MAX, UINT32_MAX};
            g_frames = FRAMES;
            g_ahead = 2;
            free_capture();
            __atomic_store_n(&g_present_got, vsync_fifo ? "fifo" : !strcmp(pe, "immediate") ? "immediate" : "mailbox",
                             __ATOMIC_RELEASE);
            return 1;
        }
        g_xefg_mode = 0;
    } else if (g_xefg_mode) {
        vk_xefg_destroy_swapchain(c);
        g_xefg_mode = 0;
    }

    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c->phys, g_surface, &caps) != VK_SUCCESS) return 0;
    g_sc_max_ext = caps.maxImageExtent;
    VkExtent2D ext = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent
                                                            : (VkExtent2D){(uint32_t)cw, (uint32_t)ch};
    if (!ext.width || !ext.height) return 0;
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->phys, g_surface, &nf, NULL);
    VkSurfaceFormatKHR fmts[64];
    if (nf > 64) nf = 64;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->phys, g_surface, &nf, fmts);
    if (!nf) return 0;
    // UNORM: the blit writes the bytes the game wrote (no sRGB encode); in HDR10 the game's own PQ picture.
    VkSurfaceFormatKHR sf = fmts[0];
    int found = gfx_hdr_pick(fmts, nf, &sf);
    for (uint32_t i = 0; i < nf && !found; i++)
        if (fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { sf = fmts[i]; found = 1; }
    for (uint32_t i = 0; i < nf && !found; i++)
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { sf = fmts[i]; found = 1; }
    int want_hdr = sf.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    int want_fsr_fg = !dlssg && !want_hdr && vk_fsr_fg_wanted() && vk_fsr_fg_available();

    // Spare images: THWOMP FG blits several at once; DLSS-G & FSR-FG also need headroom for generated presents.
    uint32_t spare = (vk_fg_wanted() || dlssg || want_fsr_fg) ? (uint32_t)VK_FG_MAX : 1;
    uint32_t count = caps.minImageCount + spare;
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;
    if (count > 8) count = 8;
    g_ahead = count > caps.minImageCount ? (int)(count - caps.minImageCount) : 1;
    // Slots in use: 2 without frame generation, as before it existed, so the pacing of the present thread (its fence
    // waits) is unchanged where RADV hangs on it (#43, #50); the device is idle below, so no slot is in flight.
    g_frames = (vk_fg_wanted() || dlssg || want_fsr_fg) ? FRAMES : 2;
    static int warned;
    if ((vk_fg_wanted() || dlssg) && g_ahead < 2 && !warned++)
        rt_log("gfx: frame generation is on but the swapchain allows no spare image (max %u): no frames are made",
               caps.maxImageCount);
    if (dlssg) {
        static int said_imgs;
        if (!said_imgs++)
            rt_log("gfx: DLSS frame generation swapchain %u images (min %u + %u spare)", count, caps.minImageCount,
                   count > caps.minImageCount ? count - caps.minImageCount : 0);
    }

    VkPresentModeKHR pmode = pick_present_mode(c->phys);
    VkSwapchainLatencyCreateInfoNV lci = {.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV,
                                          .latencyModeEnable = VK_TRUE};
    VkSwapchainCreateInfoKHR ci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = (!want_fsr_fg && c->has_low_latency) ? &lci : NULL,
        .surface = g_surface, .minImageCount = count,
        .imageFormat = sf.format, .imageColorSpace = sf.colorSpace, .imageExtent = ext, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,   // every surface supports it (the menu overlay draws into it)
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE, .preTransform = caps.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = pmode, .clipped = VK_TRUE,
        .oldSwapchain = VK_NULL_HANDLE};

    if (g_sc_is_fsr_fg || want_fsr_fg) {
        // 2. AMD Native Vulkan FSR-FG swapchain transition (MUST NOT hold vk_queue_lock across FFX calls).
        destroy_vk_swapchain_locked(c);
        if (want_fsr_fg && vk_fsr_fg_create_swapchain(c, &ci, &g_sc, &g_sc_n, g_sc_img, MAX_IMAGES)) {
            g_sc_is_fsr_fg = 1;
            g_sc_dlssg = 0;
        } else {
            vk_queue_lock();
            if (vk_dlssg_loaded()) vk_dlssg_swapchain(dlssg);
            g_sc_dlssg = dlssg;
            ci.pNext = c->has_low_latency ? &lci : NULL;
            VkResult r = sc_fns()->create(c->device, &ci, NULL, &g_sc);
            if (r != VK_SUCCESS) {
                rt_log("gfx: vkCreateSwapchainKHR failed (%d)", (int)r);
                vk_queue_unlock();
                return 0;
            }
            g_sc_n = 0;
            sc_fns()->images(c->device, g_sc, &g_sc_n, NULL);
            if (g_sc_n > MAX_IMAGES) g_sc_n = MAX_IMAGES;
            sc_fns()->images(c->device, g_sc, &g_sc_n, g_sc_img);
            g_sc_is_fsr_fg = 0;
            vk_reflex_swapchain(g_sc);
            gfx_hdr_metadata(g_sc);
            vk_queue_unlock();
        }
        g_sc_fmt = sf.format;
        g_sc_hdr = want_hdr;
        g_sc_ext = g_sc_vis = ext;
        if (cw > 0 && ch > 0 && ((uint32_t)cw < ext.width || (uint32_t)ch < ext.height)) {
            g_sc_vis = (VkExtent2D){(uint32_t)cw < ext.width ? (uint32_t)cw : ext.width,
                                    (uint32_t)ch < ext.height ? (uint32_t)ch : ext.height};
        }
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkCreateSemaphore(c->device, &semi, NULL, &g_render_done[i]);
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g_sc_img[i],
                                        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = sf.format,
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            if (vkCreateImageView(c->device, &vi, NULL, &g_sc_view[i]) != VK_SUCCESS) g_sc_view[i] = VK_NULL_HANDLE;
        }
        free_capture();
        return 1;
    }

    // 3. Standard Vulkan / NVIDIA Streamline DLSS-G swapchain path.
    vk_queue_lock();
    vk_wait_device_idle(c->device);
    if (g_sc && dlssg != g_sc_dlssg) {
        vk_reflex_swapchain(VK_NULL_HANDLE);
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkDestroySemaphore(c->device, g_render_done[i], NULL);
            if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
            g_sc_view[i] = VK_NULL_HANDLE;
        }
        g_sc_n = 0;
        sc_fns()->destroy(c->device, g_sc, NULL);
        g_sc = VK_NULL_HANDLE;
    }
    if (vk_dlssg_loaded()) vk_dlssg_swapchain(dlssg);
    g_sc_dlssg = dlssg;
    VkSwapchainKHR old = g_sc;
    ci.oldSwapchain = old;
    vk_reflex_swapchain(VK_NULL_HANDLE);
    VkResult r = sc_fns()->create(c->device, &ci, NULL, &g_sc);
    if (r != VK_SUCCESS) {
        rt_log("gfx: vkCreateSwapchainKHR failed (%d)", (int)r);
        g_sc = old;
        vk_queue_unlock();
        return 0;
    }
    for (uint32_t i = 0; i < g_sc_n; i++) {
        vkDestroySemaphore(c->device, g_render_done[i], NULL);
        if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
        g_sc_view[i] = VK_NULL_HANDLE;
    }
    if (old) sc_fns()->destroy(c->device, old, NULL);
    vk_reflex_swapchain(g_sc);
    gfx_hdr_metadata(g_sc);
    g_sc_fmt = sf.format;
    g_sc_hdr = want_hdr;
    g_sc_ext = g_sc_vis = ext;
    if (cw > 0 && ch > 0 && ((uint32_t)cw < ext.width || (uint32_t)ch < ext.height)) {
        g_sc_vis = (VkExtent2D){(uint32_t)cw < ext.width ? (uint32_t)cw : ext.width,
                                (uint32_t)ch < ext.height ? (uint32_t)ch : ext.height};
        static int logged;
        if (!logged++)
            rt_log("gfx: the driver's surface is %ux%u for a %dx%d window: the picture goes in the window's part", ext.width,
                   ext.height, cw, ch);
    }
    // the count first, then the images: DLSS frame generation's proxy (Streamline) makes its own images on the first
    // call and fills as many as the count says on the second
    g_sc_n = 0;
    sc_fns()->images(c->device, g_sc, &g_sc_n, NULL);
    if (g_sc_n > MAX_IMAGES) g_sc_n = MAX_IMAGES;
    sc_fns()->images(c->device, g_sc, &g_sc_n, g_sc_img);
    VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < g_sc_n; i++) {
        vkCreateSemaphore(c->device, &semi, NULL, &g_render_done[i]);
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g_sc_img[i],
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = sf.format,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &g_sc_view[i]) != VK_SUCCESS) g_sc_view[i] = VK_NULL_HANDLE;
    }
    free_capture();
    vk_queue_unlock();
    return 1;
}

static void sync_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 s0,
                         VkAccessFlags2 a0, VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = s0, .srcAccessMask = a0,
                               .dstStageMask = s1, .dstAccessMask = a1, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int ensure_capture_buffer(void) {
    VkCtx *c = vk_ctx();
    VkDeviceSize need = (VkDeviceSize)g_sc_ext.width * g_sc_ext.height * 4;
    if (g_cap_buf && g_cap_size == need) return 1;
    free_capture();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = need, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &g_cap_buf, &g_cap_alloc, &info) != VK_SUCCESS) { g_cap_buf = VK_NULL_HANDLE; return 0; }
    g_cap_ptr = info.pMappedData;
    g_cap_size = need;
    return g_cap_ptr != NULL;
}

void vk_thumbs_enable(int n) {
    plat_rmutex_lock(&g_pl);
    if (!g_th_n && n > 0 && (g_th_tag = calloc((size_t)n, sizeof *g_th_tag))) g_th_n = n;
    plat_rmutex_unlock(&g_pl);
}

void vk_thumbs_frame(uint64_t frame) {
    plat_rmutex_lock(&g_pl);
    g_th_frame = frame;
    plat_rmutex_unlock(&g_pl);
}

static void free_thumbs(void) {
    VkCtx *c = vk_ctx();
    if (g_th_img && c) vmaDestroyImage(c->vma, g_th_img, g_th_img_alloc);
    if (g_th_buf && c) vmaDestroyBuffer(c->vma, g_th_buf, g_th_alloc);
    g_th_img = VK_NULL_HANDLE, g_th_buf = VK_NULL_HANDLE, g_th_ptr = NULL;
    if (g_th_tag) memset(g_th_tag, 0, sizeof *g_th_tag * (size_t)g_th_n);
    memset(g_th_pending, 0, sizeof g_th_pending);
}

// The ring and the blit target in the swapchain's format; allocated on the first present, the image again when the
// swapchain format changes. A failure turns the thumbnails off for the session.
static int ensure_thumbs(void) {
    if (!g_th_n || g_th_failed || !g_th_frame) return 0;
    VkCtx *c = vk_ctx();
    if (!g_th_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = TH_BYTES * (VkDeviceSize)g_th_n,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &g_th_buf, &g_th_alloc, &info) != VK_SUCCESS || !info.pMappedData) {
            if (g_th_buf) vmaDestroyBuffer(c->vma, g_th_buf, g_th_alloc);
            g_th_buf = VK_NULL_HANDLE;
            g_th_failed = 1;
            rt_log("gfx: flight thumbnails off: no host-visible ring of %llu MB", (unsigned long long)(bi.size >> 20));
            return 0;
        }
        g_th_ptr = info.pMappedData;
    }
    // an HDR10 swapchain blits into RGBA8: its PQ codes in 8 bits, turned into sRGB when read (vk_thumbs_read)
    VkFormat tf = g_sc_hdr ? VK_FORMAT_R8G8B8A8_UNORM : g_sc_fmt;
    if (g_th_img && g_th_fmt != tf) {
        vmaDestroyImage(c->vma, g_th_img, g_th_img_alloc);   // the previous present's fence was waited for: idle
        g_th_img = VK_NULL_HANDLE;
    }
    if (!g_th_img) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = tf,
                                .extent = {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateImage(c->vma, &ci, &ai, &g_th_img, &g_th_img_alloc, NULL) != VK_SUCCESS) {
            g_th_img = VK_NULL_HANDLE;
            g_th_failed = 1;
            rt_log("gfx: flight thumbnails off: no %ux%u image", FLIGHT_THUMB_W, FLIGHT_THUMB_H);
            return 0;
        }
        g_th_fmt = tf;
    }
    return 1;
}

// dst (TRANSFER_SRC, the swapchain image just written) -> thumbnail image -> ring slot of g_th_frame.
static void record_thumb(VkCommandBuffer cb, VkImage dst, unsigned fence_slot) {
    uint64_t f = g_th_frame;
    unsigned ring = (unsigned)(f % (uint64_t)g_th_n);
    g_th_tag[ring] = 0;   // under g_pl: vk_thumbs_read no longer hands this slot out
    sync_barrier(cb, g_th_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit region = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0, 0, 0}, {(int)g_sc_ext.width, (int)g_sc_ext.height, 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}}};
    vkCmdBlitImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   VK_FILTER_LINEAR);
    sync_barrier(cb, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy bc = {.bufferOffset = TH_BYTES * ring, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                            .imageExtent = {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}};
    vkCmdCopyImageToBuffer(cb, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_th_buf, 1, &bc);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                           .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
    g_th_pending[fence_slot] = f;
    g_th_frame = 0;
}

int vk_thumbs_read(uint64_t frame, uint8_t *rgba) {
    int ok = 0;
    plat_rmutex_lock(&g_pl);
    if (g_th_n && g_th_ptr && frame) {
        unsigned ring = (unsigned)(frame % (uint64_t)g_th_n);
        if (g_th_tag[ring] == frame) {
            VkCtx *c = vk_ctx();
            vmaInvalidateAllocation(c->vma, g_th_alloc, TH_BYTES * ring, TH_BYTES);
            memcpy(rgba, g_th_ptr + TH_BYTES * ring, TH_BYTES);
            ok = g_th_fmt == VK_FORMAT_B8G8R8A8_UNORM || g_th_fmt == VK_FORMAT_B8G8R8A8_SRGB ? 2 : g_sc_hdr ? 3 : 1;
        }
    }
    plat_rmutex_unlock(&g_pl);
    if (ok == 3) {   // 8-bit PQ codes: back to 10 bits, then to sRGB at paper white
        for (size_t i = 0; i < TH_BYTES; i += 4) {
            uint32_t v = (uint32_t)rgba[i] * 1023 / 255 | ((uint32_t)rgba[i + 1] * 1023 / 255) << 10 |
                         ((uint32_t)rgba[i + 2] * 1023 / 255) << 20;
            memcpy(rgba + i, &v, 4);
        }
        gfx_hdr_to_srgb8(rgba, rgba, TH_BYTES / 4, 0);
    }
    if (ok == 2)
        for (size_t i = 0; i < TH_BYTES; i += 4) {
            uint8_t t = rgba[i];
            rgba[i] = rgba[i + 2], rgba[i + 2] = t;
        }
    return ok != 0;
}

void vk_present_capture(int on) {
    plat_rmutex_lock(&g_pl);
    g_capture = on;
    if (!on) g_cap_valid = 0;
    plat_rmutex_unlock(&g_pl);
}

int vk_present_captured(const uint8_t **px, int *w, int *h, VkFormat *fmt) {
    plat_rmutex_lock(&g_pl);
    int ok = g_cap_valid;
    if (ok) { *px = g_cap_ptr; *w = g_cap_w; *h = g_cap_h; *fmt = g_sc_fmt; }
    plat_rmutex_unlock(&g_pl);
    return ok;
}

// ctl "screen PATH": the next present saves its swapchain image as the menu's test shots do
static char g_screen_path[512];
static volatile int32_t g_screen_on;
void vk_present_screen_shot(const char *path) {
    plat_rmutex_lock(&g_pl);
    snprintf(g_screen_path, sizeof g_screen_path, "%s", path);
    plat_rmutex_unlock(&g_pl);
    __atomic_store_n(&g_screen_on, 1, __ATOMIC_RELEASE);
}

static char g_series_dir[400], g_series_path[512];
static volatile int32_t g_series_left;
void vk_present_screen_series(const char *dir, int n) {
    plat_rmutex_lock(&g_pl);
    snprintf(g_series_dir, sizeof g_series_dir, "%s", dir);
    plat_rmutex_unlock(&g_pl);
    __atomic_store_n(&g_series_left, n, __ATOMIC_RELEASE);
}

// The captured swapchain image as a PNG (the menu's test hook), RGBA with opaque alpha.
static void save_capture(const char *path) {
    size_t n = (size_t)g_cap_w * (size_t)g_cap_h * 4;
    uint8_t *px = malloc(n);
    if (!px) return;
    int bgra = g_sc_fmt == VK_FORMAT_B8G8R8A8_UNORM || g_sc_fmt == VK_FORMAT_B8G8R8A8_SRGB;
    if (g_sc_hdr) gfx_hdr_to_srgb8(g_cap_ptr, px, n / 4, g_sc_fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    else for (size_t i = 0; i < n; i += 4) {
        px[i] = g_cap_ptr[i + (bgra ? 2 : 0)];
        px[i + 1] = g_cap_ptr[i + 1];
        px[i + 2] = g_cap_ptr[i + (bgra ? 0 : 2)];
        px[i + 3] = 255;
    }
    rt_write_png(path, px, (uint32_t)g_cap_w, (uint32_t)g_cap_h);
    free(px);
    rt_log("gfx: swapchain shot %s (%dx%d)", path, g_cap_w, g_cap_h);
}

// The rectangle {x, y, w, h} of a dw x dh swapchain image the cw x ch picture goes into: the whole image with
// MKW_PICTURE_FIT=stretch, else the largest one of the picture's own aspect ratio, centred (a 16:9 picture on the Steam
// Deck's 1280x800 screen gets bars of 40 rows above and below; a wider window, bars at the sides).
void gfx_fit_rect(int cw, int ch, int dw, int dh, int out[4]) {
    out[0] = out[1] = 0, out[2] = dw, out[3] = dh;
    if (cw <= 0 || ch <= 0 || !strcmp(cfg_value("MKW_PICTURE_FIT"), "stretch")) return;
    if ((int64_t)dw * ch > (int64_t)dh * cw) out[2] = (int)(((int64_t)dh * cw + ch / 2) / ch);   // window wider: pillarbox
    else out[3] = (int)(((int64_t)dw * ch + cw / 2) / cw);                                        // taller: letterbox
    out[2] += out[2] & 1, out[3] += out[3] & 1;   // even sizes keep the bars equal
    if (out[2] > dw) out[2] = dw;
    if (out[3] > dh) out[3] = dh;
    out[0] = (dw - out[2]) / 2, out[1] = (dh - out[3]) / 2;
}

// THWOMP DLSS with frame generation (vk_backend.c): DLSS once per game frame, before frame generation, which makes its
// frames from the upscaled picture; the presents of the frames shown then skip DLSS (g_dlss_done). DLSS run on each
// shown frame would take the made frames for game frames, with the game frame's motion vectors and jitter.
#define DLSS_SLOTS 8
static VkCommandPool g_dpool;
static VkCommandBuffer g_dcb[DLSS_SLOTS];
static VkFence g_dfence[DLSS_SLOTS];
static unsigned g_dn;
static int g_dlss_done;   // this game frame's DLSS ran (or was tried) in vk_present_dlss_first: the presents skip it

VkImage vk_present_dlss_first(VkImage src, VkFormat fmt, int w, int h, const int crop[4], int *ow, int *oh) {
    g_dlss_done = 0;
    static int mv_debug = -1;   // MKW_MV_DEBUG's picture replaces the game's in the present: DLSS stays there
    if (mv_debug < 0) mv_debug = getenv("MKW_MV_DEBUG") && atoi(getenv("MKW_MV_DEBUG")) > 0;
    // Ahead of the blit when THWOMP FG or DLSS-G needs the upscaled picture first (not for AMD FSR-FG / Intel XeSS-FG,
    // which run temporal SR + vk_engine_mv + FG prepare in exact barrier order on the present command buffer).
    if (!src || mv_debug || !vk_upscaler_temporal_active()) return VK_NULL_HANDLE;
    if (!vk_fg_wanted() && vk_dlssg_frames() == 0) return VK_NULL_HANDLE;
    gfx_window_start();
    VkCtx *c = vk_ctx();
    VkImage out = VK_NULL_HANDLE;
    plat_rmutex_lock(&g_pl);
    if (!g_sc || g_sc_hdr || g_sc_is_fsr_fg || g_xefg_mode || wsys_minimized()) goto done;
    if (!g_dpool) {
        VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                       .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = DLSS_SLOTS};
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        if (vkCreateCommandPool(c->device, &pci, NULL, &g_dpool) != VK_SUCCESS) { g_dpool = VK_NULL_HANDLE; goto done; }
        ai.commandPool = g_dpool;
        if (vkAllocateCommandBuffers(c->device, &ai, g_dcb) != VK_SUCCESS) goto done;
        for (int i = 0; i < DLSS_SLOTS; i++) vkCreateFence(c->device, &fi, NULL, &g_dfence[i]);
    }
    int cx = 0, cy = 0, cw = w, ch = h;   // the crop, as present_image takes it
    if (crop && crop[2] > 0 && crop[3] > 0) { cx = crop[0]; cy = crop[1]; cw = crop[2]; ch = crop[3]; }
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx + cw > w) cw = w - cx;
    if (cy + ch > h) ch = h - cy;
    const int rect[4] = {cx, cy, cw, ch};
    int to[4];
    gfx_fit_rect(cw, ch, (int)g_sc_vis.width, (int)g_sc_vis.height, to);
    unsigned s = g_dn++ % DLSS_SLOTS;
    if (vkWaitForFences(c->device, 1, &g_dfence[s], VK_TRUE, 5000000000ull) != VK_SUCCESS) {
        rt_log("dlss: fence wait timed out");
        goto done;
    }
    g_dlss_done = 1;   // from here the presents leave DLSS alone this frame, whether it worked or not
    VkCommandBuffer cb = g_dcb[s];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    out = vk_dlss_record(cb, s, src, fmt, rect, w, h, (uint32_t)to[2], (uint32_t)to[3], to);
    vkEndCommandBuffer(cb);
    vkResetFences(c->device, 1, &g_dfence[s]);
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    // GPU wait on Streamline's FG inputs fence (no present-thread CPU stall under race load).
    VkSemaphoreSubmitInfo waits[1];
    uint32_t nw = 0;
    VkSemaphore isem;
    uint64_t ival;
    if (sl_shim_fg_inputs_take(&isem, &ival))
        waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = isem,
                                              .value = ival, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        .waitSemaphoreInfoCount = nw,
                        .pWaitSemaphoreInfos = nw ? waits : NULL,
                        .commandBufferInfoCount = 1,
                        .pCommandBufferInfos = &cbi};
    vk_queue_lock();
    VkResult r = vkQueueSubmit2(c->gfx_queue, 1, &si, g_dfence[s]);
    vk_queue_unlock();
    if (r != VK_SUCCESS) {
        rt_log("dlss: submit failed (%d)", (int)r);
        out = VK_NULL_HANDLE;
        vkQueueSubmit2(c->gfx_queue, 0, NULL, g_dfence[s]);   // the fence signals still
    }
    if (out) *ow = to[2], *oh = to[3];
done:
    plat_rmutex_unlock(&g_pl);
    return out;
}

// defer: 0 present now, 1 leave the present waiting for vk_present_flip, 2 the same without queueing the presents
// already waiting first (vk_present_blit_ahead)
static void present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4], int defer) {
    int general = layout == VK_IMAGE_LAYOUT_GENERAL;
    gfx_window_start();
    VkCtx *c = vk_ctx();
    plat_rmutex_lock(&g_pl);
    if (defer != 2 || g_flip_n >= g_ahead) flip_locked();   // (no more acquired images than the swapchain spares)
    if (gfx_hdr_cfg_changed()) plat_xchg32(&g_dirty, 1);   // MKW_HDR switched in the menu: HDR10 or SDR from now on
    // Notebook §8.4.5: detect swapchain/window extent drift (e.g. startup fullscreen under Streamline DLSS-G) while
    // preserving the #140 partial-surface quirk (g_sc_vis < g_sc_ext).
    int cur_cw = 0, cur_ch = 0;
    wsys_client_size(&cur_cw, &cur_ch);
    uint32_t want_w = (uint32_t)cur_cw, want_h = (uint32_t)cur_ch;
    if (g_sc_max_ext.width && want_w > g_sc_max_ext.width) want_w = g_sc_max_ext.width;
    if (g_sc_max_ext.height && want_h > g_sc_max_ext.height) want_h = g_sc_max_ext.height;
    int size_mismatch = (g_sc || g_xefg_mode) && cur_cw > 0 && cur_ch > 0 &&
                        g_sc_vis.width == g_sc_ext.width && g_sc_vis.height == g_sc_ext.height &&
                        (want_w != g_sc_ext.width || want_h != g_sc_ext.height);
    if (!size_mismatch || cur_cw != g_sc_built_cw || cur_ch != g_sc_built_ch) g_sc_mismatch_tries = 0;
    else if (g_sc_mismatch_tries >= 3) size_mismatch = 0;
    if ((!g_sc && !g_xefg_mode) || plat_cas32(&g_dirty, 0, 0) || size_mismatch) {
        if (size_mismatch) g_sc_mismatch_tries++;
        if (!wsys_minimized() && !create_swapchain() && !g_sc && !g_xefg_mode) goto out;
    }
    if (wsys_minimized() || (!g_sc && !g_xefg_mode)) goto out;
    if (!g_capture && turbo_drop_present(kern_now_ns())) goto out;   // turbo: the window shows at most 60 a second

    unsigned slot = g_frame % g_frames;
    if (vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 5000000000ull) != VK_SUCCESS) {
        rt_log("gfx: present fence wait timed out");
        goto out;
    }
    uint32_t idx = 0;
    uint32_t xf_slot = 0;
    VkImage dst = VK_NULL_HANDLE;
    VkImageView dst_view = VK_NULL_HANDLE;
    VkSemaphore xf_wait_sem = VK_NULL_HANDLE, xf_sig_sem = VK_NULL_HANDLE;
    uint64_t xf_wait_val = 0, xf_sig_val = 0;
    int xf_was_rel = 0, xf_reset = 0;
    VkResult r = VK_SUCCESS;
    if (g_xefg_mode) {
        if (!vk_xefg_begin_frame(c, &xf_slot, &dst, &dst_view, &xf_wait_sem, &xf_wait_val, &xf_sig_sem, &xf_sig_val,
                                 &xf_was_rel)) {
            plat_xchg32(&g_dirty, 1);
            goto out;
        }
    } else {
        r = g_sc_is_fsr_fg
                ? vk_fsr_fg_acquire_next_image(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx)
                : sc_fns()->acquire(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            plat_xchg32(&g_dirty, 1);
            if (!create_swapchain() || g_xefg_mode) goto out;
            r = g_sc_is_fsr_fg
                    ? vk_fsr_fg_acquire_next_image(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx)
                    : sc_fns()->acquire(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
        }
        static int acquire_fails;   // in a row: a timeout or a failure that keeps coming means the swapchain went bad
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {             // lost, not ready: skip the frame
            if (++acquire_fails == 3) {
                rt_log("gfx: three acquires failed in a row (%d): making the swapchain again", (int)r);
                plat_xchg32(&g_dirty, 1);
            }
            goto out;
        }
        acquire_fails = 0;
        if (r == VK_SUBOPTIMAL_KHR) plat_xchg32(&g_dirty, 1);
        dst = g_sc_img[idx];
        dst_view = g_sc_view[idx];
    }
    vkResetFences(c->device, 1, &g_fence[slot]);
    if (g_th_pending[slot]) {   // that fence has signalled: the thumbnail its submission wrote is complete
        g_th_tag[g_th_pending[slot] % (uint64_t)g_th_n] = g_th_pending[slot];
        g_th_pending[slot] = 0;
    }

    int cx = 0, cy = 0, cw = w, ch = h;
    if (crop && crop[2] > 0 && crop[3] > 0) { cx = crop[0]; cy = crop[1]; cw = crop[2]; ch = crop[3]; }
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx + cw > w) cw = w - cx;
    if (cy + ch > h) ch = h - cy;
    // A full-screen movie (the cups') on an ultrawide output (MKW_ASPECT): its middle 16:9 between black bars, as the
    // console shows it; the 2D keeps the movie there (patches.c host_ui_proj)
    if (g_aspect && ov_movie_playing() && ch * 16 / 9 < cw) cx += (cw - ch * 16 / 9) / 2, cw = ch * 16 / 9;
    window_settings_live();
    // The menu overlay: laid out before recording (its first frame starts the ImGui back end and uploads the font)
    const char *menu_shot = NULL;
    MenuTarget mt = {c->instance, c->phys, c->device, c->gfx_family, c->gfx_queue,
                     g_sc_hdr ? VK_FORMAT_R8G8B8A8_UNORM : g_sc_fmt, g_sc_ext.width,
                     g_sc_ext.height, cw, ch, g_scaler};
    int overlay = src && dst_view &&
                  menu_overlay_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), &mt, &menu_shot);
    if (!menu_shot && __atomic_exchange_n(&g_screen_on, 0, __ATOMIC_ACQ_REL)) menu_shot = g_screen_path;
    if (!menu_shot && __atomic_load_n(&g_series_left, __ATOMIC_ACQUIRE) > 0) {
        __atomic_sub_fetch(&g_series_left, 1, __ATOMIC_ACQ_REL);
        snprintf(g_series_path, sizeof g_series_path, "%s/s%06llu.png", g_series_dir, (unsigned long long)g_frame);
        menu_shot = g_series_path;
    }
    int cap = src && (g_capture || menu_shot) && ensure_capture_buffer();
    int thumb = src && g_th_n && ensure_thumbs();

    VkCommandBuffer cb = g_cb[slot];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    // #43 and #50 (RADV) hung on this thread's submission with every earlier mark finished: this one says whether the
    // GPU reached it and got through the swapchain image's transition and clear
    uint32_t prep = vk_crumb_op(cb, "present: swapchain image transition", g_sc_ext.width, g_sc_ext.height);
    if (g_xefg_mode && xf_was_rel) {
        VkImageMemoryBarrier2 qb = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                    .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .srcAccessMask = 0,
                                    .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                    .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL,
                                    .dstQueueFamilyIndex = c->gfx_family,
                                    .image = dst, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo qd = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &qb};
        vkCmdPipelineBarrier2(cb, &qd);
    } else {
        sync_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    const int rect[4] = {cx, cy, cw, ch};
    int to[4];   // where the picture goes in the swapchain image: {x, y, w, h}
    gfx_fit_rect(cw, ch, (int)g_sc_vis.width, (int)g_sc_vis.height, to);
    if (!src || to[2] != (int)g_sc_ext.width || to[3] != (int)g_sc_ext.height) {   // black bars, or all black
        VkClearColorValue black = {.float32 = {0, 0, 0, 1}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
        sync_barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    vk_crumb_end(cb, VK_CRUMB_OP, prep);
    // THWOMP colour profiles (MKW_COLOR_*, vk_color.c): a graded copy of the crop takes the game image's place below;
    // not on an HDR10 swapchain (its picture is PQ, the grading is for SDR)
    const int grect[4] = {0, 0, cw, ch};
    const int *prect = rect;
    // THWOMP motion vectors, prototype (vk_mv.c): MKW_MV_DEBUG's picture takes the game's place
    VkImage mvd = src && general && !g_sc_hdr ? vk_mv_record(cb, slot, src, fmt, rect) : VK_NULL_HANDLE;
    if (mvd) src = mvd, fmt = VK_FORMAT_R8G8B8A8_UNORM, w = cw, h = ch, prect = grect, cx = cy = 0;
    // THWOMP DLSS (vk_dlss.c, MKW_UPSCALER=dlss): the picture upscaled to the window's rectangle, HUD included, in
    // place of the game's; FSR and the blit's scale then have nothing left to do
    const int drect[4] = {0, 0, to[2], to[3]};
    VkImage dl = src && general && !g_sc_hdr && !mvd && !g_dlss_done
                     ? vk_dlss_record(cb, slot, src, fmt, prect, w, h, (uint32_t)to[2], (uint32_t)to[3], to)
                     : VK_NULL_HANDLE;
    if (dl) src = dl, fmt = VK_FORMAT_R8G8B8A8_UNORM, w = to[2], h = to[3], prect = drect, cx = cy = 0, cw = to[2], ch = to[3];
    VkImage graded = src && general && !g_sc_hdr ? vk_color_record(cb, slot, src, fmt, prect) : VK_NULL_HANDLE;
    if (graded) src = graded, fmt = VK_FORMAT_R16G16B16A16_SFLOAT, w = cw, h = ch, prect = grect, cx = cy = 0;
    // Spatial scaling (FSR 1 / NIS / MAKO) when active; else bilinear / 1:1 nearest blit
    uint32_t crumb = src ? vk_crumb_op(cb, "present scaling", (uint32_t)to[2], (uint32_t)to[3]) : 0;
    int fsr = src && general && vk_fsr_record(cb, slot, src, fmt, w, h, prect, dst, to[0], to[1], (uint32_t)to[2], (uint32_t)to[3]);
    g_scaler = fsr ? fsr : (cw != to[2] || ch != to[3]);
    if (src && !fsr) {
        if (general)   // a GENERAL source (vk_texture.c images): earlier submissions' writes become visible to the blit here
            sync_barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkImageBlit region = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{cx, cy, 0}, {cx + cw, cy + ch, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{to[0], to[1], 0}, {to[0] + to[2], to[1] + to[3], 1}}};
        VkFilter filt = (!strcmp(cfg_value("MKW_UPSCALER"), "off") && cw == to[2] && ch == to[3])
                            ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        vkCmdBlitImage(cb, src, general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filt);
        if (general)   // later submissions that write the source wait for the blit's read
            sync_barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
    }
    vk_crumb_end(cb, VK_CRUMB_OP, crumb);
    uint32_t tail = vk_crumb_op(cb, "present: overlay and hand-off to the display", g_sc_ext.width, g_sc_ext.height);
    // last: the image's layout, and the stage and access of its last write, as each step leaves it
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VkPipelineStageFlags2 last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    VkAccessFlags2 last_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    // Feed clean game frame (before ImGui overlay) into Intel XeSS-FG or AMD Native Vulkan FSR-FG (Tier-1 engine MVs).
    uint64_t pres_frame = __atomic_load_n(&g_present_frame, __ATOMIC_RELAXED);
    if (!pres_frame) pres_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (g_xefg_mode) {
        vk_xefg_record_mv(cb, c, dst, last, last_stage, last_write, xf_slot, g_sc_ext.width, g_sc_ext.height,
                          src ? pres_frame : 0, &xf_reset);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
    } else if (g_sc_is_fsr_fg && src) {
        vk_fsr_fg_record_prepare(c, cb, dst, last, g_sc_fmt, g_sc_ext.width, g_sc_ext.height, to, pres_frame,
                                 overlay, menu_is_open(), 0.0f, 0);
    }
    // On an HDR10 swapchain the menu draws into an RGBA8 image cleared to 0, then goes onto the PQ picture at paper
    // white (vk_hdr_ui.c): its sRGB bytes straight into a PQ image would put its white at 10 000 nits
    VkImageView menu_view = overlay && g_sc_hdr ? vk_hdr_ui_target(cb, g_sc_ext.width, g_sc_ext.height) : VK_NULL_HANDLE;
    if (overlay && g_sc_hdr && !menu_view) overlay = 0;
    if (overlay) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                        .imageView = menu_view ? menu_view : dst_view,
                                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        .loadOp = menu_view ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                                        .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, g_sc_ext}, .layerCount = 1,
                              .colorAttachmentCount = 1, .pColorAttachments = &ca};
        vkCmdBeginRendering(cb, &ri);
        menu_overlay_draw(cb);
        vkCmdEndRendering(cb);
        if (menu_view) vk_hdr_ui_compose(cb, dst_view, g_sc_fmt, g_sc_ext.width, g_sc_ext.height);
        last = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        last_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (cap) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy bc = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {g_sc_ext.width, g_sc_ext.height, 1}};
        vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_cap_buf, 1, &bc);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
    }
    if (thumb) {
        if (last != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
            sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
        record_thumb(cb, dst, slot);
    }
    vk_crumb_end(cb, VK_CRUMB_OP, tail);
    if (g_xefg_mode) {
        vk_xefg_record_release(cb, c, dst, last, last_stage, last_write, xf_slot);
    } else if (g_sc_is_fsr_fg) {
        // AMD FrameInterpolationSwapChainVK reads the replacement backbuffer in SHADER_READ_ONLY_OPTIMAL.
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, last_stage, last_write, VK_PIPELINE_STAGE_2_NONE, 0);
    }
    vkEndCommandBuffer(cb);
    if (!g_sc_is_fsr_fg && !g_xefg_mode)
        vk_dlssg_present(vk_dlssg_frames(), g_sc_hdr);   // THWOMP DLSS frame generation: on or off for this present

    VkSemaphoreSubmitInfo waits[2];
    uint32_t nw = 0;
    VkSemaphoreSubmitInfo sig = {0};
    if (g_xefg_mode) {
        if (xf_wait_val > 0 && xf_wait_sem)
            waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                                  .semaphore = xf_wait_sem, .value = xf_wait_val,
                                                  .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT};
        sig = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                      .semaphore = xf_sig_sem, .value = xf_sig_val,
                                      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    } else {
        waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_acquire[slot],
                                              .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        if (!g_sc_is_fsr_fg) {
            VkSemaphore isem;
            uint64_t ival;
            if (sl_shim_fg_inputs_take(&isem, &ival))   // 0 if dlss_first already took it
                waits[nw++] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = isem,
                                                      .value = ival, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
        }
        sig = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_render_done[idx],
                                      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    }
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = nw,
                        .pWaitSemaphoreInfos = nw ? waits : NULL,
                        .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi, .signalSemaphoreInfoCount = 1,
                        .pSignalSemaphoreInfos = &sig};
    vk_queue_lock();
    r = vkQueueSubmit2(c->gfx_queue, 1, &si, g_fence[slot]);
    vk_queue_unlock();
    if (r == VK_SUCCESS) {
        float dt_ms = 16.67f;
        if (g_xefg_mode) {
            uint64_t now_ns = kern_now_ns();
            if (g_xefg_last_ns && now_ns > g_xefg_last_ns) dt_ms = (float)((now_ns - g_xefg_last_ns) / 1e6);
            g_xefg_last_ns = now_ns;
        }
        g_flip_q[g_flip_n++] = (PendingFlip){.idx = idx, .xefg_mode = g_xefg_mode, .xefg_slot = xf_slot,
                                             .xefg_sig_val = xf_sig_val, .xefg_reset = xf_reset, .xefg_dt_ms = dt_ms};
        if (!defer) flip_locked();
    } else {
        // The fence was reset and the acquire semaphore is signaled: without a batch that waits on the one and
        // signals the other, this slot's next fence wait times out every time and the picture stays frozen
        // (NX2navi's idea). The image acquired goes unpresented, so the swapchain is made again.
        rt_log("gfx: present submit failed (%d)", (int)r);
        VkSubmitInfo2 empty = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = g_xefg_mode ? 0u : 1u,
                               .pWaitSemaphoreInfos = g_xefg_mode ? NULL : waits};
        vk_queue_lock();
        VkResult re = vkQueueSubmit2(c->gfx_queue, 1, &empty, g_fence[slot]);
        vk_queue_unlock();
        if (re != VK_SUCCESS) rt_log("gfx: the empty batch after it failed too (%d)", (int)re);
        plat_xchg32(&g_dirty, 1);
    }
    g_frame++;
    if (cap) {
        vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 5000000000ull);
        vmaInvalidateAllocation(c->vma, g_cap_alloc, 0, VK_WHOLE_SIZE);
        g_cap_w = (int)g_sc_ext.width;
        g_cap_h = (int)g_sc_ext.height;
        g_cap_valid = 1;
        if (menu_shot) save_capture(menu_shot);
    }
out:
    plat_rmutex_unlock(&g_pl);
}

// The window at boot, black until the game's first image: a first frame that waits for its pipelines left players with
// no window at all, only mkw.exe in the Task Manager (issue #36). Not with MKW_GPU=null.
void gfx_window_early(void) {
    const char *gpu = cfg_get("MKW_GPU");
    if (gpu && !strcmp(gpu, "null")) return;
    present_image(VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, VK_FORMAT_UNDEFINED, 0, 0, NULL, 0);
}

void vk_present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]) {
    present_image(src, layout, fmt, w, h, crop, 0);
}

void vk_present_blit(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]) {
    present_image(src, layout, fmt, w, h, crop, 1);
}

void vk_present_blit_ahead(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]) {
    present_image(src, layout, fmt, w, h, crop, 2);
}

int vk_present_ahead_max(void) { return __atomic_load_n(&g_ahead, __ATOMIC_RELAXED); }

int vk_present_image_count(void) { return (int)g_sc_n; }

void vk_present_flip(void) {
    plat_rmutex_lock(&g_pl);
    flip_one_locked();
    plat_rmutex_unlock(&g_pl);
}

void vk_present_flip_id(uint64_t id) {
    plat_rmutex_lock(&g_pl);
    if (g_flip_n == 1) g_flip_id = id;   // the game's frame: the last one waiting
    flip_one_locked();
    plat_rmutex_unlock(&g_pl);
    vk_reflex_shown(id);
}

void gfx_window_resize(int cw, int chh) {
    gfx_window_start();
    wsys_resize(cw, chh);
    plat_rmutex_lock(&g_pl);
    create_swapchain();
    plat_rmutex_unlock(&g_pl);
}

// Called by vk_shutdown before the device goes away; the window and its thread stay.
void gfx_window_release_vk(void) {
    VkCtx *c = vk_ctx();
    plat_rmutex_lock(&g_pl);
    if (c && g_started) {
        vk_queue_lock();
        vk_wait_device_idle(c->device);
        vk_queue_unlock();
        g_flip_n = 0;   // their blits are done (device idle); the swapchain goes away unpresented
        if (g_xefg_mode) {
            vk_xefg_destroy_swapchain(c);
            g_xefg_mode = 0;
        }
        menu_vk_release();
        vk_fsr_release();
        vk_color_release();
        vk_hdr_ui_release();
        vk_fg_release();
        free_capture();
        free_thumbs();
        for (int i = 0; i < FRAMES; i++) {
            vkDestroySemaphore(c->device, g_acquire[i], NULL);
            vkDestroyFence(c->device, g_fence[i], NULL);
        }
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkDestroySemaphore(c->device, g_render_done[i], NULL);
            if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
            g_sc_view[i] = VK_NULL_HANDLE;
        }
        if (g_dpool) {
            for (int i = 0; i < DLSS_SLOTS; i++) {
                if (g_dfence[i]) vkDestroyFence(c->device, g_dfence[i], NULL);
                g_dfence[i] = VK_NULL_HANDLE;
            }
            vkDestroyCommandPool(c->device, g_dpool, NULL);
            g_dpool = VK_NULL_HANDLE;
        }
        if (g_pool) vkDestroyCommandPool(c->device, g_pool, NULL);
        vk_reflex_release();
        if (g_sc) {
            if (g_sc_is_fsr_fg) {
                vk_fsr_fg_destroy_swapchain(c, g_sc);
                g_sc_is_fsr_fg = 0;
            } else {
                sc_fns()->destroy(c->device, g_sc, NULL);
            }
        }
        vk_fsr_fg_release();
        if (g_surface) {   // THWOMP: made through Streamline's proxy with DLSS frame generation: it goes the same way
            PFN_vkDestroySurfaceKHR d = (PFN_vkDestroySurfaceKHR)vk_dlss_instance_proc(c->instance, "vkDestroySurfaceKHR");
            (d ? d : vkDestroySurfaceKHR)(c->instance, g_surface, NULL);
        }
        g_sc = VK_NULL_HANDLE; g_surface = VK_NULL_HANDLE; g_pool = VK_NULL_HANDLE; g_sc_n = 0;
        g_sc_dlssg = 0; g_sc_is_fsr_fg = 0; g_xefg_mode = 0;
        g_started = 0;     // the window and its thread stay; the next gfx_window_start makes a new surface
    }
    plat_rmutex_unlock(&g_pl);
}

void gfx_window_start(void) {
    plat_rmutex_lock(&g_start_lock);
    if (!g_started) {
        if (!vk_init()) rt_fatal("gfx: no usable Vulkan device (see the vk: lines above)");
        VkCtx *c = vk_ctx();
        static int opened;
        if (!opened && !(opened = wsys_open())) rt_fatal("gfx: window creation failed");
        g_surface = wsys_surface(c->instance);
        if (!g_surface) rt_fatal("gfx: no Vulkan surface for the window");

        VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                       .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
        vkCreateCommandPool(c->device, &pci, NULL, &g_pool);
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_pool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = FRAMES};
        vkAllocateCommandBuffers(c->device, &ai, g_cb);
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (int i = 0; i < FRAMES; i++) {
            vkCreateFence(c->device, &fi, NULL, &g_fence[i]);
            vkCreateSemaphore(c->device, &semi, NULL, &g_acquire[i]);
        }
        g_frame = 0;
        g_started = 1;
        plat_rmutex_lock(&g_pl);
        create_swapchain();
        plat_rmutex_unlock(&g_pl);
        int cw = 0, ch = 0;
        wsys_client_size(&cw, &ch);
        rt_log("gfx: window %dx%d, swapchain %ux%u format %d", cw, ch, g_sc_ext.width, g_sc_ext.height, (int)g_sc_fmt);
    }
    plat_rmutex_unlock(&g_start_lock);
    vsync_ensure();
}
