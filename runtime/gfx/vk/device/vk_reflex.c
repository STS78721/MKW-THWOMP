// THWOMP All-Vendor Low-Latency Integration:
//   - NVIDIA Reflex (MKW_REFLEX=off|on|boost) via VK_NV_low_latency2 or Streamline Reflex/PCL (with §8.4.4 gated
//     VRR-ceiling frameLimitUs cap during DLSS-G to prevent OLED/VRR tearing without 60 Hz beat flicker).
//   - AMD Anti-Lag 2 (MKW_ANTILAG2=off|on) via VK_AMD_anti_lag (vkAntiLagUpdateAMD).
//   - Intel Xe Low Latency (MKW_XELL=off|on, auto-engaged when Intel XeSS-FG is active) via libxell.dll (vk_xefg.h).
#include "vk.h"
#include "vk_xefg.h"

#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "sl_shim.h"

static struct {
    PFN_vkSetLatencySleepModeNV sleep_mode;
    PFN_vkLatencySleepNV sleep;
    PFN_vkSetLatencyMarkerNV marker;
    PFN_vkAntiLagUpdateAMD anti_lag_update;
    int anti_lag_loaded;
    int anti_lag_logged;
    VkSemaphore sem;
    uint64_t sem_val;
    VkSwapchainKHR sc;
    int mode;
    unsigned cfg_seen;
    int loaded;
    volatile uint64_t sim_id;
} R = {.mode = -1};
static PlatMutex rl = PLAT_MUTEX_INIT;
static void note_start(uint64_t id);

int vk_reflex_supported(void) { return vk_ctx() && (vk_ctx()->has_low_latency || vk_dlssg_reflex()); }
int vk_antilag2_supported(void) { return vk_ctx() && vk_ctx()->has_anti_lag; }

static int antilag2_on(void) {
    VkCtx *c = vk_ctx();
    if (!c || !c->has_anti_lag || strcmp(cfg_value("MKW_ANTILAG2"), "on") != 0) return 0;
    if (!R.anti_lag_loaded) {
        R.anti_lag_loaded = 1;
        R.anti_lag_update = (PFN_vkAntiLagUpdateAMD)vkGetDeviceProcAddr(c->device, "vkAntiLagUpdateAMD");
        if (R.anti_lag_update && !R.anti_lag_logged) {
            R.anti_lag_logged = 1;
            rt_log("antilag2: AMD Anti-Lag 2 (VK_AMD_anti_lag) active");
        }
    }
    return R.anti_lag_update != NULL;
}

static void antilag2_update(VkAntiLagStageAMD stage, uint64_t frame_id) {
    if (!antilag2_on()) return;
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return;
    VkAntiLagPresentationInfoAMD pi = {.sType = VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD,
                                       .stage = stage,
                                       .frameIndex = frame_id};
    VkAntiLagDataAMD data = {.sType = VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
                             .mode = VK_ANTI_LAG_MODE_ON_AMD,
                             .maxFPS = 0,
                             .pPresentationInfo = &pi};
    R.anti_lag_update(c->device, &data);
}

static int wanted_mode(void) {
    const char *v = cfg_value("MKW_REFLEX");
    int m = !strcmp(v, "boost") ? 2 : !strcmp(v, "on") ? 1 : 0;
    return !m && vk_dlssg_frames() ? 1 : m;   // DLSS frame generation needs Reflex on (DLSSGStatus 2 otherwise)
}

// Notebook §8.4.4: NVIDIA VRR-ceiling Reflex cap (hz - hz^2/3600) strictly gated on:
//   (1) Streamline DLSS-G actively generating (vk_dlssg_running() > 1),
//   (2) MKW_VK_PRESENT != "immediate", AND
//   (3) needs_vrr_cap: non-FIFO present OR projected output (base_lim * dg_mult) exceeds display refresh (hz + 0.5).
// Keeping frameLimitUs = 0 when FIFO + 60 x 2 <= 120 Hz prevents the 58 fps base lock and 58/60 Hz OLED beat spikes.
static uint32_t dlssg_vrr_cap_us(void) {
    uint32_t dg_mult = vk_dlssg_running();
    if (dg_mult < 2) return 0;
    const char *pm = cfg_value("MKW_VK_PRESENT");
    if (pm && !strcmp(pm, "immediate")) return 0;
    double hz = vk_present_refresh_hz();
    if (hz < 40.0 || hz > 1000.0) return 0;
    // gfx_present.c promotes mailbox -> fifo while Streamline DLSS-G is active.
    int is_fifo = !pm || !*pm || !strcmp(pm, "fifo") || !strcmp(pm, "mailbox");
    const char *fps_s = cfg_value("MKW_FPS");
    double base_lim = (fps_s && !strcmp(fps_s, "30")) ? 30.0 : 60.0;
    int needs_vrr_cap = (!is_fifo) || (base_lim * (double)dg_mult > hz + 0.5);
    if (!needs_vrr_cap) return 0;
    double cap_fps = hz - (hz * hz) / 3600.0;
    if (cap_fps < 30.0) cap_fps = 30.0;
    return (uint32_t)(1000000.0 / cap_fps + 0.5);
}

// ---- through Streamline (DLSS frame generation loaded)
static int sl_mode = -1;
static uint32_t sl_cap_us = ~0u;
static volatile uint64_t sl_sleep_sum, sl_sleep_max, sl_sleep_n;

static int mfg_sleep_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = cfg_get("MKW_REFLEX_MFG_SLEEP");
        mode = !(e && *e && strcmp(e, "0") == 0);
    }
    return mode;
}

static void sl_frame_start(uint64_t id) {
    static unsigned seen = ~0u;
    static int logged_mfg_pace;
    unsigned v = cfg_version();
    uint32_t cap_us = dlssg_vrr_cap_us();
    if (v != seen || sl_mode < 0 || cap_us != sl_cap_us) {
        seen = v;
        int m = wanted_mode();
        if ((m != sl_mode || cap_us != sl_cap_us) && sl_shim_reflex_mode(m, cap_us)) {
            if (cap_us)
                rt_log("reflex: %s through Streamline (VRR cap %.1f fps / %u us)",
                       m == 2 ? "on + boost" : m ? "on" : "off", 1000000.0 / (double)cap_us, cap_us);
            else
                rt_log("reflex: %s through Streamline", m == 2 ? "on + boost" : m ? "on" : "off");
            sl_mode = m;
            sl_cap_us = cap_us;
        }
    }
    __atomic_store_n(&R.sim_id, id, __ATOMIC_RELAXED);
    int skip_sleep = vk_dlssg_frames() >= 2 && !mfg_sleep_enabled();
    if (skip_sleep) {
        if (!logged_mfg_pace) {
            logged_mfg_pace = 1;
            rt_log("reflex: 3x+ MFG active — Streamline Reflex mode & PCL markers on, double-sleep paced off (MKW_REFLEX_MFG_SLEEP=1 to re-enable)");
        }
    } else {
        uint64_t p0 = perf_begin();
        uint64_t t0 = kern_now_ns();
        sl_shim_reflex_sleep((uint32_t)id);
        uint64_t dt = kern_now_ns() - t0;
        perf_end(PERF_PACE, p0);
        __atomic_fetch_add(&sl_sleep_sum, dt, __ATOMIC_RELAXED);
        __atomic_fetch_add(&sl_sleep_n, 1, __ATOMIC_RELAXED);
        uint64_t cur = __atomic_load_n(&sl_sleep_max, __ATOMIC_RELAXED);
        while (dt > cur && !__atomic_compare_exchange_n(&sl_sleep_max, &cur, dt, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    }
    note_start(id);
    sl_shim_pcl_marker(SL_PCL_SIM_START, (uint32_t)id);
}

static int load(VkCtx *c) {
    if (R.loaded) return R.loaded > 0;
    R.loaded = -1;
    R.sleep_mode = (PFN_vkSetLatencySleepModeNV)vkGetDeviceProcAddr(c->device, "vkSetLatencySleepModeNV");
    R.sleep = (PFN_vkLatencySleepNV)vkGetDeviceProcAddr(c->device, "vkLatencySleepNV");
    R.marker = (PFN_vkSetLatencyMarkerNV)vkGetDeviceProcAddr(c->device, "vkSetLatencyMarkerNV");
    if (!R.sleep_mode || !R.sleep || !R.marker) {
        rt_log("reflex: VK_NV_low_latency2 functions missing: Reflex off");
        return 0;
    }
    VkSemaphoreTypeCreateInfo ti = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                    .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &ti};
    if (vkCreateSemaphore(c->device, &si, NULL, &R.sem) != VK_SUCCESS) return 0;
    R.loaded = 1;
    return 1;
}

static void apply_mode_locked(VkCtx *c, int force) {
    int m = wanted_mode();
    if (!force && m == R.mode) return;
    VkLatencySleepModeInfoNV mi = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV,
                                   .lowLatencyMode = m > 0, .lowLatencyBoost = m > 1, .minimumIntervalUs = 0};
    VkResult r = R.sleep_mode(c->device, R.sc, &mi);
    if (m != R.mode) rt_log("reflex: %s (%d)", m == 2 ? "on + boost" : m ? "on" : "off", (int)r);
    R.mode = m;
}

void vk_reflex_swapchain(VkSwapchainKHR sc) {
    VkCtx *c = vk_ctx();
    if (!c || !c->has_low_latency || vk_dlssg_reflex() || !load(c)) return;
    plat_mutex_lock(&rl);
    R.sc = sc;
    if (sc) apply_mode_locked(c, 1);
    plat_mutex_unlock(&rl);
}

static void mark_locked(VkLatencyMarkerNV what, uint64_t id) {
    VkSetLatencyMarkerInfoNV mi = {.sType = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV, .presentID = id,
                                   .marker = what};
    R.marker(vk_ctx()->device, R.sc, &mi);
}

static void mark_xell(VkLatencyMarkerNV what, uint64_t id) {
    if (!id || !vk_xell_active()) return;
    // Map Vulkan NV latency marker -> xell_latency_marker_type_t (0..6)
    int xm = -1;
    switch (what) {
    case VK_LATENCY_MARKER_SIMULATION_START_NV: xm = 0; break;
    case VK_LATENCY_MARKER_SIMULATION_END_NV: xm = 1; break;
    case VK_LATENCY_MARKER_RENDERSUBMIT_START_NV: xm = 2; break;
    case VK_LATENCY_MARKER_RENDERSUBMIT_END_NV: xm = 3; break;
    case VK_LATENCY_MARKER_PRESENT_START_NV: xm = vk_xefg_active() ? -1 : 4; break;
    case VK_LATENCY_MARKER_PRESENT_END_NV: xm = vk_xefg_active() ? -1 : 5; break;
    case VK_LATENCY_MARKER_INPUT_SAMPLE_NV: xm = 6; break;
    default: break;
    }
    if (xm >= 0) vk_xell_marker((uint32_t)id, xm);
}

static void mark(VkLatencyMarkerNV what, uint64_t id) {
    mark_xell(what, id);
    if (id && vk_dlssg_reflex()) {
        int pcl = what == VK_LATENCY_MARKER_INPUT_SAMPLE_NV ? SL_PCL_INPUT : (int)what;
        if (what <= VK_LATENCY_MARKER_PRESENT_END_NV || what == VK_LATENCY_MARKER_INPUT_SAMPLE_NV)
            sl_shim_pcl_marker(pcl, (uint32_t)id);
        return;
    }
    if (R.loaded <= 0 || !id) return;
    plat_mutex_lock(&rl);
    if (R.sc && R.mode > 0) mark_locked(what, id);
    plat_mutex_unlock(&rl);
}

void vk_reflex_frame_start(uint64_t id) {
    VkCtx *c = vk_ctx();
    __atomic_store_n(&R.sim_id, id, __ATOMIC_RELAXED);

    // Intel XeLL (auto-engaged during XeSS-FG or explicitly enabled via MKW_XELL=on)
    if (c && vk_xell_available()) {
        int want_xell = (!strcmp(cfg_value("MKW_XELL"), "on") || vk_xefg_active()) ? 1 : 0;
        vk_xell_update(c, want_xell, 0);
        if (vk_xell_active()) {
            uint64_t p0 = perf_begin();
            vk_xell_sleep((uint32_t)id);
            perf_end(PERF_PACE, p0);
        }
    }

    // AMD Anti-Lag 2 (VK_AMD_anti_lag)
    antilag2_update(VK_ANTI_LAG_STAGE_INPUT_AMD, id);

    if (c && vk_dlssg_reflex()) {
        sl_frame_start(id);
        mark_xell(VK_LATENCY_MARKER_SIMULATION_START_NV, id);
        return;
    }
    if (!c || R.loaded <= 0) {
        note_start(id);
        mark_xell(VK_LATENCY_MARKER_SIMULATION_START_NV, id);
        return;
    }
    unsigned v = cfg_version();
    plat_mutex_lock(&rl);
    if (v != R.cfg_seen && R.sc) {
        R.cfg_seen = v;
        apply_mode_locked(c, 0);
    }
    if (!R.sc || R.mode <= 0) {
        plat_mutex_unlock(&rl);
        note_start(id);
        mark_xell(VK_LATENCY_MARKER_SIMULATION_START_NV, id);
        return;
    }
    uint64_t want = ++R.sem_val;
    VkLatencySleepInfoNV si = {.sType = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV, .signalSemaphore = R.sem, .value = want};
    VkResult r = R.sleep(c->device, R.sc, &si);
    plat_mutex_unlock(&rl);
    if (r == VK_SUCCESS) {
        VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                                  .pSemaphores = &R.sem, .pValues = &want};
        uint64_t p0 = perf_begin();
        vkWaitSemaphores(c->device, &wi, 50000000ull);
        perf_end(PERF_PACE, p0);
    }
    note_start(id);
    mark(VK_LATENCY_MARKER_SIMULATION_START_NV, id);
}

void vk_reflex_input(void) {
    static uint64_t last;
    uint64_t id = __atomic_load_n(&R.sim_id, __ATOMIC_RELAXED);
    if (!id || id == last) return;
    last = id;
    mark(VK_LATENCY_MARKER_INPUT_SAMPLE_NV, id);
}

void vk_reflex_game_present(uint64_t id) {
    mark(VK_LATENCY_MARKER_SIMULATION_END_NV, id);
    mark(VK_LATENCY_MARKER_RENDERSUBMIT_START_NV, id);
}

void vk_reflex_submitted(uint64_t id) { mark(VK_LATENCY_MARKER_RENDERSUBMIT_END_NV, id); }

int vk_reflex_on(void) { return vk_dlssg_reflex() ? sl_mode > 0 : R.loaded > 0 && R.mode > 0; }
void vk_reflex_present(uint64_t id, int end) {
    if (!end) antilag2_update(VK_ANTI_LAG_STAGE_PRESENT_AMD, id);
    mark(end ? VK_LATENCY_MARKER_PRESENT_END_NV : VK_LATENCY_MARKER_PRESENT_START_NV, id);
}

static uint64_t started[64];
static void note_start(uint64_t id) { started[id & 63] = kern_now_ns(); }
void vk_reflex_shown(uint64_t id) {
    static uint64_t sum, n, worst;
    uint64_t t0 = started[id & 63], now = kern_now_ns();
    if (!id || !t0 || now < t0 || now - t0 > 200000000ull) return;
    uint64_t d = now - t0;
    sum += d, n++, worst = d > worst ? d : worst;
    if (n == 600) {
        uint64_t ssum = __atomic_exchange_n(&sl_sleep_sum, 0, __ATOMIC_RELAXED);
        uint64_t smax = __atomic_exchange_n(&sl_sleep_max, 0, __ATOMIC_RELAXED);
        uint64_t sn = __atomic_exchange_n(&sl_sleep_n, 0, __ATOMIC_RELAXED);
        if (sn)
            rt_log("reflex: start to present %.2f ms average, %.2f ms worst over 600 frames (Reflex %s; sleep %.2f ms avg, %.2f ms max)",
                   sum / 6e8, worst / 1e6,
                   vk_dlssg_reflex() ? (sl_mode == 2 ? "boost, Streamline" : sl_mode == 1 ? "on, Streamline" : "off")
                                     : R.mode == 2 ? "boost" : R.mode == 1 ? "on" : "off",
                   (double)ssum / (double)sn / 1e6, smax / 1e6);
        else
            rt_log("reflex: start to present %.2f ms average, %.2f ms worst over 600 frames (Reflex %s)", sum / 6e8,
                   worst / 1e6, vk_dlssg_reflex() ? (sl_mode == 2 ? "boost, Streamline" : sl_mode == 1 ? "on, Streamline" : "off")
                                                  : R.mode == 2 ? "boost" : R.mode == 1 ? "on" : "off");
        sum = n = worst = 0;
    }
}

void vk_reflex_release(void) {
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&rl);
    R.sc = VK_NULL_HANDLE;
    if (c && R.sem) vkDestroySemaphore(c->device, R.sem, NULL);
    R.sem = VK_NULL_HANDLE;
    R.loaded = 0, R.mode = -1;
    R.anti_lag_loaded = 0, R.anti_lag_update = NULL;
    plat_mutex_unlock(&rl);
}
