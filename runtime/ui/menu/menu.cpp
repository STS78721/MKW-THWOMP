// The in-game menu core: Dear ImGui state, the event queue the window adapter fills, gamepad navigation, the Vulkan back
// end on our device and the menu's pages. Free of any window system (menu.h). ImGui runs on the present path only,
// under gfx_present.c's present lock; the event functions only queue.
//
// The Vulkan set-up follows LAS Recomp's runtime/nvn/vulkan/imgui_glue.cpp (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai): dynamic rendering into the swapchain
// image, an internal descriptor pool, vertex buffers rotated over more frames than are in flight.
//
// The look (colours, rounding, the tab bar with L / R and Q / E, the window over a dimmed game) follows
// SavageWindRecomp's runtime/ui/menu.mm (https://github.com/Revivedx/SavageWindRecomp @
// 575ad88e02f9a89a9a885d90039d48af33c982f4, MIT, Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors,
// Copyright (c) 2026 Peiikai); the pages are rows of option_rows.cpp.
#include <algorithm>
#include <atomic>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "imgui_internal.h"   // SetFocusID, NavCursorVisible
#include "backends/imgui_impl_vulkan.h"
#include "ui/menu/binds_page.h"
#include "ui/menu/menu_look.h"
#include "ui/menu/menu_theme.h"
#include "ui/menu/menu_notice.h"
#include "ui/menu/settings_tabs.h"
#include "ui/menu/option_rows.h"

extern "C" {
#include "cfg.h"
#include "fs.h"
#include "input.h"
#include "input_map.h"
#include "perfmon.h"
#include "platform/platform.h"
#include "sysinfo.h"
#include "ui/menu/menu.h"
#include "ui_text.h"
#include "vk_fsr4.h"
#include "vk_fsr_fg.h"
#include "vk_xefg.h"
#include "vk_xess.h"
// host.h and vk.h pull in cpu.h, which is C only: the functions the menu needs from them, as declared there.
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void vk_queue_lock(void);
void vk_queue_unlock(void);
int vk_dlss_active(void);
uint32_t vk_dlssg_running(void);
uint32_t vk_dlssg_take_presented(void);
extern const char rt_port_version[];
int rt_game_version(void);
}

// ---- open state, any thread
static std::atomic<int> g_open;     // the menu is open
static std::atomic<int> g_reset;    // opened or closed since the last laid-out frame: drop stale input

// g_open, the input block and the log line change together under open_lock, so they cannot disagree when the window thread
// (F1, Esc), the polling thread (combo) and the present path (Continue, B) race.
static PlatMutex open_lock = PLAT_MUTEX_INIT;

// want 0 or 1 sets the state; -1 flips it. Returns the new state.
static int change_open(int want) {
    plat_mutex_lock(&open_lock);
    int open = want < 0 ? !g_open.load() : want;
    if (g_open.load() != open) {
        g_open.store(open);
        g_reset.store(1);
        input_menu(open);
        rt_log("menu: %s", open ? "open" : "closed");
    }
    plat_mutex_unlock(&open_lock);
    return open;
}

static void set_open(int open) { change_open(open); }

static int g_failed_flag();
extern "C" int menu_is_open(void) { return g_open.load(std::memory_order_relaxed); }
extern "C" void menu_toggle(void) {
    if (!g_failed_flag()) change_open(-1);
}

// ---- events from the window adapter, queued while the menu is open; the present path hands them to ImGui
enum { EV_KEY, EV_POS, EV_BUTTON, EV_WHEEL, EV_FOCUS, EV_MAX = 256 };
struct Ev { int type, a, b; float x, y; };
static PlatMutex ev_lock = PLAT_MUTEX_INIT;
static Ev ev_q[EV_MAX];
static int ev_n;

static void push(Ev e) {
    if (!menu_is_open()) return;
    plat_mutex_lock(&ev_lock);
    if (e.type == EV_POS && ev_n && ev_q[ev_n - 1].type == EV_POS) ev_q[ev_n - 1] = e;   // only the newest position
    else if (ev_n < EV_MAX) ev_q[ev_n++] = e;
    plat_mutex_unlock(&ev_lock);
}

extern "C" void menu_event_key(int key, int down) { push({EV_KEY, key, down, 0, 0}); }
extern "C" void menu_event_mouse_pos(float x, float y) { push({EV_POS, 0, 0, x, y}); }
extern "C" void menu_event_mouse_button(int button, int down) { push({EV_BUTTON, button, down, 0, 0}); }
extern "C" void menu_event_wheel(float dx, float dy) { push({EV_WHEEL, 0, 0, dx, dy}); }
extern "C" void menu_event_focus(int focused) { push({EV_FOCUS, focused, 0, 0, 0}); }

static void drain_events(ImGuiIO &io) {
    Ev q[EV_MAX];
    plat_mutex_lock(&ev_lock);
    int n = ev_n;
    for (int i = 0; i < n; i++) q[i] = ev_q[i];
    ev_n = 0;
    plat_mutex_unlock(&ev_lock);
    for (int i = 0; i < n; i++) {
        const Ev &e = q[i];
        switch (e.type) {
        case EV_KEY: io.AddKeyEvent((ImGuiKey)e.a, e.b != 0); break;
        case EV_POS: io.AddMousePosEvent(e.x, e.y); break;
        case EV_BUTTON: io.AddMouseButtonEvent(e.a, e.b != 0); break;
        case EV_WHEEL: io.AddMouseWheelEvent(e.x, e.y); break;
        case EV_FOCUS: io.AddFocusEvent(e.a != 0); break;
        }
    }
}

// ---- gamepad navigation: the Switch buttons of our SDL3 gamepad to ImGui's gamepad keys. Nintendo layout: A (east)
// activates, B (south) cancels.
static const struct { int bit; ImGuiKey key; } pad_keys[] = {
    {B_A, ImGuiKey_GamepadFaceDown}, {B_B, ImGuiKey_GamepadFaceRight}, {B_X, ImGuiKey_GamepadFaceUp},
    {B_Y, ImGuiKey_GamepadFaceLeft}, {B_L, ImGuiKey_GamepadL1}, {B_R, ImGuiKey_GamepadR1},
    {B_ZL, ImGuiKey_GamepadL2}, {B_ZR, ImGuiKey_GamepadR2}, {B_LEFT, ImGuiKey_GamepadDpadLeft},
    {B_UP, ImGuiKey_GamepadDpadUp}, {B_RIGHT, ImGuiKey_GamepadDpadRight}, {B_DOWN, ImGuiKey_GamepadDpadDown},
};
static uint64_t pad_prev;   // buttons at the last frame; a button held when the menu opened counts once released
static int stick_dir = -1;  // the D-pad button the left stick holds, -1 none

// The left stick moves the cursor as the D-pad does (ImGui's own stick handling only scrolls the page): past half way
// it holds the D-pad direction of its larger axis, kept until that axis falls under 0.35; ImGui repeats a held one.
static int stick_to_dpad(int32_t lx, int32_t ly) {
    float x = lx / 32767.0f, y = ly / 32767.0f;   // y up
    float along = stick_dir == B_LEFT ? -x : stick_dir == B_RIGHT ? x : stick_dir == B_UP ? y : stick_dir == B_DOWN ? -y : 0;
    if (stick_dir >= 0 && along > 0.35f) return stick_dir;
    if (fmaxf(fabsf(x), fabsf(y)) < 0.5f) return -1;
    return fabsf(x) > fabsf(y) ? (x < 0 ? B_LEFT : B_RIGHT) : (y > 0 ? B_UP : B_DOWN);
}

static void pad_events(ImGuiIO &io, int reset) {
    uint64_t b;
    int32_t lx, ly;
    int have = input_pad_read(&b, &lx, &ly);
    if (have) io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    else io.BackendFlags &= ~ImGuiBackendFlags_HasGamepad;
    stick_dir = stick_to_dpad(lx, ly);
    if (stick_dir >= 0) b |= 1ull << stick_dir;
    if (reset) {
        pad_prev = b;
        return;
    }
    for (const auto &k : pad_keys) {
        uint64_t m = 1ull << k.bit;
        if ((b ^ pad_prev) & m) io.AddKeyEvent(k.key, (b & m) != 0);
    }
    pad_prev = b;
}

// ---- ImGui and its Vulkan back end (present path)
static int g_ctx_ok;              // context made
static std::atomic<int> g_failed; // set-up failed for good (the menu stays closed)
static int g_failed_flag() { return g_failed.load(std::memory_order_relaxed); }
static int g_vk_ok;               // back end initialised for g_vk_fmt
static VkFormat g_vk_fmt;
static float g_font_scale;        // the scale of the uploaded font atlas; 0 when none is uploaded
static float g_style_scale;       // the scale the style was last sized for
static ImGuiStyle g_base_style;   // the menu's style at 1080 lines
static uint64_t g_last_ns;
static uint64_t g_cost_ns, g_cost_frames;   // CPU time of layout and recording while open, logged per 600 frames

static void make_context(void) {
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendPlatformName = "mkw_menu";
    menu_look_style(g_base_style);
    ImGui::GetStyle() = g_base_style;
    g_ctx_ok = 1;
}

static void vk_down(void) {
    if (!g_vk_ok) return;
    ImGui_ImplVulkan_Shutdown();
    g_vk_ok = 0;
    g_font_scale = 0;
}

static int vk_up(const MenuTarget *t) {
    if (g_vk_ok && g_vk_fmt == t->format) return 1;
    if (g_vk_ok) {   // the swapchain changed format: pipelines for the new one
        vk_queue_lock();
        vkQueueWaitIdle(t->queue);
        vk_queue_unlock();
        vk_down();
    }
    ImGui_ImplVulkan_InitInfo ii = {};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = t->instance;
    ii.PhysicalDevice = t->phys;
    ii.Device = t->device;
    ii.QueueFamily = t->queue_family;
    ii.Queue = t->queue;
    ii.DescriptorPoolSize = 16;
    ii.MinImageCount = 2;
    ii.ImageCount = 4;   // vertex buffers rotate per recorded frame: more than gfx_present.c's 2 frames in flight
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    g_vk_fmt = t->format;
    ii.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &g_vk_fmt;
    if (!ImGui_ImplVulkan_Init(&ii)) return 0;
    g_vk_ok = 1;
    return 1;
}

// Made again when the window height changes; the old texture goes after the queue is idle (CreateFontsTexture).
static int fonts_up(float scale) {
    menu_look_fonts(scale);
    vk_queue_lock();   // the upload submits on the queue and waits for it
    int ok = ImGui_ImplVulkan_CreateFontsTexture();
    vk_queue_unlock();
    ImFontAtlas *fa = ImGui::GetIO().Fonts;
    fa->ClearInputData();   // the glyphs are in the texture: the font files and the pixels are not needed again
    fa->ClearTexData();
    g_font_scale = ok ? scale : 0;
    return ok;
}

extern "C" void menu_vk_release(void) {
    if (g_ctx_ok) vk_down();
}

// ---- test hooks
// MKW_MENU_TEST=<frame>[:<frames per page>]: at that presented frame the menu opens on its first tab; each tab stays
// <frames per page> frames (default 30) and its last frame's swapchain image goes to MKW_MENU_TEST_DIR (default: the
// working directory) as menu-test-<frame>-<page>.png; after the last tab the menu closes.
// MKW_MENU_TEST_SET=<frame>:<key>=<value>[,<key>=<value>...][;<frame>:...]: cfg_set of each key (MKW_ prefix
// optional) at that presented frame; changes live settings with no input, menu open or not. mkw.ini is written only by
// the pseudo-key SAVE=1 (cfg_save, as a row change does; a failed write shows the menu's save note).
enum { TEST_PAGE_FRAMES = 30, TEST_SETS = 16 };
struct TestSet { uint64_t frame; char key[64], value[64]; };
static struct {
    int parsed;
    uint64_t at;          // MKW_MENU_TEST frame; 0 none
    uint64_t per_page;
    uint64_t opened;      // the frame the hook opened the menu; 0 not yet
    int page;             // the tab being shot; -1 none
    TestSet sets[TEST_SETS];
    int n_sets, next_set; // MKW_MENU_TEST_SET, in frame order
} g_test = {0, 0, 0, 0, -1, {}, 0, 0};

static void test_parse(void) {
    g_test.parsed = 1;
    if (const char *e = cfg_get("MKW_MENU_TEST")) {
        long long at = atoll(e), per = 0;
        if (const char *c = strchr(e, ':')) per = atoll(c + 1);
        g_test.at = at > 0 ? (uint64_t)at : 0;
        g_test.per_page = per > 0 ? (uint64_t)per : TEST_PAGE_FRAMES;
    }
    const char *s = cfg_get("MKW_MENU_TEST_SET");
    while (s && *s) {   // groups "<frame>:<key>=<value>,..." separated by ';'
        char *end;
        unsigned long long f = strtoull(s, &end, 10);
        if (*end != ':') break;
        s = end + 1;
        while (*s && *s != ';' && g_test.n_sets < TEST_SETS) {
            size_t n = strcspn(s, ",;");
            const char *eq = (const char *)memchr(s, '=', n);
            if (eq) {
                TestSet &t = g_test.sets[g_test.n_sets++];
                t.frame = f;
                int kn = (int)(eq - s), vn = (int)(s + n - eq - 1);
                snprintf(t.key, sizeof t.key, "%s%.*s", strncmp(s, "MKW_", 4) ? "MKW_" : "", kn, s);
                snprintf(t.value, sizeof t.value, "%.*s", vn, eq + 1);
            }
            s += n;
            if (*s == ',') s++;
        }
        while (*s && *s != ';') s++;
        if (*s == ';') s++;
    }
    if (g_test.at || g_test.n_sets)
        rt_log("menu: test hook: open at frame %llu, %llu frames per page, %d settings changes",
               (unsigned long long)g_test.at, (unsigned long long)g_test.per_page, g_test.n_sets);
}

static void test_apply_sets(uint64_t frame) {
    for (; g_test.next_set < g_test.n_sets && g_test.sets[g_test.next_set].frame <= frame; g_test.next_set++) {
        const TestSet &t = g_test.sets[g_test.next_set];
        rt_log("menu: test hook: frame %llu: %s=%s", (unsigned long long)frame, t.key, t.value);
        if (!strcmp(t.key, "MKW_SAVE")) rt_log("menu: test hook: cfg_save %s", cfg_save() ? "wrote" : "failed");
        else cfg_set(t.key, t.value);
    }
}


// ---- the window: title, tabs (L / R or Q / E switch), the page, and the bottom row with "Continue" and "Quit game".
// B on the gamepad and Esc close it.
// THWOMP: the Mario Kart World PC menu (ui/menu/menu_theme.h): a title bar, the categories in a list on the left, the
// page, and the A / B hints with Continue and Quit at the bottom, in the light or dark theme.
static void hint_glyph(ImDrawList *dl, ImVec2 c, float rad, const char *letter) {
    using namespace mkw_theme;
    dl->AddCircleFilled(c, rad, kText);
    ImFont *font = ImGui::GetFont();
    float fs = rad * 1.25f;
    ImVec2 ts = font->CalcTextSizeA(fs, FLT_MAX, 0, letter);
    dl->AddText(font, fs, ImVec2(c.x - ts.x * 0.5f, c.y - ts.y * 0.5f), kHeader, letter);
}

// A pill glyph (L, R) for the category switch.
static float hint_pill(ImDrawList *dl, ImVec2 p, float h, const char *letter) {
    using namespace mkw_theme;
    ImFont *font = ImGui::GetFont();
    float fs = h * 0.62f;
    ImVec2 ts = font->CalcTextSizeA(fs, FLT_MAX, 0, letter);
    float w = ts.x + h * 0.9f;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), kText, h * 0.5f);
    dl->AddText(font, fs, ImVec2(p.x + (w - ts.x) * 0.5f, p.y + (h - ts.y) * 0.5f), kHeader, letter);
    return w;
}

// The SteelTemple theme's racing band: two rows of black and white checks from x0 to x1 (whole checks, centred), with a
// red line of thickness `edge` under it (red_below, the title bar's) or over it (the footer's).
static void chequer_band(ImDrawList *dl, float x0, float x1, float y, float cell, float edge, bool red_below) {
    using namespace mkw_theme;
    int cols = (int)((x1 - x0) / cell);
    float w = cols * cell, xs = x0 + ((x1 - x0) - w) * 0.5f;
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < cols; c++)
            dl->AddRectFilled(ImVec2(xs + c * cell, y + r * cell), ImVec2(xs + (c + 1) * cell, y + (r + 1) * cell),
                              (r + c) % 2 ? IM_COL32(16, 16, 18, 255) : IM_COL32(238, 238, 242, 255));
    float ly = red_below ? y + 2 * cell : y - edge;
    dl->AddRectFilled(ImVec2(xs, ly), ImVec2(xs + w, ly + edge), kAccent);
}

static void layout_menu(uint32_t w, uint32_t h, float scale) {
    using namespace mkw_theme;
    ImGui::GetBackgroundDrawList()->AddRectFilled(ImVec2(0, 0), ImVec2((float)w, (float)h), kBackdrop);
    float ww = fminf(w * 0.86f, 1500 * scale), wh = fminf(h * 0.88f, 880 * scale);
    ImGui::SetNextWindowPos(ImVec2(w * 0.5f, h * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(ww, wh), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin("##menu", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();
    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImFont *font = ImGui::GetFont();
    const ImGuiStyle &st = ImGui::GetStyle();
    ImVec2 o = ImGui::GetWindowPos();
    float W = ImGui::GetWindowWidth(), H = ImGui::GetWindowHeight(), fs = ImGui::GetFontSize();
    float pad = 30 * scale, rounding = st.WindowRounding;
    float head_h = floorf(fs * 3.1f), foot_h = floorf(fs * 3.3f), side_w = floorf(fminf(W * 0.26f, 380 * scale));
    // the SteelTemple theme: a chequered racing band across the top of the title bar and the bottom of the footer,
    // each with a red edge; the title bar and the footer grow by it, so their contents keep their spacing
    bool steel = menu_theme_steeltemple();
    float cell = floorf(fs * 0.42f), band = steel ? cell * 2 + 3 * scale : 0;
    head_h += band, foot_h += band;
    float body_y = o.y + head_h, body_h = H - head_h - foot_h;
    float hy = o.y + band, hh = head_h - band;   // the title bar's contents, under the band

    // title bar: an accent bar, "Mario Kart World", the page title, and the version on the right
    dl->AddRectFilled(o, ImVec2(o.x + W, o.y + head_h), kHeader, rounding, ImDrawFlags_RoundCornersTop);
    dl->AddLine(ImVec2(o.x, o.y + head_h - 0.5f), ImVec2(o.x + W, o.y + head_h - 0.5f), kDivider, 1.0f);
    if (steel) chequer_band(dl, o.x + rounding, o.x + W - rounding, o.y, cell, 3 * scale, true);
    float tfs = fs * 1.3f, ty = hy + (hh - tfs) * 0.5f;
    dl->AddRectFilled(ImVec2(o.x + pad, hy + hh * 0.27f), ImVec2(o.x + pad + 6 * scale, hy + hh * 0.73f), kAccent,
                      3 * scale);
    float tx = o.x + pad + 20 * scale;
    const char *brand = "Mario Kart World";
    dl->AddText(font, tfs, ImVec2(tx, ty), kText, brand);
    tx += font->CalcTextSizeA(tfs, FLT_MAX, 0, brand).x + 14 * scale;
    dl->AddText(font, fs, ImVec2(tx, hy + (hh - fs) * 0.5f + fs * 0.08f), kTextSoft, menu_text(UI_MENU_TITLE));
    // the port version and the game update, right-aligned: what a bug report needs first
    char game[16], version[96];
    int gv = rt_game_version();
    snprintf(game, sizeof game, "%d.%d.%d", gv / 100, gv / 10 % 10, gv % 10);
    snprintf(version, sizeof version, menu_text(UI_MENU_VERSION), rt_port_version, game);
    float vw = font->CalcTextSizeA(fs * 0.85f, FLT_MAX, 0, version).x;
    dl->AddText(font, fs * 0.85f, ImVec2(o.x + W - pad - vw, hy + (hh - fs * 0.85f) * 0.5f), kTextDim, version);

    // category list
    dl->AddRectFilled(ImVec2(o.x, body_y), ImVec2(o.x + side_w, body_y + body_h), kSidebar);
    dl->AddLine(ImVec2(o.x + side_w - 0.5f, body_y), ImVec2(o.x + side_w - 0.5f, body_y + body_h), kDivider, 1.0f);
    int shown = settings_tab_shown();
    float gapy = 6 * scale, ih = floorf(fminf(fs * 2.4f, (body_h - 36 * scale - fs * 2.2f) / TAB_COUNT - gapy));
    float ix = o.x + 14 * scale, iw = side_w - 28 * scale, iy = body_y + 18 * scale;
    for (int k = 0; k < TAB_COUNT; k++) {
        ImVec2 a(ix, iy + k * (ih + gapy)), b(ix + iw, a.y + ih);
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(k);
        // not in the D-pad navigation (L / R switch pages); the mouse picks one
        if (ImGui::InvisibleButton("##cat", ImVec2(iw, ih)) && !settings_modal()) settings_select(k);
        bool hov = ImGui::IsItemHovered();
        ImGui::PopID();
        bool sel = k == shown;
        if (sel) {
            dl->AddRectFilled(a, b, kRowSel, 8 * scale);
            dl->AddRectFilled(ImVec2(a.x + 8 * scale, a.y + ih * 0.22f), ImVec2(a.x + 13 * scale, b.y - ih * 0.22f),
                              kAccent, 3 * scale);
        } else if (hov) {
            dl->AddRectFilled(a, b, kRowHover, 8 * scale);
        }
        dl->AddText(ImVec2(a.x + 26 * scale, a.y + (ih - fs) * 0.5f), sel ? kAccentText : kText, settings_tab_label(k));
    }
    // L / R under the list: the controller's page switch
    {
        float ph = fs * 1.1f, py = body_y + body_h - ph - 20 * scale, px = ix + 12 * scale;
        px += hint_pill(dl, ImVec2(px, py), ph, "L") + 8 * scale;
        hint_pill(dl, ImVec2(px, py), ph, "R");
    }

    // the page: a direct NavFlattened child of this window (option_rows.cpp), so the D-pad moves between its rows and
    // the footer buttons without a second child level in between
    ImGui::SetCursorScreenPos(ImVec2(o.x + side_w + pad, body_y + pad * 0.7f));
    opt_reserve_right(pad);
    settings_page(scale, foot_h + pad * 0.5f);
    opt_reserve_right(0);   // the start screen's pages keep their full width

    // footer: the hints (or the save failure) on the left, "Continue" and "Quit game" on the right
    float fy = o.y + H - foot_h;
    dl->AddRectFilled(ImVec2(o.x, fy), ImVec2(o.x + W, o.y + H), kHeader, rounding, ImDrawFlags_RoundCornersBottom);
    dl->AddLine(ImVec2(o.x, fy + 0.5f), ImVec2(o.x + W, fy + 0.5f), kDivider, 1.0f);
    if (steel) chequer_band(dl, o.x + rounding, o.x + W - rounding, o.y + H - cell * 2, cell, 3 * scale, false);
    float cy = fy + (foot_h - band) * 0.5f, rad = fs * 0.62f, hx = o.x + pad;
    if (!cfg_last_save_ok()) {   // stays until a save succeeds; the settings hold for the session
        dl->AddText(ImVec2(hx, cy - fs * 0.5f), kWarn, menu_text(UI_MENU_SAVE_FAILED));
    } else {
        const struct { const char *glyph; UiTextId text; } hints[] = {
            {"A", UI_MENU_HINT_OK}, {"B", UI_MENU_HINT_BACK}};
        for (const auto &e : hints) {
            hint_glyph(dl, ImVec2(hx + rad, cy), rad, e.glyph);
            hx += rad * 2 + 8 * scale;
            dl->AddText(ImVec2(hx, cy - fs * 0.5f), kTextSoft, menu_text(e.text));
            hx += ImGui::CalcTextSize(menu_text(e.text)).x + 26 * scale;
        }
    }
    const char *cont = menu_text(UI_MENU_CONTINUE), *quit = menu_text(UI_MENU_QUIT);
    float bw = fmaxf(ImGui::CalcTextSize(cont).x, ImGui::CalcTextSize(quit).x) + st.FramePadding.x * 4;
    float bh = ImGui::GetFrameHeight();
    ImGui::SetCursorScreenPos(ImVec2(o.x + W - pad - bw * 2 - 14 * scale, cy - bh * 0.5f));
    if (ImGui::Button(cont, ImVec2(bw, 0))) set_open(0);
    ImGui::SameLine(0, 14 * scale);
    if (ImGui::Button(quit, ImVec2(bw, 0))) gfx_window_request_close();

    bool was_modal = settings_modal();
    settings_tabs_done();
    if (!was_modal && (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false)))
        set_open(0);
    ImGui::End();
}

static int g_save_pending;   // a changed setting still waits for its write to mkw.ini (opt_save_tick)

// ---- the performance overlay (MKW_PERF_OVERLAY), in the top right corner. "fps": the frame rate over the presents of
// the last half second; with frame generation on (MKW_FRAMEGEN), the game's frames and the presents, "60/240 fps" as
// Lossless Scaling shows them. "full": a panel of perfmon.c's numbers, in the style of SavageWindRecomp's perf_overlay_draw
// (menu.mm): the machine's load and temperatures, the frame rate and frame times with a graph, the render thread's waits.
// Off, it costs a cfg_version load per present.
static unsigned g_perf_ver = ~0u;
static int g_perf_mode;                  // 0 off, 1 fps, 2 full
static std::atomic<int> g_perf_save;     // F10 changed the mode: mkw.ini is written on the present thread
static uint64_t g_perf_last_ns, g_perf_win_ns, g_perf_max_ns;
static int g_perf_frames, g_perf_game;   // presents and game frames in the window
static uint64_t g_perf_last_frame;
static char g_perf_text[96];
static double g_perf_fg_game, g_perf_fg_shown;   // THWOMP: the last window's game frames and presents a second ("full")

static int perf_mode_of(const char *s) { return !strcmp(s, "full") ? 2 : !strcmp(s, "fps") ? 1 : 0; }

extern "C" void menu_perf_cycle(void) {
    static const char *const modes[] = {"off", "fps", "full"};
    cfg_set("MKW_PERF_OVERLAY", modes[(perf_mode_of(cfg_value("MKW_PERF_OVERLAY")) + 1) % 3]);
    g_perf_save.store(1);
}

// The device the game renders on, for perfmon's GPU counters (by LUID), NVML (by name) and ADL (by PCI bus, else
// name); once, before full mode.
static void perf_gpu_once(const MenuTarget *t) {
    static bool done;
    if (done) return;
    done = true;
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    bool has_bus = false;
    if (ep && vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, ep) >= 0)
        for (uint32_t i = 0; i < ne && !has_bus; i++) has_bus = !strcmp(ep[i].extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    free(ep);
    VkPhysicalDevicePCIBusInfoPropertiesEXT bus = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, has_bus ? &bus : nullptr};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(t->phys, &p2);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(t->phys, &mp);
    uint64_t vram = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) vram += mp.memoryHeaps[h].size;
    perfmon_set_gpu(p2.properties.deviceName, id.deviceLUIDValid ? id.deviceLUID : NULL, has_bus ? (int)bus.pciBus : -1,
                    (float)(vram >> 20));
}

// THWOMP: the FPS line also shows the 1 % and 0.1 % lows over the last 1000 frames and the mean frame time.
static uint32_t g_dt_ring[1000];
static int g_dt_head, g_dt_count;
static char g_perf_1pct[24], g_perf_01pct[24], g_perf_ms[24];

static void perf_lows(double mean_ns) {
    snprintf(g_perf_ms, sizeof g_perf_ms, "%.1f ms", mean_ns / 1e6);
    if (g_dt_count < 10) {
        g_perf_1pct[0] = g_perf_01pct[0] = 0;
        return;
    }
    uint32_t sorted[1000];
    int n = g_dt_count;
    memcpy(sorted, g_dt_ring, n * sizeof *sorted);
    std::sort(sorted, sorted + n);
    int i1 = std::min((int)(n * 0.99f), n - 1), i01 = std::min((int)(n * 0.999f), n - 1);
    snprintf(g_perf_1pct, sizeof g_perf_1pct, "1%% %.0f", sorted[i1] ? 1e9 / sorted[i1] : 0.0);
    snprintf(g_perf_01pct, sizeof g_perf_01pct, "0.1%% %.0f", sorted[i01] ? 1e9 / sorted[i01] : 0.0);
}

static int g_perf_dlssg;   // Streamline / FSR-FG / XeSS-FG generated presents accumulated in the current window
static uint64_t g_perf_fsrfg_last, g_perf_xefg_last;

static void perf_tick(uint64_t now, uint64_t frame, const MenuTarget *t) {
    if (cfg_version() != g_perf_ver) {
        g_perf_ver = cfg_version();
        int m = perf_mode_of(cfg_value("MKW_PERF_OVERLAY"));
        if (m != g_perf_mode) {
            g_perf_last_ns = 0, g_perf_text[0] = 0;
            g_dt_head = g_dt_count = 0;
            g_perf_1pct[0] = g_perf_01pct[0] = g_perf_ms[0] = 0;
            g_perf_dlssg = 0;
            (void)vk_dlssg_take_presented();
            g_perf_fsrfg_last = vk_fsr_fg_generated_frames();
            g_perf_xefg_last = vk_xefg_generated_frames();
            if (m == 2) perf_gpu_once(t);
            perfmon_mode(m);
        }
        g_perf_mode = m;
    }
    if (g_perf_mode < 1) return;   // (the full panel shows the frame-generation rates counted here too)
    uint32_t dlssg_dp = vk_dlssg_take_presented();
    bool dlssg = vk_dlssg_running() > 0;
    bool fsrfg = vk_fsr_fg_active() != 0;
    bool xefg = vk_xefg_active() != 0;
    uint64_t fcur = vk_fsr_fg_generated_frames();
    uint64_t xcur = vk_xefg_generated_frames();
    uint64_t fdp = fcur >= g_perf_fsrfg_last ? fcur - g_perf_fsrfg_last : 0;
    uint64_t xdp = xcur >= g_perf_xefg_last ? xcur - g_perf_xefg_last : 0;
    g_perf_fsrfg_last = fcur;
    g_perf_xefg_last = xcur;
    uint64_t d = now - g_perf_last_ns;
    bool game = frame != g_perf_last_frame;   // (each present of frame generation's made frames has the same number)
    g_perf_last_frame = frame;
    if (!g_perf_last_ns || d > 2000000000ull) {   // first frame, or a stall the window should not average in
        g_perf_win_ns = g_perf_max_ns = 0;
        g_perf_frames = g_perf_game = g_perf_dlssg = 0;
    } else {
        g_perf_win_ns += d;
        g_perf_frames++;
        g_perf_game += game;
        if (dlssg) g_perf_dlssg += (int)dlssg_dp;
        else if (fsrfg) g_perf_dlssg += (int)fdp;
        else if (xefg) g_perf_dlssg += (int)xdp;
        if (d > g_perf_max_ns) g_perf_max_ns = d;
        g_dt_ring[g_dt_head] = (uint32_t)d;   // d <= 2 s here
        g_dt_head = (g_dt_head + 1) % 1000;
        if (g_dt_count < 1000) g_dt_count++;
        if (g_perf_win_ns >= 500000000ull) {
            double s = 1e9 / (double)g_perf_win_ns;
            perf_lows((double)g_perf_win_ns / g_perf_frames);
            double shown_n = dlssg && g_perf_dlssg > 0 ? (double)g_perf_dlssg
                           : (fsrfg || xefg) ? (double)(g_perf_frames + g_perf_dlssg)
                           : (double)g_perf_frames;
            g_perf_fg_game = g_perf_game * s, g_perf_fg_shown = shown_n * s;
            if (dlssg || fsrfg || xefg || strcmp(cfg_value("MKW_FRAMEGEN"), "off"))
                snprintf(g_perf_text, sizeof g_perf_text, menu_text(UI_PERF_LINE_FPS_FG), g_perf_fg_game, g_perf_fg_shown);
            else   // THWOMP: "45.9 FPS" (whole numbers from 100)
                snprintf(g_perf_text, sizeof g_perf_text, g_perf_fg_shown >= 100 ? "%.0f FPS" : "%.1f FPS",
                         g_perf_fg_shown);
            g_perf_win_ns = g_perf_max_ns = 0;
            g_perf_frames = g_perf_game = g_perf_dlssg = 0;
        }
    }
    g_perf_last_ns = now;
}

// The panel keeps its width while the numbers change: every column is as wide as the widest text it can show, measured
// on samples of 8s (Roboto's digits share one width), and the numbers are right-aligned in it.
struct PerfCol { UiTextId fmt; float sample; };

static float perf_text_w(UiTextId fmt, float v) {
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    return ImGui::CalcTextSize(b).x;
}

// A fixed column as wide as the widest of the formats (with their samples) and labels given.
static void perf_column(const char *id, const PerfCol *cols, int n, const UiTextId *labels = nullptr, int nl = 0,
                        float min_w = 0.0f) {
    float w = fmaxf(min_w, ImGui::CalcTextSize(menu_text(UI_MENU_OV_NONE)).x);
    for (int i = 0; i < n; i++) w = fmaxf(w, perf_text_w(cols[i].fmt, cols[i].sample));
    for (int i = 0; i < nl; i++) w = fmaxf(w, ImGui::CalcTextSize(menu_text(labels[i])).x);
    ImGui::TableSetupColumn(id, ImGuiTableColumnFlags_WidthFixed, w);
}

static void perf_right(const char *s, bool dim) {
    float pad = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(s).x;
    if (pad > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
    if (dim) ImGui::TextDisabled("%s", s);
    else ImGui::TextUnformatted(s);
}

// One cell of the full panel's table: fmt (a catalog format, one number) with v, or "-" when the machine gives none.
static void perf_cell(UiTextId fmt, float v) {
    ImGui::TableNextColumn();
    if (v < 0) return perf_right(menu_text(UI_MENU_OV_NONE), true);
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    perf_right(b, false);
}

static void perf_label(UiTextId label, const ImVec4 &c) {
    ImGui::TableNextColumn();
    ImGui::TextColored(c, "%s", menu_text(label));
}

static float perf_gb(float mb) { return mb < 0 ? -1 : mb / 1024; }

// The picture lines: the window, the game image the present shows, the resolution the game renders at inside it (the
// MKW_RESOLUTION applied at start, sdk/fs/romfs_res.c: the scene at those lines, 16:9), how the present scales the image to
// the window (gfx_present.c, the last present) and the presentation mode in use.
static void perf_picture(const MenuTarget *t, const ImVec4 &c) {
    enum { N = 5 };
    char v[N][64];
    snprintf(v[0], sizeof v[0], menu_text(UI_MENU_OV_FMT_SIZE), t->width, t->height);
    snprintf(v[1], sizeof v[1], menu_text(UI_MENU_OV_FMT_SIZE), (unsigned)t->image_w, (unsigned)t->image_h);
    int lines = romfs_resolution_lines();
    if (lines > 0) snprintf(v[2], sizeof v[2], menu_text(UI_MENU_OV_FMT_SIZE), (unsigned)(lines * 16 / 9), (unsigned)lines);
    else snprintf(v[2], sizeof v[2], "%s", menu_text(lines ? UI_MENU_OV_NONE : UI_MENU_RESOLUTION_ORIGINAL));
    const char *u = cfg_value("MKW_UPSCALER");
    int s = cfg_int("MKW_SHARPNESS");
    int sc = s < 0 ? 0 : s > 100 ? 100 : s;
    if (!strcmp(u, "dlss") && vk_dlss_active()) {
        snprintf(v[3], sizeof v[3], "%s", menu_text(UI_MENU_UPSCALER_DLSS));
    } else if ((!strcmp(u, "fsr4") || !strcmp(u, "fsr3")) && vk_fsr4_available()) {
        const char *ver = vk_fsr4_version_str();
        snprintf(v[3], sizeof v[3], "AMD FSR %s", (ver && *ver) ? ver : (!strcmp(u, "fsr3") ? "3.1" : "4"));
    } else if (!strcmp(u, "xess") && vk_xess_available()) {
        snprintf(v[3], sizeof v[3], "%s", menu_text(UI_MENU_UPSCALER_XESS));
    } else if (t->scaler == 2) {
        snprintf(v[3], sizeof v[3], menu_text(UI_MENU_OV_FMT_FSR), sc);
    } else if (t->scaler == 3) {
        snprintf(v[3], sizeof v[3], menu_text(UI_MENU_OV_FMT_NIS), sc);
    } else if (t->scaler == 4) {
        snprintf(v[3], sizeof v[3], menu_text(UI_MENU_OV_FMT_MAKO), sc);
    } else {
        snprintf(v[3], sizeof v[3], "%s", menu_text(t->scaler ? UI_MENU_OV_SCALE_BILINEAR : UI_MENU_OV_SCALE_NONE));
    }
    const char *pm = settings_present_name(gfx_window_present_mode());
    snprintf(v[4], sizeof v[4], "%s", pm ? pm : menu_text(UI_MENU_OV_NONE));
    static const UiTextId labels[N] = {UI_MENU_OV_WINDOW, UI_MENU_OV_OUTPUT, UI_MENU_OV_INTERNAL, UI_MENU_OV_SCALING,
                                       UI_MENU_OV_PRESENT};
    if (!ImGui::BeginTable("##perfp", 2, ImGuiTableFlags_SizingFixedFit)) return;
    float vw = 0;
    for (auto &s : v) vw = fmaxf(vw, ImGui::CalcTextSize(s).x);
    ImGui::TableSetupColumn("##p0", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("##p1", ImGuiTableColumnFlags_WidthFixed, vw);
    for (int i = 0; i < N; i++) {
        perf_label(labels[i], c);
        ImGui::TableNextColumn();
        perf_right(v[i], false);
    }
    ImGui::EndTable();
}

static void perf_full_draw(const MenuTarget *t, float scale) {
    float w = (float)t->width;
    PerfStats s;
    perfmon_snapshot(&s);
    ImGui::SetNextWindowPos(ImVec2(w - 12 * scale, 12 * scale), ImGuiCond_Always, ImVec2(1, 0));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::Begin("##perf", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoSavedSettings);
    // under the menu while it is open (the settings stay readable), else over everything
    if (g_open.load(std::memory_order_relaxed)) ImGui::BringWindowToDisplayBack(ImGui::GetCurrentWindow());
    else ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    ImGui::SetWindowFontScale(0.72f);
    const ImVec4 gpu_c(0.55f, 0.83f, 0.31f, 1), cpu_c(0.18f, 0.59f, 0.80f, 1), ram_c(0.80f, 0.45f, 0.70f, 1),
        fps_c(0.95f, 0.95f, 0.95f, 1), wait_c(0.93f, 0.76f, 0.33f, 1), pic_c(0.62f, 0.70f, 0.95f, 1);
    if (ImGui::BeginTable("##perft", 4, ImGuiTableFlags_SizingFixedFit)) {
        static const UiTextId labels[] = {UI_MENU_OV_GPU, UI_MENU_OV_VRAM, UI_MENU_OV_CPU, UI_MENU_OV_RAM};
        static const PerfCol c0[] = {{UI_MENU_OV_FPS, 888}};
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_PCT, 100}, {UI_MENU_OV_FMT_GB, 888.8f}, {UI_MENU_OV_FRAME_MS, 888.8f}};
        static const PerfCol c2[] = {{UI_MENU_OV_FMT_TEMP, 188}, {UI_MENU_OV_FMT_GB_OF, 888.8f}, {UI_MENU_OV_MAX_MS, 8888.8f}};
        static const PerfCol c3[] = {{UI_MENU_OV_FMT_POWER, 888}, {UI_MENU_OV_FMT_MHZ, 8888}, {UI_MENU_OV_GAME_PCT, 100},
                                     {UI_MENU_OV_GAME_GB, 888.8f}};
        float fg_w = 0.0f;
        if (vk_dlssg_running() || vk_fsr_fg_active() || vk_xefg_active() || strcmp(cfg_value("MKW_FRAMEGEN"), "off")) {
            char fgb[64];
            snprintf(fgb, sizeof fgb, menu_text(UI_PERF_LINE_FPS_FG), 888.0, 888.0);
            fg_w = ImGui::CalcTextSize(fgb).x;
        }
        perf_column("##c0", c0, 1, labels, 4, fg_w);
        perf_column("##c1", c1, 3);
        perf_column("##c2", c2, 3);
        perf_column("##c3", c3, 4);
        perf_label(UI_MENU_OV_GPU, gpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.gpu_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.gpu_temp_c);
        perf_cell(UI_MENU_OV_FMT_POWER, s.gpu_power_w);
        perf_label(UI_MENU_OV_VRAM, gpu_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.vram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.vram_total_mb));
        perf_cell(UI_MENU_OV_FMT_MHZ, s.gpu_clock_mhz);
        perf_label(UI_MENU_OV_CPU, cpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.cpu_total_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.cpu_temp_c);
        perf_cell(UI_MENU_OV_GAME_PCT, s.cpu_game_pct);
        perf_label(UI_MENU_OV_RAM, ram_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.ram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.ram_total_mb));
        perf_cell(UI_MENU_OV_GAME_GB, perf_gb(s.ram_game_mb));
        ImGui::TableNextColumn();   // the frame row: no label, the rate in its place
        char b[64];
        if ((vk_dlssg_running() || vk_fsr_fg_active() || vk_xefg_active() || strcmp(cfg_value("MKW_FRAMEGEN"), "off")) && g_perf_fg_shown > 0)   // "60/180 fps" with frame generation
            snprintf(b, sizeof b, menu_text(UI_PERF_LINE_FPS_FG), g_perf_fg_game, g_perf_fg_shown);
        else
            snprintf(b, sizeof b, menu_text(UI_MENU_OV_FPS), s.fps);
        ImGui::TextColored(fps_c, "%s", b);
        perf_cell(UI_MENU_OV_FRAME_MS, s.frame_ms_avg);
        perf_cell(UI_MENU_OV_MAX_MS, s.frame_ms_max);
        ImGui::EndTable();
    }
    float top = s.frame_ms_max > 50 ? s.frame_ms_max : 50;
    // as wide as the panel the tables size; the plot does not count toward that width, so the panel can still shrink
    ImGuiWindow *win = ImGui::GetCurrentWindow();
    float max_x = win->DC.CursorMaxPos.x;
    ImGui::PlotLines("##ft", s.frame_ms, PERF_HISTORY, 0, nullptr, 0, top, ImVec2(-FLT_MIN, 48 * scale));
    win->DC.CursorMaxPos.x = max_x;
    // per frame, averaged over the last half second; the labels' column stretches, so the numbers end at the panel's
    // right edge, and the table still asks for no more than its widest label and number
    if (ImGui::BeginTable("##perfw", 2, ImGuiTableFlags_SizingFixedFit)) {
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_MS, 888.88f}, {UI_MENU_OV_PER_FRAME, 888.8f}, {UI_MENU_OV_PER_MIN, 8888}};
        ImGui::TableSetupColumn("##w0", ImGuiTableColumnFlags_WidthStretch);
        perf_column("##w1", c1, 3);
        perf_label(UI_MENU_OV_REPLAY, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.replay_ms);
        perf_label(UI_MENU_OV_GPU_TIME, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.gpu_ms);
        perf_label(UI_MENU_OV_PIPE_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.pipe_wait_ms);
        perf_label(UI_MENU_OV_TEX_UPLOADS, wait_c);
        perf_cell(UI_MENU_OV_PER_FRAME, s.tex_uploads);
        perf_label(UI_MENU_OV_MAIN_CPU, cpu_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.main_cpu_ms);
        perf_label(UI_MENU_OV_RENDER_CPU, cpu_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.render_cpu_ms);
        perf_label(UI_MENU_OV_SLOW, fps_c);
        perf_cell(UI_MENU_OV_PER_MIN, (float)s.slow_frames_min);
        ImGui::EndTable();
    }
    perf_picture(t, pic_c);
    if (s.gpu_name[0]) ImGui::TextDisabled("%s", s.gpu_name);
    if (s.cpu_name[0]) ImGui::TextDisabled("%s", s.cpu_name);
    ImGui::End();
}

static void perf_draw(const MenuTarget *t, float scale) {
    if (g_perf_mode == 2) return perf_full_draw(t, scale);
    float w = (float)t->width;
    if (!g_perf_mode || !g_perf_text[0]) return;
    // with the menu open: under its window, over the dimming layout_menu drew before
    ImDrawList *dl = g_open.load(std::memory_order_relaxed) ? ImGui::GetBackgroundDrawList() : ImGui::GetForegroundDrawList();
    // THWOMP: one pill in the top right corner (the game's HUD leaves it empty): FPS, the lows, the frame time
    ImFont *font = ImGui::GetFont();
    float font_sz = 14.5f * scale, pad_x = 9.0f * scale, pad_y = 5.0f * scale, gap = 8.0f * scale;
    const char *parts[4] = {g_perf_text, g_perf_1pct, g_perf_01pct, g_perf_ms};
    static const ImU32 cols[4] = {IM_COL32(255, 255, 255, 255), IM_COL32(210, 225, 245, 225),
                                  IM_COL32(180, 205, 235, 200), IM_COL32(160, 185, 215, 230)};
    float tw = 0;
    int n = 0;
    for (const char *s : parts)
        if (s[0]) tw += (n++ ? gap : 0) + font->CalcTextSizeA(font_sz, FLT_MAX, -1.0f, s).x;
    ImVec2 p_min(w - 12.0f * scale - tw - pad_x * 2, 10.0f * scale);
    ImVec2 p_max(p_min.x + tw + pad_x * 2, p_min.y + font_sz + pad_y * 2);
    dl->AddRectFilled(p_min, p_max, IM_COL32(12, 16, 24, 210), 4.0f * scale);
    float x = p_min.x + pad_x;
    for (int i = 0; i < 4; i++) {
        if (!parts[i][0]) continue;
        dl->AddText(font, font_sz, ImVec2(x, p_min.y + pad_y), cols[i], parts[i]);
        x += font->CalcTextSizeA(font_sz, FLT_MAX, -1.0f, parts[i]).x + gap;
    }
}

extern "C" int menu_overlay_frame(uint64_t frame, const MenuTarget *t, const char **shot) {
    *shot = NULL;
    if (!g_test.parsed) test_parse();
    if (g_test.next_set < g_test.n_sets && frame >= g_test.sets[g_test.next_set].frame) test_apply_sets(frame);
    if (g_perf_save.exchange(0)) cfg_save();
    perf_tick(plat_now_ns(), frame, t);
    bool open = g_open.load(std::memory_order_relaxed);
    if (!open) {
        if (g_save_pending) g_save_pending = opt_save_tick(1);   // closed: the last change goes to mkw.ini now
        if (g_test.at && !g_test.opened && frame >= g_test.at) {
            g_test.opened = frame;
            g_test.page = 0;
            settings_select(0);
            set_open(1);
            open = true;
        } else if (!g_perf_mode && !menu_notice_shown()) {
            return 0;
        }
    }
    if (g_failed_flag()) {
        set_open(0);
        return 0;
    }
    uint64_t t0 = plat_now_ns();
    if (!g_ctx_ok) make_context();
    float scale = menu_look_scale(t->height);
    if (!vk_up(t) || ((g_font_scale != scale || menu_look_fonts_stale()) && !fonts_up(scale))) {
        rt_log("menu: Dear ImGui Vulkan back end set-up failed; the menu stays closed");
        g_failed.store(1);
        set_open(0);
        return 0;
    }
    static int theme_dark = -1;   // THWOMP: a theme change restyles at once
    if (theme_dark != menu_theme_dark()) {
        theme_dark = menu_theme_dark();
        menu_look_style(g_base_style);
        g_style_scale = 0;
    }
    if (g_style_scale != scale) {
        ImGui::GetStyle() = g_base_style;
        ImGui::GetStyle().ScaleAllSizes(scale);
        g_style_scale = scale;
    }
    settings_list_gpus(t->instance);
    ImGuiIO &io = ImGui::GetIO();
    int reset = g_reset.exchange(0);
    if (reset) {
        io.ClearInputKeys();
        io.ClearInputMouse();
        g_last_ns = 0;
        settings_opened();   // opening: the first row has the cursor
        if (GImGui->OpenPopupStack.Size) ImGui::ClosePopupToLevel(0, false);   // a confirmation left open on closing
    }
    io.DisplaySize = ImVec2((float)t->width, (float)t->height);
    double dt = g_last_ns ? (t0 - g_last_ns) / 1e9 : 1 / 60.0;
    io.DeltaTime = (float)(dt < 1e-4 ? 1e-4 : dt > 0.1 ? 0.1 : dt);
    g_last_ns = t0;
    if (!open) {   // the overlay alone: no input reaches ImGui
    } else if (g_test.page < 0) {
        drain_events(io);
        pad_events(io, reset);
    } else {   // the test hook's pages: the user's input in a background test window must not change settings
        plat_mutex_lock(&ev_lock);
        ev_n = 0;
        plat_mutex_unlock(&ev_lock);
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    if (open) layout_menu(t->width, t->height, scale);
    perf_draw(t, scale);
    menu_notice_draw((float)t->width, scale);
    ImGui::Render();
    if (open) g_save_pending = opt_save_tick(0);
    g_cost_ns += plat_now_ns() - t0;
    if (g_test.page >= 0 && frame >= g_test.opened + g_test.per_page * (uint64_t)(g_test.page + 1)) {
        static char path[512];   // this frame's image goes to a file; then the next tab, or the menu closes
        const char *dir = cfg_get("MKW_MENU_TEST_DIR");
        snprintf(path, sizeof path, "%s/menu-test-%llu-%d.png", dir ? dir : ".", (unsigned long long)frame, g_test.page);
        *shot = path;
        if (++g_test.page == TAB_COUNT) {
            g_test.page = -1;
            set_open(0);   // the next frame lays out nothing
        } else {
            settings_select(g_test.page);
        }
    }
    return ImGui::GetDrawData()->TotalVtxCount > 0;
}

extern "C" void menu_overlay_draw(VkCommandBuffer cb) {
    uint64_t t0 = plat_now_ns();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cb);
    g_cost_ns += plat_now_ns() - t0;
    if (++g_cost_frames == 600) {
        rt_log("menu: %.3f ms CPU per open frame (layout and recording, mean of 600)", g_cost_ns / 600 / 1e6);
        g_cost_ns = g_cost_frames = 0;
    }
}
