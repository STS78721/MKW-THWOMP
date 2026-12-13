// Native Pure-Vulkan Frame Warp (Reflex 2-style late depth reprojection, zero ReShade / external DLLs).
// Runs a single lightweight compute pass (~0.04 ms at 4K) right after DLSS compose splits HUD-less + UI:
// samples the latest controller/mouse camera state right before GPU submission, computes the late-input
// view-space reprojection matrix M = P * R_inv(dyaw, dpitch) * T_inv * inv(P) in double precision,
// reprojects the HUD-less 3D scene using MKW's scene depth buffer with IGN-dithered revealed-edge inpainting,
// and composites the pixel-locked premultiplied UI/HUD cleanly on top so HUD/menus never warp.
#include "vk_framewarp.h"
#include "vk.h"
#include "framewarp_spv.h"
#include "cfg.h"
#include "host.h"
#include "input.h"
#include "platform/platform.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int ready;
    VkDevice dev;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler linear;
    VkSampler nearest;
    VkQueryPool qp;
    unsigned qp_used;
    double ms_sum;
    uint64_t ms_n;
    uint64_t frames;
    uint64_t t_start_ns;
    // Live config cache (refreshed when cfg_version changes)
    unsigned cfg_ver;
    int enabled;
    int mode;        // 0=auto, 1=rstick, 2=steer, 3=demo
    int debug_mode;  // 0=off, 1=magenta borders/disocc, 2=split Warped|Original
    float strength;  // default 1.0
    // Smooth angular velocity filter for jitter-free feel
    float filt_yaw;
    float filt_pitch;
    float filt_tx;
    int logged_start;
} FwState;

static FwState FW;

static void cfg_refresh(void) {
    unsigned v = cfg_version();
    if (FW.cfg_ver == v && v != 0) return;
    FW.cfg_ver = v ? v : 1;
    FW.enabled = cfg_bool("MKW_FRAMEWARP");
    const char *m = cfg_value("MKW_FRAMEWARP_MODE");
    if (!m || !*m || !strcmp(m, "auto")) FW.mode = 0;
    else if (!strcmp(m, "rstick") || !strcmp(m, "camera")) FW.mode = 1;
    else if (!strcmp(m, "steer")) FW.mode = 2;
    else if (!strcmp(m, "demo")) FW.mode = 3;
    else FW.mode = 0;
    double st = cfg_double("MKW_FRAMEWARP_STRENGTH");
    if (st <= 0.0) st = 1.0;
    if (st > 4.0) st = 4.0;
    FW.strength = (float)st;
    const char *dbg = cfg_value("MKW_FRAMEWARP_DEBUG");
    FW.debug_mode = (dbg && *dbg) ? atoi(dbg) : 0;
    if (FW.debug_mode < 0) FW.debug_mode = 0;
    if (FW.debug_mode > 2) FW.debug_mode = 2;
}

int vk_framewarp_active(void) {
    cfg_refresh();
    return FW.enabled != 0;
}

static int fw_init(VkCtx *c) {
    if (FW.ready) return FW.ready > 0;
    FW.dev = c->device;
    FW.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!FW.push) {
        FW.ready = -1;
        return 0;
    }
    VkDescriptorSetLayoutBinding b[4] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = 4,
        .pBindings = b,
    };
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 96};
    VkSamplerCreateInfo si = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 0,
    };
    VkSamplerCreateInfo ni = si;
    ni.magFilter = VK_FILTER_NEAREST;
    ni.minFilter = VK_FILTER_NEAREST;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &FW.dsl) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &FW.linear) != VK_SUCCESS ||
        vkCreateSampler(c->device, &ni, NULL, &FW.nearest) != VK_SUCCESS) {
        FW.ready = -1;
        return 0;
    }
    VkPipelineLayoutCreateInfo li = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &FW.dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pr,
    };
    VkShaderModuleCreateInfo mi = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof framewarp_spv,
        .pCode = framewarp_spv,
    };
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(c->device, &li, NULL, &FW.layout) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) {
        FW.ready = -1;
        return 0;
    }
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = m,
                  .pName = "main"},
        .layout = FW.layout,
    };
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &FW.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) {
        FW.ready = -1;
        return 0;
    }
    VkQueryPoolCreateInfo qi = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 16,
    };
    if (vkCreateQueryPool(c->device, &qi, NULL, &FW.qp) != VK_SUCCESS) FW.qp = VK_NULL_HANDLE;
    FW.t_start_ns = plat_now_ns();
    FW.ready = 1;
    return 1;
}

static void mat4_mul(const double a[4][4], const double b[4][4], double out[4][4]) {
    double r[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += a[i][k] * b[k][j];
            r[i][j] = s;
        }
    memcpy(out, r, sizeof r);
}

static int mat4_inv(const double m[4][4], double out[4][4]) {
    double a[4][8];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) a[i][j] = m[i][j], a[i][j + 4] = (i == j) ? 1.0 : 0.0;
    for (int i = 0; i < 4; i++) {
        int piv = i;
        for (int r = i + 1; r < 4; r++)
            if (fabs(a[r][i]) > fabs(a[piv][i])) piv = r;
        if (fabs(a[piv][i]) < 1e-12) return 0;
        if (piv != i)
            for (int c = 0; c < 8; c++) { double t = a[i][c]; a[i][c] = a[piv][c]; a[piv][c] = t; }
        double d = a[i][i];
        for (int c = 0; c < 8; c++) a[i][c] /= d;
        for (int r = 0; r < 4; r++) {
            if (r == i) continue;
            double f = a[r][i];
            for (int c = 0; c < 8; c++) a[r][c] -= f * a[i][c];
        }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) out[i][j] = a[i][j + 4];
    return 1;
}

int vk_framewarp_record(VkCommandBuffer cb, VkCtx *c, VkImageView hudless_v, VkImageView ui_v, VkImageView depth_v,
                        VkImage dst_img, VkImageView dst_v, uint32_t out_w, uint32_t out_h,
                        const float cam[32][4], int is_ortho, uint64_t frame, uint32_t slot) {
    cfg_refresh();
    if (!FW.enabled || is_ortho || !hudless_v || !ui_v || !depth_v || !dst_v) return 0;
    if (!fw_init(c)) return 0;

    // Extract raw OpenGL perspective projection matrix (cam rows 7..10, Z in [-1, 1]).
    double p[4][4], ip[4][4];
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) p[r][k] = (double)cam[7 + r][k];
    if (!mat4_inv(p, ip)) return 0;

    // Sample latest controller/mouse sticks lock-free right before present submission.
    float lx = 0.0f, ly = 0.0f, rx = 0.0f, ry = 0.0f;
    input_latest_sticks(&lx, &ly, &rx, &ry);

    // Compute late-input camera yaw/pitch delta (radians) + optional chase-cam lateral orbit shift.
    // Right stick / mouse camera is direct angular velocity (~110 deg/s full tilt -> ~1.8 deg per 16.7ms frame).
    // Steering (left stick X) adds subtle responsive chase-cam lookahead (~0.75 deg + small lateral parallax).
    float target_yaw = 0.0f, target_pitch = 0.0f, target_tx = 0.0f;
    int parallax_on = 0;
    if (FW.mode == 3) {
        // Demo mode: smooth +/- 2.6 deg yaw sweep + +/- 0.45 deg pitch + lateral orbit parallax for visual proof.
        double t = (double)(plat_now_ns() - FW.t_start_ns) * 1e-9;
        target_yaw = (float)(0.045 * sin(t * 2.2)) * FW.strength;
        target_pitch = (float)(0.008 * sin(t * 1.3)) * FW.strength;
        target_tx = target_yaw * 4.5f;
        parallax_on = 1;
    } else {
        if (FW.mode == 0 || FW.mode == 1) {
            target_yaw += rx * 0.032f * FW.strength;     // ~1.83 deg at full right-stick / fast mouse flick
            target_pitch += ry * 0.020f * FW.strength;   // ~1.15 deg pitch
        }
        if (FW.mode == 0 || FW.mode == 2) {
            target_yaw += lx * 0.014f * FW.strength;     // ~0.80 deg subtle chase-cam steering lookahead
            target_tx += lx * 0.06f * FW.strength;       // subtle 3D parallax around kart
            if (fabsf(target_tx) > 1e-4f) parallax_on = 1;
        }
    }

    // Clamp max single-frame warp to +/- 7 degrees so disocclusions remain clean and comfortable.
    const float MAX_RAD = 0.122f;
    if (target_yaw > MAX_RAD) target_yaw = MAX_RAD;
    if (target_yaw < -MAX_RAD) target_yaw = -MAX_RAD;
    if (target_pitch > MAX_RAD * 0.6f) target_pitch = MAX_RAD * 0.6f;
    if (target_pitch < -MAX_RAD * 0.6f) target_pitch = -MAX_RAD * 0.6f;

    // Lightweight exponential smoothing on live input (instant in demo mode) to suppress analog stick micro-noise.
    float alpha = (FW.mode == 3) ? 1.0f : 0.65f;
    FW.filt_yaw += (target_yaw - FW.filt_yaw) * alpha;
    FW.filt_pitch += (target_pitch - FW.filt_pitch) * alpha;
    FW.filt_tx += (target_tx - FW.filt_tx) * alpha;

    // Build gather transform in view space: v_rendered = R_y(-dyaw) * R_x(+dpitch) * (v_target - (tx, 0, 0))
    double cy = cos(-(double)FW.filt_yaw), sy = sin(-(double)FW.filt_yaw);
    double cp = cos((double)FW.filt_pitch), sp = sin((double)FW.filt_pitch);
    double ry_m[4][4] = {
        { cy, 0.0,  sy, 0.0},
        {0.0, 1.0, 0.0, 0.0},
        {-sy, 0.0,  cy, 0.0},
        {0.0, 0.0, 0.0, 1.0},
    };
    double rx_m[4][4] = {
        {1.0, 0.0, 0.0, 0.0},
        {0.0,  cp, -sp, 0.0},
        {0.0,  sp,  cp, 0.0},
        {0.0, 0.0, 0.0, 1.0},
    };
    double tx_m[4][4] = {
        {1.0, 0.0, 0.0, -(double)FW.filt_tx},
        {0.0, 1.0, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.0},
        {0.0, 0.0, 0.0, 1.0},
    };
    double r_inv[4][4], rt_inv[4][4], tmp[4][4], m[4][4];
    mat4_mul(ry_m, rx_m, r_inv);
    mat4_mul(r_inv, tx_m, rt_inv);
    mat4_mul(p, rt_inv, tmp);
    mat4_mul(tmp, ip, m);

    unsigned qs = slot % 8;
    if (FW.qp && ((FW.qp_used >> qs) & 1u)) {
        uint64_t t[2];
        if (vkGetQueryPoolResults(c->device, FW.qp, qs * 2, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            t[1] > t[0]) {
            FW.ms_sum += (double)(t[1] - t[0]) * c->props.limits.timestampPeriod * 1e-6;
            FW.ms_n++;
            uint64_t next_log = (FW.frames < 300) ? 120 : 600;
            if (FW.ms_n >= next_log) {
                static const char *mnames[] = {"auto", "rstick", "steer", "demo"};
                rt_log("framewarp: %.3f ms GPU a frame (%ux%u, mode %s, strength %.2f, mean of %llu)",
                       FW.ms_sum / (double)FW.ms_n, out_w, out_h, mnames[FW.mode & 3], FW.strength,
                       (unsigned long long)FW.ms_n);
                FW.ms_sum = 0.0;
                FW.ms_n = 0;
            }
        }
    }
    if (FW.qp) {
        vkCmdResetQueryPool(cb, FW.qp, qs * 2, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, FW.qp, qs * 2);
        FW.qp_used |= 1u << qs;
    }

    struct {
        float m[16];
        float size[2];
        float inv_size[2];
        float debug_mode;
        float frame_seed;
        float flags;
        float strength;
    } pc;
    for (int col = 0; col < 4; col++)
        for (int row = 0; row < 4; row++) pc.m[col * 4 + row] = (float)m[row][col];
    pc.size[0] = (float)out_w;
    pc.size[1] = (float)out_h;
    pc.inv_size[0] = 1.0f / (float)out_w;
    pc.inv_size[1] = 1.0f / (float)out_h;
    pc.debug_mode = (float)FW.debug_mode;
    pc.frame_seed = (float)(frame & 63u);
    pc.flags = parallax_on ? 1.0f : 0.0f;
    pc.strength = FW.strength;

    VkDescriptorImageInfo di[4] = {
        {FW.linear, hudless_v, VK_IMAGE_LAYOUT_GENERAL},
        {FW.nearest, ui_v, VK_IMAGE_LAYOUT_GENERAL},
        {FW.nearest, depth_v, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, dst_v, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet w[4];
    for (uint32_t i = 0; i < 4; i++)
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = (i == 3) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &di[i],
        };

    PFN_vkCmdBindPipeline bind_pipe = (PFN_vkCmdBindPipeline)vk_dlss_proc("vkCmdBindPipeline");
    if (!bind_pipe) bind_pipe = vkCmdBindPipeline;
    bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, FW.pipe);
    FW.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, FW.layout, 0, 4, w);
    vkCmdPushConstants(cb, FW.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (out_w + 7) / 8, (out_h + 7) / 8, 1);

    VkImageMemoryBarrier2 b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = dst_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &dep);

    if (FW.qp) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, FW.qp, qs * 2 + 1);

    if (!FW.logged_start) {
        static const char *mnames[] = {"auto", "rstick", "steer", "demo"};
        rt_log("framewarp: native Vulkan Frame Warp active (%ux%u, mode %s, strength %.2f, debug %d)",
               out_w, out_h, mnames[FW.mode & 3], FW.strength, FW.debug_mode);
        FW.logged_start = 1;
    }
    FW.frames++;
    return 1;
}

void vk_framewarp_shutdown(VkCtx *c) {
    if (!c || !FW.dev) return;
    if (FW.ms_n > 0) {
        static const char *mnames[] = {"auto", "rstick", "steer", "demo"};
        rt_log("framewarp: %.3f ms GPU a frame over %llu frames (mode %s, strength %.2f)",
               FW.ms_sum / (double)FW.ms_n, (unsigned long long)FW.ms_n, mnames[FW.mode & 3], FW.strength);
    }
    if (FW.qp) vkDestroyQueryPool(c->device, FW.qp, NULL);
    if (FW.pipe) vkDestroyPipeline(c->device, FW.pipe, NULL);
    if (FW.layout) vkDestroyPipelineLayout(c->device, FW.layout, NULL);
    if (FW.dsl) vkDestroyDescriptorSetLayout(c->device, FW.dsl, NULL);
    if (FW.linear) vkDestroySampler(c->device, FW.linear, NULL);
    if (FW.nearest) vkDestroySampler(c->device, FW.nearest, NULL);
    memset(&FW, 0, sizeof FW);
}
