// SteelTemple Tier 1 Native Engine Motion Vectors, Real Depth & Pre-HUD HUDLessColor Adapter for MKW-THWOMP.
// Bridges MKW's native camera + per-object vertex motion vectors (vk_mv.c) and HUD-less compose buffer (vk_dlss.c)
// into AMD Native Vulkan FSR-FG (vk_fsr_fg.cpp) and Intel XeSS-FG (vk_xefg.cpp).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

typedef struct VkEngineMvFrame {
    uint64_t frame_id;
    uint32_t w, h;

    // Reverse-Z depth (1.0 = near, 0.0 = far) in R32_SFLOAT (converted from MKW standard [0,1] hardware depth).
    VkImage depth_r32;
    VkImageView depth_r32_view;

    // Pixel-space RG16F motion vectors (prev_px - cur_px); scale = (1, 1) for FFX / XeSS-FG.
    VkImage mv;
    VkImageView mv_view;

    // Pre-HUD post-processed 3D scene color (RGBA8_UNORM).
    VkImage hudless;
    VkImageView hudless_view;
    int has_hudless;

    // 1 on first frame, camera cut / teleport, FOV jump, or resolution change.
    int reset;

    // Camera constants (row-major 4x4, standard / Reverse-Z metadata).
    float view_to_clip[16];
    float clip_to_view[16];
    float clip_to_prev_clip[16];
    float prev_clip_to_clip[16];
    float cam_pos[3];
    float cam_right[3];
    float cam_up[3];
    float cam_fwd[3];
    float fov;
    float aspect;
    float near_plane;
    float far_plane;
} VkEngineMvFrame;

// Called by vk_dlss.c on the present command buffer right after vk_mv_frame_inputs() succeeds so AMD FSR-FG and Intel
// XeSS-FG receive MKW's exact Tier-1 hardware depth (inverted to Reverse-Z R32F), pixel-space MVs, and camera constants.
void vk_engine_mv_publish_mkw(VkCommandBuffer cb, uint64_t frame, uint32_t w, uint32_t h,
                              VkImageView depth_view, VkImage mv_img, VkImageView mv_view,
                              int reset, float fov, float aspect, float near_p, float far_p);

// Called by vk_dlss.c after dlss_compose.comp writes output-resolution HUDLessColor (D.hudless[fi]).
void vk_engine_mv_set_upscaled_hudless(uint64_t frame, VkImage img, VkImageView view, uint32_t w, uint32_t h);
int vk_engine_mv_get_upscaled_hudless(uint64_t frame, VkImage *out_img, VkImageView *out_view,
                                      uint32_t *out_w, uint32_t *out_h);

// Consumer API used by vk_fsr_fg.cpp & vk_xefg.cpp. Returns 1 when real 3D MKW engine data is ready for `frame`.
int vk_engine_mv_prepare(VkCommandBuffer cb, uint64_t frame, int dlss_hybrid, VkEngineMvFrame *out);

void vk_engine_mv_shutdown(VkCtx *c);

#ifdef __cplusplus
}
#endif
