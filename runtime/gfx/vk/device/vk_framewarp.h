// Native Pure-Vulkan Frame Warp (Reflex 2-style late depth reprojection, zero ReShade / external DLLs).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct VkCtx VkCtx;

// 1 when MKW_FRAMEWARP is enabled (live via cfg_version).
int vk_framewarp_active(void);

// Reproject upscaled HUD-less scene using late-sampled input + scene depth, then composite pixel-locked UI on top
// into dst_img (VK_IMAGE_LAYOUT_GENERAL -> VK_IMAGE_LAYOUT_GENERAL). Returns 1 if Frame Warp ran, 0 if bypassed.
int vk_framewarp_record(VkCommandBuffer cb, VkCtx *c, VkImageView hudless_v, VkImageView ui_v, VkImageView depth_v,
                        VkImage dst_img, VkImageView dst_v, uint32_t out_w, uint32_t out_h,
                        const float cam[32][4], int is_ortho, uint64_t frame, uint32_t slot);

void vk_framewarp_shutdown(VkCtx *c);
