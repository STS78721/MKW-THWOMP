// SteelTemple AMD FidelityFX Super Resolution 4.1.2 & 3.1.6 Vulkan integration (Windows + Linux / Steam Deck).
// Uses AMD FidelityFX SDK 2.4.0 (amd_fidelityfx_loader_vk.dll + amd_fidelityfx_upscaler_vk.dll on Windows;
// native amd_fidelityfx_upscaler_vk.so or libffx_vk_linux.so + SDK 2.4.0 DLLs on Linux / Steam Deck).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

// 1 when MKW_UPSCALER is "fsr4" or "fsr3".
int vk_fsr4_wanted(void);
int vk_fsr4_is_fsr3_mode(void);

// Optional Vulkan device extensions needed by FSR 4.1.2.
void vk_fsr4_pre_device(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext, uint32_t cap);
void vk_fsr4_post_device(VkPhysicalDevice phys, VkDevice dev);
void vk_fsr4_shutdown(VkCtx *c);

// Runtime status for F1 menu & performance overlay.
int vk_fsr4_available(void);
int vk_fsr4_is_lite_standin(void);
const char *vk_fsr4_version_str(void); // e.g. "4.1.2", "4.1.2 Lite", "3.1.6", or ""

// Scene-level temporal FSR 4.1.2 / FSR 3.1.6 evaluation driven by vk_dlss.c (returns 1 if ran, 0 on failure).
// All input/output images enter and leave in VK_IMAGE_LAYOUT_GENERAL.
int vk_fsr4_eval_scene(VkCommandBuffer cb,
                       VkImage color_img, VkFormat color_fmt, uint32_t color_w, uint32_t color_h, uint32_t color_usage,
                       VkImage depth_img, VkFormat depth_fmt, uint32_t depth_w, uint32_t depth_h, uint32_t depth_usage,
                       VkImageAspectFlags depth_aspect,
                       VkImage mv_img, VkFormat mv_fmt, uint32_t mv_w, uint32_t mv_h,
                       VkImage out_img, VkFormat out_fmt, uint32_t out_w, uint32_t out_h,
                       uint32_t in_w, uint32_t in_h, float jx, float jy, int reset, int depth_inverted, float dt_ms);

#ifdef __cplusplus
}
#endif
