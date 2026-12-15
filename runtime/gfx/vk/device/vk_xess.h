// SteelTemple Intel XeSS 2 / 3 (libxess.dll 2.0.2+) Vulkan Super Resolution integration for MKW-THWOMP.
// Works on Intel Arc (XMX), NVIDIA RTX/GTX (DP4a), and AMD Radeon (DP4a) on Windows.
// Compiles cleanly to a zero-overhead stub on Linux (Intel publishes no Linux XeSS binary).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

int vk_xess_wanted(void);
int vk_xess_available(void);
int vk_xess_is_xmx(void);
const char *vk_xess_model_name(void);
const char *vk_xess_version_str(void); // e.g. "2.0.2" or ""
uint64_t vk_xess_dispatches(void);

// Vulkan instance & device creation hooks (vk_device.c).
void vk_xess_pre_instance(const VkExtensionProperties *avail, uint32_t n_avail, const char **ext, uint32_t *n_ext,
                          uint32_t cap, uint32_t api_version);
void vk_xess_pre_device(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *avail, uint32_t n_avail,
                        const char **ext, uint32_t *n_ext, uint32_t cap);
void vk_xess_device_features(VkInstance inst, VkPhysicalDevice phys, void **first_pnext);
void vk_xess_post_device(VkInstance inst, VkPhysicalDevice phys, VkDevice dev);
void vk_xess_shutdown(VkCtx *c);

// Scene-level Intel XeSS 2/3 evaluation driven by vk_dlss.c (returns 1 if ran, 0 on failure).
// All input/output images enter and leave in VK_IMAGE_LAYOUT_GENERAL.
int vk_xess_eval_scene(VkCommandBuffer cb,
                       VkImage color_img, VkImageView color_view, VkFormat color_fmt, uint32_t color_w, uint32_t color_h,
                       VkImage depth_img, VkImageView depth_view, VkFormat depth_fmt, uint32_t depth_w, uint32_t depth_h,
                       VkImageAspectFlags depth_aspect,
                       VkImage mv_img, VkImageView mv_view, VkFormat mv_fmt, uint32_t mv_w, uint32_t mv_h,
                       VkImage out_img, VkImageView out_view, VkFormat out_fmt, uint32_t out_w, uint32_t out_h,
                       uint32_t in_w, uint32_t in_h, float jx, float jy, int reset, int depth_inverted);

#ifdef __cplusplus
}
#endif
