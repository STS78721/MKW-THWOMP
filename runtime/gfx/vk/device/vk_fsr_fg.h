// SteelTemple AMD Native Vulkan FSR Frame Generation (FidelityFX SDK 2.4.0: FSR 4.0.2 ML FG / FSR 3.1.x FG)
// for MKW-THWOMP. Dynamically loads amd_fidelityfx_loader_vk.dll + amd_fidelityfx_framegeneration_vk.dll on Windows.
// Consumes MKW's Tier-1 native engine depth (Reverse-Z R32F) + camera/object MVs + pre-HUD HUDLessColor (vk_engine_mv.h),
// with automatic Tier-3 optical-flow fallback on 2D menus / cutscenes.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

int vk_fsr_fg_available(void);
int vk_fsr_fg_wanted(void);
int vk_fsr_fg_active(void);
const char *vk_fsr_fg_version_str(void);
uint64_t vk_fsr_fg_generated_frames(void);

void vk_fsr_fg_post_device(VkPhysicalDevice phys, VkDevice dev);

int vk_fsr_fg_create_swapchain(const VkCtx *c, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *io_sc,
                               uint32_t *out_img_count, VkImage *out_imgs, uint32_t max_imgs);
void vk_fsr_fg_destroy_swapchain(const VkCtx *c, VkSwapchainKHR sc);

VkResult vk_fsr_fg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem,
                                      VkFence fence, uint32_t *idx);

int vk_fsr_fg_record_prepare(const VkCtx *c, VkCommandBuffer cb, VkImage present_color, VkImageLayout color_layout,
                             VkFormat present_fmt, uint32_t w, uint32_t h, const int dst_rect[4], uint64_t frame,
                             int has_overlay, int menu_open, float dt_ms, int reset);

// Replacement for vkQueuePresentKHR on an active FFX swapchain (must be called WITHOUT holding vk_queue_lock).
VkResult vk_fsr_fg_queue_present(VkQueue queue, const VkPresentInfoKHR *pi);

void vk_fsr_fg_release(void);

#ifdef __cplusplus
}
#endif
