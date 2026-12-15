// DLSS 5 Neural Rendering (opt-in BYO-DLL): loads NVIDIA's nvngx_dlssnr.dll from beside mkw.exe through the driver's
// NGX core (_nvngx.dll). No NVIDIA DLSS 5 DLL is shipped with MKW-THWOMP; without the file, the feature stays inactive.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

typedef enum {
    DLSSNR_NO_FILE = 0,   // nvngx_dlssnr.dll is not beside mkw.exe
    DLSSNR_NO_GPU,        // non-NVIDIA GPU or missing VK_NVX_* extensions
    DLSSNR_READY,         // DLL found & extensions enabled; ready to enable live
    DLSSNR_RUNNING,       // active and evaluating frames
    DLSSNR_FAILED,        // driver/GPU refused NGX Feature 18
} DlssNrState;

DlssNrState vk_dlssnr_state(void);

// Before vkCreateDevice: detects nvngx_dlssnr.dll beside mkw.exe and requests VK_NVX_binary_import / VK_NVX_image_view_handle.
void vk_dlssnr_pre_device(uint32_t vendor, const VkExtensionProperties *avail, uint32_t n_avail,
                          const char **ext, uint32_t *n_ext, uint32_t cap);

// Evaluates DLSS 5 Neural Rendering in-place on `color_img` (w x h, linear RGBA16F or RGBA8, GENERAL) using MKW's
// real standard-[0,1] hardware depth (`depth_img`/`depth_view`, iw x ih) and pixel-space motion vectors (`mv_img`/`mv_view`).
// Returns 1 if evaluated, 0 if skipped/disabled.
int vk_dlssnr_eval_mkw(VkCommandBuffer cb, VkImage color_img, VkImageView color_view, VkFormat color_fmt,
                       uint32_t w, uint32_t h,
                       VkImage depth_img, VkImageView depth_view, VkFormat depth_fmt,
                       VkImage mv_img, VkImageView mv_view, uint32_t iw, uint32_t ih, int reset);

void vk_dlssnr_shutdown(VkCtx *c);

#ifdef __cplusplus
}
#endif
