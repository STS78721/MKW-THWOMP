// Intel XeSS Frame Generation (XeSS-FG / MFG, libxess_fg.dll) & Intel Xe Low Latency (XeLL, libxell.dll)
// via a lightweight Windows Vulkan -> DX12 interop bridge for MKW-THWOMP (zero link-time D3D12/DXGI/Intel SDK deps).
// Clean no-op stubs on Linux/macOS.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkCtx VkCtx;

// ---- Part A: Intel Xe Low Latency (XeLL, libxell.dll) ----
int vk_xell_available(void);
int vk_xell_active(void);
const char *vk_xell_version_str(void);
void vk_xell_update(const VkCtx *c, int enable, uint32_t min_interval_us);
void vk_xell_sleep(uint32_t frame_id);
// marker_type maps 0..6 to XELL_SIMULATION_START..XELL_INPUT_SAMPLE.
void vk_xell_marker(uint32_t frame_id, int marker_type);

// ---- Part B: Intel XeSS-FG / MFG (libxess_fg.dll) Vulkan -> DX12 Swapchain Interop Bridge ----
int vk_xefg_wanted(void);
int vk_xefg_available(void);
int vk_xefg_active(void);
int vk_xefg_active_multiplier(void);
int vk_xefg_cfg_mult(void);
uint32_t vk_xefg_max_interpolations(void);
const char *vk_xefg_version_str(void);
uint64_t vk_xefg_generated_frames(void);
VkFormat vk_xefg_format(void);

int vk_xefg_ensure(const VkCtx *c, void *hwnd, uint32_t w, uint32_t h, int mult, int vsync_fifo);
void vk_xefg_set_mult(int mult);

int vk_xefg_begin_frame(const VkCtx *c, uint32_t *out_slot, VkImage *out_img, VkImageView *out_view,
                        VkSemaphore *out_wait_sem, uint64_t *out_wait_val,
                        VkSemaphore *out_sig_sem, uint64_t *out_sig_val, int *out_was_released);

void vk_xefg_record_mv(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write,
                       uint32_t slot, uint32_t w, uint32_t h, uint64_t frame, int *out_reset);

void vk_xefg_record_release(VkCommandBuffer cb, const VkCtx *c, VkImage dst, VkImageLayout dst_layout,
                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_write, uint32_t slot);

int vk_xefg_present(const VkCtx *c, uint32_t slot, uint64_t vk_sig_val, uint32_t frame_id,
                    float dt_ms, int reset, int vsync_fifo);

void vk_xefg_destroy_swapchain(const VkCtx *c);
void vk_xefg_shutdown(const VkCtx *c);

#ifdef __cplusplus
}
#endif
