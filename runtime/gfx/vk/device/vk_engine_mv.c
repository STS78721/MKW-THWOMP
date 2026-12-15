// SteelTemple Tier 1 Native Engine Motion Vectors, Real Depth & Pre-HUD HUDLessColor Adapter for MKW-THWOMP.
// Converts MKW's standard [0,1] scene depth (D32F / D24S8) to Reverse-Z R32_SFLOAT via engine_depth.comp (invert=1)
// so AMD Native Vulkan FSR-FG and Intel XeSS-FG consume MKW's exact 3D depth + camera/object MVs + HUDLessColor.
#include "vk_engine_mv.h"

#include <string.h>

#include "engine_depth_spv.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"

static struct {
    PlatMutex lock;
    int inited;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler nearest;

    VkImage depth_r32;
    VmaAllocation depth_r32_a;
    VkImageView depth_r32_v;
    VkBuffer depth_ssbo;
    VmaAllocation depth_ssbo_a;
    uint32_t w, h;

    VkEngineMvFrame last;
    uint64_t hl_frame;
    VkImage hl_img;
    VkImageView hl_view;
    uint32_t hl_w, hl_h;
} E = {.lock = PLAT_MUTEX_INIT, .inited = -1};

static void img_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                        VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                               .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da,
                               .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int init_pipe(VkCtx *c) {
    E.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!E.push) return 0;
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &E.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof engine_depth_spv, .pCode = engine_depth_spv};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &E.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &E.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &E.nearest) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &mod) != VK_SUCCESS) {
        if (mod) vkDestroyShaderModule(c->device, mod, NULL);
        return 0;
    }
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
                                      .layout = E.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &E.pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    return r == VK_SUCCESS;
}

static void free_imgs(VkCtx *c) {
    if (!c || !c->device) return;
    if (E.depth_r32_v) vkDestroyImageView(c->device, E.depth_r32_v, NULL);
    if (E.depth_r32 && c->vma) vmaDestroyImage(c->vma, E.depth_r32, E.depth_r32_a);
    if (E.depth_ssbo && c->vma) vmaDestroyBuffer(c->vma, E.depth_ssbo, E.depth_ssbo_a);
    E.depth_r32_v = VK_NULL_HANDLE;
    E.depth_r32 = VK_NULL_HANDLE;
    E.depth_ssbo = VK_NULL_HANDLE;
    E.w = E.h = 0;
}

static int ensure_imgs(VkCtx *c, uint32_t w, uint32_t h) {
    if (E.depth_r32 && E.w == w && E.h == h) return 1;
    if (E.depth_r32) {
        vk_queue_lock();
        vk_wait_device_idle(c->device);
        vk_queue_unlock();
        free_imgs(c);
    }
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R32_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &E.depth_r32, &E.depth_r32_a, NULL) != VK_SUCCESS) {
        E.depth_r32 = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = E.depth_r32,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = (VkDeviceSize)w * h * sizeof(float),
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    if (vkCreateImageView(c->device, &vi, NULL, &E.depth_r32_v) != VK_SUCCESS ||
        vmaCreateBuffer(c->vma, &bi, &ai, &E.depth_ssbo, &E.depth_ssbo_a, NULL) != VK_SUCCESS) {
        free_imgs(c);
        return 0;
    }
    E.w = w;
    E.h = h;
    return 1;
}

void vk_engine_mv_publish_mkw(VkCommandBuffer cb, uint64_t frame, uint32_t w, uint32_t h,
                              VkImageView depth_view, VkImage mv_img, VkImageView mv_view,
                              int reset, float fov, float aspect, float near_p, float far_p) {
    VkCtx *c = vk_ctx();
    if (!c || !cb || !depth_view || !mv_img || !mv_view || w < 32 || h < 32) return;
    plat_mutex_lock(&E.lock);
    if (E.inited < 0) E.inited = init_pipe(c);
    if (!E.inited || !ensure_imgs(c, w, h)) {
        plat_mutex_unlock(&E.lock);
        return;
    }

    // Convert MKW standard [0,1] hardware depth -> Reverse-Z R32_SFLOAT (1.0 = near, 0.0 = far) for FSR-FG & XeSS-FG.
    img_barrier(cb, E.depth_r32, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDescriptorImageInfo di0 = {E.nearest, depth_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di1 = {VK_NULL_HANDLE, E.depth_r32_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo db2 = {E.depth_ssbo, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di0},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di1},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db2},
    };
    uint32_t pc[4] = {w, h, 1u, 0u};   // invert=1: MKW standard [0,1] -> Reverse-Z [1,0]
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, E.pipe);
    E.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, E.layout, 0, 3, wr);
    vkCmdPushConstants(cb, E.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 15u) / 16u, (h + 15u) / 16u, 1);
    img_barrier(cb, E.depth_r32, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT);

    memset(&E.last, 0, sizeof E.last);
    E.last.frame_id = frame;
    E.last.w = w;
    E.last.h = h;
    E.last.depth_r32 = E.depth_r32;
    E.last.depth_r32_view = E.depth_r32_v;
    E.last.mv = mv_img;
    E.last.mv_view = mv_view;
    E.last.reset = reset;
    E.last.fov = fov;
    E.last.aspect = aspect;
    E.last.near_plane = near_p;
    E.last.far_plane = far_p;
    plat_mutex_unlock(&E.lock);
}

void vk_engine_mv_set_upscaled_hudless(uint64_t frame, VkImage img, VkImageView view, uint32_t w, uint32_t h) {
    plat_mutex_lock(&E.lock);
    E.hl_frame = frame;
    E.hl_img = img;
    E.hl_view = view;
    E.hl_w = w;
    E.hl_h = h;
    if (E.last.frame_id == frame && img && view) {
        E.last.hudless = img;
        E.last.hudless_view = view;
        E.last.has_hudless = 1;
    }
    plat_mutex_unlock(&E.lock);
}

int vk_engine_mv_get_upscaled_hudless(uint64_t frame, VkImage *out_img, VkImageView *out_view,
                                      uint32_t *out_w, uint32_t *out_h) {
    int ok = 0;
    plat_mutex_lock(&E.lock);
    if (E.hl_img && E.hl_view && E.hl_w >= 32 && E.hl_h >= 32 &&
        (frame == 0 || E.hl_frame == frame || E.hl_frame + 1 == frame)) {
        if (out_img) *out_img = E.hl_img;
        if (out_view) *out_view = E.hl_view;
        if (out_w) *out_w = E.hl_w;
        if (out_h) *out_h = E.hl_h;
        ok = 1;
    }
    plat_mutex_unlock(&E.lock);
    return ok;
}

int vk_engine_mv_prepare(VkCommandBuffer cb, uint64_t frame, int dlss_hybrid, VkEngineMvFrame *out) {
    (void)cb, (void)dlss_hybrid;
    if (!out) return 0;
    int ok = 0;
    plat_mutex_lock(&E.lock);
    if (E.last.depth_r32 && E.last.mv && E.last.w >= 32 && E.last.h >= 32 &&
        (frame == 0 || E.last.frame_id == frame || E.last.frame_id + 1 == frame)) {
        *out = E.last;
        ok = 1;
    }
    plat_mutex_unlock(&E.lock);
    return ok;
}

void vk_engine_mv_shutdown(VkCtx *c) {
    plat_mutex_lock(&E.lock);
    free_imgs(c);
    if (c && c->device) {
        if (E.pipe) vkDestroyPipeline(c->device, E.pipe, NULL);
        if (E.layout) vkDestroyPipelineLayout(c->device, E.layout, NULL);
        if (E.dsl) vkDestroyDescriptorSetLayout(c->device, E.dsl, NULL);
        if (E.nearest) vkDestroySampler(c->device, E.nearest, NULL);
    }
    E.pipe = VK_NULL_HANDLE;
    E.layout = VK_NULL_HANDLE;
    E.dsl = VK_NULL_HANDLE;
    E.nearest = VK_NULL_HANDLE;
    E.inited = -1;
    memset(&E.last, 0, sizeof E.last);
    E.hl_frame = 0;
    E.hl_img = VK_NULL_HANDLE;
    E.hl_view = VK_NULL_HANDLE;
    plat_mutex_unlock(&E.lock);
}
