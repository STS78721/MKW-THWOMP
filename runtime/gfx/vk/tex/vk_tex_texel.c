#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "nvn_tex.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_tex_internal.h"
#include "platform/platform.h"

// ---------------------------------------------------------------- texel reads and writes

int region_of(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint64_t row, uint64_t img, Region *g) {
    g->bpb = nvn_fmt_bpb(t->d.format, &g->bw, &g->bh);
    if (!g->bpb || r->width <= 0 || r->height <= 0 || r->depth < 0 || r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0 ||
        r->xoffset % g->bw || r->yoffset % g->bh)
        return 0;
    g->level = v && v->set_levels ? v->base_level : 0;
    g->layer0 = v && v->set_layers ? v->min_layer : 0;
    g->nz = r->depth ? r->depth : 1;
    g->is3d = t->d.target == NVN_TEXTURE_TARGET_3D;
    g->wb = (size_t)((r->width + g->bw - 1) / g->bw) * (size_t)g->bpb;
    g->hb = (size_t)(r->height + g->bh - 1) / (size_t)g->bh;
    g->row = row ? row : g->wb;
    g->img = img ? img : g->row * g->hb;
    g->x0 = (size_t)(r->xoffset / g->bw) * (size_t)g->bpb;
    g->y0 = (size_t)(r->yoffset / g->bh);
    return 1;
}

// Pool bytes <-> caller rows of the region alone (nvn_texels_box). MacNativeGames' nvn_mtl.m goes through a
// linear copy of the whole level; for a small region of a large texture that cost tens of milliseconds while the guest
// thread held its virtual core and the caller the texture lock (monsters2 replay, frames 765-790).
int storage_texels(const tex_t *t, const Region *g, const NVNcopyRegion *r, uint8_t *mem, int write) {
    for (int z = 0; z < g->nz; z++) {
        unsigned layer = g->is3d ? 0 : g->layer0 + (unsigned)r->zoffset + (unsigned)z;
        uint32_t slice = g->is3d ? (uint32_t)(r->zoffset + z) : 0;
        if (nvn_texels_box(&t->d, g->level, layer, (uint32_t)g->x0, (uint32_t)g->y0, slice, (uint32_t)g->wb,
                           (uint32_t)g->hb, t->mem, mem + (size_t)z * g->img, g->row, !write))
            return 0;
    }
    return 1;
}

static int read_aspect(const Tex *e, VkImageAspectFlags *a) {
    if (!e->f.depth && !e->f.stencil) { *a = VK_IMAGE_ASPECT_COLOR_BIT; return 1; }
    switch (e->t.d.format) {   // packed depth-stencil storage has no single-aspect copy
    case 0x31: *a = VK_IMAGE_ASPECT_STENCIL_BIT; return 1;
    case 0x32: case 0x34: *a = VK_IMAGE_ASPECT_DEPTH_BIT; return 1;
    default: return 0;
    }
}

// Image <-> caller rows through a staging buffer; the GPU copy is waited for.
int image_texels(Tex *e, const Region *g, const NVNcopyRegion *r, uint8_t *mem, int write) {
    static volatile int32_t n_astc, n_ds;
    VkCtx *c = vk_ctx();
    VkImageAspectFlags aspect;
    if (e->f.astc_bw && !write) {
        log_limited(&n_astc, "ReadTexels of ASTC texture %#llx: the image holds decoded RGBA8; zeros returned",
                    (unsigned long long)e->pub.addr);
        return 0;
    }
    if (!read_aspect(e, &aspect)) {
        log_limited(&n_ds, "texels of packed depth-stencil format %#x are not copied", e->t.d.format);
        return 0;
    }
    Region gd;   // vk_tex_image.c tex_drop: image level = NVN level - drop
    if (e->pub.drop) {
        if (g->level < e->pub.drop) return write;   // a write to a level the image leaves out: done; a read: nothing
        gd = *g, gd.level -= e->pub.drop, g = &gd;
    }
    if (g->level >= e->pub.levels) return 0;
    uint32_t w = (uint32_t)r->width, h = (uint32_t)r->height;
    int rgb = e->f.expand_rgb, astc = e->f.astc_bw != 0, agpu = astc && write && vk_astc_gpu();
    // The staging rows hold whole blocks (g->wb bytes, g->hb rows of blocks); Vulkan wants the extent in whole blocks
    // too, or reaching the level's edge (VUID 00207/00208): MKW writes 1019x1023 texels of BC7 into a 1024x1024 level.
    if (!astc && (g->bw > 1 || g->bh > 1)) {
        uint32_t lw = e->pub.width >> g->level, lh = e->pub.height >> g->level;
        uint32_t rw = (uint32_t)(g->wb / (size_t)g->bpb) * (uint32_t)g->bw, rh = (uint32_t)g->hb * (uint32_t)g->bh;
        lw = lw ? lw : 1, lh = lh ? lh : 1;
        w = rw < lw - (uint32_t)r->xoffset ? rw : lw - (uint32_t)r->xoffset;
        h = rh < lh - (uint32_t)r->yoffset ? rh : lh - (uint32_t)r->yoffset;
    }
    size_t texels = (size_t)w * h, ib = agpu ? 0 : astc ? 4 : rgb ? (size_t)g->bpb / 3 * 4 : 0;
    size_t slice = ib ? texels * ib : g->wb * g->hb;   // agpu: the raw blocks, decoded by vk_astc_record
    if (!write && e->host_copy && c->has_host_image_copy_src && c->copy_image_to_memory && !astc && !rgb &&
        aspect == VK_IMAGE_ASPECT_COLOR_BIT && !e->bound_to && !e->sparse && e->uploaded && g->bw == 1 && g->bh == 1 &&
        g->wb == (size_t)w * (size_t)g->bpb &&
        (e->wr_fence > 0 ? e->wr_fence <= vk_sync_fence_done() : e->host_inited)) {
        uint8_t *cpu_buf = malloc(slice * (size_t)g->nz ? slice * (size_t)g->nz : 1);
        VkImageToMemoryCopy *hr = calloc((size_t)g->nz, sizeof *hr);
        if (cpu_buf && hr) {
            for (int z = 0; z < g->nz; z++) {
                hr[z] = (VkImageToMemoryCopy){
                    .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
                    .pHostPointer = cpu_buf + slice * (size_t)z,
                    .memoryRowLength = 0,
                    .memoryImageHeight = 0,
                    .imageSubresource = {aspect, g->level, g->is3d ? 0 : g->layer0 + (uint32_t)r->zoffset + (uint32_t)z, 1},
                    .imageOffset = {r->xoffset, r->yoffset, g->is3d ? r->zoffset + z : 0},
                    .imageExtent = {w, h, 1},
                };
            }
            VkCopyImageToMemoryInfo hi = {
                .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
                .srcImage = e->pub.image,
                .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
                .regionCount = (uint32_t)g->nz,
                .pRegions = hr,
            };
            if (c->copy_image_to_memory(c->device, &hi) == VK_SUCCESS) {
                for (int z = 0; z < g->nz; z++) {
                    const uint8_t *s = cpu_buf + slice * (size_t)z;
                    uint8_t *m = mem + (size_t)z * g->img;
                    for (size_t y = 0; y < g->hb; y++) memcpy(m + y * g->row, s + y * g->wb, g->wb);
                }
                static uint64_t hic_rb_n, hic_rb_bytes;
                uint64_t cnt = __atomic_add_fetch(&hic_rb_n, 1, __ATOMIC_RELAXED);
                uint64_t totb = __atomic_add_fetch(&hic_rb_bytes, slice * (size_t)g->nz, __ATOMIC_RELAXED);
                if (cnt == 1 || cnt == 100 || cnt == 500 || cnt % 2000 == 0)
                    rt_log("vk14: host_image_copy direct readbacks=%llu (%.2f MiB, zero staging/submit)",
                           (unsigned long long)cnt, totb / 1048576.0);
                free(hr);
                free(cpu_buf);
                return 1;
            }
        }
        free(hr);
        free(cpu_buf);
    }
    // A write goes into the open upload batch, its staging freed with it, and leaves without waiting: the next
    // submission's part follows the batch in queue order. Waiting for each write (vk_upload_flush(1)) cost ~2.3 ms
    // apiece: 19 of the 22 s mkw --replay took to load the title capture's 8 155 GPU-only textures. A read waits.
    VkBuffer sb;
    VmaAllocation sa = NULL;
    if (write) vk_upload_flush_over(64ull << 20);
    uint8_t *stg;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (write) cb = vk_upload_begin_staging(slice * (size_t)g->nz, &sb, (void **)&stg);
    else stg = vk_staging(slice * (size_t)g->nz, &sb, &sa);
    VkBufferImageCopy *rg = calloc((size_t)g->nz, sizeof *rg);
    for (int z = 0; z < g->nz; z++) {
        uint8_t *s = stg + slice * (size_t)z;
        const uint8_t *m = mem + (size_t)z * g->img;
        if (write) {
            if (agpu) {
                for (size_t y = 0; y < g->hb; y++) memcpy(s + y * g->wb, m + y * g->row, g->wb);
            } else if (astc) {
                uint8_t *tight = malloc(g->wb * g->hb);
                for (size_t y = 0; y < g->hb; y++) memcpy(tight + y * g->wb, m + y * g->row, g->wb);
                uint64_t a0 = perf_begin();
                astc_decode_ldr_mt(tight, w, h, e->f.astc_bw, e->f.astc_bh, e->f.astc_srgb, s);
                perf_end(PERF_ASTC, a0);
                free(tight);
            } else if (rgb) {
                for (size_t y = 0; y < g->hb; y++) expand_rgb(e->t.d.format, m + y * g->row, s + y * w * ib, w);
            } else {
                for (size_t y = 0; y < g->hb; y++) memcpy(s + y * g->wb, m + y * g->row, g->wb);
            }
        }
        rg[z] = (VkBufferImageCopy){.bufferOffset = slice * (size_t)z,
                                    .imageSubresource = {aspect, g->level, g->is3d ? 0 : g->layer0 + (uint32_t)r->zoffset + (uint32_t)z, 1},
                                    .imageOffset = {r->xoffset, r->yoffset, g->is3d ? r->zoffset + z : 0},
                                    .imageExtent = {w, h, 1}};
    }
    if (!write) cb = vk_upload_begin();
    if (write) {
        barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        int done = 0;
        if (agpu) {
            VkAstcRegion *ar = calloc((size_t)g->nz, sizeof *ar);
            for (int z = 0; z < g->nz; z++)
                ar[z] = (VkAstcRegion){.src = slice * (size_t)z, .w = w, .h = h, .slices = 1, .level = rg[z].imageSubresource.mipLevel,
                                       .layer = rg[z].imageSubresource.baseArrayLayer, .offset = rg[z].imageOffset,
                                       .lw = e->pub.width >> g->level, .lh = e->pub.height >> g->level};
            uint64_t a0 = perf_begin();
            done = vk_astc_record(cb, sb, slice * (size_t)g->nz, ar, g->nz, e->f.astc_bw, e->f.astc_bh, e->f.astc_srgb,
                                  e->pub.image, aspect, e->f.astc_bc7, VK_NULL_HANDLE);
            perf_end(PERF_ASTC, a0);
            free(ar);
        }
        if (!agpu) vkCmdCopyBufferToImage(cb, sb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, (uint32_t)g->nz, rg);
        else if (!done) log_limited(&n_astc, "WriteTexels of ASTC texture %#llx not decoded on the GPU: left as it was",
                                    (unsigned long long)e->pub.addr);
        barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL_RW);
    } else {
        barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        vkCmdCopyImageToBuffer(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, sb, (uint32_t)g->nz, rg);
        barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_READ_BIT);
    }
    vk_upload_end();
    if (!write) {
        vk_upload_flush(1);
        vmaInvalidateAllocation(c->vma, sa, 0, VK_WHOLE_SIZE);
        for (int z = 0; z < g->nz; z++) {
            const uint8_t *s = stg + slice * (size_t)z;
            uint8_t *m = mem + (size_t)z * g->img;
            for (size_t y = 0; y < g->hb; y++) {
                if (rgb) shrink_rgb(e->t.d.format, s + y * w * ib, m + y * g->row, w);
                else memcpy(m + y * g->row, s + y * g->wb, g->wb);
            }
        }
    }
    free(rg);
    if (sa) vmaDestroyBuffer(c->vma, sb, sa);
    return 1;
}

static void zero_rows(const Region *g, uint8_t *dst) {
    for (int z = 0; z < g->nz; z++)
        for (size_t y = 0; y < g->hb; y++) memset(dst + (size_t)z * g->img + y * g->row, 0, g->wb);
}

int vk_texture_read_image(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row, uint64_t img) {
    Region g;
    if (!t || !region_of(t, v, r, row, img, &g)) return 0;
    lock();
    Tex *e = entry_of(t);
    int ok = 0;
    if (e) {
        make_fresh(e);
        ok = image_texels(e, &g, r, dst, 0);
    }
    unlock();
    if (!ok) zero_rows(&g, dst);
    return ok;
}

// ReadTexels: the pool bytes are the content of a mirrored texture the GPU has not rendered into; every other texture
// is read back from its image.
void vk_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row, uint64_t img) {
    static volatile int32_t n_bad;
    Region g;
    if (!region_of(t, v, r, row, img, &g)) {
        log_limited(&n_bad, "ReadTexels: invalid region %d,%d,%d %dx%dx%d (format %#x)", r->xoffset, r->yoffset,
                    r->zoffset, r->width, r->height, r->depth, t->d.format);
        return;
    }
    lock();
    Tex *e = entry_of(t);
    int ok = 0;
    if (e && e->pub.mirrored && !e->pub.gpu_owned) ok = storage_texels(t, &g, r, dst, 0);
    else if (e) {
        make_fresh(e);
        ok = image_texels(e, &g, r, dst, 0);
    }
    unlock();
    if (!ok) zero_rows(&g, dst);
}

// WriteTexels: a mirrored texture gets the texels in its pool bytes (and in its image once the GPU owns it); every
// other texture in its image.
void vk_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, uint64_t row, uint64_t img) {
    static volatile int32_t n_bad;
    Region g;
    if (!region_of(t, v, r, row, img, &g) || (v && v->set_format && v->format != t->d.format)) {
        log_limited(&n_bad, "WriteTexels: invalid region %d,%d,%d %dx%dx%d or view format (format %#x)", r->xoffset,
                    r->yoffset, r->zoffset, r->width, r->height, r->depth, t->d.format);
        return;
    }
    lock();
    Tex *e = entry_of(t);
    if (tracing((uintptr_t)t->mem))
        rt_log("vk: trace %#llx: WriteTexels %d,%d %dx%d into entry %p (mirrored %d, uploaded %d, gpu-owned %d)",
               (unsigned long long)(uintptr_t)t->mem, r->xoffset, r->yoffset, r->width, r->height, (void *)e,
               e ? e->pub.mirrored : -1, e ? e->uploaded : -1, e ? e->pub.gpu_owned : -1);
    if (e && e->pub.mirrored) {
        if (!storage_texels(t, &g, r, (uint8_t *)src, 1))
            log_limited(&n_bad, "WriteTexels: region outside level %u of texture %#llx", g.level, (unsigned long long)e->pub.addr);
        vk_guest_written((uintptr_t)t->mem, t->L.size);
        if (e->pub.gpu_owned) image_texels(e, &g, r, (uint8_t *)src, 1);
        else if (e->uploaded) e->wt_n++;
    } else if (e) {
        image_texels(e, &g, r, (uint8_t *)src, 1);
    }
    unlock();
}

// ---------------------------------------------------------------- CPU reads of GPU-written storage
// A mirrored texture the GPU rendered into holds its texels in its image only; its storage keeps what the CPU last put
// there. The game may still read that storage with the CPU: TotK moves its generated grass maps between pools with
// memcpy once the GPU is done, and the copy then carried zeros. Such a read writes the image back first.
//
// For wb_at_fence textures (small mirrored targets <= WB_SMALL and pitch-linear targets such as MKW's RGBA16F bone
// animation tables and water height maps), vk_texture_record_small_readbacks() piggybacks vkCmdCopyImageToBuffer onto
// the end of the rendering submission itself into a reusable host-cached staging buffer (e->rb_buf). When the CPU
// later calls nvnSyncWait(fence) -> vk_texture_write_back_small(fence), the copy has already completed with the fence,
// so write_back_from_rb() copies directly from e->rb_map into guest storage (~0.02 ms) with ZERO extra vkQueueSubmit
// or vkWaitForFences stalls (previously 14-38 ms every 59 frames in Free Roam).
static int wb_rb_eligible(const Tex *e, VkImageAspectFlags *aspect) {
    if (!e->pub.image || e->f.astc_bw || e->f.expand_rgb) return 0;
    return read_aspect(e, aspect);
}

static size_t wb_subresource_extent(const Tex *e, uint32_t lv, const Region *g, const NVNcopyRegion *r,
                                    uint32_t *out_w, uint32_t *out_h) {
    uint32_t w = (uint32_t)r->width, h = (uint32_t)r->height;
    if (g->bw > 1 || g->bh > 1) {
        uint32_t lw = e->pub.width >> lv, lh = e->pub.height >> lv;
        uint32_t rw = (uint32_t)(g->wb / (size_t)g->bpb) * (uint32_t)g->bw, rh = (uint32_t)g->hb * (uint32_t)g->bh;
        lw = lw ? lw : 1, lh = lh ? lh : 1;
        w = rw < lw ? rw : lw;
        h = rh < lh ? rh : lh;
    }
    *out_w = w, *out_h = h;
    return g->wb * g->hb * (size_t)g->nz;
}

static int owned_has(const Tex *target) {
    for (int i = 0; i < nowned; i++)
        if (owned[i] == target) return 1;
    return 0;
}

void vk_texture_record_small_readbacks(VkCommandBuffer cb, uint64_t fence) {
    if (!cb || !fence || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return;
    lock();
    int n = 0;
    for (int i = 0; i < nowned; i++) {
        Tex *e = owned[i];
        if (e->gpu_dirty && e->gpu_fence == fence && wb_at_fence(&e->t.d, e->t.L.size)) n++;
    }
    if (!n) { unlock(); return; }
    Tex *stk[32];
    Tex **cand = n <= 32 ? stk : malloc(sizeof *cand * (size_t)n);
    if (!cand) { unlock(); return; }
    n = 0;
    for (int i = 0; i < nowned; i++) {
        Tex *e = owned[i];
        if (e->gpu_dirty && e->gpu_fence == fence && wb_at_fence(&e->t.d, e->t.L.size)) cand[n++] = e;
    }
    uint64_t done = vk_sync_fence_done();
    int any = 0;
    for (int i = 0; i < n; i++) {
        Tex *e = cand[i];
        if (!owned_has(e) || !e->gpu_dirty || e->gpu_fence != fence) continue;
        VkImageAspectFlags aspect;
        if (!wb_rb_eligible(e, &aspect)) continue;
        const nvn_texdesc *d = &e->t.d;
        int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D;
        uint32_t levels = linear ? 1 : e->pub.levels, layers = linear || is3d ? 1 : e->pub.layers;
        uint32_t max_rg = levels * layers;
        if (!max_rg) continue;
        VkBufferImageCopy rg_stk[16];
        VkBufferImageCopy *rg = max_rg <= 16 ? rg_stk : malloc(sizeof *rg * (size_t)max_rg);
        if (!rg) continue;
        uint32_t nrg = 0;
        VkDeviceSize total = 0;
        for (uint32_t lv = 0; lv < levels; lv++)
            for (uint32_t ly = 0; ly < layers; ly++) {
                uint32_t nl = lv + e->pub.drop;
                view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)nl, .min_layer = (uint16_t)ly};
                NVNcopyRegion r = {.width = (int)mip(d->width, nl),
                                   .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, nl),
                                   .depth = is3d ? (int)mip(d->depth, nl) : 1};
                Region g;
                if (!region_of(&e->t, &v, &r, 0, 0, &g)) continue;
                uint32_t w, h;
                size_t bytes = wb_subresource_extent(e, lv, &g, &r, &w, &h);
                if (!bytes) continue;
                rg[nrg++] = (VkBufferImageCopy){
                    .bufferOffset = total,
                    .imageSubresource = {aspect, lv, is3d ? 0u : ly, 1u},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {w, h, (uint32_t)g.nz},
                };
                total += ((VkDeviceSize)bytes + 15ull) & ~15ull;
            }
        if (!nrg || !total) {
            if (rg != rg_stk) free(rg);
            continue;
        }
        // Reuse e->rb_buf if large enough and its previous fence has already completed on the GPU.
        if (!(e->rb_buf && e->rb_size >= (size_t)total && e->rb_fence <= done)) {
            VkBuffer nb = VK_NULL_HANDLE;
            VmaAllocation na = NULL;
            uint8_t *nm = vk_staging(total, &nb, &na);
            if (!owned_has(e) || !e->gpu_dirty || e->gpu_fence != fence) {
                vmaDestroyBuffer(vk_ctx()->vma, nb, na);
                if (rg != rg_stk) free(rg);
                continue;
            }
            if (e->rb_buf) {
                uint64_t rprev = vk_mem_defer_fence(0);
                vk_mem_defer_fence(rprev > e->rb_fence ? rprev : e->rb_fence);
                vk_defer_buffer(e->rb_buf, e->rb_alloc);
                vk_mem_defer_fence(rprev);
            }
            e->rb_buf = nb, e->rb_alloc = na, e->rb_map = nm, e->rb_size = (size_t)total;
        }
        if (!any) {
            barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            any = 1;
        }
        vkCmdCopyImageToBuffer(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, e->rb_buf, nrg, rg);
        e->rb_fence = fence;
        if (vk_guard_on()) vk_guard_note(&e->use);
        if (rg != rg_stk) free(rg);
    }
    if (any)
        barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_READ_BIT);
    if (cand != stk) free(cand);
    unlock();
}

static void write_back_from_rb(Tex *e) {
    vmaInvalidateAllocation(vk_ctx()->vma, e->rb_alloc, 0, VK_WHOLE_SIZE);
    const nvn_texdesc *d = &e->t.d;
    int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D;
    uint32_t levels = linear ? 1 : e->pub.levels, layers = linear || is3d ? 1 : e->pub.layers;
    VkDeviceSize off = 0;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) {
            uint32_t nl = lv + e->pub.drop;
            view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)nl, .min_layer = (uint16_t)ly};
            NVNcopyRegion r = {.width = (int)mip(d->width, nl),
                               .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, nl),
                               .depth = is3d ? (int)mip(d->depth, nl) : 1};
            Region g;
            if (!region_of(&e->t, &v, &r, 0, 0, &g)) continue;
            uint32_t w, h;
            size_t bytes = wb_subresource_extent(e, lv, &g, &r, &w, &h);
            if (!bytes) continue;
            storage_texels(&e->t, &g, &r, e->rb_map + off, 1);
            off += ((VkDeviceSize)bytes + 15ull) & ~15ull;
        }
    e->gpu_dirty = 0;
}

static int write_back(Tex *e) {
    if (e->rb_buf && e->rb_fence && e->rb_fence == e->gpu_fence && e->wr_fence <= e->rb_fence &&
        e->rb_fence <= vk_sync_fence_done()) {
        write_back_from_rb(e);
        return 1;   // zero-round-trip piggybacked async readback hit
    }
    const nvn_texdesc *d = &e->t.d;
    int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D;
    uint32_t levels = linear ? 1 : e->pub.levels, layers = linear || is3d ? 1 : e->pub.layers;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) {
            uint32_t nl = lv + e->pub.drop;   // the NVN level of image level lv
            view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)nl, .min_layer = (uint16_t)ly};
            NVNcopyRegion r = {.width = (int)mip(d->width, nl),
                               .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, nl),
                               .depth = is3d ? (int)mip(d->depth, nl) : 1};
            Region g;
            if (!region_of(&e->t, &v, &r, 0, 0, &g)) continue;
            uint8_t *buf = malloc(g.img * (size_t)g.nz);
            if (!buf) rt_fatal("vk: out of memory for a texture write-back");
            if (image_texels(e, &g, &r, buf, 0)) storage_texels(&e->t, &g, &r, buf, 1);
            free(buf);
        }
    e->gpu_dirty = 0;
    return 0;
}

// Mirrored textures overlapping [addr, addr+size) that the GPU wrote since their last write-back.
static int owned_dirty(uint64_t addr, uint64_t size, Tex **hit) {
    int n = 0;
    for (int i = owned_lower(addr > max_owned ? addr - max_owned : 0); i < nowned && owned[i]->pub.addr < addr + size; i++) {
        Tex *e = owned[i];
        if (__atomic_load_n(&e->gpu_dirty, __ATOMIC_RELAXED) && e->pub.addr + e->t.L.size > addr) {
            if (!hit) return 1;
            hit[n++] = e;
        }
    }
    return n;
}

// A storage image may be written by the shaders of the submission being recorded (texture lock held, vk_exec_bind.c
// tex_info). Its storage is not marked GPU-owned: only the write fence for ReadTexels.
void vk_texture_storage_bound_locked(const VkTexImage *img) {
    Tex *e = (Tex *)img;   // pub is the first member
    uint64_t f = vk_exec_recording_fence();
    if (f > e->wr_fence) e->wr_fence = f;
}

uint64_t vk_texture_last_write(const tex_t *t) {
    lock();
    Tex *e = entry_of(t);
    uint64_t f = e ? e->wr_fence : 0;
    unlock();
    return f;
}

size_t vk_texture_texel_span(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint64_t row, uint64_t img) {
    Region g;
    if (!region_of(t, v, r, row, img, &g)) return 0;
    return (size_t)(g.nz - 1) * g.img + (g.hb - 1) * g.row + g.wb;
}

int vk_texture_cpu_stale(uint64_t addr, uint64_t size) {
    if (!size || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return 0;
    plat_mutex_lock_shared(&owned_lock);
    int dirty = owned_dirty(addr, size, NULL);
    plat_mutex_unlock_shared(&owned_lock);
    return dirty;
}

// The newest submission recorded to write a GPU-written mirrored texture overlapping [addr, addr+size); 0: none.
uint64_t vk_texture_dirty_fence(uint64_t addr, uint64_t size) {
    if (!size || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return 0;
    lock();
    uint64_t f = 0;
    for (int i = owned_lower(addr > max_owned ? addr - max_owned : 0); i < nowned && owned[i]->pub.addr < addr + size; i++) {
        const Tex *e = owned[i];
        if (!e->gpu_dirty || e->pub.addr + e->t.L.size <= addr) continue;
        if (e->gpu_fence > f) f = e->gpu_fence;
        if (e->wr_fence > f) f = e->wr_fence;
    }
    unlock();
    return f;
}

// The image is the newest content only while nothing wrote the storage since the GPU render: TotK finalizes grass maps,
// reuses their storage for new data and memcpys that data on, and writing the old image back first handed the copy
// a stale map or stale resource bytes (wrong textures in the distance). Every hit is checked before any is written
// back, since a write-back is itself a CPU write to storage another hit may share; the hits then go back oldest render
// first, so where two descriptors share storage the newer render wins.
void vk_texture_write_back(uint64_t addr, uint64_t size) {
    lock();
    Tex **hit = malloc(sizeof *hit * (size_t)(nowned + 1));
    if (!hit) rt_fatal("vk: out of memory for a texture write-back");
    int n = owned_dirty(addr, size, hit), k = 0;   // owned[] cannot change while tex_lock is held
    for (int i = 0; i < n; i++) {
        if (rewritten_since_gpu(hit[i])) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    for (int i = 0; i < k; i++) write_back(hit[i]);
    for (int i = 0; i < k; i++) perf_count(PERF_CNT_WB);
    for (int i = k; i < n; i++) perf_count(PERF_CNT_WB_SKIP);
    free(hit);
    unlock();
}

// TotK's grass system renders a 128x128 RGBA8 map of cut and trampled grass into a CPU-cached pool every frame and its
// CPU code reads the pool bytes without nvnMemoryPoolInvalidateMappedRange (cut reactions: blades, insects, the cut
// itself). On the Switch the bytes are there once the frame's fence has passed. So when the
// CPU waits for a fence, mirrored targets up to WB_SMALL bytes rendered by work up to that fence go back to their
// storage, unless the CPU rewrote it since. Larger targets still go back on an invalidate, memcpy or ReadTexels.
// Pitch textures go back at the fence whatever their size (wb_at_fence). MKW fills, on the GPU, three pitch RGBA16F
// textures for each animation of its instanced characters (scale, rotation, translation: 8x1218 texels, 0x80 bytes a
// row, 152 KiB each) and its CPU code reads the pool bytes with plain loads, every frame, for each bone (1.8.0:
// main+0x42bea0). Left on the GPU, the storage stayed as the heap had it: zeros gave the bones scale 0 and stale bytes
// gave huge matrices, the giant triangles over Shy Guy Bazaar (#72; free roam there, the same drive: 17 of 600 frames
// wrong, then 0).
int vk_texture_small_dirty(void) { return __atomic_load_n(&small_pending, __ATOMIC_ACQUIRE); }

void vk_texture_write_back_small(uint64_t fence) {
    lock();
    __atomic_store_n(&small_pending, 0, __ATOMIC_RELAXED);
    plat_mutex_lock_shared(&owned_lock);
    int n = 0, later = 0;
    for (int i = 0; i < nowned; i++) n += owned[i]->gpu_dirty && wb_at_fence(&owned[i]->t.d, owned[i]->t.L.size);
    Tex **hit = n ? malloc(sizeof *hit * (size_t)n) : NULL;
    if (n && !hit) rt_fatal("vk: out of memory for a texture write-back");
    n = 0;
    for (int i = 0; i < nowned; i++) {
        Tex *e = owned[i];
        if (!e->gpu_dirty || !wb_at_fence(&e->t.d, e->t.L.size)) continue;
        if (e->gpu_fence > fence) later = 1;
        else hit[n++] = e;
    }
    plat_mutex_unlock_shared(&owned_lock);
    if (later) __atomic_store_n(&small_pending, 1, __ATOMIC_RELEASE);
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (rewritten_since_gpu(hit[i])) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    uint64_t t0 = k ? plat_now_ns() : 0;
    uint64_t n_async = 0, n_sync = 0;
    for (int i = 0; i < k; i++) {
        if (write_back(hit[i])) n_async++;
        else n_sync++;
    }
    if (k) {
        uint64_t dt = plat_now_ns() - t0;
        static uint64_t wb_calls, wb_async, wb_sync, wb_ns, wb_max_ns;
        wb_calls++;
        wb_async += n_async;
        wb_sync += n_sync;
        wb_ns += dt;
        if (dt > wb_max_ns) wb_max_ns = dt;
        if (wb_calls == 1 || wb_calls == 10 || wb_calls == 60 || wb_calls % 600 == 0 || (n_sync && wb_sync <= 8))
            rt_log("vk: wb_small: calls=%llu async=%llu sync=%llu avg=%.3f ms max=%.3f ms",
                   (unsigned long long)wb_calls, (unsigned long long)wb_async, (unsigned long long)wb_sync,
                   (double)wb_ns / (double)wb_calls / 1e6, (double)wb_max_ns / 1e6);
    }
    for (int i = 0; i < k; i++) perf_count(PERF_CNT_WB);
    for (int i = k; i < n; i++) perf_count(PERF_CNT_WB_SKIP);
    static volatile int32_t n_pitch;
    for (int i = 0; i < k; i++)
        if (hit[i]->t.L.size > WB_SMALL)
            log_limited(&n_pitch, "pitch texture %#llx %ux%u format %#x (%llu bytes) written back to its storage at fence %llu",
                        (unsigned long long)hit[i]->pub.addr, hit[i]->t.d.width, hit[i]->t.d.height, hit[i]->t.d.format,
                        (unsigned long long)hit[i]->t.L.size, (unsigned long long)fence);
    free(hit);
    unlock();
}

