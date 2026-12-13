// MKW_REPLAY_PAR (default 0; "ab": in the B blocks): one submission's replay recorded on several threads. The game
// sends a race frame as one NVN command buffer of 2,500-3,100 draws, and one thread records it in 16-23 ms
//. Here a light walk follows the replay state through the submission's ops
// without recording (0.5 ms a race frame, walk1) and cuts them into chunks of MKW_REPLAY_PAR_DRAWS draws and
// dispatches, keeping a copy of the state (VkExec) at each cut. The chunks are recorded at once, each on a thread with
// its copy into a command buffer of its own (vk_exec_chunk_begin starts it as a split does: nothing bound), the
// replay thread taking chunks too. The replay thread sends the chunks to the queue in order as they are ready
// (vk_sync_split_with; the part before them goes with the first ones), between the chunks it records and then while it
// waits: one send at the end left the GPU idle for the whole recording, while the serial replay sends a part every
// 64 draws (pab1/pab1i: recording 20.6 -> 12.7 ms a frame, the frame +5.5 ms).
// - Texture uploads were already per submission (one check per submission against its start's snapshot of written
//   pages, make_fresh_snap): all of them before the first chunk is what the serial replay does for its first part.
// - What a draw reads of earlier ops' effects stays in order: the replay state (the walk's copies), the inline uniform
//   updates (the walk lists them; vk_exec_draw_upd_seed), the GPU-written ranges (note_written, per command buffer).
// - Conditional rendering is a CPU-side decision at record time (vk_exec_xfer.c): the walk decides each condition in op
//   order, with the submission's own earlier reports as pending, and the chunks use its decisions (a race frame has one).
// - Kept serial: samples-passed counters (queries and their completion order; none in a race, walk1), and every
//   diagnosis that times ops or passes or dumps a frame.
// - The uniform snapshot drops (vk_usnap_drop, ~0.5 per submission, walk1) are made where a chunk records them: a later
//   chunk recorded first would bind the copy instead of the GPU's bytes (img-rev: whole frames black). Drops carry
//   their replay position (vk_usnap.c), and the join records again, in order, each chunk that bound a copy at a
//   position after a drop (fix_order). Dropping the recently written regions ahead instead made the draws before the
//   write read guest memory: black as well (img-rev2).
// MKW_REPLAY_WALK=1 (diagnosis): the walk alone, timed, without chunks.
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "platform/platform.h"

#define MAX_CHUNKS VK_SPLIT_EXTRA
#define MAX_THREADS 16
#define DIMG_MAX 128

typedef struct {
    int hi, depth;   // handle and OP_CALL depth
    const op_hdr *h;
    const op_hdr *ret[VK_EXEC_CALL_DEPTH];
} Pos;

typedef struct {
    Pos pos;              // first op
    VkExec *ex;           // replay state at that op (the chunk's own copy, changed by its recording)
    VkExec *ex0;          // the same, kept for a second recording
    uint64_t op0;         // ops of the submission before it (its replay positions follow, vk_exec_op_pos)
    int upd0, cond0;      // inline uniform updates and conditions of the submission before it
    int dimg0;            // depth images bound before it (P.dimg; -1: more than DIMG_MAX)
    VkCommandBuffer cb;
    uint64_t drops;       // uniform snapshot drops it made
    VkCompletionList done; // its completion callbacks, added in chunk order once every chunk is recorded
    VkExecFrame counters;  // its MKW_TRACE=gfx frame counters, summed into vk_exec_frame_all at the join
    VkUsnapLog ulog;       // the uniform snapshot regions it bound from the copy and those it dropped
} Chunk;

typedef struct { VkCommandBuffer cb; uint64_t fence; } CbSlot;
typedef struct {
    VkCommandPool pool;   // one per thread: a pool is used by one thread at a time
    CbSlot *slot;
    int nslot, cslot;
} ThreadCbs;

// A submission left serial: a samples-passed report, reset or a conditional render (ops that must stay in order), under
// two chunks, counting on at the start.
enum { WHY_REPORT, WHY_RESET, WHY_COND, WHY_QUEUE, WHY_FEW, WHY_BUSY, WHY_N };

static struct {
    int mode, walk_diag, threads, chunk_draws, first_draws, reverse, warm, depth_off;
    int auto_hot, auto_idle, workers_up;   // MKW_REPLAY_PAR=auto: armed after >=auto_hi-draw sub; lazy worker spawn
    int auto_hi, auto_lo;                  // draw thresholds for auto parallel replay (2200/1800 on >=8 threads, 4000/3300 below)
    int order[MAX_CHUNKS], norder;   // MKW_REPLAY_PAR_ORDER=a,b,c...: the first chunks taken in that order
    int cut, cut_op;                 // MKW_REPLAY_PAR_CUT, MKW_REPLAY_PAR_CUT_OP
    int oplog[2];                    // MKW_REPLAY_PAR_OPLOG
    uint64_t subs;
    // the plan of the submission being recorded
    Chunk ch[MAX_CHUNKS];
    VkExec *exbuf[MAX_CHUNKS], *exbuf0[MAX_CHUNKS];
    uint64_t plan_ops;
    int nch, plan_draws;
    const void **upd;
    int nupd, cupd;
    VkCondPlanned *cond;  // the conditions' decisions, in op order (vk_exec_cond_plan)
    int ncond, ccond;
    VkCondPlan cplan;
    VkExec end;
    VkImage dimg[DIMG_MAX];   // the depth images the walk bound, in order of first binding (vk_exec_chunk_begin)
    int ndimg, dimg_over;
    VkImage wdimg;            // the walk's current depth image
    uint32_t wdlayers;        // its layers
    VkImage dc_img;           // a layered depth image whose clears have begun and not reached every layer: no cut
    uint32_t dc_left;
    // the job
    const uint64_t *handles;
    int n;
    uint64_t fence;
    uint64_t next;        // the job's generation in the high half, the next chunk to take in the low one
    int ready[MAX_CHUNKS]; // chunk recorded (its thread is done with it)
    int sent;             // chunks sent to the queue, in order
    VkExec *ex;           // the replay thread's state: its command buffer takes the first send's part before the chunks
    uint32_t gen;
    PlatMutex lock;
    PlatCond work, finished;
    ThreadCbs tcb[MAX_THREADS + 1];   // 0: the replay thread
    // since the last perf line
    uint64_t t_job, first_ns;   // when the chunks were handed out; summed: until the first send (the GPU starts there)
    uint64_t n_par, n_serial[WHY_N], n_chunks, n_draws, walk_ns, rec_ns, max_rec_ns, drops_early, w_subs, w_frames0, n_cond, n_again;
    uint64_t n_inpass;    // chunks cut inside a pass (at twice their draws without a target change)
    int inpass;           // MKW_REPLAY_PAR_INPASS (default 1): those cuts made
} P;


static void dimg_note(VkImage img) {
    for (int i = 0; i < P.ndimg; i++)
        if (P.dimg[i] == img) return;
    if (P.ndimg == DIMG_MAX) P.dimg_over = 1;
    else P.dimg[P.ndimg++] = img;
}

static int is_draw(uint32_t op) {
    return op == OP_DRAW || op == OP_DRAW_IDX || op == OP_DRAW_IDX_IND || op == OP_DISPATCH || op == OP_DISPATCH_IND ||
           op == OP_DRAW_MESH;
}

static int is_gfx_draw(uint32_t op) {
    return op == OP_DRAW || op == OP_DRAW_IDX || op == OP_DRAW_IDX_IND || op == OP_DRAW_MESH;
}

static int closes_pass(uint32_t op) {
    switch (op) {
    case OP_CLEAR_COLOR: case OP_CLEAR_DS: case OP_BARRIER: case OP_DISPATCH: case OP_DISPATCH_IND:
    case OP_COPY_B2B: case OP_COPY_B2T: case OP_COPY_T2B: case OP_COPY_T2T: case OP_CLEAR_TEX: case OP_CLEAR_BUF:
    case OP_SIGNAL_EVENT: case OP_REPORT_COUNTER: case OP_RESET_COUNTER:
        return 1;
    default: return 0;
    }
}

// Moves p to the next op that is not BEGIN, END, JUMP or CALL; 0 past the submission's last op.
static int settle(Pos *p, const uint64_t *handles, int n) {
    for (;;) {
        const op_hdr *h = p->h;
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_)
            rt_fatal("vk: corrupt command record at %p: op %u size %u", (const void *)h, h->op, h->size);
        const p_jump *j = nvn_op_payload(h);
        switch (h->op) {
        case OP_BEGIN: p->h = nvn_op_next(h); break;
        case OP_JUMP: p->h = (const op_hdr *)(uintptr_t)j->target; break;
        case OP_CALL:
            if (p->depth >= VK_EXEC_CALL_DEPTH) rt_fatal("vk: command buffer calls nested deeper than %d", VK_EXEC_CALL_DEPTH);
            p->ret[p->depth++] = nvn_op_next(h);
            p->h = nvn_op_first(j->target);
            break;
        case OP_END:
            if (p->depth) { p->h = p->ret[--p->depth]; break; }
            if (++p->hi >= n) return 0;
            p->h = nvn_op_first(handles[p->hi]);
            break;
        default: return 1;
        }
    }
}

static void chunk_add(const Pos *p, const VkExec *st) {
    Chunk *c = &P.ch[P.nch];
    if (!P.exbuf[P.nch] && !(P.exbuf[P.nch] = malloc(sizeof(VkExec)))) rt_fatal("vk: out of memory (replay chunks)");
    if (!P.exbuf0[P.nch] && !(P.exbuf0[P.nch] = malloc(sizeof(VkExec)))) rt_fatal("vk: out of memory (replay chunks)");
    c->ex0 = P.exbuf0[P.nch], c->op0 = P.plan_ops;
    c->pos = *p, c->ex = P.exbuf[P.nch], c->upd0 = P.nupd, c->cond0 = P.ncond, c->cb = VK_NULL_HANDLE, c->drops = 0;
    c->dimg0 = P.dimg_over || (P.depth_off && P.nch) ? -1 : P.ndimg;
    c->done.n = 0, c->ulog.nhit = c->ulog.nhpos = 0;
    memset(&c->counters, 0, sizeof c->counters);
    *c->ex = *st;
    P.nch++;
}

// Draws of chunk k: the first ones grow from MKW_REPLAY_PAR_FIRST (64, doubling) up to C, so the GPU starts about as
// early as with the serial replay's 64-draw parts. With C draws from the first chunk the GPU waited for the whole
// first chunk, ~3-4 ms with every thread recording (pab2/pab2i: fence wait +3.5 ms, GPU busy +0.8).
static int chunk_size(int k, int C) {
    if (P.first_draws <= 0) return C;
    int s = P.first_draws << (k < 16 ? k : 16);
    return s < C ? s : C;
}

// The light walk: follows the replay state from ex0 through the submission into P.end without recording, cutting
// chunks of about chunk_size draws and dispatches (at most MAX_CHUNKS). 0 when an op that must stay in order shows up.
// A chunk is cut where the render target changes once it has its draws, as the serial replay splits only between
// passes (maybe_split): a cut inside a pass ends it and loads its targets again, with a full barrier between (pab3:
// GPU busy +2.7 ms a frame with 10 chunks); at twice its draws without a change, it is cut anyway. Not where only the
// layer of the depth image changes: the layered depth clears (vk_exec.c dc_layered, GPU -2.8 ms a frame, rt-z5) clear
// every layer of the shadow map at once only within the chunk that bound it first.
static int plan(const VkExec *ex0, const uint64_t *handles, int n, int C, int mv_plan) {
    VkExec *w = &P.end;
    *w = *ex0;
    P.nch = P.nupd = P.ncond = P.cplan.n = 0;
    P.plan_ops = 0;
    P.ndimg = P.dimg_over = 0, P.wdimg = P.dc_img = VK_NULL_HANDLE, P.wdlayers = P.dc_left = 0;
    struct { uint64_t id; VkExec st; VkImage wdimg; uint32_t wdlayers; } pqs[4];
    int npqs = 0;
    uint64_t pqs_cur = 0;
    int pass_open = 0;
    if (mv_plan) vk_mv_par_plan_begin(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1);
    Pos p = {0, 0, nvn_op_first(handles[0]), {0}};
    chunk_add(&p, w);
    int draws = 0, in_chunk = 0;
    while (settle(&p, handles, n)) {
        const op_hdr *h = p.h;
        const void *a = nvn_op_payload(h);
        Pos at = p;   // the op itself: a cut before it starts the next chunk there
        p.h = nvn_op_next(h);
        if (P.cut_op && P.plan_ops == (uint64_t)P.cut_op && P.nch < MAX_CHUNKS) {
            if (pass_open) { if (mv_plan) vk_mv_par_plan_pass_close(P.plan_ops + 1); pass_open = 0; }
            in_chunk = 0, chunk_add(&at, w);
        }
        if (P.oplog[1] && draws >= P.oplog[0] && draws <= P.oplog[1])
            rt_log("vk: par oplog: submission %llu after draw %d: op %llu %s", (unsigned long long)P.subs, draws,
                   (unsigned long long)P.plan_ops, nvn_op_name(h->op));
        if (pass_open && closes_pass(h->op)) {
            if (mv_plan) vk_mv_par_plan_pass_close(P.plan_ops + 1);
            pass_open = 0;
        }
        switch (h->op) {
        case OP_SET_RT:
            if (memcmp(&w->rt, a, sizeof w->rt)) {
                if (pass_open) { if (mv_plan) vk_mv_par_plan_pass_close(P.plan_ops + 1); pass_open = 0; }
                const p_set_rt *r = a;
                const VkTexImage *di = r->depth ? vk_texture_get(r->depth) : NULL;
                VkImage dimg = di ? di->image : VK_NULL_HANDLE;
                if (!P.cut && !P.cut_op && in_chunk >= chunk_size(P.nch - 1, C) && P.nch < MAX_CHUNKS &&
                    (P.depth_off || ((!dimg || dimg != P.wdimg) && !P.dc_img)))
                    in_chunk = 0, chunk_add(&at, w);
                P.wdimg = dimg, P.wdlayers = di ? di->layers : 0;
                if (dimg) dimg_note(dimg);
                w->rt = *(const p_set_rt *)a, w->rt_resolved = 0;
                // The targets' images, made now as the pass would make them (vk_texture_get): a chunk recorded before
                // the one rendering a target samples it, and a target the game registers anew each frame had no image
                // yet: the title's shadow map bound as a 32x32 stand-in, Mario lit wrong (dp01/dp10, MKW_DUMP).
                for (int i = 0; i < w->rt.n && i < 8; i++)
                    if (w->rt.color[i]) vk_texture_get(w->rt.color[i]);
            }
            break;
        case OP_CLEAR_DS:
            // The game clears its shadow map layer by layer, a pass between (e1: 2 of 3 layers still cleared one at a
            // time with cuts only kept off where the depth image stays): no cut until each layer had its clear.
            if (P.wdimg && P.wdlayers >= 2 && !P.depth_off) {
                if (P.dc_img != P.wdimg) P.dc_img = P.wdimg, P.dc_left = P.wdlayers;
                if (!--P.dc_left) P.dc_img = VK_NULL_HANDLE;
            }
            if (!vk_exec_state_op(w, h->op, a) && !vk_exec_bind_state(w, h->op, a)) vk_exec_xfer_state(w, h->op, a);
            break;
        case OP_REPORT_COUNTER:
            if (((const p_report_counter *)a)->type == NVN_COUNTER_TYPE_SAMPLES_PASSED) {
                if (mv_plan) vk_mv_par_plan_commit(0);
                return P.n_serial[WHY_REPORT]++, 0;
            }
            vk_exec_cond_plan(&P.cplan, h->op, a);
            break;
        case OP_QUEUE: {
            // Queue switch (vk_exec.c queue_switch): swap per-queue VkExec state and cut a chunk right after OP_QUEUE
            // so the preceding chunk ends with pass_end + full barrier before the next queue begins.
            uint64_t qid = ((const p_queue *)a)->id;
            if (qid == pqs_cur) break;
            if (pass_open) { if (mv_plan) vk_mv_par_plan_pass_close(P.plan_ops + 1); pass_open = 0; }
            int from = -1, to = -1;
            for (int i = 0; i < npqs; i++) {
                if (pqs[i].id == pqs_cur) from = i;
                if (pqs[i].id == qid) to = i;
            }
            if (pqs_cur && from < 0) {
                if (npqs >= 4) {
                    if (mv_plan) vk_mv_par_plan_commit(0);
                    return P.n_serial[WHY_QUEUE]++, 0;
                }
                from = npqs++, pqs[from].id = pqs_cur;
            }
            if (from >= 0) pqs[from].st = *w, pqs[from].wdimg = P.wdimg, pqs[from].wdlayers = P.wdlayers;
            int had_cur = pqs_cur != 0;
            pqs_cur = qid;
            if (to >= 0) {
                *w = pqs[to].st, w->rt_resolved = 0;
                P.wdimg = pqs[to].wdimg, P.wdlayers = pqs[to].wdlayers;
            }
            P.dc_img = VK_NULL_HANDLE, P.dc_left = 0;
            if (had_cur) {
                if (P.nch >= MAX_CHUNKS) {
                    if (mv_plan) vk_mv_par_plan_commit(0);
                    return P.n_serial[WHY_QUEUE]++, 0;
                }
                P.plan_ops++, in_chunk = 0, chunk_add(&p, w), P.plan_ops--;
            }
            break;
        }
        case OP_RESET_COUNTER:
            if (((const p_reset_counter *)a)->type == NVN_COUNTER_TYPE_SAMPLES_PASSED) {
                if (mv_plan) vk_mv_par_plan_commit(0);
                return P.n_serial[WHY_RESET]++, 0;
            }
            break;
        case OP_RENDER_COND: {
            if (P.ncond == P.ccond) {
                P.ccond = P.ccond ? P.ccond * 2 : 64;
                if (!(P.cond = realloc(P.cond, sizeof *P.cond * (size_t)P.ccond))) rt_fatal("vk: out of memory (replay chunks)");
            }
            int on = vk_exec_cond_plan(&P.cplan, h->op, a);
            P.cond[P.ncond++] = (VkCondPlanned){a, on};
            w->render_cond = *(const p_render_cond *)a, w->has_render_cond = 1, w->render_disabled = !on;
            P.n_cond++;
            break;
        }
        case OP_COPY_B2T:
            if (((const p_copy_b2t *)a)->tex) vk_texture_get(((const p_copy_b2t *)a)->tex);
            break;
        case OP_COPY_T2T: {
            const p_copy_t2t *ct = a;
            const VkTexImage *di = ct->dst ? vk_texture_get(ct->dst) : NULL;
            // astc_into_sparse() decodes ASTC source blocks straight from guest storage into the sparse BC7 array so
            // 8192x8192 source textures never allocate phantom 85 MiB Vulkan images or double-decode on the GPU.
            int skip_src = 0;
            if (ct->src && ct->src->mem && ct->dst && (ct->dst->d.flags & NVN_TEXTURE_FLAGS_SPARSE) &&
                ct->src->d.target != NVN_TEXTURE_TARGET_3D && di && vk_sparse_is(di->image) &&
                (di->format == VK_FORMAT_BC7_SRGB_BLOCK || di->format == VK_FORMAT_BC7_UNORM_BLOCK)) {
                TexVkFormat fs, fd;
                if (tex_vk_format(ct->src->d.format, &fs) && fs.astc_bw &&
                    tex_vk_format(ct->dst->d.format, &fd) && fd.astc_bw == fs.astc_bw && fd.astc_bh == fs.astc_bh)
                    skip_src = 1;
            }
            if (ct->src && !skip_src) vk_texture_get(ct->src);
            break;
        }
        case OP_CLEAR_TEX:
            if (((const p_clear_tex *)a)->tex) vk_texture_get(((const p_clear_tex *)a)->tex);
            break;
        case OP_UPDATE_UB:
            if (P.nupd == P.cupd) {
                P.cupd = P.cupd ? P.cupd * 2 : 1024;
                if (!(P.upd = realloc(P.upd, sizeof *P.upd * (size_t)P.cupd))) rt_fatal("vk: out of memory (replay chunks)");
            }
            P.upd[P.nupd++] = a;
            break;
        default:
            if (is_draw(h->op)) {
                if (is_gfx_draw(h->op) && !w->render_disabled) {
                    if (mv_plan) vk_mv_par_plan_draw(w, P.plan_ops + 1, !pass_open);
                    pass_open = 1;
                }
                draws++;
                if (P.cut_op ? 0 : P.cut ? draws == P.cut
                             : ++in_chunk >= 2 * chunk_size(P.nch - 1, C) && P.inpass && P.nch < MAX_CHUNKS && !P.dc_img) {
                    if (pass_open) { if (mv_plan) vk_mv_par_plan_pass_close(P.plan_ops + 1); pass_open = 0; }
                    P.plan_ops++, in_chunk = 0, chunk_add(&p, w), P.plan_ops--, P.n_inpass += !P.cut;
                }
            } else if (!vk_exec_state_op(w, h->op, a) && !vk_exec_bind_state(w, h->op, a)) {
                vk_exec_xfer_state(w, h->op, a);
            }
        }
        P.plan_ops++;
    }
    if (pass_open && mv_plan) vk_mv_par_plan_pass_close(P.plan_ops + 1);
    P.plan_draws = draws;
    return 1;
}

// A begun command buffer of thread t's pool for the submission of value fence.
static VkCommandBuffer chunk_cb(int t, uint64_t fence) {
    VkCtx *c = vk_ctx();
    ThreadCbs *tc = &P.tcb[t];
    if (!tc->pool) {
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                      .queueFamilyIndex = c->gfx_family};
        if (vkCreateCommandPool(c->device, &pi, NULL, &tc->pool) != VK_SUCCESS) rt_fatal("vk: replay chunk command pool");
    }
    uint64_t gpu = 0;
    vkGetSemaphoreCounterValue(c->device, c->timeline, &gpu);
    CbSlot *s = NULL;
    for (int i = 0; i < tc->nslot && !s; i++)
        if (tc->slot[i].fence <= gpu) s = &tc->slot[i];
    if (!s) {
        if (tc->nslot == tc->cslot) {
            tc->cslot = tc->cslot ? tc->cslot * 2 : 16;
            if (!(tc->slot = realloc(tc->slot, sizeof *tc->slot * (size_t)tc->cslot))) rt_fatal("vk: out of memory (replay chunks)");
        }
        s = &tc->slot[tc->nslot++];
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = tc->pool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        if (vkAllocateCommandBuffers(c->device, &ai, &s->cb) != VK_SUCCESS) rt_fatal("vk: replay chunk command buffer");
    }
    s->fence = fence;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(s->cb, &bi);
    if (vk_guard_on()) vk_guard_cb_begin(s->cb);
    return s->cb;
}

static void chunk_record(int k, int t, int again) {
    Chunk *c = &P.ch[k];
    VkExec *ex = c->ex;
    if (again) *ex = *c->ex0, memset(&c->counters, 0, sizeof c->counters);   // the first recording is not submitted
    else *c->ex0 = *ex;
    ex->cb = c->cb = chunk_cb(t, P.fence);
    ex->fence = P.fence;
    vk_mem_recording(P.fence);
    vk_completion_defer(&c->done);
    vk_exec_frame_cur = &c->counters;
    c->ulog.nhit = c->ulog.nhpos = 0;
    vk_usnap_log(&c->ulog);
    vk_exec_xfer_again(again);
    vk_exec_chunk_begin(ex, P.dimg, c->dimg0);
    vk_exec_op_pos_set(c->op0);
    vk_exec_draw_upd_seed(ex, P.upd, c->upd0);
    vk_exec_cond_use(P.cond + c->cond0, P.ncond - c->cond0);
    uint64_t d0 = vk_usnap_thread_drops();
    uint64_t ops = k == P.nch - 1 ? UINT64_MAX : P.ch[k + 1].op0 - c->op0;   // up to the next chunk's first op
    Pos p = c->pos;
    while (ops-- && settle(&p, P.handles, P.n)) {
        const op_hdr *h = p.h;
        p.h = nvn_op_next(h);
        if (h->op == OP_QUEUE) {
            vk_exec_op_pos_set(vk_exec_op_pos() + 1);   // queue state switched by plan() at the chunk cut
            continue;
        }
        vk_exec_op(ex, h);
    }
    vk_exec_chunk_end(ex);
    // Ended here, on the thread whose pool it comes from: the replay thread that submits it must not touch it, as this
    // thread may then be recording its next chunk from the same pool (vk_sync_split_with).
    vkEndCommandBuffer(c->cb);
    vk_exec_cond_use(NULL, 0);
    vk_completion_defer(NULL);
    vk_exec_frame_cur = &vk_exec_frame_all;
    vk_usnap_log(NULL);
    vk_exec_xfer_again(0);
    vk_mem_recording(t == 0 ? P.fence : 0);   // the replay thread goes on recording the submission
    c->drops = vk_usnap_thread_drops() - d0;
}

static void send_ready(int wait);

// A thread late from the previous job takes nothing of the next one: its generation no longer matches.
static void take_chunks(int t, uint32_t gen) {
    for (;;) {
        uint64_t v = __atomic_fetch_add(&P.next, 1, __ATOMIC_ACQ_REL);
        int k = (int)(uint32_t)v;
        if ((uint32_t)(v >> 32) != gen || k >= P.nch) return;
        k = P.reverse ? P.nch - 1 - k : k < P.norder && P.order[k] < P.nch ? P.order[k] : k;
        chunk_record(k, t, 0);
        plat_mutex_lock(&P.lock);   // the replay thread may wait for this chunk to send it (send_ready)
        __atomic_store_n(&P.ready[k], 1, __ATOMIC_RELEASE);
        plat_cond_broadcast(&P.finished);
        plat_mutex_unlock(&P.lock);
        if (!t) send_ready(0);
    }
}

static void worker_main(void *arg) {
    int t = (int)(intptr_t)arg;
    uint32_t seen = 0;
    for (;;) {
        plat_mutex_lock(&P.lock);
        while (P.gen == seen) plat_cond_wait(&P.work, &P.lock);
        seen = P.gen;
        plat_mutex_unlock(&P.lock);
        take_chunks(t, seen);
    }
}

static void setup(void) {
    const char *m = cfg_get("MKW_REPLAY_PAR");
    if (!m || !*m || !strcmp(m, "auto")) {
        // Default "auto": stays 100% serial for 1P/menus (<4200 draws) and automatically parallelizes heavy
        // split-screen submissions (>=4200 draws) on 4+ core CPUs without mid-pass cuts (inpass=0).
        const char *ru = cfg_get("MKW_REUSE");
        P.mode = (ru && *ru && strcmp(ru, "0")) ? 0 : 3;
    } else {
        P.mode = rt_knob("REPLAY_PAR", "0");
    }
    const char *e = cfg_get("MKW_REPLAY_WALK");
    P.walk_diag = e && atoi(e) > 0;
    e = cfg_get("MKW_REPLAY_PAR_DRAWS");
    P.chunk_draws = e && atoi(e) > 0 ? atoi(e) : 384;
    // MKW_REPLAY_PAR_WARM (120): submissions replayed serially first, so the lazily set up switches and caches settle.
    // mkw --replay sets 0: a capture holds 12-16 submissions, and with 120 none was ever recorded in chunks.
    e = cfg_get("MKW_REPLAY_PAR_WARM");
    P.warm = e ? atoi(e) : 120;
    e = cfg_get("MKW_REPLAY_PAR_FIRST");   // the first chunk's draws, doubling up to MKW_REPLAY_PAR_DRAWS; 0: all equal
    P.first_draws = e ? atoi(e) : 64;
    // MKW_REPLAY_PAR_INPASS: 0 in auto mode (avoids mid-pass store/load doubling GPU time in 4P split-screen),
    // 1 by default when explicitly forced via MKW_REPLAY_PAR=1|ab.
    P.inpass = rt_knob("REPLAY_PAR_INPASS", P.mode == 3 ? "0" : "1") != 0;
    e = cfg_get("MKW_REPLAY_PAR_THREADS");   // threads besides the replay thread
    uint32_t cpus = plat_cpu_count();
    if (e) P.threads = atoi(e);
    else if (P.mode == 3) P.threads = cpus >= 10 ? 5 : cpus >= 6 ? 3 : cpus >= 4 ? 2 : 0;
    else P.threads = cpus >= 8 ? 3 : cpus >= 4 ? 2 : 1;
    P.auto_hi = cpus >= 8 ? 2200 : 4000;
    P.auto_lo = cpus >= 8 ? 1800 : 3300;
    e = cfg_get("MKW_REPLAY_PAR_AUTO_DRAWS");
    if (e && atoi(e) > 0) P.auto_hi = atoi(e), P.auto_lo = P.auto_hi * 4 / 5;
    if (P.mode == 3 && !e && P.threads == 0) P.mode = 0;   // <4 logical cores: stay serial
    if (P.threads < 0) P.threads = 0;   // 0: the chunks in order on the replay thread (a check of the chunking alone)
    // MKW_REPLAY_PAR_DEPTH=0 (a measurement): as before 07/11/2026, chunks after the first clear depth layer by layer
    // and are cut between the layers of one depth image.
    e = cfg_get("MKW_REPLAY_PAR_DEPTH");
    P.depth_off = e && !atoi(e);
    // MKW_REPLAY_PAR_ORDER=reverse (diagnosis): chunks taken last first; with no threads, out of order without any
    // concurrency: whether a fault comes from the order chunks are recorded in or from threads racing.
    e = cfg_get("MKW_REPLAY_PAR_ORDER");
    P.reverse = e && !strcmp(e, "reverse");
    // MKW_REPLAY_PAR_CUT=X (diagnosis): two chunks, cut after the submission's X-th draw. With ORDER=1,0 and no threads
    // a fault from the recording order shows for X between the op that changes some state and the one reading it:
    // two searches over X find both.
    // MKW_REPLAY_PAR_OPLOG=from,to (diagnosis): the walk logs every op after draw `from` up to draw `to`.
    e = cfg_get("MKW_REPLAY_PAR_OPLOG");
    if (e) P.oplog[0] = atoi(e), P.oplog[1] = strchr(e, ',') ? atoi(strchr(e, ',') + 1) : P.oplog[0];
    e = cfg_get("MKW_REPLAY_PAR_CUT");
    P.cut = e ? atoi(e) : 0;
    // MKW_REPLAY_PAR_CUT_OP=X (diagnosis): as CUT, cut before the submission's X-th op (OPLOG numbers them): the op that
    // changes some state and the one that reads it, not just their draws.
    e = cfg_get("MKW_REPLAY_PAR_CUT_OP");
    P.cut_op = e ? atoi(e) : 0;
    e = cfg_get("MKW_REPLAY_PAR_ORDER");
    // MKW_REPLAY_PAR_ORDER=1,0,2 (diagnosis): the first chunks of each submission taken in that order, the rest in
    // order; with no threads it tells which pair of chunks a fault from the recording order lies in.
    for (const char *s = e; s && !P.reverse && *s && P.norder < MAX_CHUNKS; s += strcspn(s, ","), s += *s == ',')
        P.order[P.norder++] = atoi(s);
    if (P.threads > MAX_THREADS) P.threads = MAX_THREADS;
    if (P.walk_diag) rt_log("vk: light walk of each submission before its replay (MKW_REPLAY_WALK, a measurement)");
    if (!P.mode) return;
    plat_cond_init(&P.work), plat_cond_init(&P.finished);
    if (P.mode != 3) {
        for (int t = 1; t <= P.threads; t++)
            if (!plat_thread_spawn(worker_main, (void *)(intptr_t)t, "vk chunks", 0))
                rt_fatal("vk: cannot start a replay chunk thread");
        P.workers_up = 1;
        rt_log("vk: replay in chunks of %d draws on %d threads besides the replay thread%s (MKW_REPLAY_PAR)", P.chunk_draws,
               P.threads, P.mode == 2 ? ", in the B blocks" : "");
    }
}

// A chunk that bound a uniform snapshot copy at a position after a GPU write into that region (made by an earlier
// chunk that recorded later) has to bind guest memory there: the chunk records again, now that every drop position
// is known. Its first command buffer is ended and left unsubmitted; its callbacks stay queued (they free what it used).
static int wrong_hits(const Chunk *c) {
    for (int i = 0; i < c->ulog.nhit; i++)
        if (vk_usnap_drop_at(c->ulog.hit[i]) <= (uint64_t)(uint32_t)c->ulog.hpos[i]) return 1;
    return 0;
}

// Chunks from the next unsent one while they are ready, then sent together; wait: until every chunk is sent. A chunk's
// wrong_hits is known once the chunks up to it are recorded: a drop is kept at its lowest position (vk_usnap_drop),
// and later chunks only drop at positions after its own.
static void send_ready(int wait) {
    while (P.sent < P.nch) {
        int from = P.sent;
        for (int k = from; k < P.nch; k++) {
            if (!__atomic_load_n(&P.ready[k], __ATOMIC_ACQUIRE)) {
                if (!wait || k > from) break;
                plat_mutex_lock(&P.lock);
                while (!__atomic_load_n(&P.ready[k], __ATOMIC_ACQUIRE)) plat_cond_wait(&P.finished, &P.lock);
                plat_mutex_unlock(&P.lock);
            }
            Chunk *c = &P.ch[k];
            // the first recording was ended by its thread (chunk_record); the second is on this thread's pool
            if (vk_usnap_regions() && wrong_hits(c)) chunk_record(k, 0, 1), P.n_again++;
            vk_exec_frame_add(&c->counters);
            for (int i = 0; i < c->done.n; i++) vk_completion_add(c->done.e[i].fence, c->done.e[i].fn, c->done.e[i].arg);
            if (c->drops && k < P.nch - 1) P.drops_early += c->drops;
            P.sent = k + 1;
        }
        if (P.sent == from) return;
        VkCommandBuffer cbs[MAX_CHUNKS];
        for (int k = from; k < P.sent; k++) cbs[k - from] = P.ch[k].cb;
        if (!from) {
            if (P.ex->nfbl) vk_exec_barrier(P.ex);
            else vk_exec_pass_end(P.ex);
            P.first_ns += kern_now_ns() - P.t_job;
        }
        P.ex->cb = vk_sync_split_with(cbs, P.sent - from);
        if (!wait) return;
    }
}

void vk_exec_par_note_draws(uint64_t draws) {
    if (P.mode != 3) return;
    if (draws >= (uint64_t)P.auto_hi || (P.auto_hot > 0 && draws >= (uint64_t)P.auto_lo)) {
        P.auto_hot = 60, P.auto_idle = 0;
    } else if (P.auto_hot > 0) {
        if (draws >= 500) P.auto_hot--;
        else if (++P.auto_idle >= 240) P.auto_hot = 0, P.auto_idle = 0;
    }
}

int vk_exec_par(VkExec *ex, const uint64_t *handles, int n, int diag) {
    if (!P.subs++) setup();
    if (P.walk_diag && !P.mode) {   // the walk alone
        uint64_t t0 = kern_now_ns();
        plan(ex, handles, n, 256, 0);
        P.n_draws += (uint64_t)P.plan_draws;
        uint64_t d = kern_now_ns() - t0;
        P.walk_ns += d, P.w_subs++;
        if (d > P.max_rec_ns) P.max_rec_ns = d;
        return 0;
    }
    // A frame dump (MKW_DUMP) records its copies into the command buffer being recorded: with chunk threads that is
    // several at once, so it stays serial; with none (MKW_REPLAY_PAR_THREADS=0) the chunks may be dumped, in their order
    // (diag, which a dump also sets, still keeps them serial: the next step for the title's order fault).
    if (!P.mode || (P.mode != 3 && !RT_KNOB_ON(P.mode)) || (P.mode == 3 && P.auto_hot <= 0) || diag ||
        (vk_dump_armed && P.threads) || P.subs <= (uint64_t)P.warm)
        return 0;
    if (vk_exec_oq_busy()) return P.n_serial[WHY_BUSY]++, 0;
    int mv_plan = vk_mv_armed > 0;
    uint64_t t0 = kern_now_ns();
    if (!plan(ex, handles, n, P.chunk_draws, mv_plan)) return 0;
    if (P.mode == 3) {
        if (P.plan_draws >= P.auto_lo) P.auto_hot = 60, P.auto_idle = 0;
        else {
            if (mv_plan) vk_mv_par_plan_commit(0);
            if (P.plan_draws >= 500 && P.auto_hot > 0) P.auto_hot--;
            else if (P.plan_draws < 500 && ++P.auto_idle >= 240) P.auto_hot = 0, P.auto_idle = 0;
            return P.n_serial[WHY_FEW]++, 0;
        }
    }
    if (P.nch < 2) {
        if (mv_plan) vk_mv_par_plan_commit(0);
        return P.n_serial[WHY_FEW]++, 0;
    }
    if (mv_plan) vk_mv_par_plan_commit(1);
    if (!P.workers_up) {
        for (int t = 1; t <= P.threads; t++)
            if (!plat_thread_spawn(worker_main, (void *)(intptr_t)t, "vk chunks", 0))
                rt_fatal("vk: cannot start a replay chunk thread");
        P.workers_up = 1;
        rt_log("vk: replay in chunks of %d draws on %d threads besides the replay thread, auto (>= %d draws, MKW_REPLAY_PAR)",
               P.chunk_draws, P.threads, P.auto_hi);
    }
    uint64_t t1 = kern_now_ns();
    P.handles = handles, P.n = n, P.fence = ex->fence, P.ex = ex, P.sent = 0, P.t_job = t1;
    vk_exec_written_share(ex);   // before the head: the chunk threads and this one note at the same fence
    for (int k = 0; k < P.nch; k++) __atomic_store_n(&P.ready[k], 0, __ATOMIC_RELEASE);
    plat_mutex_lock(&P.lock);
    uint32_t gen = ++P.gen;
    __atomic_store_n(&P.next, (uint64_t)gen << 32, __ATOMIC_RELEASE);
    plat_cond_broadcast(&P.work);
    plat_mutex_unlock(&P.lock);
    take_chunks(0, gen);
    send_ready(1);
    if (mv_plan) vk_mv_par_end();
    uint64_t t2 = kern_now_ns();
    // The rest of the submission continues from the state after its last op, in the command buffer of the last send.
    VkExec keep = *ex;
    *ex = P.end;
    ex->cb = keep.cb, ex->fence = keep.fence, ex->recorded = keep.recorded;
    ex->views = keep.views, ex->nviews = keep.nviews, ex->cap_views = keep.cap_views;
    ex->in_pass = 0, ex->rt_resolved = 0, ex->dirty = VK_EXEC_DIRTY_ALL, ex->barrier_at = ex->last_dispatch = ex->clear_run_at = -1;
    ex->nfbl = 0, ex->fbl_mask = 0, ex->fb_dirty = 0, ex->fb_fs = NULL;
    vk_exec_draw_new_cb();
    P.n_par++, P.n_chunks += (uint64_t)P.nch, P.n_draws += (uint64_t)P.plan_draws, P.walk_ns += t1 - t0, P.rec_ns += t2 - t1;
    if (t2 - t1 > P.max_rec_ns) P.max_rec_ns = t2 - t1;
    return 1;
}

void vk_exec_par_log(void) {
    uint64_t frames = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), nf = frames - P.w_frames0;
    if (!nf && P.n_par) nf = 1;   // mkw --replay's closing line: its presents may not count as frames
    P.w_frames0 = frames;
    if (P.walk_diag && !P.mode && P.w_subs && nf)
        rt_log("perf: light walk %.3f ms per frame (%llu frames, %llu submissions, max %.3f ms each; %.0f draws per frame)",
               (double)P.walk_ns / 1e6 / (double)nf, (unsigned long long)nf, (unsigned long long)P.w_subs,
               (double)P.max_rec_ns / 1e6, (double)P.n_draws / (double)nf);
    else if (P.mode && nf)
        rt_log("perf: replay in chunks: %llu submissions (%.1f chunks, %.0f draws each), serial %llu (in-order op) %llu "
               "(under 2 chunks) %llu (counting on); in-order ops: report %llu reset %llu cond %llu queues %llu; per frame walk %.3f ms, chunks %.3f ms (max %.3f a submission); "
               "first send %.2f ms after the chunks start (a submission); "
               "uniform snapshot drops before the last chunk %llu, chunks recorded again for them %llu; conditions decided by the walk %llu; "
               "cuts inside a pass %.1f a submission (MKW_REPLAY_PAR_INPASS)", (unsigned long long)P.n_par,
               P.n_par ? (double)P.n_chunks / (double)P.n_par : 0, P.n_par ? (double)P.n_draws / (double)P.n_par : 0,
               (unsigned long long)(P.n_serial[WHY_REPORT] + P.n_serial[WHY_RESET] + P.n_serial[WHY_COND] +
                                    P.n_serial[WHY_QUEUE]),
               (unsigned long long)P.n_serial[WHY_FEW], (unsigned long long)P.n_serial[WHY_BUSY],
               (unsigned long long)P.n_serial[WHY_REPORT], (unsigned long long)P.n_serial[WHY_RESET],
               (unsigned long long)P.n_serial[WHY_COND], (unsigned long long)P.n_serial[WHY_QUEUE], (double)P.walk_ns / 1e6 / (double)nf,
               (double)P.rec_ns / 1e6 / (double)nf, (double)P.max_rec_ns / 1e6,
               P.n_par ? (double)P.first_ns / 1e6 / (double)P.n_par : 0, (unsigned long long)P.drops_early, (unsigned long long)P.n_again,
               (unsigned long long)P.n_cond, P.n_par ? (double)P.n_inpass / (double)P.n_par : 0);
    P.walk_ns = P.rec_ns = P.max_rec_ns = P.first_ns = P.n_par = P.n_chunks = P.n_draws = P.drops_early = P.w_subs = P.n_cond = P.n_again = 0;
    P.n_inpass = 0;
    memset(P.n_serial, 0, sizeof P.n_serial);
}
