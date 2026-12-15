// The pipeline-key file and the boot prewarm, split from vk_pipeline.c (see vk_pipe_internal.h).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "solid_spv.h"
#include "vk_spirv_patch.h"
#include "gfx.h"
#include "host.h"
#include "nvn_hmap.h"
#include "platform/platform.h"
#include "tex.h"
#include "vk_pipe_internal.h"

// ---- pipeline keys (pipeline-keys.bin next to the pipeline cache)
// Every graphics pipeline built in a game run appends a KeyRec: the VkPipeState it was built from with the shader
// pointers zeroed and the shaders named by their program keys instead (gfx_shader_input_id), so the record rebuilds the
// pipeline without guest memory. At the next boot vk_pipeline_prewarm (rt_boot, before the guest runs;
// MKW_PIPE_PREBUILD=0 skips it) loads each record's shaders (gfx_shader_prewarm; a record whose shader is missing is
// dropped; an integer-input vertex shader is made again from the record's attribute formats), enters each Pipe as building under the key a draw would compute, queues it to the low queue and builds the queue on
// every core. Records are deduplicated by a hash of their bytes; they are collected under P.lock by the worker that
// built the pipeline and appended by the present thread (vk_pipeline_autosave) or at exit (vk_pipeline_save). A file
// with another magic, version or record size is ignored and rewritten. Bump KEYS_VERSION when VkPipeState or the
// record changes meaning without changing size.
#define KEYS_VERSION 5                 // 3: shaders named by input id (gfx_shader.c); 4: prepared shaders by program key; 5: VkPipeState.mesh
#define XKEYS_VERSION 2                // companion file pipeline-extra-keys.bin (2: persist NVN2 compute cs_table[5])
KeyFile K = {.io = PLAT_MUTEX_INIT};

typedef struct {
    char path[PLAT_PATH_MAX * 2];
    int header_ok;
    uint64_t *seen;
    uint32_t seen_cap, seen_n;
    XKeyRec *pend;
    uint32_t pend_n, pend_cap;
    uint8_t *file;
    size_t file_n;
    PlatMutex io;
} XKeyFile;
static XKeyFile XK = {.io = PLAT_MUTEX_INIT};
volatile uint32_t xkeys_pend_n;

static uint64_t xrec_hash(const XKeyRec *r) {
    uint64_t h = pipe_fnv(FNV0, r, sizeof *r);
    return h ? h : 1;
}

static int xseen_add(uint64_t h) {
    if ((XK.seen_n + 1) * 2 > XK.seen_cap) {
        uint32_t cap = XK.seen_cap ? XK.seen_cap * 2 : 1024;
        uint64_t *t = calloc(cap, sizeof *t);
        if (!t) return 1;
        for (uint32_t i = 0; i < XK.seen_cap; i++) {
            if (!XK.seen[i]) continue;
            uint32_t j = (uint32_t)XK.seen[i] & (cap - 1);
            while (t[j]) j = (j + 1) & (cap - 1);
            t[j] = XK.seen[i];
        }
        free(XK.seen);
        XK.seen = t, XK.seen_cap = cap;
    }
    uint32_t j = (uint32_t)h & (XK.seen_cap - 1);
    while (XK.seen[j]) {
        if (XK.seen[j] == h) return 0;
        j = (j + 1) & (XK.seen_cap - 1);
    }
    XK.seen[j] = h;
    XK.seen_n++;
    return 1;
}

// Caller holds P.lock.
static void xkeys_push(const XKeyRec *r) {
    if (!xseen_add(xrec_hash(r))) return;
    if (XK.pend_n == XK.pend_cap) {
        uint32_t cap = XK.pend_cap ? XK.pend_cap * 2 : 64;
        XKeyRec *t = realloc(XK.pend, cap * sizeof *t);
        if (!t) return;
        XK.pend = t, XK.pend_cap = cap;
    }
    XK.pend[XK.pend_n++] = *r;
    __atomic_store_n(&xkeys_pend_n, XK.pend_n, __ATOMIC_RELEASE);
}

// Caller holds P.lock.
static void xkeys_note_mesh(const VkPipeState *s) {
    if (!A.on || !XK.path[0] || !s->vs) return;
    if (gfx_shader_variant_of(s->vs) || (s->mesh && gfx_shader_variant_of(s->mesh)) ||
        (s->fs && gfx_shader_variant_of(s->fs)))
        return;
    XKeyRec r;
    memset(&r, 0, sizeof r);
    r.kind = XKEY_MESH;
    memcpy(r.s0, gfx_shader_input_id(s->vs), 32);
    if (s->mesh) memcpy(r.s1, gfx_shader_input_id(s->mesh), 32), r.flags |= XKEY_FLAG_HAS_MESH;
    if (s->fs) memcpy(r.s2, gfx_shader_input_id(s->fs), 32), r.flags |= XKEY_FLAG_HAS_FS;
    r.s = *s;
    r.s.vs = r.s.fs = r.s.mesh = NULL;
    r.s.prim_restart = 0;
    xkeys_push(&r);
}

// Caller holds P.lock.
static void xkeys_note_compute(const GfxShader *cs, uint32_t first) {
    if (!A.on || !XK.path[0] || !cs) return;
    if (gfx_shader_variant_of(cs)) return;
    // Skip integer-image variants (key != iid); base compute and cs_of_mesh shaders have key == iid.
    if (memcmp(gfx_shader_key(cs), gfx_shader_input_id(cs), 32) != 0) return;
    const uint8_t *ct = gfx_shader_cs_table(cs);
    int cs_of_mesh = gfx_shader_cs_of_mesh(cs);
    // NVN2 compute shaders require their 5-byte c0 resource table to reflect resource slots identically at boot.
    if (!cs_of_mesh && !ct) return;
    XKeyRec r;
    memset(&r, 0, sizeof r);
    r.kind = XKEY_COMPUTE;
    r.flags = (first & 0xffu) | (cs_of_mesh ? XKEY_FLAG_CS_OF_MESH : 0u) | (ct ? XKEY_FLAG_CS_TABLE : 0u);
    memcpy(r.s0, gfx_shader_input_id(cs), 32);
    if (ct) memcpy(r.s1, ct, 5);
    xkeys_push(&r);
}

static void xkeys_flush(void) {
    if (!XK.path[0]) return;
    plat_mutex_lock(&XK.io);
    plat_mutex_lock(&P.lock);
    XKeyRec *r = XK.pend;
    uint32_t n = XK.pend_n;
    XK.pend = NULL, XK.pend_n = XK.pend_cap = 0;
    __atomic_store_n(&xkeys_pend_n, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&P.lock);
    if (n) {
        FILE *f = fopen(XK.path, XK.header_ok ? "ab" : "wb");
        int ok = f != NULL;
        if (ok && !XK.header_ok) {
            KeysHeader h = {{'M', 'K', 'W', '_', 'X', 'K', 'E', 'Y'}, XKEYS_VERSION, sizeof(XKeyRec)};
            ok = fwrite(&h, sizeof h, 1, f) == 1;
        }
        if (ok) ok = fwrite(r, sizeof *r, n, f) == n;
        if (ok) ok = plat_file_sync(f);
        if (f) ok = !fclose(f) && ok;
        if (ok) XK.header_ok = 1;
        else rt_log("vk_pipeline: cannot write %s", XK.path);
    }
    free(r);
    plat_mutex_unlock(&XK.io);
}

static void xkeys_open(void) {
    if (!A.on || !P.cache_path[0]) return;
    snprintf(XK.path, sizeof XK.path, "%s", P.cache_path);
    char *slash = strrchr(XK.path, '\\'), *fslash = strrchr(XK.path, '/');
    if (fslash > slash) slash = fslash;
    snprintf(slash ? slash + 1 : XK.path, sizeof XK.path - (size_t)(slash ? slash + 1 - XK.path : 0),
             "pipeline-extra-keys.bin");
    FILE *f = fopen(XK.path, "rb");
    if (!f) return;
    KeysHeader h;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len >= (long)sizeof h && fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "MKW_XKEY", 8) &&
        h.version == XKEYS_VERSION && h.rec_size == sizeof(XKeyRec)) {
        XK.header_ok = 1;
        size_t n = ((size_t)len - sizeof h) / sizeof(XKeyRec);
        if (n && (XK.file = malloc(n * sizeof(XKeyRec))) && fread(XK.file, sizeof(XKeyRec), n, f) == n) XK.file_n = n;
        else free(XK.file), XK.file = NULL;
        for (size_t i = 0; i < XK.file_n; i++) xseen_add(xrec_hash((const XKeyRec *)XK.file + i));
        if (len != (long)(sizeof h + n * sizeof(XKeyRec))) XK.header_ok = 0;
    } else {
        rt_log("vk_pipeline: %s has another format or version; it is rewritten", XK.path);
    }
    fclose(f);
    if (!XK.header_ok && XK.file_n) {
        XKeyRec *t = malloc(XK.file_n * sizeof *t);
        if (t) {
            memcpy(t, XK.file, XK.file_n * sizeof *t);
            XK.pend = t, XK.pend_n = XK.pend_cap = (uint32_t)XK.file_n;
            __atomic_store_n(&xkeys_pend_n, XK.pend_n, __ATOMIC_RELEASE);
        }
    }
}

static uint64_t rec_hash(const KeyRec *r) {
    uint64_t h = pipe_fnv(FNV0, r, sizeof *r);
    return h ? h : 1;
}

// 1 if h was new. Caller holds P.lock.
static int seen_add(uint64_t h) {
    if ((K.seen_n + 1) * 2 > K.seen_cap) {
        uint32_t cap = K.seen_cap ? K.seen_cap * 2 : 4096;
        uint64_t *t = calloc(cap, sizeof *t);
        if (!t) return 1;
        for (uint32_t i = 0; i < K.seen_cap; i++) {
            if (!K.seen[i]) continue;
            uint32_t j = (uint32_t)K.seen[i] & (cap - 1);
            while (t[j]) j = (j + 1) & (cap - 1);
            t[j] = K.seen[i];
        }
        free(K.seen);
        K.seen = t, K.seen_cap = cap;
    }
    uint32_t j = (uint32_t)h & (K.seen_cap - 1);
    while (K.seen[j]) {
        if (K.seen[j] == h) return 0;
        j = (j + 1) & (K.seen_cap - 1);
    }
    K.seen[j] = h;
    K.seen_n++;
    return 1;
}

static void rec_fill(KeyRec *r, const VkPipeState *s) {
    memset(r, 0, sizeof *r);
    memcpy(r->vs, gfx_shader_input_id(s->vs), 32);
    if (s->fs) memcpy(r->fs, gfx_shader_input_id(s->fs), 32), r->has_fs = 1;
    r->s = *s;
    r->s.vs = r->s.fs = r->s.mesh = NULL;
    r->s.prim_restart = 0;   // dynamic state: the same pipeline either way
}

// A pipeline was built for a draw: queue its record for the file. Caller holds P.lock.
static void keys_note(const VkPipeState *s) {
    // Mesh pipelines persist in pipeline-extra-keys.bin so pipeline-keys.bin stays backward-compatible.
    if (mesh_pipe(s)) {
        xkeys_note_mesh(s);
        return;
    }
    // Variants (vk_spec.c) have no prepared file: a record of one could not be loaded at the next boot.
    if (!A.on || !K.path[0] || gfx_shader_variant_of(s->vs) || (s->fs && gfx_shader_variant_of(s->fs))) return;
    KeyRec r;
    rec_fill(&r, s);
    if (!seen_add(rec_hash(&r))) return;
    if (K.pend_n == K.pend_cap) {
        uint32_t cap = K.pend_cap ? K.pend_cap * 2 : 64;
        KeyRec *t = realloc(K.pend, cap * sizeof *t);
        if (!t) return;
        K.pend = t, K.pend_cap = cap;
    }
    K.pend[K.pend_n++] = r;
}

// Appends the pending records (present thread or exit; never the render thread).
void keys_flush(void) {
    if (!K.path[0]) return;
    plat_mutex_lock(&K.io);
    plat_mutex_lock(&P.lock);
    KeyRec *r = K.pend;
    uint32_t n = K.pend_n;
    K.pend = NULL, K.pend_n = K.pend_cap = 0;
    plat_mutex_unlock(&P.lock);
    if (n) {
        FILE *f = fopen(K.path, K.header_ok ? "ab" : "wb");
        int ok = f != NULL;
        if (ok && !K.header_ok) {
            KeysHeader h = {{'M', 'K', 'W', '_', 'P', 'K', 'E', 'Y'}, KEYS_VERSION, sizeof(KeyRec)};   // keys_open checks it
            ok = fwrite(&h, sizeof h, 1, f) == 1;
        }
        if (ok) ok = fwrite(r, sizeof *r, n, f) == n;
        if (ok) ok = plat_file_sync(f);   // appended records on the disk before the next append
        if (f) ok = !fclose(f) && ok;
        if (ok) K.header_ok = 1;
        else rt_log("vk_pipeline: cannot write %s", K.path);
    }
    free(r);
    plat_mutex_unlock(&K.io);
    xkeys_flush();
}

// Reads the key file into K.file and its record hashes into the set. Caller holds P.lock (ensure_init).
void keys_open(void) {
    if (!A.on || !P.cache_path[0]) return;
    snprintf(K.path, sizeof K.path, "%s", P.cache_path);
    char *slash = strrchr(K.path, '\\'), *fslash = strrchr(K.path, '/');
    if (fslash > slash) slash = fslash;
    snprintf(slash ? slash + 1 : K.path, sizeof K.path - (size_t)(slash ? slash + 1 - K.path : 0), "pipeline-keys.bin");
    FILE *f = fopen(K.path, "rb");
    if (!f) return;
    KeysHeader h;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len >= (long)sizeof h && fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "MKW_PKEY", 8) &&
        h.version == KEYS_VERSION && h.rec_size == sizeof(KeyRec)) {
        K.header_ok = 1;
        size_t n = ((size_t)len - sizeof h) / sizeof(KeyRec);
        if (n && (K.file = malloc(n * sizeof(KeyRec))) && fread(K.file, sizeof(KeyRec), n, f) == n) K.file_n = n;
        else free(K.file), K.file = NULL;
        for (size_t i = 0; i < K.file_n; i++) seen_add(rec_hash((const KeyRec *)K.file + i));
        if (len != (long)(sizeof h + n * sizeof(KeyRec)))   // a torn append: rewrite the file from what was read
            K.header_ok = 0;
    } else {
        rt_log("vk_pipeline: %s has another format or version; it is rewritten", K.path);
    }
    fclose(f);
    if (!K.header_ok && K.file_n) {   // keep the whole records of a torn file
        KeyRec *t = malloc(K.file_n * sizeof *t);
        if (t) memcpy(t, K.file, K.file_n * sizeof *t), K.pend = t, K.pend_n = K.pend_cap = (uint32_t)K.file_n;
    }
    xkeys_open();
}

static double now_ms(void) { return (double)plat_now_ns() / 1e6; }

// Caller holds P.lock.
static void prebuild_report(void) {
    rt_log("vk_pipeline: prebuild done: %u built, %u failed, %u asked for by a draw first; %.0f ms after the device was "
           "ready", K.built, K.failed, K.promoted, now_ms() - K.t0);
}

static void pipe_worker(void *arg) {
    int me = (int)(intptr_t)arg;
    plat_mutex_lock(&P.lock);
    for (;;) {
        // With 3 or more workers one never takes low-queue work, so a waiting draw's library starts at once
        // (not with MKW_PIPE_WAIT=draw).
        while (!U.head && !A.head && !(A.low && (A.threads < 3 || !U.on || A.low_running < A.threads - 1))) {
            U.idle++;
            plat_cond_wait(&work_cv, &P.lock);
            U.idle--;
        }
        if (U.head) {   // a library a draw waits for
            LibJob *lj = U.head;
            if (!(U.head = lj->next)) U.tail = NULL;
            lj->b->job = NULL;
            if (A.prio_low[me]) A.prio_low[me] = 0, plat_thread_priority(PLAT_PRIO_NORMAL);
            U.by_worker++, U.running++;
            lib_build(lj->b, lj->kind, &lj->s, &lj->k, lj->l);   // releases P.lock while building
            U.running--;
            free(lj);
            continue;
        }
        Job *j = A.head;
        int lowrun = !j;
        if (j) {
            if (!(A.head = j->next)) A.tail = NULL;
        } else {
            j = A.low;
            if ((A.low = j->next)) A.low->prev = NULL;
            else A.low_tail = NULL;
            A.low_running++;
        }
        j->next = j->prev = NULL;
        j->worker = me;
        if (j->low != A.prio_low[me]) {   // under P.lock, so a draw raising this thread (promote) is not undone
            A.prio_low[me] = j->low;
            plat_thread_priority(j->low ? PLAT_PRIO_BELOW_NORMAL : PLAT_PRIO_NORMAL);
        }
        // Step 1 for a job a draw waits for: its stage libraries and the fast link. Step 2, the optimised build, goes to
        // the head of the low queue, so a burst of new pipelines gets every fast link before any optimised build.
        if (P.gpl && !j->k.meshp && (!j->prebuild || j->demanded) && !j->p->info.pipeline && !j->p->fast_tried && j->p->lay) {
            int final;
            VkPipeline f = gpl_link(&j->s, &j->k, j->p->lay, 1, &final);   // releases P.lock while building
            j->p->fast_tried = 1;
            if (f && !j->p->info.pipeline) {
                j->p->fast = j->p->info.pipeline = f, P.g.wlinks++;
                plat_cond_broadcast(&done_cv);
                j->low = 1, j->worker = -1, P.g.requeued++;
                j->prev = NULL, j->next = A.low;
                if (A.low) A.low->prev = j;
                else A.low_tail = j;
                A.low = j;
                A.low_running -= lowrun;
                continue;
            } else if (f) {
                vkDestroyPipeline(P.device, f, NULL);
            }
        }
        plat_mutex_unlock(&P.lock);
        VkPipeline pipe = create_graphics(&j->s, &j->k, j->l, j->fs_off);
        plat_mutex_lock(&P.lock);
        if (pipe || !j->p->fast) j->p->info.pipeline = pipe;   // a failed optimised build keeps the fast-linked one
        if (pipe && j->p->fast) P.g.swaps++;
        j->p->building = 0;
        j->p->job = NULL;
        if (pipe) {
            P.stats.graphics++, P.stats.async_built++;
            if (!j->prebuild) keys_note(&j->s);
        } else {
            P.stats.failures++;
            rt_log("vk_pipeline: graphics pipeline not built: pipeline creation failed");
        }
        if (j->prebuild) {
            if (pipe) K.built++;
            else K.failed++;
            K.promoted += j->demanded;
            if (!--K.left && !K.loading) prebuild_report();
        }
        A.low_running -= lowrun;
        if (!--A.inflight) plat_cond_broadcast(&A.idle);
        plat_cond_broadcast(&done_cv);
        if (pipe && (!j->prebuild || j->demanded)) perf_count(PERF_CNT_PIPE_ASYNC);   // a draw waited for it
        free(j);
    }
    return;
}

// Starts the pool on first use: a quarter of the logical processors, 2 to 4; one under 14 GiB of usable RAM, because
// RADV compiling one of MKW's large pipelines holds gigabytes (heaptrack, run68: 5.2 GB of the process's peak inside
// vkCreateGraphicsPipelines on three workers, and systemd-oomd ended runs 54-67 on a machine with 13.4 GiB usable).
// The cut is below 16: a 16 GB machine reports 15.3-15.6 GiB after firmware and iGPU reservations (issue #132).
// MKW_PIPE_WORKERS=<n> sets it. Caller holds P.lock.
static int workers_start(void) {
    if (A.threads) return 1;
    uint32_t cpus = plat_cpu_count();
    int n = cpus / 4 < 2 ? 2 : cpus / 4 > MAX_WORKERS ? MAX_WORKERS : (int)(cpus / 4);
    float used, total = 0, proc;
    plat_mem_info(&used, &total, &proc);
    if (total > 0 && total < 14 * 1024) n = 1;
    const char *w = cfg_get("MKW_PIPE_WORKERS");
    if (w && atoi(w) > 0) n = atoi(w) > MAX_WORKERS ? MAX_WORKERS : atoi(w);
    for (int i = 0; i < n; i++) {
        PlatThread *t = plat_thread_new(pipe_worker, (void *)(intptr_t)A.threads, "pipe worker");
        if (!t) break;
        A.thread[A.threads++] = t;   // kept: promote() raises a worker running a prebuild job
    }
    if (A.threads) rt_log("vk_pipeline: %d background graphics pipeline workers", A.threads);
    else rt_log("vk_pipeline: cannot start pipeline workers; building synchronously");
    return A.threads != 0;
}

void workers_drain(void) {
    plat_mutex_lock(&P.lock);
    K.loading = 0;
    for (Job *j = A.low, *n; j; j = n) {   // queued prebuild jobs are dropped, not built
        n = j->next;
        j->p->building = 0, j->p->job = NULL;
        A.inflight--, K.left--;
        free(j);
    }
    A.low = A.low_tail = NULL;
    for (LibJob *j = U.head, *n; j; j = n) {   // queued library jobs too: their entries read as failed builds
        n = j->next;
        j->b->job = NULL, j->b->building = 0;
        free(j);
    }
    U.head = U.tail = NULL;
    while (A.inflight) plat_cond_wait(&A.idle, &P.lock);
    while (U.running) plat_cond_wait(&done_cv, &P.lock);
    plat_mutex_unlock(&P.lock);
}

void vk_pipeline_async_busy(unsigned *inflight, int *building) {
    *inflight = __atomic_load_n(&A.inflight, __ATOMIC_RELAXED);
    int idle = __atomic_load_n(&U.idle, __ATOMIC_RELAXED);
    *building = A.threads > idle ? A.threads - idle : 0;
}

void vk_pipeline_async_enable(void) {
    U.on = strcmp(cfg_value("MKW_PIPE_WAIT"), "draw") != 0;
    const char *e = cfg_get("MKW_PIPE_SYNC");
    if (e && *e && strcmp(e, "0")) return;
    A.on = 1;
}

// A draw needs a pipeline a prebuild job owns: the job moves to the draw queue, or its worker to normal priority.
// Caller holds P.lock.
static void promote(Pipe *p) {
    Job *j = p->job;
    if (!j || !j->low) return;
    j->low = 0, j->demanded = 1;
    if (j->worker < 0) {
        if (j->prev) j->prev->next = j->next;
        else A.low = j->next;
        if (j->next) j->next->prev = j->prev;
        else A.low_tail = j->prev;
        j->next = j->prev = NULL;
        if (A.tail) A.tail->next = j;
        else A.head = j;
        A.tail = j;
        plat_cond_signal(&work_cv);
    } else if (A.prio_low[j->worker]) {
        A.prio_low[j->worker] = 0;
        plat_thread_set_priority(A.thread[j->worker], PLAT_PRIO_NORMAL);
    }
}

// Enters a missing pipeline: built here (mode 0), or queued for a draw (1) or for the prebuild (2). Failures are
// entered too. *queued: 1 when a job owns it. Caller holds P.lock.
static Pipe *pipe_miss(const VkPipeState *s, const GKey *k, uint64_t h, int mode, int *queued) {
    *queued = 0;
    const char *why = NULL;
    Bindings B = {0};
    Layout *l = NULL;
    uint32_t span = binding_span(s->vs);
    if (gfx_shader_stage(s->vs) != GFX_STAGE_VS || (s->fs && gfx_shader_stage(s->fs) != GFX_STAGE_FS)) why = "stage mismatch";
    else if (k->topo_class == 3) why = "patches need tessellation stages, which are not translated";
    else if (k->meshp) {   // one set: task, mesh, fragment (mesh_offsets)
        uint32_t mo, fo;
        mesh_offsets(s, &mo, &fo);
        if (!vk_ctx()->has_mesh) why = "no VK_EXT_mesh_shader";
        else if (vk_mesh_cs_on()) why = "task/mesh drawn as compute (MKW_MESH_COMPUTE)";
        else if (!add_stage(&B, s->vs, 0) || (s->mesh && !add_stage(&B, s->mesh, mo)) || (s->fs && !add_stage(&B, s->fs, fo)))
            why = "too many bindings";
        else if (!(l = layout_get(&B))) why = "descriptor layout creation failed";
    } else if (P.indep) {
        Bindings F = {0};
        if (!add_stage(&B, s->vs, 0) || (s->fs && !add_stage(&F, s->fs, 0))) why = "too many bindings";
        else if (!(l = layout_pair(&B, &F))) why = "descriptor layout creation failed";
        span = 1;
    } else if (!add_stage(&B, s->vs, 0) || (s->fs && !add_stage(&B, s->fs, span - 1))) why = "too many bindings";
    else if (!(l = layout_get(&B))) why = "descriptor layout creation failed";
    char lack[128];
    if (!why && !k->meshp && !layout_covers(s, l, span - 1, lack, sizeof lack)) why = lack, l = NULL;
    VkPipeline pipe = VK_NULL_HANDLE;
    Job *j = NULL;
    if (!why && mode && workers_start() && (j = calloc(1, sizeof *j))) {
        *j = (Job){.l = l, .fs_off = span - 1, .low = mode == 2, .prebuild = mode == 2, .worker = -1, .s = *s, .k = *k};
    } else if (!why && !(pipe = create_graphics(s, k, l, span - 1))) {
        why = "pipeline creation failed";
    }
    if (why) {
        P.stats.failures++;
        rt_log("vk_pipeline: graphics pipeline not built: %s", why);
    } else if (!j) {
        P.stats.graphics++;
        if (mode != 2) keys_note(s);
    }
    Pipe *p = pipe_add(k, sizeof *k, h, pipe, l, l ? &B : NULL, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_shader_inputs(s->vs, NULL));
    if (!j || !p) {
        free(j);
        return p;
    }
    j->p = p;
    p->building = 1, p->job = j;
    if (mode == 2) {
        j->prev = A.low_tail;
        if (A.low_tail) A.low_tail->next = j;
        else A.low = j;
        A.low_tail = j;
        K.left++;
    } else {
        if (A.tail) A.tail->next = j;
        else A.head = j;
        A.tail = j;
    }
    A.inflight++;
    plat_cond_signal(&work_cv);
    *queued = 1;
    return p;
}

// A job still in the draw queue goes to the head of the low queue: its pipeline has (or is about to have) a fast-linked
// one, so the optimised build waits behind other draws' misses. Caller holds P.lock.
static void job_lower(Job *j) {
    if (!j || j->worker >= 0 || j->low) return;
    if (A.head == j) {
        if (!(A.head = j->next)) A.tail = NULL;
    } else {
        Job *q = A.head;
        while (q && q->next != j) q = q->next;
        if (!q) return;
        if (!(q->next = j->next)) A.tail = q;
    }
    j->low = 1, P.g.requeued++;
    j->prev = NULL, j->next = A.low;
    if (A.low) A.low->prev = j;
    else A.low_tail = j;
    A.low = j;
}

#define LIB_HELPERS 4   // lib_wait's helper threads at once; beyond them a draw waits for a worker

static void lib_helper(void *arg) {
    LibJob *j = arg;
    plat_mutex_lock(&P.lock);
    lib_build(j->b, j->kind, &j->s, &j->k, j->l);
    U.helpers--;
    plat_mutex_unlock(&P.lock);
    free(j);
}

// A draw waits for pipeline s: its missing pre-rasterization and fragment shader libraries go to the head of the
// worker queues (U), so they build in parallel on idle workers, and this thread sleeps until both are published or
// end (now_ms) passes. A job no worker took within 1 ms (all busy) is built on a helper thread, never here: a driver
// build may not return, and this thread must be free to give up at end (issue #36: AMD's Windows driver 26.10.1 held
// the first frame in one library build; the window never opened). Caller holds P.lock.
static void lib_wait(const VkPipeState *s, const GKey *k, Layout *l, double end) {
    ViKey vk_;
    PrKey pk;
    FsKey fk;
    FoKey ok;
    lib_keys(s, k, &vk_, &pk, &fk, &ok);
    U.waits++;
    const void *key[2] = {&pk, &fk};
    uint32_t size[2] = {sizeof pk, sizeof fk};
    Lib *b[2];
    int queued = 0;
    for (int i = 0; i < 2; i++) {
        uint64_t h = key_hash(key[i], size[i]);
        if ((b[i] = lib_find(h, key[i], size[i]))) continue;
        if (!half_layout(l, i)) return;   // gpl_link reports it
        LibJob *j = calloc(1, sizeof *j);
        if (!j || !(b[i] = lib_new(h, key[i], size[i]))) {
            free(j);
            return;
        }
        *j = (LibJob){.b = b[i], .kind = i ? LIB_FS : LIB_PR, .l = l, .s = *s, .k = *k};
        b[i]->job = j;
        if (U.tail) U.tail->next = j;
        else U.head = j;
        U.tail = j;
        U.queued++, queued++;
    }
    if (queued) plat_cond_broadcast(&work_cv);
    double steal_at = now_ms() + 1.0;
    for (;;) {
        if (!b[0]->building && !b[1]->building) return;
        double now = now_ms();
        if (now >= end) {
            U.timeouts++;
            return;
        }
        Lib *q = b[0]->job ? b[0] : b[1]->job ? b[1] : NULL;
        if (q && (now >= steal_at || !U.idle) && U.helpers < LIB_HELPERS) {
            LibJob *j = lib_take(q);
            if (plat_thread_spawn(lib_helper, j, "pipe lib", 0)) {
                U.stolen++, U.helpers++;
            } else {   // no thread: back to the head of the queue for a worker
                j->next = U.head, U.head = j, q->job = j;
                if (!U.tail) U.tail = j;
                steal_at = end;
            }
            continue;
        }
        if (q && now >= steal_at) steal_at = end;   // helpers all busy: a worker takes it
        double until = q && steal_at < end ? steal_at : end;
        plat_cond_wait_ms(&done_cv, &P.lock, (uint32_t)(until - now) + 1);
    }
}

#define GIVE_UP_MS 5000u   // a wait this long (the one-shot draws' 30 s) that ends without the pipeline gives it up

static const char *lib_state(const void *key, uint32_t size) {
    Lib *b = lib_find(key_hash(key, size), key, size);
    return !b ? "absent" : b->job ? "queued" : b->building ? "building" : b->pipe ? "built" : "failed";
}

static void shader_hex(const GfxShader *sh, char out[65]) {
    const uint8_t *id = sh ? gfx_shader_key(sh) : NULL;
    if (!id) {
        snprintf(out, 65, "none");
        return;
    }
    for (int i = 0; i < 32; i++) snprintf(out + 2 * i, 3, "%02x", id[i]);
}

// A draw waited its whole wait_ms and the pipeline is still building: the driver may never return it (issue #36: AMD's
// Windows driver 26.10.1, the first frame waited 30 s per frame for one full-screen pipeline and the window never
// opened). The shader keys name the prepared SPIR-V (spirv/<key>.*); the library states say which build is stuck.
// Caller holds P.lock.
static void gave_up_report(Pipe *p, const VkPipeState *s, const GKey *k, uint32_t wait_ms) {
    static int n;
    if (n++ >= 8) return;
    char vs[65], fs[65], libs[96] = "";
    shader_hex(s->vs, vs), shader_hex(s->fs, fs);
    if (P.gpl && !k->meshp) {
        ViKey v;
        PrKey pk;
        FsKey fk;
        FoKey ok;
        lib_keys(s, k, &v, &pk, &fk, &ok);
        snprintf(libs, sizeof libs, "; libraries: pre-rasterization %s, fragment %s, fast link %s",
                 lib_state(&pk, sizeof pk), lib_state(&fk, sizeof fk), p->fast_tried ? "tried" : "not tried");
    }
    rt_log("vk_pipeline: a draw gave up on its pipeline after %u ms; later draws skip it until it is built. vs %s fs %s%s; "
           "workers %d (%d idle, %d on libraries), %u jobs in flight",
           wait_ms, vs, fs, libs, A.threads, U.idle, U.running, (unsigned)A.inflight);
}

VkPipeline pipe_graphics(const VkPipeState *s, const VkPipeInfo **info, int async, int *pending, uint32_t wait_ms,
                           int low) {
    if (info) *info = NULL;
    if (pending) *pending = 0;
    if (!s->vs || !ensure_init()) return VK_NULL_HANDLE;
    GKey k;
    gkey_fill(s, &k);
    uint64_t h = key_hash(&k, sizeof k);
    plat_mutex_lock(&P.lock);
    Pipe *p = pipe_find(&k, sizeof k, h);
    int queued;
    if (p) {
        if (!p->building) P.stats.hits++;
    } else {
        p = pipe_miss(s, &k, h, async, &queued);
        if (low && p && p->building) job_lower(p->job);   // behind the draws' own misses
    }
    // A draw that would wait (wait_ms) gets its missing shader libraries built at once, the vertex and fragment ones in
    // parallel on idle workers (lib_wait; about 0.12 ms per library from the driver's disk cache, 5-180 ms cold), and
    // links them here: its own job may queue behind optimised builds of earlier pipelines. The job then only does the
    // optimised build, from the low queue. Other draws leave the libraries to the job and are skipped meanwhile.
    // MKW_PIPE_WAIT=draw builds them on this thread one after the other instead, as before; MKW_GPL_DRAW_BUILD=0
    // leaves them to the job.
    static int draw_build = -1;
    if (draw_build < 0) {
        const char *e = cfg_get("MKW_GPL_DRAW_BUILD");
        draw_build = !(e && !strcmp(e, "0"));
        rt_log("vk_pipeline: a draw that waits for its pipeline %s", !draw_build ? "leaves its libraries to its job"
               : U.on ? "has its libraries built in parallel on the workers, ahead of other jobs"
                      : "builds its libraries itself (MKW_PIPE_WAIT=draw)");
    }
    if (p && p->gave_up && p->building && !p->info.pipeline) wait_ms = 0;   // one full wait per pipeline, not one per frame
    double end = wait_ms ? now_ms() + wait_ms : 0;
    if (p && p->building && P.gpl && !k.meshp && !p->info.pipeline && !p->fast_tried && p->lay) {
        int final = 0, build = wait_ms != 0 && draw_build;
        uint64_t p0 = perf_begin(), t0 = pipe_qpc();
        if (build && U.on) {
            job_lower(p->job);   // its worker would only wait for the same libraries; it links them if this draw cannot
            lib_wait(s, &k, (Layout *)p->lay, end);   // releases P.lock while waiting
            build = 0;                                // links here when both libraries exist (gpl_link build 0)
        } else if (build) {
            p->fast_tried = 1;   // the job, if a worker takes it meanwhile, goes straight to the optimised build
        }
        VkPipeline f = p->info.pipeline ? VK_NULL_HANDLE : gpl_link(s, &k, p->lay, build, &final);   // build 1 releases P.lock
        perf_end(PERF_PIPE, p0);
        if (wait_ms && draw_build) {
            double ms = ms_since(t0);
            P.g.dlinks++, P.g.dlink_ms += ms;
            if (ms > P.g.dlink_max) P.g.dlink_max = ms;
            if (ms > 5.0 && P.g.slow++ < 16)
                rt_log("vk_pipeline: gpl: a waiting draw %s its libraries in %.1f ms", U.on ? "got" : "built", ms);
        }
        if (final) p->fast_tried = 1;
        if (f && !p->info.pipeline) {
            p->fast = p->info.pipeline = f;
            job_lower(p->job);
            plat_cond_broadcast(&done_cv);
        } else if (f) {
            vkDestroyPipeline(P.device, f, NULL);   // a worker published one while the lock was free
        }
    }
    if (p && p->building && !p->info.pipeline) {
        promote(p);
        uint64_t p0 = wait_ms ? perf_begin() : 0;   // the wait counts as the render thread's pipeline time
        double now;
        while (p->building && !p->info.pipeline && wait_ms && (now = now_ms()) < end)
            plat_cond_wait_ms(&done_cv, &P.lock, (uint32_t)(end - now) + 1);
        if (wait_ms) perf_end(PERF_PIPE, p0);
        if (wait_ms && !p->building) perf_count(PERF_CNT_PIPE_WAIT);
    }
    int wait = p && p->building && !p->info.pipeline;
    if (wait) P.stats.pending_skips++;
    if (wait && wait_ms >= GIVE_UP_MS && !p->gave_up) p->gave_up = 1, gave_up_report(p, s, &k, wait_ms);
    VkPipeline pipe = p ? p->info.pipeline : VK_NULL_HANDLE;
    plat_mutex_unlock(&P.lock);
    if (wait) {
        perf_count(PERF_CNT_PIPE_SKIP);
        if (pending) *pending = 1;
        return VK_NULL_HANDLE;
    }
    if (!p) return VK_NULL_HANDLE;
    if (info) *info = &p->info;
    return pipe;
}

VkPipeline vk_pipeline_graphics_async(const VkPipeState *s, const VkPipeInfo **info, int *pending, uint32_t wait_ms) {
    return pipe_graphics(s, info, A.on, pending, wait_ms, 0);
}

// As vk_pipeline_graphics_async without waiting, a miss built from the low queue: pipelines no draw needs to be drawn
// (MKW_SPEC's variants, vk_spec.c) do not hold back the ones that skip draws until they exist.
VkPipeline vk_pipeline_graphics_async_low(const VkPipeState *s, const VkPipeInfo **info, int *pending) {
    return pipe_graphics(s, info, A.on, pending, 0, 1);
}

// ---- boot prewarm from the key file (comment at "pipeline keys")

#define PREWARM_STALL_MS 20000u   // vk_pipeline_prewarm: this long without a pipeline finished and the boot goes on

static int id_cmp(const void *x, const void *y) { return memcmp(x, y, 32); }

typedef struct {
    const GfxShader *cs;
    uint32_t first;
} WarmCsJob;

static struct {
    WarmCsJob *jobs;
    size_t n;
    volatile int64_t next;
    volatile int32_t built, failed;
} WC;

static VkPipeline compute_create_in(const GfxShader *cs, VkPipelineLayout layout, uint32_t first, VkPipelineCache cache);
static Layout *compute_layout(const GfxShader *cs, Bindings *B, const char **why);
static VkPipeline compute_get(const GfxShader *cs, uint32_t first, const VkPipeInfo **info, int record_key);

// Builds queued prebuild jobs until the low queue and compute prebuild array are empty, beside the pipe_worker pool.
static void warm_builder(void *arg) {
    (void)arg;
    for (;;) {
        int64_t ci = plat_inc64(&WC.next) - 1;
        if (ci < (int64_t)WC.n) {
            VkPipeline cp = compute_get(WC.jobs[ci].cs, WC.jobs[ci].first, NULL, 0);
            if (cp) plat_inc32(&WC.built);
            else plat_inc32(&WC.failed);
            continue;
        }
        break;
    }
    plat_mutex_lock(&P.lock);
    while (A.low) {
        Job *j = A.low;
        if ((A.low = j->next)) A.low->prev = NULL;
        else A.low_tail = NULL;
        j->next = j->prev = NULL;
        j->low = 0;                    // not on a pool thread: promote() has nothing to raise
        plat_mutex_unlock(&P.lock);
        VkPipeline pipe = create_graphics(&j->s, &j->k, j->l, j->fs_off);
        plat_mutex_lock(&P.lock);
        if (pipe || !j->p->fast) j->p->info.pipeline = pipe;   // a failed optimised build keeps the fast-linked one
        if (pipe && j->p->fast) P.g.swaps++;
        j->p->building = 0;
        j->p->job = NULL;
        if (pipe) {
            P.stats.graphics++, P.stats.async_built++, K.built++;
        } else {
            P.stats.failures++, K.failed++;
            rt_log("vk_pipeline: graphics pipeline not built: pipeline creation failed");
        }
        K.promoted += j->demanded;
        K.left--;
        if (!--A.inflight) plat_cond_broadcast(&A.idle);
        plat_cond_broadcast(&done_cv);
        free(j);
    }
    plat_mutex_unlock(&P.lock);
    return;
}

// A mark next to the keys while the boot builds them, naming the GPU and driver. One left by a start that died there
// (a driver that crashes on one of these pipelines would kill every start) skips the prewarm on that GPU and driver
// from then on: the pipelines are built as the game draws them. Another driver tries again. (NX2navi's idea.)
static int prewarm_mark(char *path, size_t cap) {
    const VkPhysicalDeviceProperties *p = &vk_ctx()->props;
    char who[320];
    snprintf(who, sizeof who, "%04x:%04x %s driver %u\n", p->vendorID, p->deviceID, p->deviceName, p->driverVersion);
    snprintf(path, cap, "%s", K.path);
    char *dot = strrchr(path, '.');
    if (dot) snprintf(dot, cap - (size_t)(dot - path), ".prewarm");
    uint64_t n = 0;
    char *old = (char *)plat_file_read(path, &n);
    int same = old && n == strlen(who) && !memcmp(old, who, n);
    free(old);
    if (same) {
        rt_log("vk_pipeline: prewarm skipped: the last start died building pipelines on this GPU and driver (%s)", path);
        return 0;
    }
    if (!plat_file_write_atomic(path, who, strlen(who))) rt_log("vk_pipeline: cannot write %s", path);
    return 1;
}

void vk_pipeline_prewarm(void) {
    const char *gpu = rt_config()->gpu;
    if (!A.on || (gpu && !strcmp(gpu, "null"))) return;
    if (!cfg_bool("MKW_PIPE_PREBUILD")) {   // prebuild_start logs the off case
        ensure_init();
        return;
    }
    double t0 = now_ms();
    K.warm = 1;
    if (!ensure_init() || (!K.file_n && !XK.file_n)) {
        rt_log("vk_pipeline: prewarm: no pipeline keys (%s)", K.path[0] ? K.path : "<none>");
        return;
    }
    char mark[sizeof K.path + 16];
    if (!prewarm_mark(mark, sizeof mark)) return;
    const KeyRec *r = (const KeyRec *)K.file;
    const XKeyRec *xr = (const XKeyRec *)XK.file;
    size_t n = K.file_n, xn = XK.file_n, m = 0;
    size_t max_ids = 2 * n + 3 * xn;
    uint8_t (*ids)[32] = malloc((max_ids ? max_ids : 1) * 32);
    const GfxShader **sh = calloc(max_ids ? max_ids : 1, sizeof *sh);
    if (!ids || !sh) {
        free(ids), free(sh);
        plat_file_delete(mark);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        memcpy(ids[m++], r[i].vs, 32);
        if (r[i].has_fs) memcpy(ids[m++], r[i].fs, 32);
    }
    for (size_t i = 0; i < xn; i++) {
        // Only preload graphics/mesh (and cs_of_mesh base) shaders via generic gfx_shader_prewarm; normal compute
        // shaders MUST be loaded with their saved NVN2 cs_table[5] via gfx_shader_load_compute() so reflect() maps
        // their c0 resource slots identically to live play!
        if (xr[i].kind == XKEY_MESH) {
            memcpy(ids[m++], xr[i].s0, 32);
            if (xr[i].flags & XKEY_FLAG_HAS_MESH) memcpy(ids[m++], xr[i].s1, 32);
            if (xr[i].flags & XKEY_FLAG_HAS_FS) memcpy(ids[m++], xr[i].s2, 32);
        } else if (xr[i].kind == XKEY_COMPUTE && (xr[i].flags & XKEY_FLAG_CS_OF_MESH)) {
            memcpy(ids[m++], xr[i].s0, 32);
        }
    }
    qsort(ids, m, 32, id_cmp);
    size_t u = 0;
    for (size_t i = 0; i < m; i++)
        if (!u || memcmp(ids[u - 1], ids[i], 32)) memcpy(ids[u++], ids[i], 32);
    int cpus = (int)plat_cpu_count();
    gfx_shader_prewarm((const uint8_t(*)[32])ids, u, sh);
    double t1 = now_ms();

    if (P.indep) {   // vertex output unions first: workers may take a job before the queue is complete
        uint64_t pair = 0, uni = 0, pairs = 0;
        for (size_t i = 0; i < n; i++) {
            const uint8_t (*v)[32] = bsearch(r[i].vs, ids, u, 32, id_cmp);
            const uint8_t (*f)[32] = r[i].has_fs ? bsearch(r[i].fs, ids, u, 32, id_cmp) : NULL;
            if (!v || !f || !sh[v - ids] || !sh[f - ids]) continue;
            GfxShaderIo io[32];
            vs_outs(sh[v - ids], sh[f - ids], io);
            pair += (uint64_t)__builtin_popcount(gfx_shader_inputs(sh[f - ids], NULL)), pairs++;
        }
        for (uint32_t j = 0; j < VS_OUTS_CAP; j++) uni += VO.vs[j] ? (uint64_t)__builtin_popcount(VO.mask[j]) : 0;
        rt_log("vk_pipeline: vertex output unions: %u vertex shaders, %.2f locations each; %llu pairs read %.2f each",
               VO.n, VO.n ? (double)uni / VO.n : 0.0, (unsigned long long)pairs, pairs ? (double)pair / pairs : 0.0);
    }
    WC.jobs = xn ? malloc(xn * sizeof *WC.jobs) : NULL;
    WC.n = 0, WC.next = 0, WC.built = 0, WC.failed = 0;
    uint32_t queued = 0, dropped = 0, known = 0, mesh_queued = 0;
    // Load compute shaders (with their saved NVN2 cs_table[5]) before taking P.lock.
    for (size_t i = 0; i < xn && WC.jobs; i++) {
        if (xr[i].kind != XKEY_COMPUTE) continue;
        const GfxShader *cs = NULL;
        if (xr[i].flags & XKEY_FLAG_CS_OF_MESH) {
            const uint8_t (*v0)[32] = bsearch(xr[i].s0, ids, u, 32, id_cmp);
            const GfxShader *base = v0 ? sh[v0 - ids] : NULL;
            cs = base ? gfx_shader_cs_variant(base) : NULL;
        } else if (xr[i].flags & XKEY_FLAG_CS_TABLE) {
            cs = gfx_shader_load_compute(xr[i].s0, xr[i].s1);
        }
        if (!cs) dropped++;
        else WC.jobs[WC.n++] = (WarmCsJob){.cs = cs, .first = xr[i].flags & 0xffu};
    }
    plat_mutex_lock(&P.lock);
    K.t0 = t1;
    K.loading = 1;
    for (size_t i = 0; i < n; i++) {
        const uint8_t (*v)[32] = bsearch(r[i].vs, ids, u, 32, id_cmp);
        const uint8_t (*f)[32] = r[i].has_fs ? bsearch(r[i].fs, ids, u, 32, id_cmp) : NULL;
        const GfxShader *vs = v ? sh[v - ids] : NULL, *fs = f ? sh[f - ids] : NULL;
        if (!vs || (r[i].has_fs && !fs)) {
            dropped++;
            continue;
        }
        VkPipeState s = r[i].s;
        // A vertex shader fed integer attributes was drawn as its integer-input variant, which the record names by
        // the base program (gfx_shader.c int_input_variant keeps the program key as its id): built from the base, the
        // pipeline paired float inputs with integer formats, the likely cause of RADV's crash in run49.
        GfxShaderAnswers a = {0};
        GfxShaderAnswers af = {0};
        vk_pipeline_answers(&s, GFX_STAGE_VS, &a);
        vk_pipeline_answers(&s, GFX_STAGE_FS, &af);
        s.vs = gfx_shader_int_variant(vs, &a), s.fs = fs ? gfx_shader_int_variant(fs, &af) : NULL;
        GKey k;
        gkey_fill(&s, &k);
        uint64_t h = key_hash(&k, sizeof k);
        int q = 0;
        if (pipe_find(&k, sizeof k, h)) known++;
        else pipe_miss(&s, &k, h, 2, &q), queued += (uint32_t)q;
    }
    int native_mesh = vk_ctx()->has_mesh && !vk_mesh_cs_on();
    for (size_t i = 0; i < xn; i++) {
        if (xr[i].kind == XKEY_MESH) {
            if (!native_mesh) continue;
            const uint8_t (*v0)[32] = bsearch(xr[i].s0, ids, u, 32, id_cmp);
            const uint8_t (*v1)[32] = (xr[i].flags & XKEY_FLAG_HAS_MESH) ? bsearch(xr[i].s1, ids, u, 32, id_cmp) : NULL;
            const uint8_t (*v2)[32] = (xr[i].flags & XKEY_FLAG_HAS_FS) ? bsearch(xr[i].s2, ids, u, 32, id_cmp) : NULL;
            const GfxShader *vs = v0 ? sh[v0 - ids] : NULL;
            const GfxShader *msh = v1 ? sh[v1 - ids] : NULL;
            const GfxShader *fs = v2 ? sh[v2 - ids] : NULL;
            if (!vs || ((xr[i].flags & XKEY_FLAG_HAS_MESH) && !msh) || ((xr[i].flags & XKEY_FLAG_HAS_FS) && !fs)) {
                dropped++;
                continue;
            }
            VkPipeState s = xr[i].s;
            GfxShaderAnswers af = {0};
            vk_pipeline_answers(&s, GFX_STAGE_FS, &af);
            s.vs = vs, s.mesh = msh, s.fs = fs ? gfx_shader_int_variant(fs, &af) : NULL;
            GKey k;
            gkey_fill(&s, &k);
            uint64_t h = key_hash(&k, sizeof k);
            int q = 0;
            if (pipe_find(&k, sizeof k, h)) known++;
            else pipe_miss(&s, &k, h, 2, &q), queued += (uint32_t)q, mesh_queued += (uint32_t)q;
        }
    }
    K.loading = 0;
    plat_mutex_unlock(&P.lock);
    free(ids), free(sh);

    PlatThread *t[64];
    int nt = 0;
    size_t total_jobs = (size_t)queued + WC.n;
    for (int i = 0; i < cpus && i < 64 && total_jobs; i++)
        if ((t[nt] = plat_thread_new(warm_builder, NULL, "pipe prewarm"))) nt++;
    if (!nt && total_jobs) warm_builder(NULL);
    // The boot waits while pipelines keep finishing; PREWARM_STALL_MS without one and the game starts, the rest built
    // on in the background (issue #36: AMD's Windows drivers 25.2.1 and 26.10.1 took 264-442 s for one pipeline of
    // 11-19, and the window opened that much later).
    uint32_t last = 0;
    double last_t = now_ms();
    int i = 0, stalled = 0;
    for (; i < nt && !stalled; i++) {
        while (!plat_thread_join_ns(t[i], 2000000000u)) {
            uint32_t done = K.built + K.failed + (uint32_t)(WC.built + WC.failed);
            if (done != last) last = done, last_t = now_ms();
            rt_log("vk_pipeline: prewarm: %u of %zu pipelines, %.0f ms", done, total_jobs, now_ms() - t1);
            if ((stalled = now_ms() - last_t >= PREWARM_STALL_MS)) break;
        }
    }
    if (stalled)
        for (i--; i < nt; i++) plat_thread_detach(t[i]);
    plat_mutex_lock(&P.lock);
    // then the jobs a pool worker took, under the same rule: the joins only watch the prewarm's own threads, and a pool
    // worker's build the driver never returned held the boot for good
    while (K.left && !stalled) {
        uint32_t done = K.built + K.failed + (uint32_t)(WC.built + WC.failed);
        if (done != last) last = done, last_t = now_ms();
        if ((stalled = now_ms() - last_t >= PREWARM_STALL_MS)) break;
        plat_cond_wait_ms(&done_cv, &P.lock, 2000);
    }
    if (stalled)
        rt_log("vk_pipeline: prewarm: no pipeline finished in %u ms; the game starts, %u pipelines still building in the "
               "background", PREWARM_STALL_MS, K.left);
    rt_log("vk_pipeline: prewarm: %zu graphics + %zu extra (%u mesh, %zu compute) records: %u gfx + %d cs built, "
           "%u failed, %u already built, %u dropped; shaders %.0f ms, pipelines %.0f ms on %d threads, total %.0f ms",
           n, xn, mesh_queued, WC.n, K.built, (int)WC.built, K.failed + (uint32_t)WC.failed, known, dropped,
           t1 - t0, now_ms() - t1, nt, now_ms() - t0);
    free(K.file);
    K.file = NULL;
    free(XK.file);
    XK.file = NULL;
    if (!stalled) free(WC.jobs), WC.jobs = NULL, WC.n = 0;
    plat_mutex_unlock(&P.lock);
    plat_file_delete(mark);   // the boot got through: a stall above left the rest to the background, not a crash
}

// ensure_init's hook: without a prewarm (MKW_PIPE_PREBUILD=0, or the device came up first elsewhere) the records
// are not built. Caller holds no lock.
void prebuild_start(void) {
    plat_mutex_lock(&P.lock);
    if ((K.file || XK.file) && !K.warm) {
        rt_log("vk_pipeline: prebuild off%s; %zu+%zu records not built",
               !cfg_bool("MKW_PIPE_PREBUILD") ? " (MKW_PIPE_PREBUILD=0)" : " (no boot prewarm)", K.file_n, XK.file_n);
        free(K.file);
        K.file = NULL;
        free(XK.file);
        XK.file = NULL;
    }
    plat_mutex_unlock(&P.lock);
}

// A compute pipeline for cs in layout, with FIRST_STORE (sm86 glsl/first_store.py) set to first when not 0;
// VK_NULL_HANDLE on failure. No lock needed (cache is driver-synchronised).
#define FIRST_STORE_ID 0x7ff0u
static VkPipeline compute_create_in(const GfxShader *cs, VkPipelineLayout layout, uint32_t first, VkPipelineCache cache) {
    uint64_t words;
    const uint32_t *code = gfx_shader_spirv(cs, &words);
    PipeMod m = make_stage_mod(code, words);
    if (!m.ok) return VK_NULL_HANDLE;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rqc;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"},
                                      .layout = layout};
    VkSpecializationMapEntry fse = {FIRST_STORE_ID, 0, sizeof first};
    VkSpecializationInfo fsi = {1, &fse, sizeof first, &first};
    if (first) ci.stage.pSpecializationInfo = &fsi;
    pin_subgroup32(&ci.stage, &rqc, code, words);
    if (!ci.stage.pNext && vk_caps.cs_wide) {   // vk_caps.c cs_wide: Adreno's wave limit for barriers
        rqc = (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .requiredSubgroupSize = vk_caps.cs_wide};
        ci.stage.pNext = &rqc;
    }
    pipe_mod_attach(&m, &ci.stage);
    if (vk_ctx()->has_exec_stats) ci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    if (vk_ctx()->has_exec_stats && cfg_get("MKW_SPEC_ISA")) ci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(P.device, cache, 1, &ci, NULL, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    else if (vk_ctx()->has_exec_stats) log_stats(pipe, &(VkPipeState){.vs = cs});
    if (pipe && vk_ctx()->set_name) {   // validation messages name the program (build/spirv/<key>.glsl)
        const uint8_t *k = gfx_shader_key(cs);
        char name[24];
        snprintf(name, sizeof name, "cs %02x%02x%02x%02x%02x%02x%02x%02x", k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]);
        vk_ctx()->set_name(P.device, &(VkDebugUtilsObjectNameInfoEXT){.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
                           .objectType = VK_OBJECT_TYPE_PIPELINE, .objectHandle = (uint64_t)pipe, .pObjectName = name});
    }
    pipe_mod_free(&m);
    return pipe;
}

// The layout of a compute shader in *B; NULL with *why on failure. Caller holds P.lock.
static Layout *compute_layout(const GfxShader *cs, Bindings *B, const char **why) {
    Layout *l = NULL;
    if (gfx_shader_stage(cs) != GFX_STAGE_CS) *why = "not a compute shader";
    else if (!add_stage(B, cs, 0)) *why = "too many bindings";
    else if (!(l = layout_get(B))) *why = "descriptor layout creation failed";
    return l;
}

// Lock-free during vkCreateComputePipelines so background graphics workers and waiting draws never stall on P.lock.
static VkPipeline compute_get(const GfxShader *cs, uint32_t first, const VkPipeInfo **info, int record_key) {
    if (info) *info = NULL;
    if (!cs || !ensure_init()) return VK_NULL_HANDLE;
    struct { const GfxShader *cs; uint32_t compute; } k = {cs, 1 + first};
    uint64_t h = key_hash(&k, sizeof k);
    plat_mutex_lock(&P.lock);
    Pipe *p = pipe_find(&k, sizeof k, h);
    while (p && p->building) plat_cond_wait(&done_cv, &P.lock);
    if (p) {
        P.stats.hits++;
        VkPipeline pipe = p->info.pipeline;
        const VkPipeInfo *pi = &p->info;
        plat_mutex_unlock(&P.lock);
        if (info) *info = pi;
        return pipe;
    }
    const char *why = NULL;
    Bindings B = {0};
    Layout *l = compute_layout(cs, &B, &why);
    p = pipe_add(&k, sizeof k, h, VK_NULL_HANDLE, l, l ? &B : NULL, VK_PIPELINE_BIND_POINT_COMPUTE, 0);
    if (!p) {
        plat_mutex_unlock(&P.lock);
        return VK_NULL_HANDLE;
    }
    if (why) {
        P.stats.failures++;
        rt_log("vk_pipeline: compute pipeline not built: %s", why);
        const VkPipeInfo *pi = &p->info;
        plat_mutex_unlock(&P.lock);
        if (info) *info = pi;
        return VK_NULL_HANDLE;
    }
    p->building = 1;
    VkPipelineLayout lay = l->layout;
    plat_mutex_unlock(&P.lock);

    uint64_t p0 = perf_begin();
    VkPipeline pipe = compute_create_in(cs, lay, first, P.cache);
    perf_end(PERF_PIPE, p0);

    plat_mutex_lock(&P.lock);
    p->info.pipeline = pipe;
    p->building = 0;
    if (!pipe) {
        P.stats.failures++;
        rt_log("vk_pipeline: compute pipeline not built: pipeline creation failed");
    } else {
        P.stats.compute++;
        if (record_key) xkeys_note_compute(cs, first);
    }
    plat_cond_broadcast(&done_cv);
    const VkPipeInfo *pi = &p->info;
    plat_mutex_unlock(&P.lock);
    if (info) *info = pi;
    return pipe;
}

VkPipeline vk_pipeline_compute_first(const GfxShader *cs, uint32_t first, const VkPipeInfo **info) {
    return compute_get(cs, first, info, 1);
}

VkPipeline vk_pipeline_compute(const GfxShader *cs, const VkPipeInfo **info) { return vk_pipeline_compute_first(cs, 0, info); }

// ---- Offline driver-cache prewarm (--warm-shaders)
// Compiles GPL stage libraries (VS pre-rasterization, FS fragment) and compute pipelines for every prepared shader in
// spirv/ into a temporary VkPipelineCache (destroyed on exit so pipeline-cache.bin stays lean while the GPU driver's
// disk shader cache retains every compiled stage ISA).
typedef struct {
    uint8_t (*keys)[32];
    size_t n, cap;
    VkPipelineCache cache;
    volatile int64_t next;
    volatile int32_t vs_ok, fs_ok, cs_ok, failed, skipped;
} WarmSpirv;

static int hex_nibble(char c) {
    return c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1;
}

static int warm_add_key(WarmSpirv *W, const uint8_t key[32]) {
    if (W->n == W->cap) {
        size_t cap = W->cap ? W->cap * 2 : 16384;
        uint8_t (*t)[32] = realloc(W->keys, cap * 32);
        if (!t) return 0;
        W->keys = t, W->cap = cap;
    }
    memcpy(W->keys[W->n++], key, 32);
    return 1;
}

static int warm_pack_cb(const uint8_t key[32], void *ctx) {
    return warm_add_key((WarmSpirv *)ctx, key);
}

static int warm_list_cb(const char *name, void *ctx) {
    WarmSpirv *W = ctx;
    if (strlen(name) != 64 + 9 || strcmp(name + 64, ".res.json") != 0) return 1;
    uint8_t key[32];
    for (int i = 0; i < 32; i++) {
        int hi = hex_nibble(name[i * 2]), lo = hex_nibble(name[i * 2 + 1]);
        if (hi < 0 || lo < 0) return 1;
        key[i] = (uint8_t)(hi << 4 | lo);
    }
    return warm_add_key(W, key);
}

static int64_t warm_sort_bindings(Bindings *B) {
    for (uint32_t i = 1; i < B->n; i++)
        for (uint32_t j = i; j > 0 && B->b[j - 1].binding > B->b[j].binding; j--) {
            VkDescriptorSetLayoutBinding t = B->b[j]; B->b[j] = B->b[j - 1]; B->b[j - 1] = t;
            VkPipeBinding u = B->pb[j]; B->pb[j] = B->pb[j - 1]; B->pb[j - 1] = u;
        }
    int64_t total = 0;
    for (uint32_t i = 0; i < B->n; i++) {
        if (i && B->b[i].binding == B->b[i - 1].binding) return -1;
        total += B->b[i].descriptorCount;
    }
    return total;
}

static void warm_compute_shader(WarmSpirv *W, const GfxShader *s) {
    Bindings B = {0};
    if (!add_stage(&B, s, 0)) {
        plat_inc32(&W->failed);
        return;
    }
    int64_t total = warm_sort_bindings(&B);
    if (total < 0) {
        plat_inc32(&W->failed);
        return;
    }
    int push = !P.draw_cache && total <= (int64_t)P.max_push;
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
                                           .bindingCount = B.n, .pBindings = B.b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout lay = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(P.device, &dci, NULL, &dsl) == VK_SUCCESS) {
        VkPipelineLayoutCreateInfo lci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                          .setLayoutCount = 1, .pSetLayouts = &dsl};
        if (vkCreatePipelineLayout(P.device, &lci, NULL, &lay) == VK_SUCCESS) {
            int fs_mode = gfx_shader_first_store(s);
            int any_ok = 0;
            for (uint32_t f = 0; f <= (uint32_t)(fs_mode > 0 ? 2 : 0); f++) {
                VkPipeline pipe = compute_create_in(s, lay, f, W->cache);
                if (pipe) vkDestroyPipeline(P.device, pipe, NULL), any_ok = 1;
            }
            if (any_ok) plat_inc32(&W->cs_ok);
            else plat_inc32(&W->failed);
            vkDestroyPipelineLayout(P.device, lay, NULL);
        } else {
            plat_inc32(&W->failed);
        }
        vkDestroyDescriptorSetLayout(P.device, dsl, NULL);
    } else {
        plat_inc32(&W->failed);
    }
}

static void warm_spirv_worker(void *arg) {
    WarmSpirv *W = arg;
    for (int64_t i; (i = plat_inc64(&W->next) - 1) < (int64_t)W->n;) {
        GfxShader *s = gfx_shader_load_ephemeral(W->keys[i]);
        if (!s) {
            plat_inc32(&W->skipped);
            continue;
        }
        int stage = gfx_shader_stage(s), mk = gfx_shader_mesh_kind(s);
        if ((stage == GFX_STAGE_VS && mk == GFX_MESH_NONE) || stage == GFX_STAGE_FS) {
            if (!P.gpl || !P.indep) {
                plat_inc32(&W->skipped);
                gfx_shader_free_ephemeral(s);
                continue;
            }
            Bindings B = {0};
            if (!add_stage(&B, s, 0)) {
                plat_inc32(&W->failed);
                gfx_shader_free_ephemeral(s);
                continue;
            }
            int64_t total = warm_sort_bindings(&B);
            if (total < 0) {
                plat_inc32(&W->failed);
                gfx_shader_free_ephemeral(s);
                continue;
            }
            int is_fs = stage == GFX_STAGE_FS;
            int push = !P.draw_cache && P.push_stage == (is_fs ? GFX_STAGE_FS : GFX_STAGE_VS) && total <= (int64_t)P.max_push;
            VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                   .flags = push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
                                                   .bindingCount = B.n, .pBindings = B.b};
            VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
            VkPipelineLayout lay = VK_NULL_HANDLE;
            if (vkCreateDescriptorSetLayout(P.device, &dci, NULL, &dsl) == VK_SUCCESS) {
                VkDescriptorSetLayout sets[2] = {is_fs ? VK_NULL_HANDLE : dsl, is_fs ? dsl : VK_NULL_HANDLE};
                VkPipelineLayoutCreateInfo lci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                  .flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT,
                                                  .setLayoutCount = 2, .pSetLayouts = sets};
                if (vkCreatePipelineLayout(P.device, &lci, NULL, &lay) == VK_SUCCESS) {
                    VkPipeState st = {0};
                    GKey gk = {0};
                    gk.samples = 1;
                    gk.clamp = !P.dyn_clamp && P.f_depth_clamp ? 1 : 0;
                    VkPipeline pipe = VK_NULL_HANDLE;
                    if (!is_fs) {
                        st.vs = s, st.samples = 1, st.depth_clamp = 1;
                        PrKey pk = {.kind = LIB_PR, .vs = s, .clamp = gk.clamp};
                        pipe = lib_create_in(LIB_PR, &st, &gk, lay, &pk, W->cache);
                        if (pipe) plat_inc32(&W->vs_ok);
                        else plat_inc32(&W->failed);
                    } else {
                        st.fs = s, st.samples = 1;
                        FsKey fk = {.kind = LIB_FS, .fs = s, .samples = 1};
                        pipe = lib_create_in(LIB_FS, &st, &gk, lay, &fk, W->cache);
                        if (pipe) plat_inc32(&W->fs_ok);
                        else plat_inc32(&W->failed);
                    }
                    if (pipe) vkDestroyPipeline(P.device, pipe, NULL);
                    vkDestroyPipelineLayout(P.device, lay, NULL);
                } else {
                    plat_inc32(&W->failed);
                }
                vkDestroyDescriptorSetLayout(P.device, dsl, NULL);
            } else {
                plat_inc32(&W->failed);
            }
        } else if (stage == GFX_STAGE_CS) {
            warm_compute_shader(W, s);
        } else if (mk != GFX_MESH_NONE && vk_mesh_cs_on()) {
            const GfxShader *cs = gfx_shader_cs_variant(s);
            if (cs) warm_compute_shader(W, cs);
            else plat_inc32(&W->skipped);
        } else {
            plat_inc32(&W->skipped);
        }
        gfx_shader_free_ephemeral(s);
    }
}

int vk_pipeline_warm_spirv(void) {
    double t0 = now_ms();
    if (!ensure_init()) {
        rt_log("vk_pipeline: warm-shaders: Vulkan device init failed");
        return 1;
    }
    const char *dir = gfx_shader_prepared_dir();
    WarmSpirv W = {0};
    // Enumerate packed entries first, then any loose .res.json files on disk, and deduplicate by 32-byte key.
    gfx_shader_pack_foreach(GFX_SHADER_PACK_RES, warm_pack_cb, &W);
    plat_file_list(dir, ".res.json", warm_list_cb, &W);
    if (W.n > 1) {
        qsort(W.keys, W.n, 32, id_cmp);
        size_t u = 0;
        for (size_t i = 0; i < W.n; i++)
            if (!u || memcmp(W.keys[u - 1], W.keys[i], 32)) memcpy(W.keys[u++], W.keys[i], 32);
        W.n = u;
    }
    if (!W.n) {
        rt_log("vk_pipeline: warm-shaders: no prepared shaders found in %s", dir);
        free(W.keys);
        vk_pipeline_shutdown();
        vk_shutdown();
        gfx_shader_shutdown();
        return 1;
    }
    VkPipelineCacheCreateInfo cci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (vkCreatePipelineCache(P.device, &cci, NULL, &W.cache) != VK_SUCCESS) W.cache = VK_NULL_HANDLE;
    int cpus = (int)plat_cpu_count();
    int max_t = 24;
    float used = 0, total = 0, proc = 0;
    plat_mem_info(&used, &total, &proc);
    if (total > 0 && total < 14 * 1024) max_t = 8;
    int nt = cpus > max_t ? max_t : cpus;
    if (nt < 1) nt = 1;
    rt_log("vk_pipeline: warm-shaders: warming %zu prepared shaders from %s on %d threads (GPL %s)",
           W.n, dir, nt, P.gpl && P.indep ? "on" : "off (compute only)");
    PlatThread *th[32];
    int spawned = 0;
    for (int i = 0; i < nt && i < 32; i++)
        if ((th[spawned] = plat_thread_new(warm_spirv_worker, &W, "warm shaders"))) spawned++;
    if (!spawned) warm_spirv_worker(&W);
    for (int i = 0; i < spawned; i++) {
        while (!plat_thread_join_ns(th[i], 2000000000u)) {
            int32_t done = W.vs_ok + W.fs_ok + W.cs_ok + W.failed + W.skipped;
            rt_log("vk_pipeline: warm-shaders: %d / %zu (vs %d, fs %d, cs %d, failed %d) %.1f s",
                   done, W.n, (int)W.vs_ok, (int)W.fs_ok, (int)W.cs_ok, (int)W.failed, (now_ms() - t0) / 1000.0);
        }
    }
    rt_log("vk_pipeline: warm-shaders: done in %.1f s - %d VS + %d FS + %d CS warmed (%d failed, %d skipped) into GPU driver cache",
           (now_ms() - t0) / 1000.0, (int)W.vs_ok, (int)W.fs_ok, (int)W.cs_ok, (int)W.failed, (int)W.skipped);
    if (W.cache) vkDestroyPipelineCache(P.device, W.cache, NULL);
    free(W.keys);
    vk_pipeline_shutdown();
    vk_shutdown();
    gfx_shader_shutdown();
    return 0;
}

