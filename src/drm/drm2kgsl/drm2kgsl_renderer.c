/*
 * Copyright 2022 Google LLC
 * Copyright 2026 DroidVM
 * SPDX-License-Identifier: MIT
 *
 * Deliberately MIT, not the GPL this project defaults to: this file began as the KGSL
 * analogue of virglrenderer's msm_renderer.c and carries Google's copyright above, and
 * MIT is what virglrenderer requires of contributions -- which is what this file is for.
 *
 * KGSL native-context backend.
 *
 * This is the KGSL analogue of msm_renderer.c.  The guest runs stock
 * drm/msm (freedreno/turnip) userspace over vdrm/virtio and therefore speaks
 * the *msm* wire protocol (msm_proto.h) and registers under
 * VIRTGPU_DRM_CONTEXT_MSM.  The host GPU on this device is a Qualcomm KGSL
 * character device (/dev/kgsl-3d0), not a DRM/msm device.  So this backend
 * implements the msm protocol server on top of KGSL ioctls.
 *
 * Three impedance mismatches between the msm protocol and KGSL are bridged
 * here:
 *
 *  1) Guest-assigned iova.  The msm protocol has the guest pick the GPU VA of
 *     every BO (util_vma_heap over [va_start, va_start+va_size)) and send it
 *     in GEM_NEW/GEM_SET_IOVA; the host must place the BO at exactly that VA.
 *     KGSL's GPUMEM_ALLOC_ID / GPUOBJ_IMPORT assign their *own* gpuaddr and
 *     provide no way to pin an arbitrary one.  We bridge this with a single
 *     giant Virtual Buffer Object (VBO) per context that reserves the whole
 *     reported VA range; each BO is bound into the VBO at
 *     target_offset = guest_iova - vbo_base via GPUMEM_BIND_RANGES.  Binding
 *     adds a *second* mapping at the guest iova -- the child keeps its own
 *     unused KGSL-assigned gpuaddr, so there is no conflict.
 *
 *  2) Exportable memory.  KGSL can only *import* dmabufs, never export them,
 *     but the guest needs the BO as a HOST3D blob (dmabuf) it can map and that
 *     the display pipeline can scan out.  So the backing is allocated from a
 *     dma-heap (exportable dmabuf) and then GPUOBJ_IMPORT'ed into KGSL.  The
 *     same dmabuf fd is what get_blob() hands back -- which flows through the
 *     existing share66 GuestAccept path exactly like gfxstream today.
 *
 *  3) Fence seqno.  The msm protocol has the guest assign the submit seqno
 *     (MSM_SUBMIT_FENCE_SN_IN).  KGSL normally assigns its own timestamp, and
 *     its user-generated timestamp mode requires strictly increasing values.
 *     A large guest submit may therefore be split into several KGSL submits;
 *     a per-submitqueue map translates each guest fence to the final host
 *     timestamp.  A sync_file fd for the vdrm ring fence is obtained from the
 *     completed submit via TIMESTAMP_EVENT(FENCE) and fed to drm_timeline.
 */

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/types.h>

#include <linux/dma-heap.h>
#include <linux/memfd.h>
#include <linux/udmabuf.h>

#ifdef __ANDROID__
#include <android/log.h>
#endif

/* The vendored KGSL/msm uapi headers carry the kernel's __user annotation,
 * which is not defined in a pure userspace build; neutralise it.
 */
#ifndef __user
#define __user
#endif

#include "virgl_context.h"
#include "virgl_util.h"
#include "virglrenderer.h"

#include "util/hash_table.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/u_atomic.h"

#include "drm_context.h"
#include "drm_fence.h"
#include "drm_hw.h"
#include "drm_util.h"

#include "drm-uapi/msm_drm.h" /* msm wire structs: drm_msm_param, submit_bo/cmd */
#include "msm/msm_proto.h"
#include "drm2kgsl/msm_kgsl.h"
#include "drm2kgsl/drm2kgsl_renderer.h"

/*
 * The VBO reserves the guest's entire GPU VA range.  It is virtual-only
 * (no backing until children are bound), so a large reservation is cheap.
 * We probe the largest size the kernel accepts, walking down this ladder, and
 * report the achieved size as va_size in the capset.
 */
static const uint64_t vbo_size_ladder[] = {
   0x10000000000ull, /* 1 TiB   */
   0x04000000000ull, /* 256 GiB */
   0x03000000000ull, /* 192 GiB */
   0x02000000000ull, /* 128 GiB */
   0x01000000000ull, /* 64 GiB  */
   0x00400000000ull, /* 16 GiB  */
   0x00100000000ull, /* 4 GiB   */
};

/* Filled at probe, consumed at context create.  Global because the capset is
 * global; every context must reproduce the same VA layout.
 */
static uint64_t g_va_start;
static uint64_t g_va_size;
static uint64_t g_chip_id;
static unsigned kgsl_retire_delay_ms(void);
static uint32_t g_gpu_id;
static uint32_t g_max_freq;
static uint32_t g_gmem_size;
static uint64_t g_gmem_base;
static uint32_t g_highest_bank_bit;
static uint64_t g_uche_trap_base;
static unsigned g_nr_timelines;

/* KGSL rejects a GPU_COMMAND with more than this many IB objects before it
 * even looks at the command list.  Keep this local to the backend because the
 * value is a KGSL kernel ABI limit, not part of the msm wire protocol. */
#define KGSL_GPU_COMMAND_MAX_IBS 2000u
/* A830 can fault when a large indirect HFI IB list is followed by another
 * submission before it retires. This also reproduces with standalone KGSL
 * CP_MEM_WRITE/NOP IBs, without a guest or renderer. Keep its IB descriptors
 * inline: (1024-byte HFI message - 32-byte hfi_submit_cmd) / 12-byte IB = 82.
 * Split asynchronously and retain the final chunk's GPU completion point. */
#define KGSL_A830_GPU_COMMAND_MAX_IBS 82u

/* Guest seqno 0 maps to KGSL timestamp 1 because timestamp 0 is reserved. */
#define KGSL_GUEST_TS(seqno) ((uint32_t)(seqno) + 1u)

/*
 * Power constraint.  msm-adreno-tz / GMU treat virtio IBs as idle, so a
 * native-game-style KGSL_PROP_PWR_CONSTRAINT floor is required.  This kernel
 * rejects PWR_PERC_* and accepts PWR_MAX.
 *
 * Do not vote MAX on every GPU_COMMAND: guest DWM presents every vsync
 * (~70-120/s) and would pin turbo for the whole session.  A process-wide
 * 250 ms window of GPU_COMMAND rate decides (DWM and MC share the
 * Graphics ring, so queue ordinals cannot split them):
 *   >= enter (default 130/s) -> SETPROPERTY MAX
 *   hold_ms (default 400) below enter -> CONSTRAINT_NONE
 * Idle desktop is DWM-only (~70-120/s).  MC+DWM was ~210/s.  After MC
 * exits the window falls back to DWM and the hold expires.
 * NCTX_PWR_CONSTRAINT:
 *   unset / max            -> rate hysteresis + PWR_MAX
 *   always                 -> every submit MAX (old pin-the-clock behaviour)
 *   perc / perc:N          -> same hysteresis, PWR_PERC N (falls back)
 *   0 / off                -> disabled
 * NCTX_PWR_ENTER, NCTX_PWR_HOLD_MS override the thresholds.
 */
#define KGSL_PWR_KIND_OFF     0
#define KGSL_PWR_KIND_PERC    1
#define KGSL_PWR_KIND_MAX     2
#define KGSL_PWR_PERC_DEFAULT 80u
#define KGSL_PWR_WIN_NS       (250ull * 1000000ull)
#define KGSL_PWR_ENTER_DEFAULT 130u
#define KGSL_PWR_HOLD_MS_DEFAULT 400u

/* The Adreno 830's chip id without its fuse byte (KGSL reports revisions such as
 * 0x44050001): compared with that byte masked off.
 */
#define KGSL_A830_CHIP_ID UINT64_C(0x44050000)

/* Aggregate tracing for the host-side arena and fence paths.  Set
 * CROSVM_DRM2KGSL_DIAG=1 to enable it.  Counters are process-wide
 * because the arena is shared by all KGSL contexts in the renderer process. */
struct kgsl_diag_stats {
   uint64_t attach_calls;
   uint64_t arena_imports;
   uint64_t dmabuf_imports;
   uint64_t opaque_exports;
   uint64_t arena_opaque_exports;
   uint64_t shmem_blob_exports;
   uint64_t paged_blob_exports;
   uint64_t arena_blob_exports;
   uint64_t dmabuf_blob_exports;
   uint64_t immediate_fences;
   uint64_t queued_fences;
   uint64_t wait_calls;
   uint64_t wait_timeouts;
   uint64_t wait_errors;
   uint64_t wait_ns;
};

static struct {
   pthread_once_t once;
   bool enabled;
   struct kgsl_diag_stats stats;
} g_kgsl_diag = {
   .once = PTHREAD_ONCE_INIT,
};

static void
kgsl_diag_log(const char *fmt, ...)
{
   va_list va;

   va_start(va, fmt);
#ifdef __ANDROID__
   __android_log_vprint(ANDROID_LOG_ERROR, "crosvm", fmt, va);
#else
   vfprintf(stderr, fmt, va);
   fputc('\n', stderr);
   fflush(stderr);
#endif
   va_end(va);
}

static void
kgsl_diag_init_once(void)
{
   const char *env = getenv("CROSVM_DRM2KGSL_DIAG");
   g_kgsl_diag.enabled = env && strcmp(env, "1") == 0;
   if (g_kgsl_diag.enabled)
      kgsl_diag_log("KGSL_DIAG enabled");
}

static bool
kgsl_diag_enabled(void)
{
   pthread_once(&g_kgsl_diag.once, kgsl_diag_init_once);
   return g_kgsl_diag.enabled;
}

/* The KGSL flags a guest's memory is imported with: its cache mode, and KGSL_MEMFLAGS_IOCOHERENT, by
 * which every GPU access to it snoops the CPUs' caches. DRM2KGSL_NONCOHERENT (an A/B switch, read once):
 *   unset or 0: coherent always, as before;
 *   1: never -- a measurement of what coherence costs the GPU only: CPU writes a guest keeps in a
 *      cached mapping may then be missed, and the GPU's writes read stale;
 *   2: only where the mapping is cached (MSM_BO_CACHED*, or a cached map_info), as Android's own KGSL
 *      clients import: a write-combined mapping holds nothing in a cache for the GPU to miss.
 * Either only for objects of DRM2KGSL_NONCOHERENT_MIN_KB or more (default 4096: render targets and large
 * textures), so the command streams and small buffers a guest's CPU writes stay coherent and the GPU
 * never runs commands a cache still holds.
 * An iPadOS guest's 2048x2732 frame took 5-6 ms of GPU time whatever the GPU clock (160 MHz 6.6 ms,
 * 1050 MHz 4.7) and the bus level, its frame target 22 MB of coherent guest pages. */
static bool kgsl_parse_u64_env(const char *name, uint64_t *value);

static uint32_t
kgsl_guest_memflags(bool cached, uint64_t size)
{
   static int mode = -1;
   static uint64_t min_kb = 4096;
   if (mode < 0) {
      const char *env = getenv("DRM2KGSL_NONCOHERENT");
      kgsl_parse_u64_env("DRM2KGSL_NONCOHERENT_MIN_KB", &min_kb);
      mode = env && (env[0] == '1' || env[0] == '2') ? env[0] - '0' : 0;
      if (mode)
         _drm_log(VIRGL_LOG_LEVEL_WARNING, "DRM2KGSL_NONCOHERENT=%d from %" PRIu64 " KiB\n", mode, min_kb);
   }
   const bool coherent = mode == 0 || size < (min_kb << 10) || (mode == 2 && cached);
   /* The first few objects imported without coherence, for a log that shows the switch took (the
    * default log level drops drm_log's). */
   static uint32_t logged;
   if (!coherent && p_atomic_inc_return(&logged) <= 8)
      _drm_log(VIRGL_LOG_LEVEL_WARNING, "non-coherent import: %" PRIu64 " KiB, %s\n", size >> 10,
               cached ? "cached" : "write-combined");
   return (coherent ? KGSL_MEMFLAGS_IOCOHERENT : 0) |
      ((cached ? KGSL_CACHEMODE_WRITEBACK : KGSL_CACHEMODE_WRITECOMBINE) << KGSL_CACHEMODE_SHIFT);
}

/* WAITTIMESTAMP_CTXTID is slower than the sync_file path on Adreno 830.
 * Keep the optimization enabled for other GPUs, while allowing explicit A/B
 * overrides without changing the default behavior for existing devices. */
static bool
kgsl_use_wait_timestamp(void)
{
   if (getenv("NCTX_NO_WAITTS"))
      return false;
   if (getenv("NCTX_WAITTS"))
      return true;
   return (g_chip_id & ~UINT64_C(0xff)) != KGSL_A830_CHIP_ID;
}

static void
kgsl_diag_report(const char *where)
{
   const struct kgsl_diag_stats *s = &g_kgsl_diag.stats;

   if (!kgsl_diag_enabled())
      return;

   kgsl_diag_log("KGSL_DIAG where=%s attach=%" PRIu64
           " arena_import=%" PRIu64 " dmabuf_import=%" PRIu64
           " opaque_export=%" PRIu64 " arena_opaque_export=%" PRIu64
           " shmem_blob=%" PRIu64 " paged_blob=%" PRIu64
           " arena_blob=%" PRIu64 " dmabuf_blob=%" PRIu64
           " fence_immediate=%" PRIu64 " fence_queued=%" PRIu64
           " wait=%" PRIu64 " timeout=%" PRIu64 " error=%" PRIu64
           " wait_ms=%" PRIu64,
           where,
           p_atomic_read(&s->attach_calls),
           p_atomic_read(&s->arena_imports),
           p_atomic_read(&s->dmabuf_imports),
           p_atomic_read(&s->opaque_exports),
           p_atomic_read(&s->arena_opaque_exports),
           p_atomic_read(&s->shmem_blob_exports),
           p_atomic_read(&s->paged_blob_exports),
           p_atomic_read(&s->arena_blob_exports),
           p_atomic_read(&s->dmabuf_blob_exports),
           p_atomic_read(&s->immediate_fences),
           p_atomic_read(&s->queued_fences),
           p_atomic_read(&s->wait_calls),
           p_atomic_read(&s->wait_timeouts),
           p_atomic_read(&s->wait_errors),
           p_atomic_read(&s->wait_ns) / 1000000);
}

/* The single VBO shared by every context (see drm2kgsl_renderer_create).  Allocated
 * once at probe and kept alive for the renderer's lifetime by g_keeper_fd (the
 * probe fd is closed by drm_renderer_init; KGSL memory is freed when the last fd
 * of the process closes, so we hold one open).
 */
static uint32_t g_vbo_id;
static int g_keeper_fd = -1;

struct kgsl_arena_extent {
   uint64_t offset;
   uint64_t size;
   uint32_t refs;
   struct kgsl_arena_extent *next;
};

static struct {
   pthread_mutex_t lock;
   bool initialized;
   bool enabled;
   int fd;
   /* Byte offset of the arena inside `fd`.  crosvm's KgslPool is a slice of the
    * one guest_mem memfd, not an fd of its own, so every udmabuf window over the
    * arena has to be biased by this.  Zero for a whole-fd arena. */
   uint64_t fd_offset;
   uint8_t *host_va;
   uint64_t size;
   struct kgsl_arena_extent *free_list;
   struct kgsl_arena_extent *allocations;
} g_blob_arena = {
   .lock = PTHREAD_MUTEX_INITIALIZER,
   .fd = -1,
};

/* Per-context VA slicing: KGSL pagetables are per-process, so every guest
 * process's turnip shares one host VBO.  All guests allocate iovas from the
 * same capset va_start, so concurrent clients (gnome-shell + Xwayland +
 * greeter + ...) clobber each other's VBO bindings — the deterministic
 * CP opcode-0 faults and smashed desktop geometry.  Each context therefore
 * gets a disjoint slice of the VBO, handed to the guest via GET_PARAM
 * (MSM_PARAM_VA_START/VA_SIZE), which the patched guest prefers over the
 * (global) capset values. */
/* Slice geometry is derived once at init from the *actual* VBO size KGSL
 * granted (g_va_size), not hardcoded: the slice *count* scales with the VBO so
 * a larger VA range yields more concurrent contexts rather than a fixed 32.
 * We carve as many slices as fit at KGSL_VA_SLICE_MIN (turnip treats va_size as
 * this context's entire GPU VA budget, so a slice must not shrink below it),
 * capped by KGSL_VA_SLICES, then spread the whole VBO evenly across them.  A
 * 64GB VBO -> 32 x 2GB; a 128GB VBO -> 32 x 4GB; a 256GB VBO -> 32 x 8GB; a 16GB
 * VBO auto-drops to 8 x 2GB instead of starving each context.
 *
 * 32 slices, not the bitmask's 64: a context's slice is all the GPU address space
 * its process gets, and a compositor maps every client's surfaces into its own.
 * An iPadOS render server at 2048x2732 held 1.8 of a 2GB slice at an idle home
 * screen, and the next BO its turnip made found no range: the device was lost.
 * A guest runs 5-15 GPU contexts at once; 32 leaves room and doubles the slice. */
#define KGSL_VA_MAX_SLICES 128
#define KGSL_VA_SLICES     32
#define KGSL_VA_SLICE_MIN  (2ull << 30)
static pthread_mutex_t g_va_slices_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_va_slices_used[KGSL_VA_MAX_SLICES / 64]; /* bitmask; bit i = slice i in use */
static uint64_t g_va_slice_size;  /* per-context slice size (set at init) */
static unsigned g_va_nslices;     /* number of slices carved (<= KGSL_VA_MAX_SLICES) */

static const char dma_heap_path[] = "/dev/dma_heap/system";

/*
 * KGSL object: extends drm_object with KGSL-specific bookkeeping.
 *
 *  - mem_id:     KGSL GPU memory id (from GPUOBJ_IMPORT), used to free and to
 *                identify the child in BIND_RANGES.
 *  - dmabuf_fd:  the exportable backing fd (from dma-heap), handed to get_blob
 *                and mmap'd for GEM_UPLOAD.
 *  - iova:       guest-assigned GPU VA where the BO is bound in the VBO
 *                (0 == not currently bound).
 *  - blob_size:  page-aligned size, i.e. the VA span reserved in the VBO.
 */
struct kgsl_object {
   struct drm_object base;
   uint32_t mem_id;
   int dmabuf_fd;      /* the blob-backing fd: a THP memfd for our BOs, or an
                        * imported dmabuf for external (attach_resource) BOs */
   void *host_map;     /* our own mapping of a memfd BO (kept for the KGSL
                        * useraddr import lifetime; NULL for imported dmabufs) */
   uint64_t host_map_size;
   uint64_t iova;
   uint64_t blob_size;
   uint32_t flags;
   bool exported   : 1;
   bool exportable : 1;
   bool is_shm     : 1; /* backing is a memfd (SHM blob) vs an imported dmabuf */
   bool arena_backed : 1;
   bool pending_dmabuf_import : 1;
   /* GUEST-ALLOC: the guest owns the pages.  GEM_NEW only records iova/size/flags; the object
    * has no mem_id and no backing until get_blob() receives the VMM's dma-buf over those same
    * guest pages.  This inverts the host-allocating path, where the object is complete before
    * the blob exists -- so anything reading mem_id between the two has to tolerate 0. */
   bool guest_alloc : 1;
   uint64_t arena_offset;
   /* Paged arena BO (mem_id == 0): scattered arena backing, stitched to the
    * contiguous iova via multi-entry BIND_RANGES; map is a MAP_FIXED stitch of
    * the arena memfd (owned, munmap on free). */
   struct msm_gem_new_run *runs;
   uint32_t nr_runs;
   uint8_t *map;
};
DEFINE_CAST(drm_object, kgsl_object)

/* KGSL contexts use user-generated timestamps, while the msm protocol exposes
 * its own per-submit fence sequence.  A large guest submit may need several
 * KGSL submissions, so keep the final host timestamp for every guest fence. */
struct kgsl_queue_timestamp_map {
   uint32_t last_host_timestamp;
   uint32_t last_fault_count;
   uint32_t *guest_fences;
   uint32_t *host_timestamps;
   size_t count;
   size_t capacity;
};

static void
kgsl_queue_timestamp_map_free(struct kgsl_queue_timestamp_map *map)
{
   if (!map)
      return;
   free(map->guest_fences);
   free(map->host_timestamps);
   free(map);
}

static void
kgsl_queue_timestamp_map_delete(struct hash_entry *entry)
{
   kgsl_queue_timestamp_map_free(entry->data);
}

static bool
kgsl_queue_timestamp_map_reserve(struct kgsl_queue_timestamp_map *map)
{
   if (map->count < map->capacity)
      return true;

   size_t new_capacity = map->capacity ? map->capacity * 2 : 64;
   size_t bytes = size_mul(new_capacity, sizeof(*map->guest_fences));
   if (new_capacity < map->capacity || bytes == SIZE_MAX ||
       size_mul(new_capacity, sizeof(*map->host_timestamps)) == SIZE_MAX)
      return false;

   uint32_t *guest = realloc(map->guest_fences,
                             new_capacity * sizeof(*map->guest_fences));
   uint32_t *host = realloc(map->host_timestamps,
                            new_capacity * sizeof(*map->host_timestamps));
   if (!guest || !host) {
      /* Keep the original arrays usable if either allocation failed. */
      if (guest)
         map->guest_fences = guest;
      if (host)
         map->host_timestamps = host;
      return false;
   }

   map->guest_fences = guest;
   map->host_timestamps = host;
   map->capacity = new_capacity;
   return true;
}

static bool
kgsl_queue_timestamp_map_append(struct kgsl_queue_timestamp_map *map,
                                 uint32_t guest_fence,
                                 uint32_t host_timestamp)
{
   if (!kgsl_queue_timestamp_map_reserve(map))
      return false;

   map->guest_fences[map->count] = guest_fence;
   map->host_timestamps[map->count] = host_timestamp;
   map->count++;
   map->last_host_timestamp = host_timestamp;
   return true;
}

static bool
kgsl_queue_timestamp_map_lookup(const struct kgsl_queue_timestamp_map *map,
                                uint32_t guest_fence,
                                uint32_t *host_timestamp)
{
   /* Fence values are normally monotonic.  Search backwards so a repeated
    * value (from a malformed guest) resolves to the newest submission. */
   for (size_t i = map->count; i > 0; i--) {
      if (map->guest_fences[i - 1] == guest_fence) {
         *host_timestamp = map->host_timestamps[i - 1];
         return true;
      }
   }
   return false;
}

struct kgsl_context {
   struct drm_context base;

   /* Chosen once at context creation so submissions cannot change mode if the
    * process environment is modified later. */
   bool use_wait_timestamp;

   /* WAIT_FENCE fast-path state. The handler queries the retired timestamp
    * instead of sleeping in WAITTIMESTAMP_CTXTID; if this kernel does not
    * implement that query we must not re-issue a failing ioctl on every guest
    * poll (~250/s), so the failure is latched here and the bounded fallback is
    * used for the rest of the context's life. */
   bool wait_fence_readts_unsupported;
   uint64_t wait_fence_readts_calls;
   uint64_t wait_fence_readts_ready;
   uint64_t wait_fence_fallback_calls;

   struct msm_shmem *shmem;

   /* The per-context VBO that owns the whole guest VA range. */
   uint32_t vbo_id;
   uint64_t vbo_base;

   /* dma-heap fd for exportable backing allocations. */
   int dma_heap_fd;

   /* This context's disjoint VA slice (see g_va_slices_used). */
   uint64_t va_slice_base;
   uint64_t va_slice_size;
   int va_slice_idx;

   /* The blessed arena object (gem_new covering the whole reported VA range):
    * one backing + one bind + one guest map for the context's lifetime; every
    * non-SCANOUT BO afterwards is bookkeeping aliasing into it.  NULL until
    * the guest blesses (legacy guests never do — full per-BO path remains). */
   struct kgsl_object *arena;

   /* blob_id 0 (the msm shmem control buffer) sub-allocated from the
    * pre-shared blob arena instead of its own memfd; the range must be
    * detached before drm_context_deinit() (see kgsl_renderer_destroy). */
   bool shmem_arena_backed;
   uint64_t shmem_arena_offset;

   /* GUEST-ALLOC: the dma-buf the VMM built over the guest's pages for the blob it is about to
    * create, parked here between virgl_renderer_resource_set_guest_blob_fd() and the get_blob()
    * that consumes it.  One slot is enough because those two calls are consecutive on the same
    * (single) command thread; a second set before the first is consumed is a bug, not a queue,
    * and is reported rather than silently dropping an fd. */
   int pending_guest_fd;

   /* The guest hands a guest-allocated BO's pages back to its own allocator once the resource
    * is gone, so a stale VBO range of such a BO maps pages the guest has since given to something
    * else, and a GPU access through it would land there silently.  This context therefore unbinds
    * a freed guest-allocated BO's ranges and clears its slice when it goes (see
    * kgsl_renderer_free_object).  That is safe because a guest releases such a resource only once
    * its submissions are done with it: Linux turnip closes a freed BO's handle after the queue's
    * fence at the free (its zombie VMAs), freedreno passes its BOs to EXECBUFFER so the kernel
    * holds them until the fence, and the iPadOS driver keeps a closed resource until the
    * submissions made before the close finish.  Host-allocated BOs keep the no-unbind rule below.
    * NCTX_KEEP_FREED_RANGES=1 leaves freed guest BOs bound as well (the earlier behavior). */
   bool unbind_freed;

   /* Maps submitqueue-id (== KGSL drawctxt id) to ring_idx. */
   struct hash_table *sq_to_ring_idx_table;

   /* Maps submitqueue-id to the host timestamp sequence used for KGSL. */
   struct hash_table *sq_to_timestamp_table;

   /* Cumulative faults in this guest context, including closed queues. */
   uint64_t fault_count;

   /* When the context's last submissions to a constrained queue were made (CLOCK_MONOTONIC ns, a ring): whether the queue is
    * producing frames at a rate that its constraint is for (kgsl_constraint_now). */
   uint64_t constrained_submits[8];
   unsigned constrained_next;
   bool constraint_on;   /* the constrained queue's KGSL context has its constraint set now (kgsl_constraint_update) */

   /* Whether the guest asked for its fault count (MSM_PARAM_FAULTS): then this context's GPU resets count in the shmem's
    * global_faults (kgsl_note_reset). A guest that reads global_faults from the shmem alone (Linux turnip) never asks, and keeps
    * seeing 0 there. */
   bool report_resets;

   /* NCTX_STREAM_CHECK (diagnostic): the command streams of the last submissions as they were when submitted -- each
    * command and the indirect buffers it calls, one level -- to tell a stream the guest changed while the GPU had not
    * retired it (kgsl_stream_check_verify). */
   struct kgsl_stream_rec {
      uint32_t ts, queue;      /* ts 0: free */
      unsigned n;
      bool retired, dumped;    /* retired: kept until its slot is taken again, for the dump of a later hang */
      uint64_t submit_ns;
      struct { uint64_t iova; uint32_t size; uint8_t *copy; bool ib1; } r[48];
   } stream_recs[24];
   unsigned stream_next;
   unsigned stream_fault_gen;   /* the host's GPU fault count this context last saw (kgsl_fault_generation) */

   struct drm_timeline timelines[];
};
DEFINE_CAST(drm_context, kgsl_context)

static uint32_t
kgsl_queue_timestamp(const struct kgsl_context *kctx, uint32_t queue_id,
                     uint32_t guest_fence)
{
   struct hash_entry *entry = _mesa_hash_table_search(
      kctx->sq_to_timestamp_table, (void *)(uintptr_t)queue_id);
   uint32_t host_timestamp;

   if (entry && kgsl_queue_timestamp_map_lookup(entry->data, guest_fence,
                                                 &host_timestamp))
      return host_timestamp;

   /* Preserve the old behavior for a fence submitted before its map entry was
    * recorded, and for queues created by an older in-process caller. */
   return KGSL_GUEST_TS(guest_fence);
}

/*
 * ---------------------------------------------------------------------------
 * Low-level KGSL helpers
 * ---------------------------------------------------------------------------
 */

static int
kgsl_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret;
}

/* Process-wide: SETPROPERTY of a perc level that this kernel rejects is
 * remembered so later submits skip the failing flavour. */
static pthread_once_t g_pwr_once = PTHREAD_ONCE_INIT;
static mtx_t g_pwr_mutex;
static int g_pwr_kind = KGSL_PWR_KIND_MAX;
static unsigned g_pwr_perc = KGSL_PWR_PERC_DEFAULT;
static bool g_pwr_perc_ok = true;
static bool g_pwr_always;
static unsigned g_pwr_enter = KGSL_PWR_ENTER_DEFAULT;
static unsigned g_pwr_hold_ms = KGSL_PWR_HOLD_MS_DEFAULT;
static uint64_t g_pwr_win_start_ns;
static uint32_t g_pwr_win_subs;
static uint64_t g_pwr_last_hot_ns;
static bool g_pwr_hot;
static bool g_pwr_applied;
static uint32_t g_pwr_last_ctx;
static int g_pwr_last_fd = -1;

static uint64_t
kgsl_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static unsigned
kgsl_env_uint(const char *name, unsigned def)
{
   const char *e = getenv(name);
   if (!e || !e[0])
      return def;
   return (unsigned)atoi(e);
}

static void
kgsl_pwr_init_once(void)
{
   const char *env = getenv("NCTX_PWR_CONSTRAINT");
   mtx_init(&g_pwr_mutex, mtx_plain);
   g_pwr_kind = KGSL_PWR_KIND_MAX;
   g_pwr_perc = KGSL_PWR_PERC_DEFAULT;
   g_pwr_always = false;
   g_pwr_enter = kgsl_env_uint("NCTX_PWR_ENTER", KGSL_PWR_ENTER_DEFAULT);
   g_pwr_hold_ms = kgsl_env_uint("NCTX_PWR_HOLD_MS", KGSL_PWR_HOLD_MS_DEFAULT);
   if (g_pwr_enter < 1)
      g_pwr_enter = 1;
   if (g_pwr_hold_ms < 50)
      g_pwr_hold_ms = 50;
   if (!env || !env[0])
      return;
   if (!strcmp(env, "0") || !strcmp(env, "off")) {
      g_pwr_kind = KGSL_PWR_KIND_OFF;
      return;
   }
   if (!strcmp(env, "always")) {
      g_pwr_always = true;
      return;
   }
   if (!strcmp(env, "max"))
      return;
   if (!strncmp(env, "perc:", 5)) {
      unsigned v = (unsigned)atoi(env + 5);
      g_pwr_kind = KGSL_PWR_KIND_PERC;
      if (v < (unsigned)KGSL_CONSTRAINT_PWR_PERC_MIN)
         v = KGSL_CONSTRAINT_PWR_PERC_MIN;
      if (v > (unsigned)KGSL_CONSTRAINT_PWR_PERC_MAX)
         v = KGSL_CONSTRAINT_PWR_PERC_MAX;
      g_pwr_perc = v;
      return;
   }
   if (!strcmp(env, "perc")) {
      g_pwr_kind = KGSL_PWR_KIND_PERC;
      return;
   }
   drm_log("NCTX_PWR_CONSTRAINT=%s unrecognised; using rate+PWR_MAX", env);
}

static int
kgsl_pwr_set(int fd, uint32_t ctx_id, unsigned type, unsigned level)
{
   struct kgsl_device_constraint_pwrlevel pwr = { .level = level };
   struct kgsl_device_constraint c = {
      .type = type,
      .context_id = ctx_id,
      .data = &pwr,
      .size = type == KGSL_CONSTRAINT_NONE ? 0 : sizeof(pwr),
   };
   struct kgsl_device_getproperty req = {
      .type = KGSL_PROP_PWR_CONSTRAINT,
      .value = &c,
      .sizebytes = sizeof(c),
   };
   if (type == KGSL_CONSTRAINT_NONE) {
      c.data = NULL;
      c.size = 0;
   }
   return kgsl_ioctl(fd, IOCTL_KGSL_SETPROPERTY, &req);
}

static void
kgsl_pwr_apply(int fd, uint32_t ctx_id)
{
   int ret;

   if (g_pwr_kind == KGSL_PWR_KIND_OFF)
      return;

   if (g_pwr_kind == KGSL_PWR_KIND_PERC && g_pwr_perc_ok) {
      ret = kgsl_pwr_set(fd, ctx_id, KGSL_CONSTRAINT_PWRLEVEL, g_pwr_perc);
      if (ret == 0) {
         if (!g_pwr_applied)
            drm_log("PWR_CONSTRAINT perc:%u on ctx %u", g_pwr_perc, ctx_id);
         g_pwr_applied = true;
         g_pwr_last_ctx = ctx_id;
         g_pwr_last_fd = fd;
         return;
      }
      drm_log("PWR_PERC %u rejected (%s); falling back to PWR_MAX",
              g_pwr_perc, strerror(errno));
      g_pwr_perc_ok = false;
   }

   ret = kgsl_pwr_set(fd, ctx_id, KGSL_CONSTRAINT_PWRLEVEL,
                      KGSL_CONSTRAINT_PWR_MAX);
   if (ret == 0) {
      if (!g_pwr_applied)
         drm_log("PWR_CONSTRAINT PWR_MAX on ctx %u", ctx_id);
      g_pwr_applied = true;
      g_pwr_kind = KGSL_PWR_KIND_MAX;
      g_pwr_last_ctx = ctx_id;
      g_pwr_last_fd = fd;
      return;
   }
   drm_log("PWR_CONSTRAINT failed (%s); disabling", strerror(errno));
   g_pwr_kind = KGSL_PWR_KIND_OFF;
}

static void
kgsl_pwr_clear(void)
{
   if (!g_pwr_applied || g_pwr_last_fd < 0)
      return;
   (void)kgsl_pwr_set(g_pwr_last_fd, g_pwr_last_ctx, KGSL_CONSTRAINT_NONE, 0);
   g_pwr_applied = false;
}

/* Process-wide 250 ms GPU_COMMAND window.  Returns whether this cmdbatch
 * should carry KGSL_CMDBATCH_PWR_CONSTRAINT. */
static bool
kgsl_pwr_on_submit(int fd, uint32_t ctx_id)
{
   uint64_t now, hold_ns, elapsed;
   uint32_t rate;
   bool want_hot, was_hot;

   pthread_once(&g_pwr_once, kgsl_pwr_init_once);
   if (g_pwr_kind == KGSL_PWR_KIND_OFF)
      return false;

   mtx_lock(&g_pwr_mutex);
   now = kgsl_now_ns();
   if (g_pwr_always) {
      kgsl_pwr_apply(fd, ctx_id);
      mtx_unlock(&g_pwr_mutex);
      return g_pwr_applied;
   }

   if (!g_pwr_win_start_ns)
      g_pwr_win_start_ns = now;
   g_pwr_win_subs++;
   elapsed = now - g_pwr_win_start_ns;
   if (elapsed >= KGSL_PWR_WIN_NS) {
      rate = (uint32_t)((g_pwr_win_subs * 1000000000ull) / elapsed);
      g_pwr_win_start_ns = now;
      g_pwr_win_subs = 0;
   } else {
      /* Divide by the full 250 ms window while accumulating so a 2-IB DWM
       * repaint burst a few ms after window reset does not compute >250/s and
       * false-trigger PWR_MAX on idle desktop.  Real 3D workloads still trip
       * enter immediately once enough submits land inside the 250 ms window. */
      rate = (uint32_t)((g_pwr_win_subs * 1000000000ull) / KGSL_PWR_WIN_NS);
   }

   was_hot = g_pwr_hot;
   if (rate >= g_pwr_enter) {
      g_pwr_last_hot_ns = now;
      want_hot = true;
   } else {
      hold_ns = (uint64_t)g_pwr_hold_ms * 1000000ull;
      want_hot = g_pwr_hot && g_pwr_last_hot_ns &&
                 (now - g_pwr_last_hot_ns) < hold_ns;
   }

   if (want_hot && !was_hot)
      drm_log("PWR hot ctx %u rate=%u/s", ctx_id, rate);
   else if (!want_hot && was_hot)
      drm_log("PWR cold ctx %u rate=%u/s", ctx_id, rate);
   g_pwr_hot = want_hot;

   if (want_hot)
      kgsl_pwr_apply(fd, ctx_id);
   else
      kgsl_pwr_clear();

   mtx_unlock(&g_pwr_mutex);
   return g_pwr_applied && g_pwr_hot;
}

/* Guest turnip allocates every BO from the VA range returned by GET_PARAM.
 * That range is per renderer context in the KGSL nctx backend, even though
 * the backing VBO is shared by the host process. Keep the check overflow-safe
 * because both endpoints are guest-controlled 64-bit values. */
static bool
kgsl_iova_in_slice(const struct kgsl_context *kctx, uint64_t iova,
                   uint64_t size)
{
   if (!size || size > kctx->va_slice_size || iova < kctx->va_slice_base)
      return false;

   return iova - kctx->va_slice_base <= kctx->va_slice_size - size;
}

static bool
kgsl_relax_slice_checks(void)
{
   return getenv("NCTX_RELAX_SLICE") != NULL;
}

/* The KGSL fault log reports the address actually dereferenced by the GPU,
 * while the submit log reports only the IB start.  During a reproduction we
 * can therefore look for a 64-bit field carrying the fault's low dword.  The
 * default is the low dword from the current 0x31008fd438 fault; override it
 * with NCTX_IB_FAULT_LO32=0x... for a later fault. */
static bool
kgsl_nctx_fault_low32(uint32_t *out)
{
   const char *value = getenv("NCTX_IB_FAULT_LO32");
   if (!value || !*value)
      value = "0x008fd438";

   char *end = NULL;
   errno = 0;
   unsigned long long parsed = strtoull(value, &end, 0);
   if (errno || end == value || *end || parsed > UINT32_MAX)
      return false;

   *out = (uint32_t)parsed;
   return true;
}

static int
kgsl_va_slice_claim(void)
{
   int idx = -1;

   pthread_mutex_lock(&g_va_slices_lock);
   for (unsigned i = 0; i < g_va_nslices; i++) {
      uint64_t bit = 1ull << (i & 63u);
      if (!(g_va_slices_used[i >> 6] & bit)) {
         idx = (int)i;
         g_va_slices_used[i >> 6] |= bit;
         break;
      }
   }
   pthread_mutex_unlock(&g_va_slices_lock);

   return idx;
}

static void
kgsl_va_slice_release(struct kgsl_context *kctx)
{
   if (kctx->va_slice_idx < 0 || (unsigned)kctx->va_slice_idx >= KGSL_VA_MAX_SLICES)
      return;

   pthread_mutex_lock(&g_va_slices_lock);
   g_va_slices_used[(unsigned)kctx->va_slice_idx >> 6] &= ~(1ull << ((unsigned)kctx->va_slice_idx & 63u));
   pthread_mutex_unlock(&g_va_slices_lock);
   kctx->va_slice_idx = -1;
}

static int
kgsl_getprop(int fd, unsigned int type, void *value, size_t size)
{
   struct kgsl_device_getproperty req = {
      .type = type,
      .value = value,
      .sizebytes = size,
   };
   return kgsl_ioctl(fd, IOCTL_KGSL_DEVICE_GETPROPERTY, &req);
}

/* Clean+invalidate [va, va+len) to the point of coherency.  DC CIVAC is
 * EL0-legal under SCTLR_EL1.UCI (Linux sets it), and arm64 D-caches are PIPT,
 * so this scrubs every alias of the underlying pages — including lines the
 * kernel dirtied while zero-filling fresh shmem folios. */
static void
kgsl_cache_clean_inv(void *va, size_t len)
{
#if defined(__aarch64__)
   uint64_t ctr;
   __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
   size_t line = 4u << ((ctr >> 16) & 0xf); /* DminLine, in bytes */
   uintptr_t p = (uintptr_t)va & ~(uintptr_t)(line - 1);
   uintptr_t end = (uintptr_t)va + len;
   for (; p < end; p += line)
      __asm__ volatile("dc civac, %0" ::"r"(p) : "memory");
   __asm__ volatile("dsb sy" ::: "memory");
#else
   (void)va;
   (void)len;
#endif
}

static bool
kgsl_parse_u64_env(const char *name, uint64_t *value)
{
   const char *str = getenv(name);
   if (!str || !*str)
      return false;

   char *end = NULL;
   errno = 0;
   unsigned long long parsed = strtoull(str, &end, 0);
   if (errno || !end || *end)
      return false;
   *value = parsed;
   return true;
}

static bool
kgsl_blob_arena_init(void)
{
   pthread_mutex_lock(&g_blob_arena.lock);
   if (g_blob_arena.initialized) {
      bool enabled = g_blob_arena.enabled;
      pthread_mutex_unlock(&g_blob_arena.lock);
      return enabled;
   }

   g_blob_arena.initialized = true;
   uint64_t fd_value, host_va, size;
   if (!kgsl_parse_u64_env("CROSVM_DRM2KGSL_ARENA_FD", &fd_value) ||
       !kgsl_parse_u64_env("CROSVM_DRM2KGSL_ARENA_HOST_VA", &host_va) ||
       !kgsl_parse_u64_env("CROSVM_DRM2KGSL_ARENA_SIZE", &size) ||
       fd_value > INT32_MAX || !host_va || !size ||
       (host_va | size) & (getpagesize() - 1) ||
       fcntl((int)fd_value, F_GETFD) < 0) {
      pthread_mutex_unlock(&g_blob_arena.lock);
      return false;
   }

   /* Optional: absent means the arena owns the whole fd. */
   uint64_t fd_offset = 0;
   kgsl_parse_u64_env("CROSVM_DRM2KGSL_ARENA_FD_OFFSET", &fd_offset);
   if (fd_offset & (getpagesize() - 1)) {
      drm_err("arena fd_offset 0x%" PRIx64 " is not page aligned", fd_offset);
      pthread_mutex_unlock(&g_blob_arena.lock);
      return false;
   }

   /* Never hand out the first 2 MiB.  The Gunyah RM rejects a memparcel whose
    * base is the base of the SHARE window it lives in, so a BO landing at arena
    * offset 0 fails to share -- the same defect the gfxstream HostVisiblePool
    * reserves kBaseGuardBytes for, and the same one the virtio-gpu BAR guard
    * exists for. Two MiB is cheap next to a pool measured in GiB. */
   const uint64_t base_guard = 2ull << 20;
   if (size <= base_guard) {
      drm_err("arena size 0x%" PRIx64 " is not larger than the base guard", size);
      pthread_mutex_unlock(&g_blob_arena.lock);
      return false;
   }

   struct kgsl_arena_extent *extent = calloc(1, sizeof(*extent));
   if (!extent) {
      pthread_mutex_unlock(&g_blob_arena.lock);
      return false;
   }
   extent->offset = base_guard;
   extent->size = size - base_guard;
   g_blob_arena.fd = (int)fd_value;
   g_blob_arena.fd_offset = fd_offset;
   g_blob_arena.host_va = (uint8_t *)(uintptr_t)host_va;
   g_blob_arena.size = size;
   g_blob_arena.free_list = extent;
   g_blob_arena.enabled = true;
   pthread_mutex_unlock(&g_blob_arena.lock);

   drm_log("pre-shared blob arena: fd=%d fd_offset=0x%" PRIx64 " host_va=%p "
           "size=0x%" PRIx64 " (first 0x%" PRIx64 " reserved)",
           g_blob_arena.fd, g_blob_arena.fd_offset, g_blob_arena.host_va,
           g_blob_arena.size, base_guard);
   return true;
}

static bool
kgsl_blob_arena_alloc(uint64_t size, uint64_t *out_offset)
{
   if (!kgsl_blob_arena_init())
      return false;

   size = ALIGN_POT(size, getpagesize());
   struct kgsl_arena_extent *allocation = calloc(1, sizeof(*allocation));
   if (!allocation)
      return false;

   pthread_mutex_lock(&g_blob_arena.lock);
   struct kgsl_arena_extent **link = &g_blob_arena.free_list;
   while (*link && (*link)->size < size)
      link = &(*link)->next;
   if (!*link) {
      pthread_mutex_unlock(&g_blob_arena.lock);
      free(allocation);
      return false;
   }

   struct kgsl_arena_extent *extent = *link;
   *out_offset = extent->offset;
   extent->offset += size;
   extent->size -= size;
   if (!extent->size) {
      *link = extent->next;
      free(extent);
   }

   allocation->offset = *out_offset;
   allocation->size = size;
   allocation->refs = 1;
   allocation->next = g_blob_arena.allocations;
   g_blob_arena.allocations = allocation;
   pthread_mutex_unlock(&g_blob_arena.lock);
   drm_dbg("arena alloc off=0x%" PRIx64 " size=0x%" PRIx64 " refs=1",
           *out_offset, size);
   return true;
}

static bool
kgsl_blob_arena_retain(uint64_t offset, uint64_t size)
{
   size = ALIGN_POT(size, getpagesize());
   pthread_mutex_lock(&g_blob_arena.lock);
   struct kgsl_arena_extent *allocation = g_blob_arena.allocations;
   while (allocation &&
          (allocation->offset != offset || allocation->size != size))
      allocation = allocation->next;
   if (!allocation) {
      pthread_mutex_unlock(&g_blob_arena.lock);
      drm_err("arena retain unknown range off=0x%" PRIx64 " size=0x%" PRIx64,
              offset, size);
      return false;
   }

   uint32_t refs = ++allocation->refs;
   pthread_mutex_unlock(&g_blob_arena.lock);
   drm_dbg("arena retain off=0x%" PRIx64 " size=0x%" PRIx64 " refs=%u",
           offset, size, refs);
   return true;
}

static void
kgsl_blob_arena_free(uint64_t offset, uint64_t size)
{
   size = ALIGN_POT(size, getpagesize());

   pthread_mutex_lock(&g_blob_arena.lock);
   struct kgsl_arena_extent **allocation_link = &g_blob_arena.allocations;
   while (*allocation_link &&
          ((*allocation_link)->offset != offset ||
           (*allocation_link)->size != size))
      allocation_link = &(*allocation_link)->next;
   if (!*allocation_link) {
      pthread_mutex_unlock(&g_blob_arena.lock);
      drm_err("arena release unknown range off=0x%" PRIx64 " size=0x%" PRIx64,
              offset, size);
      return;
   }

   struct kgsl_arena_extent *extent = *allocation_link;
   if (--extent->refs) {
      uint32_t refs = extent->refs;
      pthread_mutex_unlock(&g_blob_arena.lock);
      drm_dbg("arena release off=0x%" PRIx64 " size=0x%" PRIx64 " refs=%u",
              offset, size, refs);
      return;
   }
   *allocation_link = extent->next;
   extent->next = NULL;

   struct kgsl_arena_extent **link = &g_blob_arena.free_list;
   while (*link && (*link)->offset < offset)
      link = &(*link)->next;
   extent->next = *link;
   *link = extent;

   if (extent->next && extent->offset + extent->size == extent->next->offset) {
      struct kgsl_arena_extent *next = extent->next;
      extent->size += next->size;
      extent->next = next->next;
      free(next);
   }

   struct kgsl_arena_extent *prev = NULL;
   for (struct kgsl_arena_extent *it = g_blob_arena.free_list;
        it && it != extent; it = it->next)
      prev = it;
   if (prev && prev->offset + prev->size == extent->offset) {
      prev->size += extent->size;
      prev->next = extent->next;
      free(extent);
   }
   pthread_mutex_unlock(&g_blob_arena.lock);
   drm_dbg("arena release off=0x%" PRIx64 " size=0x%" PRIx64 " refs=0",
           offset, size);
}

/* Allocate an exportable dmabuf from the system dma-heap. */
static int
kgsl_dma_heap_alloc(int heap_fd, uint64_t size)
{
   struct dma_heap_allocation_data alloc = {
      .len = size,
      .fd_flags = O_RDWR | O_CLOEXEC,
   };

   if (kgsl_ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc)) {
      drm_err("DMA_HEAP_IOCTL_ALLOC(%" PRIu64 ") failed: %s", size, strerror(errno));
      return -1;
   }

   return alloc.fd;
}

/*
 * Allocate BO backing that crosvm's GuestAccept share can pin.  The share does
 * pin_user_pages_fast(FOLL_LONGTERM), which fails on ZONE_MOVABLE pages; this
 * device has no unmovable zone to migrate to.  A shmem THP (2 MiB) faulted here
 * is served by the gh_hugepage_reserve pool -> non-movable -> pinnable.  We back
 * the BO with a memfd (so it has an fd for the blob), fault it as a huge page,
 * and import it into KGSL by user address.  Returns the KGSL memory id (0 on
 * failure) and, on success, *out_memfd / *out_map / *out_map_size.
 */
/* Import a dmabuf into KGSL, returning its GPU memory id (0 on failure). */
static uint32_t
kgsl_import_dmabuf(int fd, int dmabuf_fd, uint32_t kgsl_flags)
{
   struct kgsl_gpuobj_import_dma_buf priv = {
      .fd = dmabuf_fd,
   };
   struct kgsl_gpuobj_import req = {
      .priv = (uintptr_t)&priv,
      .priv_len = sizeof(priv),
      .flags = kgsl_flags,
      .type = KGSL_USER_MEM_TYPE_DMABUF,
   };

   if (kgsl_ioctl(fd, IOCTL_KGSL_GPUOBJ_IMPORT, &req)) {
      drm_err("GPUOBJ_IMPORT failed: %s", strerror(errno));
      return 0;
   }

   return req.id;
}

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

static pthread_mutex_t g_udmabuf_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_udmabuf_fd = -1;

static int
kgsl_get_udmabuf_fd(void)
{
   int fd = p_atomic_read(&g_udmabuf_fd);
   if (fd >= 0)
      return fd;

   pthread_mutex_lock(&g_udmabuf_lock);
   fd = p_atomic_read(&g_udmabuf_fd);
   if (fd < 0) {
      int opened = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
      if (opened >= 0) {
         p_atomic_set(&g_udmabuf_fd, opened);
         fd = opened;
      } else {
         int saved_errno = errno;
         pthread_mutex_unlock(&g_udmabuf_lock);
         errno = saved_errno;
         return -1;
      }
   }
   pthread_mutex_unlock(&g_udmabuf_lock);
   return fd;
}
/*
 * Allocate BO backing store that crosvm's GuestAccept share can actually pin.
 *
 * dma-heap / plain shmem memory is ZONE_MOVABLE; crosvm shares blobs with
 * pin_user_pages_fast(FOLL_LONGTERM), which refuses movable pages (EFAULT).
 * Instead we collapse a sealed memfd into a single order-9 (2MB) folio the same
 * way gfxstream's RingBlob pool does: fault it through a PMD-aligned mapping and
 * MADV_COLLAPSE.  The in-process collapse allocation is what gh_hugepage_reserve
 * intercepts, so the folio comes from the module's non-movable reserve pool
 * (plain MADV_HUGEPAGE + fault is NOT intercepted for shmem and stays movable).
 * The memfd itself becomes the guest-shared SHM blob; a transient udmabuf view
 * of it is imported into KGSL for GPU access (see below).
 *
 * Returns the KGSL memory id (0 on failure); *out_dmabuf gets the memfd.
 */
static uint32_t
kgsl_alloc_thp_bo(int fd, uint64_t size, uint32_t kgsl_flags, int *out_dmabuf)
{
   uint64_t map_size = ALIGN_POT(size, 0x200000); /* 2 MiB for the THP path */

   int memfd = syscall(__NR_memfd_create, "kgsl-bo",
                       MFD_CLOEXEC | MFD_ALLOW_SEALING);
   if (memfd < 0) {
      drm_err("memfd_create failed: %s", strerror(errno));
      return 0;
   }
   if (ftruncate(memfd, map_size) ||
       fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK)) {  /* udmabuf requires it */
      drm_err("ftruncate/seal(%" PRIu64 ") failed: %s", map_size, strerror(errno));
      close(memfd);
      return 0;
   }

   /* Collapse each 2MB chunk into a reserve-pool order-9 folio before the
    * udmabuf GUP-pins it.  Reserve map_size + 2MB, carve out a PMD-aligned
    * window, map the memfd there, MADV_HUGEPAGE + fault + MADV_COLLAPSE.  The
    * folio persists in the shmem page cache after the temp mapping is torn down.
    */
   void *rsv = mmap(NULL, map_size + 0x200000, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   if (rsv == MAP_FAILED) {
      drm_err("reserve mmap failed: %s", strerror(errno));
      close(memfd);
      return 0;
   }
   uintptr_t aligned_addr =
      ((uintptr_t)rsv + 0x200000 - 1) & ~(uintptr_t)(0x200000 - 1);
   void *aligned = mmap((void *)aligned_addr, map_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED, memfd, 0);
   if (aligned != MAP_FAILED) {
      madvise(aligned, map_size, MADV_HUGEPAGE);
      memset(aligned, 0, map_size);
      madvise(aligned, map_size, MADV_COLLAPSE);
      /* Evict our zero-fill from the (PIPT) CPU caches to PoC.  The guest maps
       * most BOs write-combine, so its writes go straight to DRAM; any clean
       * zero lines left here (from this memset or the kernel's page clearing)
       * alias those writes and are exactly what the host CPU and the
       * IO-coherent GPU keep snooping — CP then executes zeros (type-0 write
       * to reg 0 -> AHB error + opcode-0 fault, the glmark2 DEVICE LOST). */
      kgsl_cache_clean_inv(aligned, map_size);
   }
   munmap(rsv, map_size + 0x200000);

   /* Import a *transient* udmabuf view of the collapsed memfd into KGSL for GPU
    * access.  Split rationale: KGSL needs a dmabuf (useraddr import EINVALs
    * here), but crosvm must GuestAccept-share the *memfd* (SHM) not the udmabuf
    * — udmabuf VMAs are VM_PFNMAP, so crosvm's pin_user_pages_fast(FOLL_LONGTERM)
    * EFAULTs on them; a shmem memfd mapping pins fine.  Both fds reference the
    * same non-movable reserve folio, so the BO stays zero-copy.  KGSL's dma_buf
    * attachment holds a ref to the udmabuf, so its fd can close after import.
    */
   int udev = kgsl_get_udmabuf_fd();
   if (udev < 0) {
      drm_err("open /dev/udmabuf failed: %s", strerror(errno));
      close(memfd);
      return 0;
   }
   struct udmabuf_create uc = {
      .memfd = memfd,
      .flags = UDMABUF_FLAGS_CLOEXEC,
      .offset = 0,
      .size = map_size,
   };
   int udmabuf = ioctl(udev, UDMABUF_CREATE, &uc);
   if (udmabuf < 0) {
      drm_err("UDMABUF_CREATE failed: %s", strerror(errno));
      close(memfd);
      return 0;
   }

   uint32_t mem_id = kgsl_import_dmabuf(fd, udmabuf, kgsl_flags);
   close(udmabuf);  /* KGSL's dma_buf attachment keeps the pages */
   if (!mem_id) {
      close(memfd);
      return 0;
   }

   *out_dmabuf = memfd;  /* SHM handle crosvm hands to the guest */
   return mem_id;
}

/* A udmabuf covering exactly [offset, offset+size) of the arena.  Every arena
 * consumer goes through this so the fd_offset bias is applied in one place: on a
 * crosvm KgslPool the arena is a slice of the guest_mem memfd, so a window built
 * at the raw arena offset would land somewhere in guest RAM. */
static int
kgsl_arena_window(uint64_t offset, uint64_t size)
{
   int udev = kgsl_get_udmabuf_fd();
   if (udev < 0) {
      drm_err("open /dev/udmabuf failed: %s", strerror(errno));
      return -1;
   }
   struct udmabuf_create uc = {
      .memfd = g_blob_arena.fd,
      .flags = UDMABUF_FLAGS_CLOEXEC,
      .offset = g_blob_arena.fd_offset + offset,
      .size = size,
   };
   int udmabuf = ioctl(udev, UDMABUF_CREATE, &uc);
   if (udmabuf < 0) {
      drm_err("UDMABUF_CREATE(arena off=0x%" PRIx64 " fd_off=0x%" PRIx64
              " size=0x%" PRIx64 ") failed: %s",
              offset, g_blob_arena.fd_offset, size, strerror(errno));
      return -1;
   }
   return udmabuf;
}

static uint32_t
kgsl_alloc_arena_bo(int fd, uint64_t size, uint32_t kgsl_flags,
                    uint64_t *out_offset)
{
   uint64_t offset;
   if (!kgsl_blob_arena_alloc(size, &offset)) {
      drm_err("pre-shared blob arena exhausted (request=0x%" PRIx64 ")", size);
      return 0;
   }

   uint8_t *host_ptr = g_blob_arena.host_va + offset;
   memset(host_ptr, 0, size);
   kgsl_cache_clean_inv(host_ptr, size);

   int udmabuf = kgsl_arena_window(offset, size);
   if (udmabuf < 0) {
      kgsl_blob_arena_free(offset, size);
      return 0;
   }

   uint32_t mem_id = kgsl_import_dmabuf(fd, udmabuf, kgsl_flags);
   close(udmabuf);
   if (!mem_id) {
      kgsl_blob_arena_free(offset, size);
      return 0;
   }

   *out_offset = offset;
   return mem_id;
}

static void
kgsl_free_gpuobj(int fd, uint32_t mem_id)
{
   struct kgsl_gpuobj_free req = { .id = mem_id };
   kgsl_ioctl(fd, IOCTL_KGSL_GPUOBJ_FREE, &req);
}

/*
 * Import an existing sub-region [offset, offset+size) of the pre-shared arena
 * as its own KGSL mem_id, via a udmabuf window over the arena memfd.  Unlike
 * kgsl_alloc_arena_bo() this does NOT reserve the range from the arena
 * free-list and does NOT scrub it — the range is already owned & populated by
 * the exporting context; we only need a second KGSL handle so a second context
 * can bind the same pages at its own iova (cross-context dmabuf import).  The
 * The caller also retains the source allocation while the imported object is
 * alive.  This prevents source-context teardown from returning a range that is
 * still mapped by another context.
 */
static uint32_t
kgsl_import_arena_region(int fd, uint64_t offset, uint64_t size,
                         uint32_t kgsl_flags)
{
   int udmabuf = kgsl_arena_window(offset, size);
   if (udmabuf < 0)
      return 0;

   uint32_t mem_id = kgsl_import_dmabuf(fd, udmabuf, kgsl_flags);
   close(udmabuf);
   return mem_id;
}

/*
 * Bind (op == KGSL_GPUMEM_RANGE_OP_BIND) or unbind a child object into this
 * context's VBO at the guest-chosen iova.  This is what makes the BO visible
 * to the GPU at exactly the address the guest baked into its cmdstreams.
 */
static int
kgsl_vbo_op(struct kgsl_context *kctx, uint32_t child_id, uint64_t iova,
            uint64_t size, uint32_t op)
{
   if (!kgsl_iova_in_slice(kctx, iova, size)) {
      drm_err("iova 0x%" PRIx64 " (size 0x%" PRIx64
              ") outside ctx slice %d [0x%" PRIx64 ", 0x%" PRIx64 ")",
              iova, size, kctx->va_slice_idx, kctx->va_slice_base,
              kctx->va_slice_base + kctx->va_slice_size);
      if (!kgsl_relax_slice_checks())
         return -EINVAL;
   }

   if (size > g_va_size || iova < kctx->vbo_base ||
       iova - kctx->vbo_base > g_va_size - size) {
      drm_err("iova 0x%" PRIx64 " (size 0x%" PRIx64 ") outside VBO [0x%" PRIx64
              ", 0x%" PRIx64 ")", iova, size, kctx->vbo_base,
              kctx->vbo_base + g_va_size);
      return -EINVAL;
   }

   struct kgsl_gpumem_bind_range range = {
      .child_offset = 0,
      .target_offset = iova - kctx->vbo_base,
      .length = size,
      .child_id = child_id,
      .op = op,
   };
   struct kgsl_gpumem_bind_ranges req = {
      .ranges = (uintptr_t)&range,
      .ranges_nents = 1,
      .ranges_size = sizeof(range),
      .id = kctx->vbo_id,
      .flags = 0, /* synchronous */
      .fence_id = 0,
   };

   if (kgsl_ioctl(kctx->base.fd, IOCTL_KGSL_GPUMEM_BIND_RANGES, &req)) {
      drm_err("BIND_RANGES(op=%u, child=%u, off=0x%" PRIx64 ") failed: %s",
              op, child_id, iova - kctx->vbo_base, strerror(errno));
      return -errno;
   }

   return 0;
}

static inline int
kgsl_vbo_bind(struct kgsl_context *kctx, struct kgsl_object *obj, uint64_t iova)
{
   int ret = kgsl_vbo_op(kctx, obj->mem_id, iova, obj->blob_size,
                         KGSL_GPUMEM_RANGE_OP_BIND);
   if (!ret)
      obj->iova = iova;
   return ret;
}

static inline void
kgsl_vbo_unbind(UNUSED struct kgsl_context *kctx, UNUSED struct kgsl_object *obj)
{
   if (!obj->iova)
      return;
   kgsl_vbo_op(kctx, obj->mem_id, obj->iova, obj->blob_size,
               KGSL_GPUMEM_RANGE_OP_UNBIND);
   obj->iova = 0;
}

/* Stitch a paged-arena BO's scattered runs to its contiguous iova with a
 * single multi-entry BIND_RANGES against the arena child. */
static int
kgsl_vbo_bind_runs(struct kgsl_context *kctx, struct kgsl_object *obj,
                   uint64_t iova)
{
   if (!kgsl_iova_in_slice(kctx, iova, obj->blob_size)) {
      drm_err("paged BO iova 0x%" PRIx64 " (size 0x%" PRIx64
              ") outside ctx slice %d [0x%" PRIx64 ", 0x%" PRIx64 ")",
              iova, obj->blob_size, kctx->va_slice_idx, kctx->va_slice_base,
              kctx->va_slice_base + kctx->va_slice_size);
      if (!kgsl_relax_slice_checks())
         return -EINVAL;
   }

   if (obj->blob_size > g_va_size || iova < kctx->vbo_base ||
       iova - kctx->vbo_base > g_va_size - obj->blob_size) {
      drm_err("iova 0x%" PRIx64 " (size 0x%" PRIx64 ") outside VBO", iova,
              obj->blob_size);
      return -EINVAL;
   }

   struct kgsl_gpumem_bind_range *ranges =
      calloc(obj->nr_runs, sizeof(*ranges));
   if (!ranges)
      return -ENOMEM;

   uint64_t off = 0;
   for (uint32_t i = 0; i < obj->nr_runs; i++) {
      ranges[i] = (struct kgsl_gpumem_bind_range) {
         .child_offset = obj->runs[i].arena_off,
         .target_offset = (iova + off) - kctx->vbo_base,
         .length = obj->runs[i].len,
         .child_id = kctx->arena->mem_id,
         .op = KGSL_GPUMEM_RANGE_OP_BIND,
      };
      off += obj->runs[i].len;
   }

   struct kgsl_gpumem_bind_ranges req = {
      .ranges = (uintptr_t)ranges,
      .ranges_nents = obj->nr_runs,
      .ranges_size = sizeof(*ranges),
      .id = kctx->vbo_id,
      .flags = 0, /* synchronous */
   };

   int ret = kgsl_ioctl(kctx->base.fd, IOCTL_KGSL_GPUMEM_BIND_RANGES, &req);
   free(ranges);
   if (ret) {
      drm_err("BIND_RANGES(%u runs @ 0x%" PRIx64 ") failed: %s", obj->nr_runs,
              iova, strerror(errno));
      return -errno;
   }
   return 0;
}

/*
 * ---------------------------------------------------------------------------
 * Object lifecycle
 * ---------------------------------------------------------------------------
 */

static struct kgsl_object *
kgsl_object_create(uint32_t mem_id, int dmabuf_fd, uint32_t flags,
                   uint64_t size, uint64_t blob_size)
{
   struct kgsl_object *obj = calloc(1, sizeof(*obj));
   if (!obj)
      return NULL;

   obj->base.handle = mem_id; /* mirror for symmetry with msm's gem handle */
   obj->base.size = size;
   obj->mem_id = mem_id;
   obj->dmabuf_fd = dmabuf_fd;
   obj->flags = flags;
   obj->blob_size = blob_size;

   return obj;
}

/* Attachment keeps the dma-buf alive. A context that only opens a shared
 * resource need not establish a GPU mapping until it uses the object. */
static bool
kgsl_finish_dmabuf_import(struct kgsl_context *kctx, struct kgsl_object *obj)
{
   if (!obj->pending_dmabuf_import)
      return true;

   obj->mem_id = kgsl_import_dmabuf(kctx->base.fd, obj->dmabuf_fd, 0);
   if (!obj->mem_id)
      return false;

   obj->base.handle = obj->mem_id;
   obj->pending_dmabuf_import = false;
   if (kgsl_diag_enabled())
      p_atomic_inc(&g_kgsl_diag.stats.dmabuf_imports);
   return true;
}

static struct kgsl_object *
kgsl_object_from_res_id(struct kgsl_context *kctx, uint32_t res_id)
{
   struct drm_object *dobj = drm_context_get_object_from_res_id(&kctx->base, res_id);
   return dobj ? to_kgsl_object(dobj) : NULL;
}

static struct kgsl_object *
kgsl_object_from_blob_id(struct kgsl_context *kctx, uint64_t blob_id)
{
   struct drm_object *dobj =
      drm_context_retrieve_object_from_blob_id(&kctx->base, blob_id);
   return dobj ? to_kgsl_object(dobj) : NULL;
}

static void
kgsl_renderer_free_object(struct drm_context *dctx, struct drm_object *dobj)
{
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct kgsl_object *obj = to_kgsl_object(dobj);

   /* Note: no explicit VBO unbind here (see kgsl_ccmd_gem_set_iova) — a bind
    * holds its own reference on the child, so pages stay mapped for any
    * in-flight submit until the guest reuses the VA. */

   if (obj->pending_dmabuf_import) {
      close(obj->dmabuf_fd);
      free(obj);
      return;
   }

   /* Paged arena BO: bookkeeping + the stitched host view only. */
   if (!obj->mem_id) {
      if (obj->map)
         munmap(obj->map, obj->blob_size);
      free(obj->runs);
      free(obj);
      return;
   }

   if (obj == kctx->arena)
      kctx->arena = NULL;

   if (obj->arena_backed) {
      kgsl_free_gpuobj(dctx->fd, obj->mem_id);
      kgsl_blob_arena_free(obj->arena_offset, obj->blob_size);
      free(obj);
      return;
   }

   /* obj->map aliases host_map for our memfd BOs -- only free a distinct one. */
   if (obj->map && obj->map != obj->host_map)
      munmap(obj->map, obj->blob_size);

   /* A guest-allocated BO in a context that unbinds them: every range of it in this context's
    * slice goes before the free (an unbind names its child, so a BO bound since over part of the
    * range keeps its own), and a later access through a stale VA reads KGSL's zero page instead
    * of pages the guest reused.  The guest has waited for this context's submissions first. */
   if (kctx->unbind_freed && obj->guest_alloc)
      kgsl_vbo_op(kctx, obj->mem_id, kctx->va_slice_base, kctx->va_slice_size,
                  KGSL_GPUMEM_RANGE_OP_UNBIND);

   kgsl_free_gpuobj(dctx->fd, obj->mem_id); /* releases the useraddr pin first */

   if (obj->host_map)
      munmap(obj->host_map, obj->host_map_size);
   if (obj->dmabuf_fd >= 0)
      close(obj->dmabuf_fd);

   free(obj);
}

/*
 * ---------------------------------------------------------------------------
 * msm ccmd handlers -> KGSL
 * ---------------------------------------------------------------------------
 */

static void *
kgsl_ctx_rsp(struct kgsl_context *kctx, const struct vdrm_ccmd_req *hdr, size_t len)
{
   return drm_context_rsp(&kctx->base, hdr, len);
}

static int
kgsl_ccmd_nop(UNUSED struct drm_context *dctx, UNUSED struct vdrm_ccmd_req *hdr)
{
   return 0;
}

static int
kgsl_query_faults(struct kgsl_context *kctx, uint64_t *value)
{
   /* KGSL can force-retire a faulted drawobj and replay later submissions.
    * A later userspace fence write therefore does not prove fault-free
    * execution. Query only this guest's owned contexts, never global sysfs
    * counters (which also include unrelated Android applications).
    * Called on the serialized command path, like queue create/close. */
   hash_table_foreach(kctx->sq_to_timestamp_table, entry) {
      struct kgsl_queue_timestamp_map *map = entry->data;
      struct kgsl_context_property_fault faults = { 0 };
      struct kgsl_context_property property = {
         .data = (uintptr_t)&faults,
         .size = sizeof(faults),
         .type = KGSL_CONTEXT_PROP_FAULTS,
         .contextid = (uintptr_t)entry->key,
      };
      int ret = kgsl_getprop(kctx->base.fd, KGSL_PROP_CONTEXT_PROPERTY,
                            &property, sizeof(property));
      if (ret)
         return -errno;

      uint32_t count = (uint32_t)faults.faults;
      if (count != map->last_fault_count) {
         kctx->fault_count += (uint32_t)(count - map->last_fault_count);
         map->last_fault_count = count;
         drm_err("GPU fault queue=%u timestamp=%u count=%u",
                 property.contextid, faults.timestamp, count);
      }
   }
   if (kctx->shmem)
      kctx->shmem->global_faults = (uint32_t)kctx->fault_count;
   *value = kctx->fault_count;
   return 0;
}

/* Map an MSM_PARAM_* to the value the guest expects, from cached KGSL props. */
static uint64_t
kgsl_msm_param(struct kgsl_context *kctx, uint32_t param)
{
   switch (param) {
   case MSM_PARAM_GPU_ID:      return g_gpu_id;
   case MSM_PARAM_CHIP_ID:     return g_chip_id;
   case MSM_PARAM_MAX_FREQ:    return g_max_freq;
   case MSM_PARAM_GMEM_SIZE:   return g_gmem_size;
   case MSM_PARAM_GMEM_BASE:   return g_gmem_base;
   case MSM_PARAM_VA_START:    return kctx->va_slice_base;
   case MSM_PARAM_VA_SIZE:     return kctx->va_slice_size;
   case MSM_PARAM_PRIORITIES:  return g_nr_timelines; /* == MSM_PARAM_NR_RINGS */
   case MSM_PARAM_HIGHEST_BANK_BIT: return g_highest_bank_bit;
   case MSM_PARAM_UCHE_TRAP_BASE:   return g_uche_trap_base;
   case MSM_PARAM_TIMESTAMP: {
      /* Report a monotonic 19.2 MHz counter matching Adreno's always-on timer
       * so freedreno GL_ARB_timer_query / glGetInteger64v(GL_TIMESTAMP) work. */
      struct timespec ts;
      if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
         return ((uint64_t)ts.tv_sec * 19200000ULL) +
                ((uint64_t)ts.tv_nsec * 192ULL / 10000ULL);
      return 0;
   }
   default:
      drm_dbg("unhandled MSM_PARAM %u", param);
      return 0;
   }
}

/* Count a GPU reset KGSL blamed on a queue's context since the last submission (KGSL_PROP_GPU_RESET_STAT, which clears it) in the
 * shmem's global_faults, as msm counts a context's faults for MSM_PARAM_FAULTS; an innocent context's reset does not count, as
 * turnip's KGSL backend has it. Nothing else tells a guest: KGSL skips a reset context's later work and still retires its
 * timestamps, so each fence after it signals at once with nothing drawn (an iPadOS guest on an Adreno 840 ran GFXBench Aztec at
 * 1300 fps after one CP fault, and reported it). */
static void
kgsl_note_reset(struct kgsl_context *kctx, uint32_t drawctxt_id)
{
   uint32_t status = drawctxt_id;
   if (kgsl_getprop(kctx->base.fd, KGSL_PROP_GPU_RESET_STAT, &status, sizeof(status)) ||
       status == KGSL_CTX_STAT_NO_ERROR || status == KGSL_CTX_STAT_INNOCENT_CONTEXT_RESET_EXT)
      return;
   /* in fault_count, which kgsl_query_faults also adds to and writes to global_faults whole */
   kctx->fault_count++;
   kctx->shmem->global_faults = (uint32_t)kctx->fault_count;
   drm_err("queue %u: the GPU was reset with this context %s (fault %u of the context)", drawctxt_id,
           status == KGSL_CTX_STAT_GUILTY_CONTEXT_RESET_EXT ? "guilty" : "involved", kctx->shmem->global_faults);
}

/* KGSL timestamp for a guest fence seqno. Guest seqnos start at 0, which is
 * KGSL's "unused" timestamp value; bias every timestamp that crosses into
 * KGSL by +1 so the first guest submit never lands on it. The mapping is
 * applied on submit, fence-event and wait alike, so it stays consistent.
 * (Defensive: a GPU_COMMAND EPROTO observed on 6.12/A840 turned out to be
 * the post-fault marker, not a timestamp rejection -- but ts=0 remains a
 * reserved value worth staying off of. Verified neutral on A830.)
 */
/* The KGSL priority of a submitqueue's msm priority (0 highest, g_nr_timelines of them). KGSL has 16 priorities, 0 highest,
 * four to a ringbuffer; the kernel's default is 8, the third ringbuffer. With one guest priority every queue keeps the default.
 * With more, the guest's higher ones keep the default and its lowest -- turnip's medium and low -- takes the fourth
 * ringbuffer (12), which the default's preempts: a guest compositor's frames still come before the guest's applications'.
 *
 * A guest queue is never put in the second ringbuffer (KGSL 4-7), where the higher ones went before. Android's own UI renders
 * there with the vendor driver (launcher and system UI at 4), and a guest context at 5 beside them had its tile memory passes
 * broken whenever they drew: within one ringbuffer the vendor contexts' work comes in between a guest pass's bins and nothing
 * keeps the guest's tile memory, while between ringbuffers KGSL preempts with a save and a restore. The vendor driver leaves
 * surfaces whole in tile memory (the launcher's page while it scrolls, 1536 wide), so an iPadOS guest's render server, which
 * loads and stores its 2048x2732 framebuffer through tile memory, got that rectangle zeroed -- (0,0)-(1536,2400) -- and 32x8
 * blocks of what it had drawn stored elsewhere, in one of its two framebuffers: a part of the screen flickering at every other
 * frame, after any Android animation (leaving and entering the VM's display was enough). Measured on an Adreno 840 with the
 * guest forced to tile memory: at KGSL 5, 9 to 16 of 16 re-entries left such a frame and 24 launcher page swipes did; at the
 * default, 0 of 24 and none after 64 swipes. KGSL's preemption switch does not change it (it is not that preemption).
 */
static uint32_t
kgsl_priority_flags(uint32_t prio)
{
   if (g_nr_timelines <= 1 || prio + 1 < g_nr_timelines)
      return KGSL_CONTEXT_PRIORITY_UNDEF;
   return (12 << KGSL_CONTEXT_PRIORITY_SHIFT) & KGSL_CONTEXT_PRIORITY_MASK;
}

/* A submitqueue whose work has a deadline -- a compositor's frames, which must be done within the display's next refresh or
 * two. The guest asks with DRM2KGSL_SUBMITQUEUE_DEADLINE in the queue's flags (this protocol's own, beyond msm's), as a
 * guest driver does for a queue made at high or realtime global priority. Its KGSL context carries a power constraint at the
 * GPU's highest level (KGSL_PROP_PWR_CONSTRAINT) while the queue produces frames at an animation's rate, and none otherwise
 * (kgsl_constraint_update); the context is made with KGSL_CONTEXT_PWR_CONSTRAINT, so KGSL applies whatever constraint it has to
 * each of its submissions -- runs the GPU at full clock while that submission runs -- and its governor decides again once the
 * constraint expires. (KGSL_CMDBATCH_PWR_CONSTRAINT on a submission alone is not honored on this hardware-scheduled GPU,
 * Adreno 840: no constraint was set.) The governor alone looks only at how busy the
 * GPU was: an iPadOS guest at 2048x2732 kept it 55-65% busy, so a third of the compositor's frame passes ran at 160 MHz, its
 * main pass 4.5 ms there and 1.5 ms at 1200 MHz, and frames missed the 120 Hz deadline with the GPU idle between them.
 * DRM2KGSL_PWR_CONSTRAINT (read once): unset, the queues that ask; 0, none; "all", every queue (a measurement). */
#define DRM2KGSL_SUBMITQUEUE_DEADLINE 0x80000000u
#define KGSL_RING_IDX_CONSTRAINED 0x100u

static bool
kgsl_queue_constrained(uint32_t queue_flags)
{
   static int mode = -1;
   if (mode < 0) {
      const char *env = getenv("DRM2KGSL_PWR_CONSTRAINT");
      mode = !env ? 1 : !strcmp(env, "all") ? 2 : strcmp(env, "0") ? 1 : 0;
      _drm_log(VIRGL_LOG_LEVEL_WARNING, "DRM2KGSL_PWR_CONSTRAINT: %s\n",
               mode == 2 ? "every queue" : mode ? "queues that ask" : "off");
   }
   return mode == 2 || (mode == 1 && (queue_flags & DRM2KGSL_SUBMITQUEUE_DEADLINE));
}

/* Whether a constrained queue should have its constraint now: while it submits at DRM2KGSL_PWR_CONSTRAINT_MIN_RATE a second
 * or more (default 60; 0, always), measured as that many tenths of it within the last 100 ms (six), and until it falls below
 * half of that (three: hysteresis, so a frame late by a refresh does not drop it). A deadline queue that draws now and then -- a compositor at an idle screen, updating a clock 13 times a
 * second -- has the slack to run at the governor's clock: asked every time, its constraint held the GPU at 1200 MHz through an
 * idle home screen at 1% load. During an animation (a page swipe: 100 frames a second, two submissions each) it asks. */
static bool
kgsl_constraint_now(struct kgsl_context *kctx)
{
   static uint64_t min_rate = 60;
   static bool read;
   if (!read) {
      kgsl_parse_u64_env("DRM2KGSL_PWR_CONSTRAINT_MIN_RATE", &min_rate);
      read = true;
   }
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   const uint64_t now = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
   const unsigned n = ARRAY_SIZE(kctx->constrained_submits);
   kctx->constrained_submits[kctx->constrained_next++ % n] = now;
   if (!min_rate)
      return true;
   /* The sixth most recent submission, this one counted: six within 100 ms is 60 a second (three, 30, to keep it). */
   unsigned count = (unsigned)MIN2(min_rate / 10, (uint64_t)n);
   if (kctx->constraint_on)
      count = MAX2(count / 2, 2u);
   if (count < 2)
      return true;
   const uint64_t then = kctx->constrained_submits[(kctx->constrained_next - count) % n];
   return then && now - then <= 100000000ull;
}

/* The context's power constraint: the GPU's highest level while a submission that asks for it runs. */
static bool
kgsl_set_pwr_constraint(int fd, uint32_t drawctxt_id, bool on)
{
   struct kgsl_device_constraint_pwrlevel level = { .level = KGSL_CONSTRAINT_PWR_MAX };
   struct kgsl_device_constraint constraint = {
      .type = on ? KGSL_CONSTRAINT_PWRLEVEL : KGSL_CONSTRAINT_NONE,
      .context_id = drawctxt_id,
      .data = &level,
      .size = sizeof(level),
   };
   struct kgsl_device_getproperty prop = {
      .type = KGSL_PROP_PWR_CONSTRAINT,
      .value = &constraint,
      .sizebytes = sizeof(constraint),
   };
   if (kgsl_ioctl(fd, IOCTL_KGSL_SETPROPERTY, &prop)) {
      drm_err("PWR_CONSTRAINT on context %u failed: %s", drawctxt_id, strerror(errno));
      return false;
   }
   static uint32_t logged;
   if (p_atomic_inc_return(&logged) <= 16)
      _drm_log(VIRGL_LOG_LEVEL_WARNING, "context %u: power constraint %s\n", drawctxt_id, on ? "at the highest level" : "off");
   return true;
}

/* sched_setattr's argument (linux/sched/types.h, which bionic does not export). */
struct kgsl_sched_attr {
   uint32_t size, sched_policy;
   uint64_t sched_flags;
   int32_t sched_nice;
   uint32_t sched_priority;
   uint64_t sched_runtime, sched_deadline, sched_period;
   uint32_t sched_util_min, sched_util_max;
};
#define KGSL_SCHED_FLAG_KEEP_ALL       0x18   /* SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS */
#define KGSL_SCHED_FLAG_UTIL_CLAMP_MIN 0x20

/* The VMM's vCPU threads (crosvm_vcpu*) while any constrained queue animates (kgsl_constraint_update): their utilization clamp
 * raised to DRM2KGSL_VCPU_UCLAMP_MIN (default 1024, the most; 0, never), back to 0 when the last stops. The host's schedutil picks
 * a core's frequency from the utilization of what runs on it, and a guest compositor's frame -- a short run of each of several
 * threads in turn, one stage after another -- kept each vCPU 20-34% busy through page swipes: the host ran them at 2.2-2.7 GHz of
 * 3.0-3.1 while one stage of a frame (SpringBoard's scroll layout) took 15-30 ms. The clamp is the CPU's counterpart of the GPU's
 * power constraint: the guest's deadline, told to the host's governor only while frames are due. An A/B within one boot: the file
 * DRM2KGSL_VCPU_UCLAMP_FILE names (default /data/local/tmp/drm2kgsl-vcpu-uclamp), where it holds a number, overrides the value
 * at each start of an animation. */
static uint32_t
kgsl_vcpu_uclamp_value(void)
{
   static uint64_t value = 1024;
   static const char *file;
   if (!file) {
      kgsl_parse_u64_env("DRM2KGSL_VCPU_UCLAMP_MIN", &value);
      file = getenv("DRM2KGSL_VCPU_UCLAMP_FILE");
      if (!file)
         file = "/data/local/tmp/drm2kgsl-vcpu-uclamp";
   }
   uint64_t chosen = value;
   int fd = open(file, O_RDONLY | O_CLOEXEC);
   if (fd >= 0) {
      char text[16] = {0};
      char *end;
      if (read(fd, text, sizeof(text) - 1) > 0) {
         const unsigned long long parsed = strtoull(text, &end, 0);
         if (end != text)
            chosen = parsed;
      }
      close(fd);
   }
   return (uint32_t)MIN2(chosen, 1024);
}

static void
kgsl_vcpu_animating(int delta)
{
   static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
   static int animating;
   static uint32_t applied;   /* the clamp the vCPU threads carry */
   pthread_mutex_lock(&lock);
   const bool was = animating > 0;
   animating = MAX2(animating + delta, 0);
   const bool now = animating > 0;
   const uint32_t value = was != now && now ? kgsl_vcpu_uclamp_value() : 0;
   if (was != now && value != applied) {
      unsigned threads = 0, set = 0;
      DIR *tasks = opendir("/proc/self/task");
      if (tasks) {
         for (struct dirent *task; (task = readdir(tasks));) {
            if (task->d_name[0] == '.')
               continue;
            char path[64], comm[32] = {0};
            snprintf(path, sizeof(path), "/proc/self/task/%s/comm", task->d_name);
            int fd = open(path, O_RDONLY | O_CLOEXEC);
            if (fd < 0)
               continue;
            ssize_t n = read(fd, comm, sizeof(comm) - 1);
            close(fd);
            if (n <= 0 || strncmp(comm, "crosvm_vcpu", 11))
               continue;
            struct kgsl_sched_attr attr = {
               .size = sizeof(attr),
               .sched_flags = KGSL_SCHED_FLAG_KEEP_ALL | KGSL_SCHED_FLAG_UTIL_CLAMP_MIN,
               .sched_util_min = value,
            };
            threads++;
            if (!syscall(__NR_sched_setattr, atoi(task->d_name), &attr, 0))
               set++;
         }
         closedir(tasks);
      }
      applied = value;
      static uint32_t logged;
      if (p_atomic_inc_return(&logged) <= 16 || set != threads)
         _drm_log(VIRGL_LOG_LEVEL_WARNING, "vCPU uclamp.min %u: %u of %u threads (%s)\n", (unsigned)value,
                  set, threads, set == threads ? "ok" : strerror(errno));
   }
   pthread_mutex_unlock(&lock);
}

/* A constrained queue's submission: its context's constraint set or cleared as its rate rises above or falls below the
 * threshold (kgsl_constraint_now), an ioctl only where that changes; the vCPUs' clamp follows (kgsl_vcpu_animating). */
static void
kgsl_constraint_update(struct kgsl_context *kctx, uint32_t drawctxt_id)
{
   const bool want = kgsl_constraint_now(kctx);
   if (want != kctx->constraint_on && kgsl_set_pwr_constraint(kctx->base.fd, drawctxt_id, want)) {
      kctx->constraint_on = want;
      kgsl_vcpu_animating(want ? 1 : -1);
   }
}

static int
kgsl_drawctxt_create(struct kgsl_context *kctx, uint32_t prio, bool constrained, uint32_t *out_id)
{
   /* Mirror the flags turnip's own KGSL backend uses (proven on this device);
    * the guest submits its own fence seqno (MSM_SUBMIT_FENCE_SN_IN), so add
    * USER_GENERATED_TS so KGSL takes the timestamp from us.  Adding TYPE_VK /
    * PER_CONTEXT_TS made DRAWCTXT_CREATE return EINVAL; a priority (bits 12-15)
    * is taken with these flags.
    */
   /* PWR_CONSTRAINT lets SETPROPERTY(KGSL_PROP_PWR_CONSTRAINT) stick to this
    * drawctxt.  TYPE_VK / PER_CONTEXT_TS already EINVAL on this device; if
    * this bit is also rejected, retry without it -- SETPROPERTY may still
    * work, and if it does not we disable the feature after the first fail. */
   const uint32_t base_flags = KGSL_CONTEXT_SAVE_GMEM |
                               KGSL_CONTEXT_NO_GMEM_ALLOC |
                               KGSL_CONTEXT_PREAMBLE |
                               KGSL_CONTEXT_USER_GENERATED_TS;
   struct kgsl_drawctxt_create req = {
      .flags = base_flags | KGSL_CONTEXT_PWR_CONSTRAINT | kgsl_priority_flags(prio),
   };

   if (kgsl_ioctl(kctx->base.fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req)) {
      req.flags = base_flags | kgsl_priority_flags(prio);
      req.drawctxt_id = 0;
      if (kgsl_ioctl(kctx->base.fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req)) {
         drm_err("DRAWCTXT_CREATE failed: %s", strerror(errno));
         return -errno;
      }
   }

   *out_id = req.drawctxt_id;
   return 0;
}

static void
kgsl_drawctxt_destroy(struct kgsl_context *kctx, uint32_t drawctxt_id)
{
   struct kgsl_drawctxt_destroy req = { .drawctxt_id = drawctxt_id };
   kgsl_ioctl(kctx->base.fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &req);
}

/*
 * IOCTL_SIMPLE forwards a small allow-list of drm/msm ioctls.  On a real msm
 * host these hit the kernel directly; here we emulate them against KGSL.
 */
static int
kgsl_ccmd_ioctl_simple(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_ioctl_simple_req *req = to_msm_ccmd_ioctl_simple_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   unsigned payload_len = _IOC_SIZE(req->cmd);
   size_t req_len = size_add(sizeof(*req), payload_len);

   if (hdr->len != req_len) {
      drm_err("%u != %zu", hdr->len, req_len);
      return -EINVAL;
   }
   if (payload_len > 128) {
      drm_err("invalid ioctl payload length: %u", payload_len);
      return -EINVAL;
   }

   unsigned iocnr = _IOC_NR(req->cmd) - DRM_COMMAND_BASE;

   struct msm_ccmd_ioctl_simple_rsp *rsp;
   size_t rsp_len = sizeof(*rsp);
   if (req->cmd & IOC_OUT)
      rsp_len = size_add(rsp_len, payload_len);

   rsp = kgsl_ctx_rsp(kctx, hdr, rsp_len);
   if (!rsp)
      return -ENOMEM;

   /* Copy payload so we can write outputs back for IOC_OUT ioctls. */
   char payload[payload_len];
   memcpy(payload, req->payload, payload_len);

   switch (iocnr) {
   case DRM_MSM_GET_PARAM: {
      struct drm_msm_param *p = (void *)payload;
      if (p->param == MSM_PARAM_FAULTS) {
         uint64_t value = 0;
         kctx->report_resets = true;   /* from now on each submission counts its context's GPU resets (kgsl_note_reset) */
         rsp->ret = kgsl_query_faults(kctx, &value);
         p->value = value;
      } else {
         p->value = kgsl_msm_param(kctx, p->param);
         rsp->ret = 0;
      }
      break;
   }
   case DRM_MSM_SET_PARAM:
      /* comm/cmdline debug params -- accept and ignore. */
      rsp->ret = 0;
      break;
   case DRM_MSM_SUBMITQUEUE_NEW: {
      struct drm_msm_submitqueue *q = (void *)payload;
      uint32_t id;
      bool constrained = kgsl_queue_constrained(q->flags);
      rsp->ret = kgsl_drawctxt_create(kctx, q->prio, constrained, &id);
      if (!rsp->ret) {
         struct kgsl_queue_timestamp_map *timestamps =
            calloc(1, sizeof(*timestamps));
         if (!timestamps) {
            kgsl_drawctxt_destroy(kctx, id);
            rsp->ret = -ENOMEM;
            break;
         }

         q->id = id;
         if (constrained)
            _drm_log(VIRGL_LOG_LEVEL_WARNING, "context %u: constrained while it submits at an animation's rate\n", id);
         unsigned ring_idx = (MIN2(q->prio, g_nr_timelines - 1) + 1) |
                             (constrained ? KGSL_RING_IDX_CONSTRAINED : 0);
         if (!_mesa_hash_table_insert(kctx->sq_to_ring_idx_table,
                                      (void *)(uintptr_t)id,
                                      (void *)(uintptr_t)ring_idx) ||
             !_mesa_hash_table_insert(kctx->sq_to_timestamp_table,
                                      (void *)(uintptr_t)id, timestamps)) {
            _mesa_hash_table_remove_key(kctx->sq_to_ring_idx_table,
                                        (void *)(uintptr_t)id);
            struct hash_entry *entry = _mesa_hash_table_search(
               kctx->sq_to_timestamp_table, (void *)(uintptr_t)id);
            if (entry)
               _mesa_hash_table_remove(kctx->sq_to_timestamp_table, entry);
            kgsl_queue_timestamp_map_free(timestamps);
            kgsl_drawctxt_destroy(kctx, id);
            rsp->ret = -ENOMEM;
         }
      }
      break;
   }
   case DRM_MSM_SUBMITQUEUE_CLOSE: {
      uint32_t id = *(uint32_t *)payload;
      uint64_t ignored;
      int fault_ret = kgsl_query_faults(kctx, &ignored);
      if (fault_ret && kctx->shmem)
         kctx->shmem->async_error++;
      kgsl_drawctxt_destroy(kctx, id);
      _mesa_hash_table_remove_key(kctx->sq_to_ring_idx_table,
                                  (void *)(uintptr_t)id);
      struct hash_entry *timestamp_entry = _mesa_hash_table_search(
         kctx->sq_to_timestamp_table, (void *)(uintptr_t)id);
      if (timestamp_entry) {
         kgsl_queue_timestamp_map_free(timestamp_entry->data);
         _mesa_hash_table_remove(kctx->sq_to_timestamp_table, timestamp_entry);
      }
      rsp->ret = 0;
      break;
   }
   default:
      drm_err("unsupported IOCTL_SIMPLE: %08x (nr %u)", req->cmd, iocnr);
      rsp->ret = -EINVAL;
      break;
   }

   if (req->cmd & IOC_OUT)
      memcpy(rsp->payload, payload, payload_len);

   return 0;
}

/*
 * GEM_NEW: allocate exportable backing from the dma-heap, import into KGSL,
 * and bind into the VBO at the guest-chosen iova.
 */
static int
kgsl_ccmd_gem_new(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_gem_new_req *req = to_msm_ccmd_gem_new_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   uint64_t blob_size = ALIGN_POT(req->size, getpagesize());
   int ret = 0;

   if (kgsl_diag_enabled())
      kgsl_diag_log("gem_new ctx=%u blob_id=%u size=0x%" PRIx64 " flags=0x%x iova=0x%" PRIx64,
                    dctx->base.ctx_id, req->blob_id, req->size, req->flags, req->iova);

   if (!drm_context_blob_id_valid(dctx, req->blob_id)) {
      drm_err("Invalid blob_id %u", req->blob_id);
      ret = -EINVAL;
      goto out_error;
   }

   /*
    * Every BO is guest-allocated. The guest owns the pages -- it took them from its own
    * drm_buddy pool before sending this -- so there is nothing to allocate here and nothing to
    * bind yet either: kgsl_vbo_bind() needs a mem_id, which does not exist until the pages
    * arrive as the dma-buf the VMM builds for the matching RESOURCE_CREATE_BLOB. Record what
    * the guest chose; get_blob() finishes the object.
    *
    * A request without MSM_BO_GUEST_ALLOC comes from a guest mesa predating guest-alloc, and
    * there is no longer a host allocator to serve it. Say exactly that: the alternative is an
    * object with no backing, which surfaces much later as a GPU fault at an address nothing
    * ever mapped.
    */
   if (!(req->flags & MSM_BO_GUEST_ALLOC)) {
      drm_err("gem_new blob_id=%u without MSM_BO_GUEST_ALLOC: this host allocates no BO "
              "backing. The guest mesa is older than the guest-alloc protocol, or the VMM "
              "did not offer VIRTIO_GPU_F_CREATE_GUEST_HANDLE (needs --gpu udmabuf=true and "
              "--pre-alloc drm-guest-mb).", req->blob_id);
      ret = -ENOTSUP;
      goto out_error;
   }

   struct kgsl_object *obj =
      kgsl_object_create(0 /* no mem_id until import */, -1,
                         req->flags & ~MSM_BO_GUEST_ALLOC, req->size, blob_size);
   if (!obj) {
      ret = -ENOMEM;
      goto out_error;
   }
   obj->guest_alloc = true;
   obj->iova = req->iova;   /* bound in get_blob(), once there is something to bind */
   drm_context_object_set_blob_id(dctx, &obj->base, req->blob_id);

   drm_dbg("guest-alloc obj=%p blob_id=%u iova=0x%" PRIx64 " size=0x%" PRIx64,
           (void *)obj, req->blob_id, req->iova, blob_size);
   return 0;

out_error:
   if (kctx->shmem)
      kctx->shmem->async_error++;
   return ret;
}

/*
 * GEM_SET_IOVA: (re)bind an existing object at a new iova, or unbind when the
 * guest passes iova == 0 (releasing an imported BO's address).
 */
static int
kgsl_ccmd_gem_set_iova(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_gem_set_iova_req *req = to_msm_ccmd_gem_set_iova_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct kgsl_object *obj = kgsl_object_from_res_id(kctx, req->res_id);

   if (!obj) {
      /* Not every attached resource is a kgsl object: the boot framebuffer
       * (an iovec-backed virtio-gpu 2D resource, typically res_id=2) has no
       * GEM/arena backing, so when Xorg's -background none takeover imports
       * it and turnip asks for an iova, the lookup misses.  That miss must
       * not go through out_error: async_error is added to the fault count
       * turnip polls, and one tick turns into a phantom "GPU faulted or
       * hung" device-lost that wedges zink for the life of the X server
       * (same escalation the arena-import comment below describes).  Log it
       * and carry on — the worst case is a blit from an unbound VA, which
       * stays contained to this context. */
      drm_err("Could not lookup obj: res_id=%u (ignored, not escalated)", req->res_id);
      return 0;
   }

   /* Never explicitly unbind: a submit referencing this BO may still be on
    * the GPU (drm/msm pins submit BOs until retire; guest turnip relies on
    * that — eager unbinds made the CP read zeros mid-flight, deterministic
    * "opcode error | opcode=0x00000000" hard faults).  KGSL's VBO machinery
    * makes stale ranges safe: a bind holds a reference on the child (pages
    * outlive GPUOBJ_FREE) and a later bind over the same range removes or
    * splits the stale entries and drops their references (kgsl_vbo.c,
    * kgsl_memdesc_add_range).  The range simply stays mapped until the guest
    * reuses the VA — exactly the msm lifetime the guest assumes.
    */
   if (!req->iova) {
      drm_dbg("GEM_SET_IOVA ctx-slice=%d res_id=%u old=0x%" PRIx64
              " new=0x0", kctx->va_slice_idx, req->res_id, obj->iova);
      obj->iova = 0;
      return 0;
   }

   drm_dbg("GEM_SET_IOVA ctx-slice=%d res_id=%u old=0x%" PRIx64
           " new=0x%" PRIx64 " size=0x%" PRIx64,
           kctx->va_slice_idx, req->res_id, obj->iova, req->iova,
           obj->blob_size);
   if (!kgsl_iova_in_slice(kctx, req->iova, obj->blob_size)) {
      drm_err("GEM_SET_IOVA res_id=%u crosses ctx slice=%d: iova=0x%" PRIx64
              " size=0x%" PRIx64, req->res_id, kctx->va_slice_idx,
              req->iova, obj->blob_size);
      if (!kgsl_relax_slice_checks())
         goto out_error;
   }

   if (!kgsl_finish_dmabuf_import(kctx, obj))
      goto out_error;

   /* Paged arena BOs: re-stitch the same runs at the new iova (old ranges
    * stay until overwritten, per the no-unbind rule). */
   if (!obj->mem_id) {
      if (obj->nr_runs && kgsl_vbo_bind_runs(kctx, obj, req->iova))
         goto out_error;
      obj->iova = req->iova;
      return 0;
   }

   if (obj->iova != req->iova) {
      int ret = kgsl_vbo_bind(kctx, obj, req->iova);
      if (ret)
         goto out_error;
   }

   return 0;

out_error:
   if (kctx->shmem)
      kctx->shmem->async_error++;
   return 0;
}

static int
kgsl_map_object(struct kgsl_context *kctx, struct kgsl_object *obj)
{
   if (!kgsl_finish_dmabuf_import(kctx, obj))
      return -ENOMEM;

   if (obj->map)
      return 0;

   if (obj->arena_backed) {
      obj->map = g_blob_arena.host_va + obj->arena_offset;
      return 0;
   }

   /* Paged arena BOs have no backing fd of their own: stitch their runs of
    * the arena memfd into one linear view (mirror of what the guest does with
    * its stage-1 tables). */
   if (!obj->mem_id) {
      if (!kctx->arena || !obj->nr_runs)
         return -ENOENT;
      uint8_t *span = mmap(NULL, obj->blob_size, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (span == MAP_FAILED)
         return -ENOMEM;
      uint64_t off = 0;
      for (uint32_t i = 0; i < obj->nr_runs && off < obj->blob_size; i++) {
         uint64_t len = MIN2(obj->runs[i].len, obj->blob_size - off);
         if (mmap(span + off, len, PROT_READ | PROT_WRITE,
                  MAP_SHARED | MAP_FIXED, kctx->arena->dmabuf_fd,
                  obj->runs[i].arena_off) == MAP_FAILED) {
            drm_err("stitch mmap failed: %s", strerror(errno));
            munmap(span, obj->blob_size);
            return -ENOMEM;
         }
         off += len;
      }
      obj->map = span;
      return 0;
   }

   /* Our own BOs already keep a host mapping of the memfd for the KGSL useraddr
    * import -- reuse it rather than mapping twice.
    */
   if (obj->host_map) {
      obj->map = obj->host_map;
      return 0;
   }

   uint8_t *map = mmap(NULL, obj->blob_size, PROT_READ | PROT_WRITE,
                       MAP_SHARED, obj->dmabuf_fd, 0);
   if (map == MAP_FAILED) {
      drm_err("mmap failed: %s", strerror(errno));
      return -ENOMEM;
   }

   obj->map = map;
   return 0;
}

static int
kgsl_ccmd_gem_cpu_prep(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_gem_cpu_prep_req *req = to_msm_ccmd_gem_cpu_prep_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct msm_ccmd_gem_cpu_prep_rsp *rsp = kgsl_ctx_rsp(kctx, hdr, sizeof(*rsp));

   if (!rsp)
      return -ENOMEM;

   /* The dmabuf is shared coherently with the guest through the same pages, so
    * once the referencing submit has retired there is nothing extra to do.
    * The guest polls CPU_PREP, so returning ready (0) is correct for coherent
    * memory; non-coherent cache maintenance is handled by the guest's own
    * mapping attributes.
    */
   rsp->ret = 0;
   return 0;
}

static int
kgsl_ccmd_gem_set_name(UNUSED struct drm_context *dctx, UNUSED struct vdrm_ccmd_req *hdr)
{
   /* KGSL has no per-BO debug name; accept and ignore. */
   return 0;
}

static int
kgsl_ccmd_gem_upload(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_gem_upload_req *req = to_msm_ccmd_gem_upload_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);

   if (req->pad || req->len > (hdr->len - sizeof(*req))) {
      drm_err("Invalid upload ccmd");
      return -EINVAL;
   }

   struct kgsl_object *obj = kgsl_object_from_res_id(kctx, req->res_id);
   if (!obj) {
      drm_err("No obj: res_id=%u", req->res_id);
      return -ENOENT;
   }

   if (size_add(req->off, req->len) > obj->base.size)
      return -EFAULT;

   int ret = kgsl_map_object(kctx, obj);
   if (ret)
      return ret;

   memcpy(&obj->map[req->off], req->payload, req->len);
   return 0;
}

static void
kgsl_scan_fault_addresses(struct drm_context *dctx, uint64_t ib_iova,
                          const uint32_t *ib, uint32_t nd)
{
   uint32_t fault_low32;
   if (!kgsl_nctx_fault_low32(&fault_low32))
      return;

   for (uint32_t w = 0; w + 1 < nd; w++) {
      if (ib[w] != fault_low32)
         continue;

      uint64_t candidate =
         (uint64_t)ib[w] | ((uint64_t)ib[w + 1] << 32);
      struct kgsl_object *cover = NULL;
      struct kgsl_object *low_owner = NULL;
      uint64_t expected = 0;
      hash_table_foreach(dctx->resource_table, ent) {
         struct kgsl_object *o = (struct kgsl_object *)ent->data;
         if (!o->iova)
            continue;
         if (candidate >= o->iova && candidate - o->iova < o->blob_size)
            cover = o;
         uint32_t low_offset = fault_low32 - (uint32_t)o->iova;
         if ((uint64_t)low_offset < o->blob_size) {
            low_owner = o;
            expected = o->iova + low_offset;
         }
      }

      if (!cover) {
         drm_log("IB-SCAN FAULT-LOW ib=0x%" PRIx64
                 "+0x%x raw=%08x:%08x candidate=0x%" PRIx64
                 " UNBOUND low-owner=%p base=0x%" PRIx64
                 " expected=0x%" PRIx64 " size=0x%" PRIx64,
                 ib_iova, w * 4, ib[w + 1], ib[w], candidate,
                 (void *)low_owner, low_owner ? low_owner->iova : 0,
                 expected, low_owner ? low_owner->blob_size : 0);
      }
   }
}

static void
kgsl_scan_reg_to_mem_addresses(struct drm_context *dctx, uint64_t ib_iova,
                               const uint32_t *ib, uint32_t nd)
{
   for (uint32_t w = 0; w < nd; w++) {
      if ((ib[w] >> 28) != 0x7 || ((ib[w] >> 16) & 0x7f) != 0x3e)
         continue;

      uint32_t payload_dwords = ib[w] & 0x3fff;
      if (payload_dwords < 3)
         continue;

      if (w + 3 >= nd) {
         drm_log("IB-SCAN TRUNCATED REG_TO_MEM ib=0x%" PRIx64
                 "+0x%x packet-dwords=%u remaining=%u",
                 ib_iova, w * 4, payload_dwords + 1, nd - w);
         continue;
      }

      uint64_t candidate =
         (uint64_t)ib[w + 2] | ((uint64_t)ib[w + 3] << 32);
      struct kgsl_object *cover = NULL;
      struct kgsl_object *low_owner = NULL;
      uint64_t expected = 0;
      hash_table_foreach(dctx->resource_table, ent) {
         struct kgsl_object *o = (struct kgsl_object *)ent->data;
         if (!o->iova)
            continue;
         if (candidate >= o->iova && candidate - o->iova < o->blob_size)
            cover = o;
         uint32_t low_offset = ib[w + 2] - (uint32_t)o->iova;
         if ((uint64_t)low_offset < o->blob_size) {
            low_owner = o;
            expected = o->iova + low_offset;
         }
      }

      if (!cover && low_owner) {
         drm_log("IB-SCAN BAD REG_TO_MEM ib=0x%" PRIx64
                 "+0x%x raw=%08x:%08x candidate=0x%" PRIx64
                 " low-owner=%p base=0x%" PRIx64
                 " expected=0x%" PRIx64 " size=0x%" PRIx64,
                 ib_iova, (w + 2) * 4, ib[w + 3], ib[w + 2], candidate,
                 (void *)low_owner, low_owner->iova, expected,
                 low_owner->blob_size);
      }
   }
}

/*
 * GEM_SUBMIT: translate the msm submit (bo table + cmd table) into a KGSL
 * GPU_COMMAND.  Each IB cmd references the VBO (which holds every BO mapping)
 * at the guest iova; the guest-assigned seqno is passed through as the KGSL
 * user-generated timestamp.
 */
/* What the check has seen: ranges kept and ranges it could not read, submissions verified while pending and found
 * unchanged, verified after they had retired (no answer), and found changed while pending. */
static uint64_t g_sc_kept, g_sc_unreadable, g_sc_pending_same, g_sc_retired, g_sc_retired_changed, g_sc_changed, g_sc_submits;

static bool
kgsl_stream_check_enabled(void)
{
   static int on = -1;
   if (on < 0)
      on = getenv("NCTX_STREAM_CHECK") || access("/data/local/tmp/nctx-stream-check", F_OK) == 0;
   return on;
}

/* The host's view of [iova, iova + size) of the guest's GPU address space, or NULL. */
static const uint8_t *
kgsl_stream_ptr(struct drm_context *dctx, struct kgsl_context *kctx, uint64_t iova, uint32_t size)
{
   hash_table_foreach(dctx->resource_table, ent) {
      struct kgsl_object *o = (struct kgsl_object *)ent->data;
      if (o->iova && iova >= o->iova && iova + size <= o->iova + o->blob_size) {
         if (kgsl_map_object(kctx, o))
            return NULL;
         return (const uint8_t *)o->map + (iova - o->iova);
      }
   }
   return NULL;
}

static void
kgsl_stream_rec_free(struct kgsl_stream_rec *rec)
{
   for (unsigned i = 0; i < rec->n; i++)
      free(rec->r[i].copy);
   memset(rec, 0, sizeof(*rec));
}

static uint64_t
kgsl_stream_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * NSEC_PER_SEC + ts.tv_nsec;
}

/* The host's count of GPU faults (the second number of the device's gpufaults file), read at most every 50 ms: KGSL
 * recovers from a hang within a second or so and then calls the stuck submission retired, so its change is the one sign
 * of a hang a context can still see afterwards. 0 when the file cannot be read. */
static unsigned
kgsl_fault_generation(void)
{
   static uint64_t read_ns;
   static unsigned count;
   uint64_t now = kgsl_stream_now_ns();
   if (read_ns && now - read_ns < 50 * 1000000ull)
      return count;
   read_ns = now;
   FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/gpufaults", "r");
   if (f) {
      unsigned a = 0, b = 0;
      if (fscanf(f, "%u %u", &a, &b) == 2)
         count = b;
      fclose(f);
   }
   return count;
}

/* A submission that KGSL has not retired two seconds after it was handed over is a hang: the context's kept submissions,
 * oldest first -- the stuck one, those behind it and the retired ones before it whose slots are not taken yet -- go to
 * /data/local/tmp/nctx-hang-<slice>-<queue>-<ts>.bin as kgslcap records ('S' queue ts, 'B' address size bytes for every
 * range, 'I' address dwords for each command of the submission), which cap2rd.py turns into a capture cffdump reads. */
static void
kgsl_stream_dump(struct kgsl_context *kctx, const struct kgsl_stream_rec *stuck)
{
   static unsigned dumps;
   if (dumps >= 40)
      return;
   char path[128];
   snprintf(path, sizeof(path), "/data/local/tmp/nctx-hang-%d-%u-%u.bin", kctx->va_slice_idx, stuck->queue, stuck->ts);
   FILE *f = fopen(path, "wb");
   if (!f) {
      drm_err("STREAM-HANG ctx-slice=%d queue=%u ts=%u: cannot write %s", kctx->va_slice_idx, stuck->queue, stuck->ts, path);
      return;
   }
   dumps++;
   unsigned order[ARRAY_SIZE(kctx->stream_recs)], n = 0;
   for (unsigned k = 0; k < ARRAY_SIZE(kctx->stream_recs); k++)
      if (kctx->stream_recs[k].ts)
         order[n++] = k;
   for (unsigned i = 1; i < n; i++)
      for (unsigned j = i; j > 0 && kctx->stream_recs[order[j]].submit_ns < kctx->stream_recs[order[j - 1]].submit_ns; j--) {
         unsigned t = order[j]; order[j] = order[j - 1]; order[j - 1] = t;
      }
   for (unsigned i = 0; i < n; i++) {
      struct kgsl_stream_rec *rec = &kctx->stream_recs[order[i]];
      rec->dumped = true;
      fputc('S', f); fwrite(&rec->queue, 4, 1, f); fwrite(&rec->ts, 4, 1, f);
      for (unsigned r = 0; r < rec->n; r++) {
         fputc('B', f); fwrite(&rec->r[r].iova, 8, 1, f); fwrite(&rec->r[r].size, 4, 1, f);
         fwrite(rec->r[r].copy, 1, rec->r[r].size, f);
      }
      for (unsigned r = 0; r < rec->n; r++) {
         if (!rec->r[r].ib1)
            continue;
         uint32_t dwords = rec->r[r].size / 4;
         fputc('I', f); fwrite(&rec->r[r].iova, 8, 1, f); fwrite(&dwords, 4, 1, f);
      }
      drm_err("STREAM-HANG ctx-slice=%d queue=%u ts=%u %s, %u ranges, handed over %" PRIu64 " ms ago", kctx->va_slice_idx,
              rec->queue, rec->ts, rec->retired ? "retired" : "PENDING", rec->n,
              (kgsl_stream_now_ns() - rec->submit_ns) / 1000000);
   }
   fclose(f);
   drm_err("STREAM-HANG wrote %s (%u submissions)", path, n);
}

/* Every kept submission: a range that no longer reads as it did while KGSL has not retired the submission's timestamp was
 * changed under the GPU, which is reported with the first words that differ; a retired submission is kept, marked, until
 * its slot is taken again. One still pending after two seconds is dumped with the others (kgsl_stream_dump). */
static void
kgsl_stream_check_verify(struct drm_context *dctx, struct kgsl_context *kctx)
{
   /* The host counted a GPU fault since this context last looked: what it holds is written out, whoever hung. */
   unsigned gen = kgsl_fault_generation();
   if (gen != kctx->stream_fault_gen) {
      bool first = !kctx->stream_fault_gen;
      kctx->stream_fault_gen = gen;
      if (!first) {
         const struct kgsl_stream_rec *newest = NULL;
         for (unsigned k = 0; k < ARRAY_SIZE(kctx->stream_recs); k++) {
            const struct kgsl_stream_rec *rec = &kctx->stream_recs[k];
            if (rec->ts && !rec->dumped && (!newest || rec->submit_ns > newest->submit_ns))
               newest = rec;
         }
         if (newest)
            kgsl_stream_dump(kctx, newest);
      }
   }
   for (unsigned k = 0; k < ARRAY_SIZE(kctx->stream_recs); k++) {
      struct kgsl_stream_rec *rec = &kctx->stream_recs[k];
      if (!rec->ts || rec->retired)
         continue;
      int changed = -1;
      uint32_t at = 0, was = 0, is = 0;
      for (unsigned i = 0; i < rec->n && changed < 0; i++) {
         const uint8_t *now = kgsl_stream_ptr(dctx, kctx, rec->r[i].iova, rec->r[i].size);
         if (!now) {
            changed = (int)i; at = UINT32_MAX;
            break;
         }
         if (memcmp(now, rec->r[i].copy, rec->r[i].size)) {
            for (uint32_t w = 0; w + 4 <= rec->r[i].size; w += 4) {
               if (memcmp(now + w, rec->r[i].copy + w, 4)) {
                  at = w; memcpy(&was, rec->r[i].copy + w, 4); memcpy(&is, now + w, 4);
                  break;
               }
            }
            changed = (int)i;
         }
      }
      struct kgsl_device_waittimestamp_ctxtid wait = {
         .context_id = rec->queue, .timestamp = rec->ts, .timeout = 0,
      };
      bool retired = kgsl_ioctl(dctx->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait) == 0;
      if (changed >= 0 && !retired)
         drm_err("STREAM-CHECK ctx-slice=%d queue=%u ts=%u NOT RETIRED: range %d of %u at 0x%" PRIx64 "+0x%x %s"
                 " (offset 0x%x was %08x is %08x)", kctx->va_slice_idx, rec->queue, rec->ts, changed, rec->n,
                 rec->r[changed].iova, rec->r[changed].size, at == UINT32_MAX ? "is no longer mapped" : "changed",
                 at, was, is);
      if (changed >= 0 && !retired)
         g_sc_changed++;
      else if (retired && changed >= 0)
         g_sc_retired_changed++;
      else if (retired)
         g_sc_retired++;
      else
         g_sc_pending_same++;
      if (changed >= 0)
         kgsl_stream_rec_free(rec);
      else if (retired)
         rec->retired = true;
      else if (!rec->dumped && kgsl_stream_now_ns() - rec->submit_ns > 2 * NSEC_PER_SEC)
         kgsl_stream_dump(kctx, rec);
   }
}

static void
kgsl_stream_rec_add(struct drm_context *dctx, struct kgsl_context *kctx, struct kgsl_stream_rec *rec,
                    uint64_t iova, uint32_t size, bool ib1)
{
   if (rec->n == ARRAY_SIZE(rec->r) || !size || size > (1u << 20))
      return;
   const uint8_t *now = kgsl_stream_ptr(dctx, kctx, iova, size);
   if (!now) {
      g_sc_unreadable++;
      return;
   }
   g_sc_kept++;
   uint8_t *copy = malloc(size);
   if (!copy)
      return;
   memcpy(copy, now, size);
   rec->r[rec->n].iova = iova; rec->r[rec->n].size = size; rec->r[rec->n].copy = copy; rec->r[rec->n].ib1 = ib1;
   rec->n++;
}

/* Keeps the submission's commands, and the indirect buffers each calls (CP_INDIRECT_BUFFER, one level), as they are now. */
static void
kgsl_stream_check_record(struct drm_context *dctx, struct kgsl_context *kctx, uint32_t queue, uint32_t ts,
                         const struct kgsl_command_object *cmds, unsigned n)
{
   /* The next slot that holds nothing pending: a submission KGSL has not retired keeps its copy (a hang's dump needs it). */
   struct kgsl_stream_rec *rec = NULL;
   for (unsigned tries = 0; tries < ARRAY_SIZE(kctx->stream_recs) && !rec; tries++) {
      struct kgsl_stream_rec *slot = &kctx->stream_recs[kctx->stream_next++ % ARRAY_SIZE(kctx->stream_recs)];
      if (!slot->ts || slot->retired)
         rec = slot;
   }
   if (!rec)
      return;
   kgsl_stream_rec_free(rec);
   rec->ts = ts; rec->queue = queue; rec->submit_ns = kgsl_stream_now_ns();
   if (++g_sc_submits % 1000 == 1)
      drm_err("STREAM-CHECK stats: %" PRIu64 " submissions, ranges kept %" PRIu64 " unreadable %" PRIu64
              ", checks pending-unchanged %" PRIu64 " retired-unchanged %" PRIu64 " retired-changed %" PRIu64
              " changed-while-pending %" PRIu64,
              g_sc_submits, g_sc_kept, g_sc_unreadable, g_sc_pending_same, g_sc_retired, g_sc_retired_changed, g_sc_changed);
   for (unsigned i = 0; i < n; i++) {
      kgsl_stream_rec_add(dctx, kctx, rec, cmds[i].gpuaddr, (uint32_t)cmds[i].size, true);
      const uint32_t *ib = (const uint32_t *)kgsl_stream_ptr(dctx, kctx, cmds[i].gpuaddr, (uint32_t)cmds[i].size);
      if (!ib)
         continue;
      for (uint32_t w = 0; w + 3 < cmds[i].size / 4; w++) {
         if ((ib[w] >> 28) != 0x7 || ((ib[w] >> 16) & 0x7f) != 0x3f)
            continue;
         kgsl_stream_rec_add(dctx, kctx, rec, (uint64_t)ib[w + 1] | ((uint64_t)ib[w + 2] << 32),
                             (ib[w + 3] & 0xfffff) * 4, false);
         w += 3;
      }
   }
}

static int
kgsl_ccmd_gem_submit(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_gem_submit_req *req = to_msm_ccmd_gem_submit_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);

   size_t sz = sizeof(*req);
   sz = size_add(sz, size_mul(req->nr_bos, sizeof(struct drm_msm_gem_submit_bo)));
   sz = size_add(sz, size_mul(req->nr_cmds, sizeof(struct drm_msm_gem_submit_cmd)));
   if (sz > hdr->len) {
      drm_err("out of bounds: nr_bos=%u, nr_cmds=%u", req->nr_bos, req->nr_cmds);
      return -ENOSPC;
   }

   const struct drm_msm_gem_submit_bo *bos = (void *)req->payload;
   const struct drm_msm_gem_submit_cmd *cmds =
      (void *)&req->payload[req->nr_bos * sizeof(struct drm_msm_gem_submit_bo)];

   if (req->nr_cmds == 0)
      return 0;

   struct kgsl_command_object *kcmds =
      calloc(req->nr_cmds, sizeof(*kcmds));
   if (!kcmds)
      return -ENOMEM;

   unsigned n = 0;
   for (uint32_t i = 0; i < req->nr_cmds; i++) {
      const struct drm_msm_gem_submit_cmd *c = &cmds[i];

      if (c->type != MSM_SUBMIT_CMD_BUF &&
          c->type != MSM_SUBMIT_CMD_IB_TARGET_BUF)
         continue;

      if (c->submit_idx >= req->nr_bos) {
         drm_err("submit_idx %u out of range", c->submit_idx);
         free(kcmds);
         return -EINVAL;
      }

      struct kgsl_object *obj =
         kgsl_object_from_res_id(kctx, bos[c->submit_idx].handle);
      if (!obj || !obj->iova) {
         drm_err("cmd bo res_id=%u has no iova", bos[c->submit_idx].handle);
         free(kcmds);
         return -EINVAL;
      }

      /* KGSL receives a raw GPU command object. Reject wrapped or truncated
       * ranges before constructing it; otherwise a malformed guest command can
       * make the CP fetch beyond the host mapping and turn into a page fault. */
      if ((uint64_t)c->submit_offset > obj->blob_size ||
          (uint64_t)c->size > obj->blob_size - c->submit_offset) {
         drm_err("submit range out of bounds: ctx-slice=%d res_id=%u "
                 "offset=0x%x size=0x%x blob=0x%" PRIx64,
                 kctx->va_slice_idx, bos[c->submit_idx].handle,
                 c->submit_offset, c->size, obj->blob_size);
         free(kcmds);
         return -EINVAL;
      }

      drm_dbg("GEM_SUBMIT ctx-slice=%d queue=%u fence=%u res_id=%u "
              "iova=0x%" PRIx64 " offset=0x%x size=0x%x",
              kctx->va_slice_idx, req->queue_id, req->fence,
              bos[c->submit_idx].handle, obj->iova, c->submit_offset,
              c->size);

      kcmds[n++] = (struct kgsl_command_object) {
         .gpuaddr = obj->iova + c->submit_offset,
         .size = c->size,
         .flags = KGSL_CMDLIST_IB,
         .id = kctx->vbo_id, /* address lives in the VBO's mapping */
      };

      /* NCTX_IB_CHECK: host-side visibility probe for the CP-reads-zeros
       * fault — dump the IB's first/last dwords as the CPU sees them at
       * submit time.  Valid cmdstreams start with type4/type7 headers
       * (0x4xxxxxxx/0x7xxxxxxx); zeros here mean the guest's writes never
       * reached these pages, zeros only at the GPU mean a bad VBO binding. */
      if (getenv("NCTX_IB_CHECK") && !kgsl_map_object(kctx, obj)) {
         const uint32_t *ib = (uint32_t *)(obj->map + c->submit_offset);
         uint32_t nd = c->size / 4;
         drm_log("IB-CHECK iova=0x%" PRIx64 " size=0x%x head=%08x %08x %08x %08x tail=%08x %08x %08x %08x",
                 obj->iova + c->submit_offset, c->size,
                 nd > 0 ? ib[0] : 0, nd > 1 ? ib[1] : 0,
                 nd > 2 ? ib[2] : 0, nd > 3 ? ib[3] : 0,
                 nd > 3 ? ib[nd - 4] : 0, nd > 2 ? ib[nd - 3] : 0,
                 nd > 1 ? ib[nd - 2] : 0, nd > 0 ? ib[nd - 1] : 0);

         /* Do not leave host cache aliases behind after the diagnostic read.
          * The guest updates these shared BOs through a WC mapping; a later
          * GPU access must not snoop a stale line populated by this probe. */
         kgsl_cache_clean_inv((void *)ib, c->size);
      }

      /* NCTX_IB_SCAN: walk the IB1 for CP_INDIRECT_BUFFER (type7, opcode
       * 0x3f) calls and verify each IB2 target against our object table:
       * is the target iova inside a bound BO, and is its content non-zero
       * host-side?  Directly answers "unbound target" vs "unwritten pages"
       * for the recurring CP opcode-0 hard fault at ib1+0xD968. */
      if (getenv("NCTX_IB_SCAN") && !kgsl_map_object(kctx, obj)) {
         const uint32_t *ib = (uint32_t *)(obj->map + c->submit_offset);
         uint32_t nd = c->size / 4;
         for (uint32_t w = 0; w + 3 < nd; w++) {
            if ((ib[w] >> 28) != 0x7 || ((ib[w] >> 16) & 0x7f) != 0x3f)
               continue;
            uint64_t tgt = (uint64_t)ib[w + 1] | ((uint64_t)ib[w + 2] << 32);
            uint32_t tsz = ib[w + 3] & 0xfffff; /* dwords */
            /* find a BO covering tgt */
            struct kgsl_object *tobj = NULL;
            hash_table_foreach(dctx->resource_table, ent) {
               struct kgsl_object *o = (struct kgsl_object *)ent->data;
               if (o->iova && tgt >= o->iova && tgt < o->iova + o->blob_size) {
                  tobj = o;
                  break;
               }
            }
            uint32_t thead = 0;
            if (tobj && !kgsl_map_object(kctx, tobj)) {
               uint64_t target_offset = tgt - tobj->iova;
               uint64_t available_dwords =
                  (tobj->blob_size - target_offset) / sizeof(uint32_t);
               uint32_t target_dwords =
                  MIN2((uint64_t)tsz, available_dwords);
               const uint32_t *target_ib =
                  (const uint32_t *)(tobj->map + target_offset);
               if (target_dwords)
                  thead = target_ib[0];
               kgsl_scan_fault_addresses(dctx, tgt, target_ib,
                                         target_dwords);
               kgsl_scan_reg_to_mem_addresses(dctx, tgt, target_ib,
                                              target_dwords);
               kgsl_cache_clean_inv((void *)target_ib,
                                    target_dwords * sizeof(uint32_t));
            }
            drm_log("IB-SCAN ib1=0x%" PRIx64 "+0x%x -> ib2=0x%" PRIx64 " sz=0x%x %s head=%08x",
                    obj->iova + c->submit_offset, w * 4, tgt, tsz,
                    tobj ? "BOUND" : "UNBOUND!", thead);
            w += 3;
         }

         /* Also inspect every adjacent dword pair as a possible 64-bit GPU
          * address.  Only emit a line when its low dword matches the fault
          * under investigation and the reconstructed address is not covered
          * by a currently bound BO.  This catches a torn/overwritten high
          * dword without flooding the log with ordinary command payload. */
         kgsl_scan_fault_addresses(dctx, obj->iova + c->submit_offset,
                                   ib, nd);
         kgsl_scan_reg_to_mem_addresses(dctx,
                                        obj->iova + c->submit_offset, ib, nd);
         kgsl_cache_clean_inv((void *)ib, c->size);
      }
   }

   const struct hash_entry *entry = _mesa_hash_table_search(
      kctx->sq_to_ring_idx_table, (void *)(uintptr_t)req->queue_id);
   if (!entry) {
      drm_err("unknown submitqueue: %u", req->queue_id);
      free(kcmds);
      return -EINVAL;
   }
   unsigned ring_idx = (uintptr_t)entry->data & ~KGSL_RING_IDX_CONSTRAINED;
   if ((uintptr_t)entry->data & KGSL_RING_IDX_CONSTRAINED)
      kgsl_constraint_update(kctx, req->queue_id);
   if (kctx->report_resets && kctx->shmem)
      kgsl_note_reset(kctx, req->queue_id);

   struct hash_entry *timestamp_entry = _mesa_hash_table_search(
      kctx->sq_to_timestamp_table, (void *)(uintptr_t)req->queue_id);
   if (!timestamp_entry) {
      drm_err("missing timestamp state for submitqueue: %u", req->queue_id);
      free(kcmds);
      return -EINVAL;
   }
   struct kgsl_queue_timestamp_map *timestamps = timestamp_entry->data;

   /* Reserve the mapping before submitting any work.  The guest fence must
    * remain waitable even when this submit contains many KGSL chunks. */
   if (!kgsl_queue_timestamp_map_reserve(timestamps)) {
      drm_err("timestamp map allocation failed queue=%u fence=%u",
              req->queue_id, req->fence);
      free(kcmds);
      if (kctx->shmem)
         kctx->shmem->async_error++;
      return 0;
   }

   uint32_t first_timestamp = KGSL_GUEST_TS(req->fence);
   if (first_timestamp <= timestamps->last_host_timestamp) {
      if (timestamps->last_host_timestamp == UINT32_MAX) {
         drm_err("KGSL timestamp sequence exhausted queue=%u", req->queue_id);
         free(kcmds);
         if (kctx->shmem)
            kctx->shmem->async_error++;
         return 0;
      }
      first_timestamp = timestamps->last_host_timestamp + 1;
   }

   /* g_chip_id keeps KGSL's fuse byte (see the probe), so the Adreno 830 is told with it masked off */
   const unsigned max_ibs = (g_chip_id & ~UINT64_C(0xff)) == KGSL_A830_CHIP_ID
                               ? KGSL_A830_GPU_COMMAND_MAX_IBS
                               : KGSL_GPU_COMMAND_MAX_IBS;

   /* Filtering can leave no IBs. Preserve the empty KGSL marker submit
    * without underflowing n - 1 and generating out-of-bounds chunks. */
   const unsigned chunk_count =
      n ? (n - 1) / max_ibs + 1 : 1;
   uint64_t final_timestamp64 = (uint64_t)first_timestamp + chunk_count - 1;
   if (final_timestamp64 > UINT32_MAX) {
      drm_err("KGSL timestamp range exhausted queue=%u fence=%u chunks=%u",
              req->queue_id, req->fence, chunk_count);
      free(kcmds);
      if (kctx->shmem)
         kctx->shmem->async_error++;
      return 0;
   }

   /* The stream check keeps a submission under the KGSL timestamp its last chunk retires at */
   if (kgsl_stream_check_enabled()) {
      kgsl_stream_check_verify(dctx, kctx);
      kgsl_stream_check_record(dctx, kctx, req->queue_id, (uint32_t)final_timestamp64, kcmds, n);
   }

   int ret = 0;
   unsigned submitted = 0;
   /* Rate window is process-wide (DWM+MC share the Graphics ring).  The
    * cmdbatch flag is what makes a stored SETPROPERTY floor take effect.
    * A deadline queue (KGSL_RING_IDX_CONSTRAINED) has its own constraint,
    * kgsl_constraint_update's, which this floor's clear would undo; it is
    * left out of the rate window. */
   const bool pwr_flag = !((uintptr_t)entry->data & KGSL_RING_IDX_CONSTRAINED) &&
                         kgsl_pwr_on_submit(dctx->fd, req->queue_id);
   for (unsigned chunk = 0; chunk < chunk_count; chunk++) {
      unsigned first = chunk * max_ibs;
      unsigned count = MIN2(n - first, max_ibs);
      struct kgsl_gpu_command cmd = {
         .flags = KGSL_CMDBATCH_SUBMIT_IB_LIST |
                  (pwr_flag ? KGSL_CMDBATCH_PWR_CONSTRAINT : 0),
         .cmdlist = (uintptr_t)&kcmds[first],
         .cmdsize = sizeof(struct kgsl_command_object),
         .numcmds = count,
         .context_id = req->queue_id,
         .timestamp = first_timestamp + chunk,
      };

      ret = kgsl_ioctl(dctx->fd, IOCTL_KGSL_GPU_COMMAND, &cmd);
      if (ret)
         break;
      submitted++;
   }

   if (ret) {
      drm_err("GPU_COMMAND failed: %s queue=%u fence=%u cmds=%u "
              "chunk=%u/%u submitted=%u", strerror(errno), req->queue_id,
              req->fence, n, submitted, chunk_count, submitted);
      if (submitted < chunk_count) {
         unsigned first = submitted * max_ibs;
         unsigned count = MIN2(n - first, max_ibs);
         drm_err("GPU_COMMAND failed chunk range: [%u, %u)", first,
                 first + count);
      }
      free(kcmds);
      if (kctx->shmem)
         kctx->shmem->async_error++;
      return 0; /* async error, not a protocol error */
   }

   uint32_t final_timestamp = (uint32_t)final_timestamp64;
   if (!kgsl_queue_timestamp_map_append(timestamps, req->fence,
                                        final_timestamp)) {
      /* This should be impossible because the slot was reserved above, but
       * keep the submit from becoming unwaitable if the map implementation
       * changes later. */
      drm_err("timestamp map append failed queue=%u fence=%u",
              req->queue_id, req->fence);
      free(kcmds);
      if (kctx->shmem)
         kctx->shmem->async_error++;
      return 0;
   }
   free(kcmds);


   /* Feed the ring timeline so the vdrm ring fence signals when the GPU passes
    * the seqno.  Adreno 830 defaults to TIMESTAMP_EVENT(FENCE)+poll because
    * its WAITTIMESTAMP_CTXTID path is substantially slower.  Other GPUs use
    * the timestamp path unless NCTX_NO_WAITTS is set.  NCTX_WAITTS forces the
    * timestamp path for an explicit A/B, and NCTX_NO_FENCE skips the out-fence
    * entirely for diagnostic use. */
   if (!getenv("NCTX_NO_FENCE")) {
      if (kctx->use_wait_timestamp) {
         drm_timeline_set_last_timestamp(&kctx->timelines[ring_idx - 1],
                                         req->queue_id, final_timestamp);
      } else {
         struct kgsl_timestamp_event_fence fence_priv = { .fence_fd = -1 };
         struct kgsl_timestamp_event event = {
            .type = KGSL_TIMESTAMP_EVENT_FENCE,
            .timestamp = final_timestamp,
            .context_id = req->queue_id,
            .priv = &fence_priv, /* void __user *; kernel writes fence_fd back */
            .len = sizeof(fence_priv),
         };

         if (!kgsl_ioctl(dctx->fd, IOCTL_KGSL_TIMESTAMP_EVENT, &event) &&
             fence_priv.fence_fd >= 0) {
            drm_timeline_set_last_fence_fd(&kctx->timelines[ring_idx - 1],
                                           fence_priv.fence_fd);
         }
      }
   }

   return 0;
}

static int
kgsl_ccmd_submitqueue_query(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_submitqueue_query_req *req =
      to_msm_ccmd_submitqueue_query_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct msm_ccmd_submitqueue_query_rsp *rsp =
      kgsl_ctx_rsp(kctx, hdr, size_add(sizeof(*rsp), req->len));

   if (!rsp)
      return -ENOMEM;

   /* KGSL exposes no submitqueue introspection; report empty. */
   rsp->ret = 0;
   rsp->out_len = 0;
   return 0;
}

/* The nctx-retire-delay-ms diagnostic for a polled fence: one KGSL has retired is retired for the guest only once the delay
 * has passed since a poll first saw it. */
static int
kgsl_retire_delayed(int ret, uint32_t queue, uint32_t ts)
{
   const unsigned delay_ms = kgsl_retire_delay_ms();
   if (ret || !delay_ms)
      return ret;

   static uint32_t seen_ts, seen_queue;
   static uint64_t seen_ns;
   const uint64_t now = kgsl_stream_now_ns();
   if (seen_ts != ts || seen_queue != queue) {
      seen_ts = ts;
      seen_queue = queue;
      seen_ns = now;
   }
   return now - seen_ns < delay_ms * 1000000ull ? -ETIMEDOUT : 0;
}

static int
kgsl_ccmd_wait_fence(struct drm_context *dctx, struct vdrm_ccmd_req *hdr)
{
   const struct msm_ccmd_wait_fence_req *req = to_msm_ccmd_wait_fence_req(hdr);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct msm_ccmd_wait_fence_rsp *rsp = kgsl_ctx_rsp(kctx, hdr, sizeof(*rsp));

   if (!rsp)
      return -ENOMEM;

   /* Never stall the single-threaded host: the guest polls if the fence is not
    * yet signaled, so this handler must always return promptly.
    *
    * DroidVM_F: timeout 0 is NOT a non-blocking poll here -- KGSL treats a zero
    * timeout as "wait indefinitely", which is exactly what we observed on the
    * tablet: a WAIT_FENCE ccmd entered the dispatcher and never came back
    * (round-trip probe: "CCMD enter WAIT_FENCE ... n=49" with no matching
    * handler_done), wedging the guest VM.
    *
    * DroidVM_F2 (this change): even a 1ms timeout costs the host real time --
    * the guest polls WAIT_FENCE ~250x/s, and the ioctl's own tail in the probe
    * was p99 = max = 8004us, i.e. it does not honour 1ms on this kernel.  Under
    * bursty submission (measured up to 2895 submits/s) that turns into seconds
    * of host backlog, which the guest then waits out as multi-second stalls.
    *
    * So query first: KGSL_TIMESTAMP_RETIRED via READTIMESTAMP_CTXTID is a plain
    * read (no wait) and tells us exactly whether the GPU passed the timestamp,
    * which is the same condition WAITTIMESTAMP waits for.  Not retired => report
    * -ETIMEDOUT immediately (guest re-polls after its backoff, same semantics as
    * before) instead of sleeping in the kernel.  If the kernel rejects that
    * ioctl we cache the failure once and keep the old bounded path, so this can
    * never make the machine worse than it was.
    */
   if (kgsl_stream_check_enabled())
      kgsl_stream_check_verify(dctx, kctx);

   const uint32_t ts = kgsl_queue_timestamp(kctx, req->queue_id, req->fence);

   if (!kctx->wait_fence_readts_unsupported) {
      struct kgsl_cmdstream_readtimestamp_ctxtid read = {
         .context_id = req->queue_id,
         .type = KGSL_TIMESTAMP_RETIRED,
         .timestamp = 0,
      };

      if (!kgsl_ioctl(dctx->fd, IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID, &read)) {
         kctx->wait_fence_readts_calls++;

         if (read.timestamp >= ts) {
            kctx->wait_fence_readts_ready++;
            rsp->ret = kgsl_retire_delayed(0, req->queue_id, ts);
         } else {
            rsp->ret = -ETIMEDOUT;
         }

         if ((kctx->wait_fence_readts_calls & 4095) == 0) {
            drm_log("wait_fence: nonblocking readts calls=%" PRIu64 " ready=%" PRIu64
                    " notready=%" PRIu64 " (guest re-polls; host never sleeps)",
                    kctx->wait_fence_readts_calls, kctx->wait_fence_readts_ready,
                    kctx->wait_fence_readts_calls - kctx->wait_fence_readts_ready);
         }

         return 0;
      }

      kctx->wait_fence_readts_unsupported = true;
      drm_log("wait_fence: READTIMESTAMP_CTXTID unavailable (%s); "
              "falling back to the bounded 1ms WAITTIMESTAMP path",
              strerror(errno));
   }

   kctx->wait_fence_fallback_calls++;
   if ((kctx->wait_fence_fallback_calls & 1023) == 0) {
      drm_log("wait_fence: bounded fallback in use, calls=%" PRIu64,
              kctx->wait_fence_fallback_calls);
   }

   struct kgsl_device_waittimestamp_ctxtid wait = {
      .context_id = req->queue_id,
      .timestamp = ts,
      .timeout = 1,
   };

   rsp->ret = kgsl_ioctl(dctx->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait)
                 ? -errno
                 : 0;
   rsp->ret = kgsl_retire_delayed(rsp->ret, wait.context_id, wait.timestamp);
   return 0;
}

static int
kgsl_ccmd_set_debuginfo(UNUSED struct drm_context *dctx, UNUSED struct vdrm_ccmd_req *hdr)
{
   /* Guest process comm/cmdline -- no KGSL equivalent, accept and ignore. */
   return 0;
}

static const struct drm_ccmd ccmd_dispatch[] = {
#define HANDLER(N, n)                                                            \
   [MSM_CCMD_##N] = { #N, kgsl_ccmd_##n, sizeof(struct msm_ccmd_##n##_req) }
   HANDLER(NOP, nop),
   HANDLER(IOCTL_SIMPLE, ioctl_simple),
   HANDLER(GEM_NEW, gem_new),
   HANDLER(GEM_SET_IOVA, gem_set_iova),
   HANDLER(GEM_CPU_PREP, gem_cpu_prep),
   HANDLER(GEM_SET_NAME, gem_set_name),
   HANDLER(GEM_SUBMIT, gem_submit),
   HANDLER(GEM_UPLOAD, gem_upload),
   HANDLER(SUBMITQUEUE_QUERY, submitqueue_query),
   HANDLER(WAIT_FENCE, wait_fence),
   HANDLER(SET_DEBUGINFO, set_debuginfo),
#undef HANDLER
};

/*
 * ---------------------------------------------------------------------------
 * virgl_context vtable
 * ---------------------------------------------------------------------------
 */

static void
kgsl_renderer_attach_resource(struct virgl_context *vctx, struct virgl_resource *res)
{
   struct drm_context *dctx = to_drm_context(vctx);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct kgsl_object *obj = kgsl_object_from_res_id(kctx, res->res_id);

   if (obj)
      return;

   if (kgsl_diag_enabled())
      p_atomic_inc(&g_kgsl_diag.stats.attach_calls);

   drm_dbg("attach res_id=%u map_ptr=%p map_size=0x%" PRIx64 " map_info=0x%x",
           res->res_id, res->map_ptr, res->map_size, res->map_info);

   /* Cross-context import of an arena-backed BO.  Every BO on this path lives in
    * the single pre-shared arena, so when one context shares a BO to another
    * (e.g. vkcube's presented swapchain buffer imported by the weston-zink
    * compositor) the exporter (drm2kgsl_renderer_get_blob) hands crosvm a dup of the
    * whole arena memfd (VIRGL_RESOURCE_FD_SHM) plus map_ptr = arena base + the
    * BO's offset.  virgl_resource_export_fd() would report SHM and the DMABUF-only
    * path below would silently skip it -> res_id never registered -> the guest's
    * following GEM_SET_IOVA misses -> we bump async_error -> turnip escalates that
    * to a phantom "GPU faulted or hung" device-lost (the whole 71s-crash cascade).
    * Instead recover the sub-region from map_ptr, re-import it as our own mem_id,
    * and register res_id so GEM_SET_IOVA binds it into this context's VBO. */
   if (kgsl_blob_arena_init() && res->map_ptr &&
       (uint8_t *)res->map_ptr >= g_blob_arena.host_va &&
       (uint8_t *)res->map_ptr < g_blob_arena.host_va + g_blob_arena.size) {
      uint64_t offset = (uint8_t *)res->map_ptr - g_blob_arena.host_va;
      uint64_t size = ALIGN_POT(res->map_size, getpagesize());
      if (!size || offset + size > g_blob_arena.size) {
         drm_err("arena import res_id=%u bad range off=0x%" PRIx64
                 " size=0x%" PRIx64, res->res_id, offset, size);
         return;
      }

      uint32_t kgsl_flags = kgsl_guest_memflags(res->map_info == VIRGL_RENDERER_MAP_CACHE_CACHED, size);

      if (!kgsl_blob_arena_retain(offset, size))
         return;

      uint32_t mem_id = kgsl_import_arena_region(dctx->fd, offset, size, kgsl_flags);
      if (!mem_id) {
         kgsl_blob_arena_free(offset, size);
         return;
      }

      if (kgsl_diag_enabled())
         p_atomic_inc(&g_kgsl_diag.stats.arena_imports);

      uint32_t flags = res->map_info == VIRGL_RENDERER_MAP_CACHE_CACHED
         ? MSM_BO_CACHED : 0;
      struct kgsl_object *nobj = kgsl_object_create(mem_id, -1, flags, size, size);
      if (!nobj) {
         kgsl_free_gpuobj(dctx->fd, mem_id);
         kgsl_blob_arena_free(offset, size);
         return;
      }
      nobj->is_shm = true;
      nobj->arena_backed = true;
      nobj->arena_offset = offset;

      drm_context_object_set_res_id(dctx, &nobj->base, res->res_id);
      drm_dbg("arena cross-ctx import res_id=%u off=0x%" PRIx64 " size=0x%" PRIx64
              " mem_id=%u", res->res_id, offset, size, mem_id);
      return;
   }

   int fd;
   enum virgl_resource_fd_type fd_type = virgl_resource_export_fd(res, &fd);
   if (fd_type != VIRGL_RESOURCE_FD_DMABUF) {
      if (fd_type != VIRGL_RESOURCE_FD_INVALID)
         close(fd);
      return;
   }

   off_t size = lseek(fd, 0, SEEK_END);
   if (size < 0) {
      drm_err("lseek failed: %s", strerror(errno));
      close(fd);
      return;
   }

   struct kgsl_object *nobj =
      kgsl_object_create(0, fd, 0, size, ALIGN_POT(size, getpagesize()));
   if (!nobj) {
      close(fd);
      return;
   }

   nobj->pending_dmabuf_import = true;
   drm_context_object_set_res_id(dctx, &nobj->base, res->res_id);
}

static enum virgl_resource_fd_type
kgsl_renderer_export_opaque_handle(struct virgl_context *vctx,
                                   struct virgl_resource *res, int *out_fd)
{
   struct drm_context *dctx = to_drm_context(vctx);
   struct kgsl_context *kctx = to_kgsl_context(dctx);
   struct kgsl_object *obj = kgsl_object_from_res_id(kctx, res->res_id);

   if (!obj) {
      drm_err("invalid res_id %u", res->res_id);
      return VIRGL_RESOURCE_FD_INVALID;
   }

   if (!obj->exportable)
      return VIRGL_RESOURCE_FD_INVALID;

   /* An arena-backed BO must NOT export the arena fd itself.  On a crosvm
    * KgslPool that fd is the whole guest_mem memfd, so handing it out would give
    * the importer every page of guest RAM rather than this BO.  Build a udmabuf
    * bounded to the BO instead; byte zero of it is byte zero of the resource. */
   int fd;
   if (obj->arena_backed) {
      fd = kgsl_arena_window(obj->arena_offset, obj->blob_size);
      if (fd < 0)
         return VIRGL_RESOURCE_FD_INVALID;
   } else {
      fd = os_dupfd_cloexec(obj->dmabuf_fd);
      if (fd < 0) {
         drm_err("dup failed: %s", strerror(errno));
         return VIRGL_RESOURCE_FD_INVALID;
      }
   }

   if (kgsl_diag_enabled()) {
      p_atomic_inc(&g_kgsl_diag.stats.opaque_exports);
      if (obj->arena_backed)
         p_atomic_inc(&g_kgsl_diag.stats.arena_opaque_exports);
   }

   *out_fd = fd;
   return VIRGL_RESOURCE_FD_DMABUF;
}

/* Arena-mode variant of drm_context_get_shmem_blob(): the generic helper backs
 * the shmem control buffer with its own memfd, whose host mapping lies outside
 * the pre-shared arena, so it would take the runtime-SHARE path while every
 * other BO of the context is already in the guest's stage-2.  Sub-allocate from
 * the arena instead and hand back map_ptr so the resource maps inside it.  Host and guest both map this range cacheable,
 * so no explicit maintenance is needed (unlike the WC-mapped BOs). */
static int
kgsl_get_arena_shmem_blob(struct kgsl_context *kctx, uint64_t blob_size,
                          uint32_t blob_flags, struct virgl_context_blob *blob)
{
   struct drm_context *dctx = &kctx->base;

   if (blob_flags != VIRGL_RENDERER_BLOB_FLAG_USE_MAPPABLE) {
      drm_err("invalid blob_flags: 0x%x", blob_flags);
      return -EINVAL;
   }
   if (dctx->shmem || dctx->blob_size) {
      drm_err("there can be only one!");
      return -EINVAL;
   }
   if (blob_size < sizeof(*kctx->shmem) || blob_size > UINT32_MAX) {
      drm_err("invalid blob size 0x%" PRIx64, blob_size);
      return -EINVAL;
   }

   int fd = os_dupfd_cloexec(g_blob_arena.fd);
   if (fd < 0) {
      drm_err("arena dup failed: %s", strerror(errno));
      return -ENOMEM;
   }

   uint64_t offset;
   if (!kgsl_blob_arena_alloc(blob_size, &offset)) {
      drm_err("arena exhausted for shmem blob (size=0x%" PRIx64 ")", blob_size);
      close(fd);
      return -ENOMEM;
   }

   /* Arena ranges are recycled — scrub whatever the last tenant left. */
   uint8_t *ptr = g_blob_arena.host_va + offset;
   memset(ptr, 0, blob_size);

   dctx->shmem = (struct vdrm_shmem *)ptr;
   dctx->shmem->rsp_mem_offset = sizeof(*kctx->shmem);
   dctx->rsp_mem = ptr + sizeof(*kctx->shmem);
   dctx->rsp_mem_sz = blob_size - sizeof(*kctx->shmem);
   dctx->blob_size = blob_size;

   kctx->shmem_arena_backed = true;
   kctx->shmem_arena_offset = offset;

   blob->type = VIRGL_RESOURCE_FD_SHM;
   blob->u.fd = fd;
   blob->map_ptr = ptr;
   blob->map_info = VIRGL_RENDERER_MAP_CACHE_CACHED;
   return 0;
}

/* Park the VMM's dma-buf for the guest-allocated blob whose get_blob() comes next. */
static int
drm2kgsl_renderer_set_guest_blob_fd(struct virgl_context *vctx, uint64_t blob_id, int fd)
{
   struct kgsl_context *kctx = to_kgsl_context(to_drm_context(vctx));

   if (kctx->pending_guest_fd >= 0) {
      /* Two sets without an intervening get_blob means the pairing assumption is wrong, and
       * dropping the older fd would leak it silently. */
      drm_err("guest blob fd already pending (blob_id=%" PRIu64 "); dropping the stale one",
              blob_id);
      close(kctx->pending_guest_fd);
   }
   kctx->pending_guest_fd = fd;
   return 0;
}

static int
drm2kgsl_renderer_get_blob(struct virgl_context *vctx, uint32_t res_id, uint64_t blob_id,
                       uint64_t blob_size, uint32_t blob_flags,
                       struct virgl_context_blob *blob)
{
   struct drm_context *dctx = to_drm_context(vctx);
   struct kgsl_context *kctx = to_kgsl_context(dctx);

   if ((blob_id >> 32) != 0) {
      drm_err("invalid blob_id: %" PRIu64, blob_id);
      return -EINVAL;
   }

   /* blob_id 0 is the msm shmem control buffer. */
   if (blob_id == 0) {
      int ret = kgsl_blob_arena_init()
         ? kgsl_get_arena_shmem_blob(kctx, blob_size, blob_flags, blob)
         : drm_context_get_shmem_blob(dctx, "kgsl-shmem", sizeof(*kctx->shmem),
                                      blob_size, blob_flags, blob);
      if (ret)
         return ret;
      if (kgsl_diag_enabled())
         p_atomic_inc(&g_kgsl_diag.stats.shmem_blob_exports);
      kctx->shmem = to_msm_shmem(dctx->shmem);
      return 0;
   }

   if (!drm_context_res_id_unused(dctx, res_id)) {
      drm_err("Invalid res_id %u", res_id);
      return -EINVAL;
   }

   struct kgsl_object *obj = kgsl_object_from_blob_id(kctx, blob_id);
   if (!obj) {
      drm_err("No object for ctx=%u blob_id %" PRIu64, dctx->base.ctx_id, blob_id);
      return -ENOENT;
   }

   if (obj->exported) {
      drm_err("Already exported!");
      return -EINVAL;
   }

   if (obj->blob_size != blob_size) {
      drm_err("Invalid blob size 0x%" PRIx64 " != 0x%" PRIx64, obj->blob_size, blob_size);
      return -EINVAL;
   }

   /*
    * GUEST-ALLOC completion.  GEM_NEW left this object empty on purpose; the pages are the
    * guest's, and they reach us as the dma-buf the VMM built from the blob's iovecs and handed
    * over with virgl_renderer_resource_set_guest_blob_fd().  Import it, bind it at the iova the
    * guest already picked, and the object is whole.
    *
    * Failing here is worth being loud about: the guest has committed to this iova and cannot
    * retry with different pages, so a silent -ENOENT would surface much later as a GPU fault.
    */
   if (obj->guest_alloc) {
      if (kctx->pending_guest_fd < 0) {
         drm_err("guest-alloc blob_id=%" PRIu64 " has no dma-buf from the VMM; "
                 "is udmabuf enabled and CREATE_GUEST_HANDLE set?", blob_id);
         return -ENOENT;
      }
      int gfd = kctx->pending_guest_fd;
      kctx->pending_guest_fd = -1;

      uint32_t kgsl_flags = kgsl_guest_memflags(obj->flags & (MSM_BO_CACHED_COHERENT | MSM_BO_CACHED), obj->blob_size);

      uint32_t mem_id = kgsl_import_dmabuf(dctx->fd, gfd, kgsl_flags);
      if (!mem_id) {
         close(gfd);
         return -ENOMEM;
      }
      obj->mem_id = mem_id;
      obj->dmabuf_fd = gfd;   /* handed to the resource below; KGSL keeps its own reference */

      int bret = kgsl_vbo_bind(kctx, obj, obj->iova);
      if (bret) {
         drm_err("guest-alloc bind failed blob_id=%" PRIu64 " iova=0x%" PRIx64,
                 blob_id, obj->iova);
         return bret;
      }
      drm_dbg("guest-alloc completed blob_id=%" PRIu64 " mem_id=%u iova=0x%" PRIx64,
              blob_id, mem_id, obj->iova);
   }

   drm_context_object_set_res_id(dctx, &obj->base, res_id);

   /* Paged arena BOs have no backing fd of their own, but the guest still
    * creates a virtio resource for each one (submits reference BOs by res_id).
    * Hand back a dup of the arena memfd so the resource plumbing is satisfied;
    * the guest never maps these (CPU access goes through its own stage-1
    * stitch of the arena) and the fd dies with the resource. */
   if (!obj->mem_id) {
      if (!kctx->arena)
         return -EINVAL;
      int afd = os_dupfd_cloexec(kctx->arena->dmabuf_fd);
      if (afd < 0)
         return -EINVAL;
      blob->type = VIRGL_RESOURCE_FD_SHM;
      blob->u.fd = afd;
      blob->map_info = VIRGL_RENDERER_MAP_CACHE_WC;
      obj->exported = true;
      obj->exportable = false;
      if (kgsl_diag_enabled())
         p_atomic_inc(&g_kgsl_diag.stats.paged_blob_exports);
      return 0;
   }

   if (obj->arena_backed) {
      int fd = os_dupfd_cloexec(g_blob_arena.fd);
      if (fd < 0) {
         drm_err("arena dup failed: %s", strerror(errno));
         return -EINVAL;
      }
      blob->type = VIRGL_RESOURCE_FD_SHM;
      blob->u.fd = fd;
      blob->map_ptr = g_blob_arena.host_va + obj->arena_offset;
      /* Bias by where the arena starts inside the fd: on a crosvm KgslPool the
       * arena is a slice of the guest_mem memfd, so the raw arena offset would
       * point somewhere in guest RAM. The (offset, size) pair is what bounds
       * what the importer can reach, not the fd. */
      blob->fd_offset = g_blob_arena.fd_offset + obj->arena_offset;
      blob->map_info = (obj->flags & (MSM_BO_CACHED | MSM_BO_CACHED_COHERENT))
         ? VIRGL_RENDERER_MAP_CACHE_CACHED
         : VIRGL_RENDERER_MAP_CACHE_WC;
      obj->exported = true;
      obj->exportable = !!(blob_flags & VIRGL_RENDERER_BLOB_FLAG_USE_MAPPABLE);
      if (kgsl_diag_enabled())
         p_atomic_inc(&g_kgsl_diag.stats.arena_blob_exports);
      return 0;
   }

   /* Hand back the backing fd for the guest to map through GuestAccept.  Our own
    * BOs are THP memfds (SHM); externally-imported BOs are dmabufs.
    */
   int fd = os_dupfd_cloexec(obj->dmabuf_fd);
   if (fd < 0) {
      drm_err("dup failed: %s", strerror(errno));
      return -EINVAL;
   }

   blob->type = obj->is_shm ? VIRGL_RESOURCE_FD_SHM : VIRGL_RESOURCE_FD_DMABUF;
   blob->u.fd = fd;
   blob->fd_offset = 0;

   if (obj->flags & (MSM_BO_CACHED | MSM_BO_CACHED_COHERENT))
      blob->map_info = VIRGL_RENDERER_MAP_CACHE_CACHED;
   else
      blob->map_info = VIRGL_RENDERER_MAP_CACHE_WC;

   obj->exported = true;
   obj->exportable = !!(blob_flags & VIRGL_RENDERER_BLOB_FLAG_USE_MAPPABLE);
   if (kgsl_diag_enabled())
      p_atomic_inc(&g_kgsl_diag.stats.dmabuf_blob_exports);

   return 0;
}

/* NCTX_RETIRE_DELAY_MS, or the number in /data/local/tmp/nctx-retire-delay-ms (diagnostic): the guest hears that a timestamp
 * retired this many milliseconds after KGSL says so -- whether what the guest does on completion (reusing the memory the
 * submission read) comes too early for a GPU that had not quite finished. */
static unsigned
kgsl_retire_delay_ms(void)
{
   static int ms = -1;
   if (ms < 0) {
      const char *text = getenv("NCTX_RETIRE_DELAY_MS");
      ms = text ? atoi(text) : 0;
      FILE *f = fopen("/data/local/tmp/nctx-retire-delay-ms", "r");
      if (f) {
         if (fscanf(f, "%d", &ms) != 1)
            ms = 0;
         fclose(f);
      }
      if (ms < 0 || ms > 1000)
         ms = 0;
      drm_err("RETIRE-DELAY %d ms", ms);
   }
   return (unsigned)ms;
}

/* drm_timeline wait_timestamp hook: block the per-context sync thread until the
 * GPU retires (ctx_id, timestamp), bypassing TIMESTAMP_EVENT(FENCE)+sync_file.
 * arg is the KGSL device fd.  Chunked timeout keeps drm_timeline_fini responsive
 * (ETIMEDOUT => caller re-waits); GPU fault/recovery returns an error that the
 * caller treats as retired, matching the sync_file signal-on-error behavior. */
static int
kgsl_timeline_wait_timestamp(void *arg, uint32_t ctx_id, uint32_t timestamp)
{
   int fd = (int)(intptr_t)arg;
   bool diag = kgsl_diag_enabled();
   struct timespec start = { 0 };
   struct timespec end = { 0 };
   struct kgsl_device_waittimestamp_ctxtid wait = {
      .context_id = ctx_id,
      .timestamp = timestamp,
      .timeout = 3000, /* ms */
   };

   if (diag) {
      p_atomic_inc(&g_kgsl_diag.stats.wait_calls);
      clock_gettime(CLOCK_MONOTONIC, &start);
   }

   int ret = kgsl_ioctl(fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait);
   int saved_errno = errno;

   if (diag) {
      clock_gettime(CLOCK_MONOTONIC, &end);
      uint64_t start_ns = (uint64_t)start.tv_sec * NSEC_PER_SEC + start.tv_nsec;
      uint64_t end_ns = (uint64_t)end.tv_sec * NSEC_PER_SEC + end.tv_nsec;
      if (end_ns >= start_ns)
         p_atomic_add(&g_kgsl_diag.stats.wait_ns, end_ns - start_ns);
      if (ret == -1) {
         if (saved_errno == ETIMEDOUT)
            p_atomic_inc(&g_kgsl_diag.stats.wait_timeouts);
         else
            p_atomic_inc(&g_kgsl_diag.stats.wait_errors);
      }
   }

   if (ret == 0) {
      if (kgsl_retire_delay_ms())
         usleep(kgsl_retire_delay_ms() * 1000);
      return 0; /* retired */
   }
   return saved_errno == ETIMEDOUT ? ETIMEDOUT : (saved_errno ? saved_errno : -1);
}

static int
kgsl_renderer_submit_fence(struct virgl_context *vctx, uint32_t flags,
                           uint32_t ring_idx, uint64_t fence_id)
{
   struct drm_context *dctx = to_drm_context(vctx);
   struct kgsl_context *kctx = to_kgsl_context(dctx);

   if (ring_idx > g_nr_timelines) {
      drm_err("invalid ring_idx: %u", ring_idx);
      return -EINVAL;
   }

   /* ring_idx 0 is the host-CPU timeline: already passed by the time we are
    * called.  Likewise if the queue produced no out-fence, signal immediately.
    */
   if (ring_idx == 0 || !drm_timeline_has_pending(&kctx->timelines[ring_idx - 1])) {
      if (kgsl_diag_enabled())
         p_atomic_inc(&g_kgsl_diag.stats.immediate_fences);
      vctx->fence_retire(vctx, ring_idx, fence_id);
      return 0;
   }

   int ret = drm_timeline_submit_fence(&kctx->timelines[ring_idx - 1], flags, fence_id);
   if (ret == 0 && kgsl_diag_enabled())
      p_atomic_inc(&g_kgsl_diag.stats.queued_fences);
   return ret;
}

static void
kgsl_renderer_fence_retire(struct virgl_context *vctx, uint32_t ring_idx,
                           uint64_t fence_id)
{
   vctx->fence_retire(vctx, ring_idx, fence_id);
}

static void
kgsl_renderer_destroy(struct virgl_context *vctx)
{
   struct drm_context *dctx = to_drm_context(vctx);
   struct kgsl_context *kctx = to_kgsl_context(dctx);

   kgsl_diag_report("context-destroy");

   for (unsigned i = 0; i < g_nr_timelines; i++)
      drm_timeline_fini(&kctx->timelines[i]);

   /* Arena-backed shmem: return the range and detach it, or
    * drm_context_unmap_shmem_blob() would munmap a hole into the long-lived
    * arena mapping (SIGSEGV once the offset is reused by a later BO). */
   if (kctx->shmem_arena_backed) {
      kgsl_blob_arena_free(kctx->shmem_arena_offset, dctx->blob_size);
      dctx->shmem = NULL;
      dctx->rsp_mem = NULL;
      dctx->rsp_mem_sz = 0;
      dctx->blob_size = 0;
      kctx->shmem = NULL;
      kctx->shmem_arena_backed = false;
   }

   /* A context that unbinds freed BOs leaves nothing bound in its slice either: an unbind of
    * child 0 clears the whole range, whatever it maps (ranges of BOs it moved or imported), so
    * the next context to claim the slice starts from the zero page. */
   if (kctx->unbind_freed && kctx->va_slice_idx >= 0)
      kgsl_vbo_op(kctx, 0, kctx->va_slice_base, kctx->va_slice_size, KGSL_GPUMEM_RANGE_OP_UNBIND);

   drm_context_deinit(dctx); /* frees remaining objects via free_object */


   /* The VBO is global (shared by all contexts) -- do not free it here. */
   kgsl_va_slice_release(kctx);
   if (kctx->dma_heap_fd >= 0)
      close(kctx->dma_heap_fd);

   _mesa_hash_table_destroy(kctx->sq_to_ring_idx_table, NULL);
   _mesa_hash_table_destroy(kctx->sq_to_timestamp_table,
                            kgsl_queue_timestamp_map_delete);

   if (kctx->constraint_on)
      kgsl_vcpu_animating(-1);
   for (unsigned k = 0; k < ARRAY_SIZE(kctx->stream_recs); k++)
      kgsl_stream_rec_free(&kctx->stream_recs[k]);
   free(kctx);
}

/*
 * Reserve the whole guest VA range as a single VBO, walking the size ladder
 * down until the kernel accepts it.  Returns 0 and fills *out_id / *out_base /
 * *out_size on success.
 */
static int
kgsl_alloc_vbo(int fd, uint32_t *out_id, uint64_t *out_base, uint64_t *out_size)
{
   /* The VBO flag lives in bit 34, so it can only be expressed through the
    * 64-bit-flags GPUOBJ_ALLOC ioctl (GPUMEM_ALLOC_ID's flags are 32-bit).
    * For a VBO, `size` is the virtual address range to reserve; the VBO flag
    * makes it virtual-only (no physical backing).  The alloc path does not use
    * va_len.  GPUOBJ_ALLOC does not return the gpuaddr, so query it separately
    * with GPUOBJ_INFO.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(vbo_size_ladder); i++) {
      struct kgsl_gpuobj_alloc req = {
         .size = vbo_size_ladder[i],
         .flags = KGSL_MEMFLAGS_VBO,
      };

      if (kgsl_ioctl(fd, IOCTL_KGSL_GPUOBJ_ALLOC, &req)) {
         drm_dbg("GPUOBJ_ALLOC(VBO, size=0x%" PRIx64 ") failed: %s",
                 vbo_size_ladder[i], strerror(errno));
         continue;
      }

      struct kgsl_gpuobj_info info = { .id = req.id };
      if (kgsl_ioctl(fd, IOCTL_KGSL_GPUOBJ_INFO, &info)) {
         drm_dbg("GPUOBJ_INFO(id=%u) failed: %s", req.id, strerror(errno));
         kgsl_free_gpuobj(fd, req.id);
         continue;
      }

      drm_log("VBO ok: id=%u gpuaddr=0x%" PRIx64 " size=0x%" PRIx64,
              req.id, (uint64_t)info.gpuaddr, vbo_size_ladder[i]);
      *out_id = req.id;
      *out_base = info.gpuaddr;
      *out_size = vbo_size_ladder[i];
      return 0;
   }

   drm_err("VBO allocation failed at every size: %s", strerror(errno));
   return -ENOMEM;
}

struct virgl_context *
drm2kgsl_renderer_create(int fd, size_t debug_len, const char *debug_name)
{
   if (kgsl_diag_enabled())
      kgsl_diag_log("KGSL_DIAG context-create pid=%d", getpid());

   drm_dbg("");

   struct kgsl_context *kctx =
      calloc(1, sizeof(*kctx) + g_nr_timelines * sizeof(kctx->timelines[0]));
   if (!kctx)
      return NULL;
   bool drm_initialized = false;

   kctx->use_wait_timestamp = kgsl_use_wait_timestamp();
   kctx->dma_heap_fd = -1;
   kctx->pending_guest_fd = -1;   /* calloc gives 0, which is a valid fd */
   kctx->unbind_freed = !getenv("NCTX_KEEP_FREED_RANGES");
   if (!kctx->unbind_freed)
      drm_log("context %.*s: freed guest BOs stay bound (NCTX_KEEP_FREED_RANGES)",
              (int)(debug_name ? debug_len : 0), debug_name ? debug_name : "");
   if (kgsl_diag_enabled())
      kgsl_diag_log("KGSL_DIAG sync-mode gpu_id=%u chip_id=0x%" PRIx64
                    " mode=%s",
                    g_gpu_id,
                    g_chip_id,
                    kctx->use_wait_timestamp ? "timestamp-wait" : "legacy-sync-file");

   /* Sentinel: no VA slice claimed yet.  fail_early / destroy only return a
    * slice when this is >= 0, so a failure before the claim below (or a double
    * free) never clears a bit that belongs to another live context. */
   kctx->va_slice_idx = -1;

   kctx->dma_heap_fd = open(dma_heap_path, O_RDONLY | O_CLOEXEC);
   if (kctx->dma_heap_fd < 0) {
      drm_err("open %s failed: %s", dma_heap_path, strerror(errno));
      goto fail_early;
   }

   /* All contexts share the single global VBO allocated at probe time.  KGSL
    * memory ids are per-process, so g_vbo_id is valid on this context's fd too.
    * Sharing one VBO keeps va_start stable regardless of what else (e.g. the
    * virgl 2D path) allocates GPU VA between probe and context creation -- a
    * per-context VBO would drift and no longer match the reported va_start.
    */
   kctx->vbo_id = g_vbo_id;
   kctx->vbo_base = g_va_start;

   /* Claim a disjoint VA slice for this context (geometry set at init). */
   {
      int idx = kgsl_va_slice_claim();
      if (idx < 0) {
         drm_err("out of VA slices (%u contexts)", g_va_nslices);
         goto fail_early;
      }
      kctx->va_slice_idx = idx;
      kctx->va_slice_base = g_va_start + (uint64_t)idx * g_va_slice_size;
      kctx->va_slice_size = g_va_slice_size;
      drm_log("VA slice %d: [0x%" PRIx64 ", +%lluGB)", idx,
              kctx->va_slice_base, (unsigned long long)(g_va_slice_size >> 30));
   }

   if (!drm_context_init(&kctx->base, fd, ccmd_dispatch, ARRAY_SIZE(ccmd_dispatch)))
      goto fail_early;
   drm_initialized = true;

   kctx->sq_to_ring_idx_table = _mesa_hash_table_create_u32_keys(NULL);
   kctx->sq_to_timestamp_table = _mesa_hash_table_create_u32_keys(NULL);
   if (!kctx->sq_to_ring_idx_table || !kctx->sq_to_timestamp_table) {
      drm_err("submitqueue timestamp table allocation failed");
      goto fail_early;
   }

   for (unsigned i = 0; i < g_nr_timelines; i++) {
      drm_timeline_init(&kctx->timelines[i], &kctx->base.base, "kgsl-sync",
                        i + 1, kgsl_renderer_fence_retire);
      /* Timestamp mode avoids sync_file allocation; legacy mode uses the
       * TIMESTAMP_EVENT(FENCE)+poll path. */
      if (kctx->use_wait_timestamp)
         drm_timeline_set_wait_timestamp_fn(&kctx->timelines[i],
                                            kgsl_timeline_wait_timestamp,
                                            (void *)(intptr_t)fd);
   }

   kctx->base.base.destroy = kgsl_renderer_destroy;
   kctx->base.base.attach_resource = kgsl_renderer_attach_resource;
   kctx->base.base.export_opaque_handle = kgsl_renderer_export_opaque_handle;
   kctx->base.base.get_blob = drm2kgsl_renderer_get_blob;
   kctx->base.base.set_guest_blob_fd = drm2kgsl_renderer_set_guest_blob_fd;
   kctx->base.base.submit_fence = kgsl_renderer_submit_fence;
   kctx->base.free_object = kgsl_renderer_free_object;

   /* msm wire protocol only requires 4-byte alignment. */
   kctx->base.ccmd_alignment = 4;

   return &kctx->base.base;

fail_early:
   /* Return the VA slice if we already claimed one.  Without this, every
    * failed create (e.g. drm_context_init OOM) permanently leaks a slice;
    * after 32 leaks all CtxCreate return ENOMEM until crosvm restarts. */
   kgsl_va_slice_release(kctx);
   if (drm_initialized)
      drm_context_deinit(&kctx->base);
   _mesa_hash_table_destroy(kctx->sq_to_ring_idx_table, NULL);
   _mesa_hash_table_destroy(kctx->sq_to_timestamp_table,
                            kgsl_queue_timestamp_map_delete);
   if (kctx->dma_heap_fd >= 0)
      close(kctx->dma_heap_fd);
   if (!drm_initialized)
      close(fd);
   free(kctx);
   return NULL;
}

/*
 * ---------------------------------------------------------------------------
 * Probe
 * ---------------------------------------------------------------------------
 */

int
drm2kgsl_renderer_probe(int fd, struct virgl_renderer_capset_drm *capset)
{
   if (kgsl_diag_enabled())
      kgsl_diag_log("KGSL_DIAG probe pid=%d", getpid());

   drm_log("");

   struct kgsl_devinfo devinfo = { 0 };
   if (kgsl_getprop(fd, KGSL_PROP_DEVICE_INFO, &devinfo, sizeof(devinfo))) {
      drm_err("KGSL_PROP_DEVICE_INFO failed: %s", strerror(errno));
      return -ENOTSUP;
   }

   /* The chip id as KGSL gives it, fuse byte and all. It used to go to the guest with its last byte zeroed (the
    * device table of the guest's Mesa then had no entry for the Adreno 840's 0x44050a31, only "patch level 0"
    * ones added for this host); the tables have the real ids now -- 0x43051401, 0x44050001, 0x44050a31 -- and that
    * byte is what tells an Adreno 840 of 2 slices (0x44050a21) from one of 3, which are different device entries.
    */
   g_chip_id = devinfo.chip_id;
   /* Some vendor KGSL builds leave devinfo.gpu_id at zero.  Keep the
    * chip-id-derived value exposed through the guest capset for compatibility;
    * the A830 fence policy below matches the canonical chip id directly. */
   g_gpu_id = devinfo.gpu_id;
   if (!g_gpu_id)
      g_gpu_id = ((devinfo.chip_id >> 24) & 0xff) * 100 +
                 ((devinfo.chip_id >> 16) & 0xff) * 10 +
                 ((devinfo.chip_id >>  8) & 0xff);
   drm_log("KGSL chip_id=0x%" PRIx64 " -> reported 0x%" PRIx64 " gpu_id=%u",
           (uint64_t)devinfo.chip_id, g_chip_id, g_gpu_id);
   g_gmem_size = devinfo.gmem_sizebytes;

   uint64_t gmem_iova = 0;
   kgsl_getprop(fd, KGSL_PROP_UCHE_GMEM_VADDR, &gmem_iova, sizeof(gmem_iova));
   g_gmem_base = gmem_iova;

   g_highest_bank_bit = 0;
   kgsl_getprop(fd, KGSL_PROP_HIGHEST_BANK_BIT, &g_highest_bank_bit,
                sizeof(g_highest_bank_bit));

   if (kgsl_getprop(fd, KGSL_PROP_UCHE_TRAP_BASE, &g_uche_trap_base,
                    sizeof(g_uche_trap_base)))
      g_uche_trap_base = 0x1fffffffff000ull; /* known hardcoded fallback */

   /* Read host Adreno max GPU clock so guests (e.g. Mesa freedreno) see a
    * non-zero MSM_PARAM_MAX_FREQ and enable GL_ARB_timer_query (OpenGL 4.6). */
   g_max_freq = 0;
   {
      FILE *fp = fopen("/sys/class/kgsl/kgsl-3d0/max_gpuclk", "r");
      if (fp) {
         unsigned long long hz = 0;
         if (fscanf(fp, "%llu", &hz) == 1 && hz > 0 && hz <= UINT32_MAX)
            g_max_freq = (uint32_t)hz;
         fclose(fp);
      }
      if (!g_max_freq)
         g_max_freq = 1000000000u; /* 1 GHz fallback */
   }

   /* Reserve the one global VBO covering the guest VA range and report its
    * base/size as va_start/va_size.  Keep it (and an fd to keep KGSL's
    * per-process memory alive) for the whole renderer lifetime; every context
    * binds into this same VBO.
    */
   if (kgsl_alloc_vbo(fd, &g_vbo_id, &g_va_start, &g_va_size))
      return -ENOTSUP;
   g_keeper_fd = dup(fd);
   if (g_keeper_fd < 0) {
      drm_err("dup keeper fd failed: %s", strerror(errno));
      return -ENOMEM;
   }

   /* One priority, one ring (each priority is a ring, as msm's are), unless the host offers more: DRM2KGSL_PRIORITIES=2 or 3
    * gives the guest that many submitqueue priorities, the higher ones the kernel's default and the lowest below it
    * (kgsl_priority_flags). Opt-in: a guest made for one ring is unchanged without it.
    * Measured on an SM8650 (Adreno 750) with the iPadOS guest's render server raised to the second ringbuffer: the GPU clock
    * stayed at its lowest (231 MHz, the governor seeing 63-68% busy) and GFXBench ALU 2 onscreen fell from 95-98 to 43-48 fps;
    * unset, the clock went to 422-578 MHz. Why the governor held is not known. Leave it unset.
    */
   uint64_t priorities = 1;
   kgsl_parse_u64_env("DRM2KGSL_PRIORITIES", &priorities);
   g_nr_timelines = (unsigned)CLAMP(priorities, 1, 3);

   /* Advertise a recent drm/msm uabi so the guest turnip enables the modern
    * code paths (userspace IOVA, FENCE_SN_IN).  There is no real msm kernel
    * behind us, but the guest gates features on these numbers.
    */
   capset->version_major = 1;
   capset->version_minor = 12;
   capset->version_patchlevel = 0;

   capset->wire_format_version = 2;
   capset->u.msm.has_cached_coherent = 1;
   capset->u.msm.priorities = g_nr_timelines;
   capset->u.msm.va_start = g_va_start;
   capset->u.msm.va_size = g_va_size;
   capset->u.msm.gpu_id = g_gpu_id;
   capset->u.msm.max_freq = g_max_freq;
   capset->u.msm.gmem_size = g_gmem_size;
   capset->u.msm.gmem_base = g_gmem_base;
   capset->u.msm.chip_id = g_chip_id;
   capset->u.msm.highest_bank_bit = g_highest_bank_bit;
   capset->u.msm.uche_trap_base = g_uche_trap_base;
   capset->u.msm.has_preemption = VIRTGPU_CAP_BOOL_FALSE;
   capset->u.msm.has_raytracing = VIRTGPU_CAP_BOOL_FALSE;
   /* Host udmabuf entries require host-page-aligned offsets and lengths. */
   const long backing_page = sysconf(_SC_PAGESIZE);
   _Static_assert(offsetof(struct virgl_renderer_capset_drm, u.msm.backing_page_tag) == 112,
                  "guest backing capability wire offset");
   if (backing_page == 4096 || backing_page == 16384 || backing_page == 65536) {
      capset->u.msm.backing_page_tag = 0x31475042; /* BPG1 */
      capset->u.msm.backing_page_size = backing_page;
   }

   drm_log("gpu_id=%u chip_id=0x%" PRIx64 " va_start=0x%" PRIx64
           " va_size=0x%" PRIx64 " gmem_size=%u hbb=%u",
           g_gpu_id, g_chip_id, g_va_start, g_va_size, g_gmem_size,
           g_highest_bank_bit);

   if (!g_va_size) {
      drm_log("no usable VA range");
      return -ENOTSUP;
   }

   /* Derive slice geometry from the VBO KGSL actually granted.  Aim for
    * KGSL_VA_SLICES slices, but keep each slice >=
    * KGSL_VA_SLICE_MIN so a small VBO trades context count for a usable
    * per-context VA budget rather than handing turnip a slice too small to
    * allocate into. */
   {
      unsigned want = KGSL_VA_SLICES;
      const char *env_slices = getenv("DRM2KGSL_VA_SLICES");
      if (env_slices && env_slices[0] >= '0' && env_slices[0] <= '9') {
         char *end = NULL;
         errno = 0;
         unsigned long parsed = strtoul(env_slices, &end, 10);
         if (errno == 0 && end != env_slices && *end == '\0' && parsed >= 1) {
            if (parsed > KGSL_VA_MAX_SLICES)
               parsed = KGSL_VA_MAX_SLICES;
            want = (unsigned)parsed;
         }
      }
      uint64_t slice = g_va_size / want;
      /* Align slice size down to 2 MiB so every va_slice_base stays page/2 MiB aligned
       * even for non-power-of-2 slice counts (e.g., 48/60/96) and never hits BIND_RANGES EINVAL. */
      slice &= ~((1ull << 21) - 1);
      if (slice < KGSL_VA_SLICE_MIN) {
         slice = KGSL_VA_SLICE_MIN;
         want = (unsigned)(g_va_size / slice);
         if (want > KGSL_VA_MAX_SLICES)
            want = KGSL_VA_MAX_SLICES;
      }
      if (want == 0) {
         drm_log("VA range 0x%" PRIx64 " too small for even one %lluGB slice",
                 g_va_size, (unsigned long long)(KGSL_VA_SLICE_MIN >> 30));
         return -ENOTSUP;
      }
      g_va_slice_size = slice;
      g_va_nslices = want;
      drm_log("VA slices: %u x %lluGB over VBO 0x%" PRIx64,
              g_va_nslices, (unsigned long long)(slice >> 30), g_va_size);
   }

   return 0;
}
