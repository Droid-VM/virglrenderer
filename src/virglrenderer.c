/**************************************************************************
 *
 * Copyright (C) 2014 Red Hat Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 *
 **************************************************************************/

#include <stdio.h>
#include <time.h>

#include <epoxy/gl.h>

#include <sys/stat.h>
#include <fcntl.h>
#include <errno.h>
#include <unistd.h>
#include <sys/mman.h>
#if defined(__linux__)
#include <linux/udmabuf.h>
#include <dirent.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#endif

#include "pipe/p_state.h"
#include "util/u_format.h"
#include "util/u_math.h"
#include "vkr_allocator.h"
#include "vkr_virgl_adapter.h"
#include "drm_renderer.h"
#include "vrend_renderer.h"
#include "proxy/proxy_renderer.h"
#include "vrend_winsys.h"

#include "virglrenderer.h"
#include "virglrenderer_hw.h"

#include "virgl_context.h"
#include "virgl_fence.h"
#include "virgl_resource.h"
#include "virgl_util.h"

struct global_state {
   bool client_initialized;
   void *cookie;
   int flags;
   const struct virgl_renderer_callbacks *cbs;

   bool resource_initialized;
   bool context_initialized;
   bool winsys_initialized;
   bool vrend_initialized;
   bool vkr_initialized;
   bool proxy_initialized;
   bool external_winsys_initialized;
   bool fence_initialized;
};

static struct global_state state;

/* new API - just wrap internal API for now */

static int virgl_renderer_resource_create_internal(struct virgl_renderer_resource_create_args *args,
                                                   UNUSED struct iovec *iov, UNUSED uint32_t num_iovs,
                                                   void *image)
{
   struct virgl_resource *res;
   struct pipe_resource *pipe_res;
   struct vrend_renderer_resource_create_args vrend_args =  { 0 };

   if (!state.vrend_initialized)
      return EINVAL;

   /* do not accept handle 0 */
   if (args->handle == 0)
      return EINVAL;

   vrend_args.target = args->target;
   vrend_args.format = args->format;
   vrend_args.bind = args->bind;
   vrend_args.width = args->width;
   vrend_args.height = args->height;
   vrend_args.depth = args->depth;
   vrend_args.array_size = args->array_size;
   vrend_args.nr_samples = args->nr_samples;
   vrend_args.last_level = args->last_level;
   vrend_args.flags = args->flags;

   pipe_res = vrend_renderer_resource_create(&vrend_args, image);
   if (!pipe_res)
      return EINVAL;

   res = virgl_resource_create_from_pipe(args->handle, pipe_res, iov, num_iovs);
   if (!res) {
      vrend_renderer_resource_destroy((struct vrend_resource *)pipe_res);
      return -ENOMEM;
   }

   res->map_info = vrend_renderer_resource_get_map_info(pipe_res);

   return 0;
}

int virgl_renderer_resource_create(struct virgl_renderer_resource_create_args *args,
                                   struct iovec *iov, uint32_t num_iovs)
{
   TRACE_FUNC();
   return virgl_renderer_resource_create_internal(args, iov, num_iovs, NULL);
}

int virgl_renderer_resource_import_eglimage(struct virgl_renderer_resource_create_args *args, void *image)
{
   TRACE_FUNC();
   return virgl_renderer_resource_create_internal(args, NULL, 0, image);
}

void virgl_renderer_resource_set_priv(uint32_t res_handle, void *priv)
{
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res)
      return;

   res->private_data = priv;
}

void *virgl_renderer_resource_get_priv(uint32_t res_handle)
{
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res)
      return NULL;

   return res->private_data;
}

static bool detach_resource(struct virgl_context *ctx, void *data)
{
   struct virgl_resource *res = data;
   ctx->detach_resource(ctx, res);
   return true;
}

void virgl_renderer_resource_unref(uint32_t res_handle)
{
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   struct virgl_context_foreach_args args;

   if (!res)
      return;

   args.callback = detach_resource;
   args.data = res;
   virgl_context_foreach(&args);

   virgl_resource_remove(res->res_id);
}

#define DROIDVM_THERMAL_CAPSET_MAGIC 0x54454D50u /* "TEMP" */

struct droidvm_thermal_caps {
   uint32_t magic;
   uint32_t version;
   int32_t gpu_temp_mc;
   int32_t cpu_temp_mc;
   uint32_t gpu_freq_khz;
   uint32_t gpu_max_freq_khz;
   uint32_t gpu_busy_pct;
   int32_t soc_temp_mc;
};

#if defined(__linux__) && defined(ENABLE_DRM)
#define DROIDVM_THERMAL_CACHE_NS 250000000ull /* 250 ms */

static pthread_once_t g_thermal_scan_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_thermal_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_thermal_cpu_paths[8][96];
static int g_thermal_cpu_count = 0;
static char g_thermal_gpu_fb_path[96] = { 0 };
static char g_thermal_soc_path[96] = { 0 };
static struct droidvm_thermal_caps g_thermal_cache = { 0 };
static uint64_t g_thermal_cache_ns = 0;

static uint64_t droidvm_monotonic_ns(void)
{
   struct timespec ts;
   if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
      return 0;
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void droidvm_scan_thermal_zones(void)
{
   DIR *dir = opendir("/sys/class/thermal");
   if (!dir)
      return;

   struct dirent *de;
   while ((de = readdir(dir)) != NULL) {
      if (strncmp(de->d_name, "thermal_zone", 12) != 0)
         continue;
      char tpath[128], type[64];
      snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", de->d_name);
      int fd = open(tpath, O_RDONLY | O_CLOEXEC);
      if (fd < 0)
         continue;
      ssize_t n = read(fd, type, sizeof(type) - 1);
      close(fd);
      if (n <= 0)
         continue;
      type[n] = '\0';
      while (n > 0 && (type[n - 1] == '\n' || type[n - 1] == '\r'))
         type[--n] = '\0';

      if ((strncmp(type, "cpuss-", 6) == 0 || strncmp(type, "cpu-", 4) == 0) &&
          g_thermal_cpu_count < 8) {
         snprintf(g_thermal_cpu_paths[g_thermal_cpu_count],
                  sizeof(g_thermal_cpu_paths[0]),
                  "/sys/class/thermal/%s/temp", de->d_name);
         g_thermal_cpu_count++;
      } else if (g_thermal_gpu_fb_path[0] == '\0' &&
                 (strncmp(type, "gpuss-", 6) == 0 || strncmp(type, "gpu", 3) == 0)) {
         snprintf(g_thermal_gpu_fb_path, sizeof(g_thermal_gpu_fb_path),
                  "/sys/class/thermal/%s/temp", de->d_name);
      } else if (g_thermal_soc_path[0] == '\0' &&
                 (strcmp(type, "skin-msm-therm") == 0 || strcmp(type, "socd") == 0 ||
                  strcmp(type, "ddr") == 0)) {
         snprintf(g_thermal_soc_path, sizeof(g_thermal_soc_path),
                  "/sys/class/thermal/%s/temp", de->d_name);
      }
   }
   closedir(dir);
}

static int droidvm_read_sysfs_i64(const char *path, int64_t *out)
{
   int fd = open(path, O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return -1;
   char buf[64];
   ssize_t n = read(fd, buf, sizeof(buf) - 1);
   close(fd);
   if (n <= 0)
      return -1;
   buf[n] = '\0';
   char *end = NULL;
   long long v = strtoll(buf, &end, 10);
   if (end == buf)
      return -1;
   *out = (int64_t)v;
   return 0;
}

static int32_t droidvm_norm_mc(int64_t raw)
{
   if (raw > -200 && raw < 300)
      return (int32_t)(raw * 1000);
   return (int32_t)raw;
}

static void droidvm_fill_thermal_caps(void *caps)
{
   if (!caps || drm_renderer_capset(NULL) < sizeof(struct droidvm_thermal_caps))
      return;

   pthread_once(&g_thermal_scan_once, droidvm_scan_thermal_zones);

   uint64_t now_ns = droidvm_monotonic_ns();
   pthread_mutex_lock(&g_thermal_cache_lock);
   if (g_thermal_cache.magic == DROIDVM_THERMAL_CAPSET_MAGIC &&
       now_ns >= g_thermal_cache_ns &&
       (now_ns - g_thermal_cache_ns) < DROIDVM_THERMAL_CACHE_NS) {
      memcpy(caps, &g_thermal_cache, sizeof(g_thermal_cache));
      pthread_mutex_unlock(&g_thermal_cache_lock);
      return;
   }
   pthread_mutex_unlock(&g_thermal_cache_lock);

   struct droidvm_thermal_caps out;
   memset(&out, 0, sizeof(out));
   out.magic = DROIDVM_THERMAL_CAPSET_MAGIC;
   out.version = 1;

   int64_t val = 0;
   if (droidvm_read_sysfs_i64("/sys/class/kgsl/kgsl-3d0/temp", &val) == 0)
      out.gpu_temp_mc = droidvm_norm_mc(val);
   else if (g_thermal_gpu_fb_path[0] &&
            droidvm_read_sysfs_i64(g_thermal_gpu_fb_path, &val) == 0)
      out.gpu_temp_mc = droidvm_norm_mc(val);

   int32_t max_cpu = 0;
   for (int i = 0; i < g_thermal_cpu_count; i++) {
      if (droidvm_read_sysfs_i64(g_thermal_cpu_paths[i], &val) == 0) {
         int32_t mc = droidvm_norm_mc(val);
         if (mc > max_cpu && mc < 150000)
            max_cpu = mc;
      }
   }
   out.cpu_temp_mc = max_cpu;

   if (droidvm_read_sysfs_i64("/sys/class/kgsl/kgsl-3d0/gpuclk", &val) == 0 && val > 0)
      out.gpu_freq_khz = (uint32_t)(val / 1000);
   if (droidvm_read_sysfs_i64("/sys/class/kgsl/kgsl-3d0/max_gpuclk", &val) == 0 && val > 0)
      out.gpu_max_freq_khz = (uint32_t)(val / 1000);
   if (droidvm_read_sysfs_i64("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage", &val) == 0 && val >= 0)
      out.gpu_busy_pct = (uint32_t)val;
   if (g_thermal_soc_path[0] && droidvm_read_sysfs_i64(g_thermal_soc_path, &val) == 0)
      out.soc_temp_mc = droidvm_norm_mc(val);

   pthread_mutex_lock(&g_thermal_cache_lock);
   g_thermal_cache = out;
   g_thermal_cache_ns = droidvm_monotonic_ns();
   pthread_mutex_unlock(&g_thermal_cache_lock);

   memcpy(caps, &out, sizeof(out));
}
#endif

void virgl_renderer_fill_caps(uint32_t set, uint32_t version,
                              void *caps)
{
   switch (set) {
   case VIRGL_RENDERER_CAPSET_VIRGL:
   case VIRGL_RENDERER_CAPSET_VIRGL2:
      if (state.vrend_initialized)
         vrend_renderer_fill_caps(set, version, (union virgl_caps *)caps);
      break;
   case VIRGL_RENDERER_CAPSET_VENUS:
      if (state.vkr_initialized)
         vkr_adapter_get_capset(caps);
      break;
   case VIRGL_RENDERER_CAPSET_DRM:
#if defined(__linux__) && defined(ENABLE_DRM)
      if (version == DROIDVM_THERMAL_CAPSET_MAGIC) {
         droidvm_fill_thermal_caps(caps);
         break;
      }
#endif
      drm_renderer_capset(caps);
      break;
   default:
      break;
   }
}

static void per_context_fence_retire(struct virgl_context *ctx,
                                     uint32_t ring_idx,
                                     uint64_t fence_id)
{
   state.cbs->write_context_fence(state.cookie,
                                  ctx->ctx_id,
                                  ring_idx,
                                  fence_id);
}

int virgl_renderer_context_create_with_flags(uint32_t ctx_id,
                                             uint32_t ctx_flags,
                                             uint32_t nlen,
                                             const char *name)
{
   const enum virgl_renderer_capset capset_id =
      ctx_flags & VIRGL_RENDERER_CONTEXT_FLAG_CAPSET_ID_MASK;
   struct virgl_context *ctx;
   int ret;

   TRACE_FUNC();

   /* user context id must be greater than 0 */
   if (ctx_id == 0)
      return EINVAL;

   /* unsupported flags */
   if (ctx_flags & ~VIRGL_RENDERER_CONTEXT_FLAG_CAPSET_ID_MASK)
      return EINVAL;

   ctx = virgl_context_lookup(ctx_id);
   if (ctx) {
      return ctx->capset_id == capset_id ? 0 : EINVAL;
   }

   switch (capset_id) {
   case VIRGL_RENDERER_CAPSET_VIRGL:
   case VIRGL_RENDERER_CAPSET_VIRGL2:
      if (!state.vrend_initialized)
         return EINVAL;
      ctx = vrend_renderer_context_create(ctx_id, nlen, name);
      break;
   case VIRGL_RENDERER_CAPSET_VENUS:
      if (state.proxy_initialized)
         ctx = proxy_context_create(ctx_id, ctx_flags, nlen, name);
      else if (state.vkr_initialized)
         ctx = vkr_adapter_context_create(ctx_id, nlen, name);
      else
         return EINVAL;
      break;
   case VIRGL_RENDERER_CAPSET_DRM:
      /* -1: use the device picked at drm_renderer_init time (KGSL host: no /dev/dri). */
      ctx = drm_renderer_create(nlen, name, -1);
      break;
   default:
      return EINVAL;
      break;
   }
   if (!ctx)
      return ENOMEM;

   ctx->ctx_id = ctx_id;
   ctx->capset_id = capset_id;
   ctx->fence_retire = per_context_fence_retire;

   ret = virgl_context_add(ctx);
   if (ret) {
      ctx->destroy(ctx);
      return ret;
   }

   return 0;
}

int virgl_renderer_context_create(uint32_t handle, uint32_t nlen, const char *name)
{
   return virgl_renderer_context_create_with_flags(handle,
                                                   VIRGL_RENDERER_CAPSET_VIRGL2,
                                                   nlen,
                                                   name);
}

void virgl_renderer_context_destroy(uint32_t handle)
{
   TRACE_FUNC();
   virgl_context_remove(handle);
}

int virgl_renderer_submit_cmd(void *buffer,
                              int ctx_id,
                              int ndw)
{
   TRACE_FUNC();
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);
   if (!ctx)
      return EINVAL;

   if (ndw < 0 || (unsigned)ndw > UINT32_MAX / sizeof(uint32_t))
      return EINVAL;

   return ctx->submit_cmd(ctx, buffer, ndw * sizeof(uint32_t));
}

/* CPU-copy fallback for transfers on fd-backed blob resources that have no
 * vrend pipe resource (e.g. DRM native-context BOs used as KMS scanout).
 * crosvm's display readback (the VNC / screenshot fallback when the display
 * backend cannot import a dmabuf) issues transfer_read with ctx_id 0, which
 * previously returned EINVAL for such blobs, leaving the display black.
 *
 * The blob carries no format/pitch metadata, so interpret the transfer as a
 * linear 32bpp image with a host pitch equal to the caller's stride (crosvm
 * passes its framebuffer stride; scanout BOs are linear and 32bpp on this
 * stack, so the pitches match for the full-width flush this path serves).
 */
static int
virgl_resource_transfer_blob(struct virgl_resource *res,
                             const struct vrend_transfer_info *info,
                             int transfer_mode)
{
   const struct pipe_box *box = info->box;
   const uint32_t bpp = 4;
   void *map = res->mapped;
   bool tmp_map = false;
   int ret = 0;

   if (res->fd < 0 ||
       (res->fd_type != VIRGL_RESOURCE_FD_SHM &&
        res->fd_type != VIRGL_RESOURCE_FD_DMABUF))
      return EINVAL;
   if (!box || box->width < 0 || box->height < 0 || !res->map_size)
      return EINVAL;

   if (!map) {
      /* Map at fd_offset, not 0. A resource's fd is not necessarily a dedicated object: the
       * drm2kgsl arena hands out dups of one big memfd (a crosvm Drm2KgslPool is a slice of the guest
       * RAM memfd) and expresses the resource's position with fd_offset. Mapping from 0 reads
       * whatever happens to live at the start of that fd, and SIGBUSes outright once
       * fd_offset + map_size passes the end of it. */
      map = mmap(NULL, res->map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                 res->fd, res->fd_offset);
      if (map == MAP_FAILED)
         return EINVAL;
      tmp_map = true;
   }

   const uint32_t row_len = (uint32_t)box->width * bpp;
   const uint32_t stride = info->stride ? info->stride : row_len;

   for (int h = 0; h < box->height; h++) {
      const uint64_t iov_off = info->offset + (uint64_t)h * stride;
      const uint64_t res_off =
         ((uint64_t)box->y + h) * stride + (uint64_t)box->x * bpp;

      if (res_off + row_len > res->map_size) {
         ret = EINVAL;
         break;
      }
      if (transfer_mode == VIRGL_TRANSFER_FROM_HOST)
         vrend_write_to_iovec(info->iovec, info->iovec_cnt, iov_off,
                              (char *)map + res_off, row_len);
      else
         vrend_read_from_iovec(info->iovec, info->iovec_cnt, iov_off,
                               (char *)map + res_off, row_len);
   }

   if (tmp_map)
      munmap(map, res->map_size);
   return ret;
}

int virgl_renderer_transfer_write_iov(uint32_t handle,
                                      uint32_t ctx_id,
                                      int level,
                                      uint32_t stride,
                                      uint32_t layer_stride,
                                      struct virgl_box *box,
                                      uint64_t offset,
                                      struct iovec *iovec,
                                      unsigned int iovec_cnt)
{
   TRACE_FUNC();

   struct virgl_resource *res = virgl_resource_lookup(handle);
   struct vrend_transfer_info transfer_info;

   if (!res)
      return EINVAL;

   transfer_info.level = level;
   transfer_info.stride = stride;
   transfer_info.layer_stride = layer_stride;
   transfer_info.box = (struct pipe_box *)box;
   transfer_info.offset = offset;
   transfer_info.iovec = iovec;
   transfer_info.iovec_cnt = iovec_cnt;
   transfer_info.synchronized = false;

   if (ctx_id) {
      struct virgl_context *ctx = virgl_context_lookup(ctx_id);
      if (!ctx)
         return EINVAL;

      return ctx->transfer_3d(ctx, res, &transfer_info,
                              VIRGL_TRANSFER_TO_HOST);
   } else {
      if (!res->pipe_resource)
         return virgl_resource_transfer_blob(res, &transfer_info,
                                             VIRGL_TRANSFER_TO_HOST);

      return vrend_renderer_transfer_pipe(res->pipe_resource, &transfer_info,
                                          VIRGL_TRANSFER_TO_HOST);
   }
}

int virgl_renderer_transfer_read_iov(uint32_t handle, uint32_t ctx_id,
                                     uint32_t level, uint32_t stride,
                                     uint32_t layer_stride,
                                     struct virgl_box *box,
                                     uint64_t offset, struct iovec *iovec,
                                     int iovec_cnt)
{
   TRACE_FUNC();
   struct virgl_resource *res = virgl_resource_lookup(handle);
   struct vrend_transfer_info transfer_info;

   if (!res)
      return EINVAL;

   transfer_info.level = level;
   transfer_info.stride = stride;
   transfer_info.layer_stride = layer_stride;
   transfer_info.box = (struct pipe_box *)box;
   transfer_info.offset = offset;
   transfer_info.iovec = iovec;
   transfer_info.iovec_cnt = iovec_cnt;
   transfer_info.synchronized = false;

   if (ctx_id) {
      struct virgl_context *ctx = virgl_context_lookup(ctx_id);
      if (!ctx)
         return EINVAL;

      return ctx->transfer_3d(ctx, res, &transfer_info,
                              VIRGL_TRANSFER_FROM_HOST);
   } else {
      if (!res->pipe_resource)
         return virgl_resource_transfer_blob(res, &transfer_info,
                                             VIRGL_TRANSFER_FROM_HOST);

      return vrend_renderer_transfer_pipe(res->pipe_resource, &transfer_info,
                                          VIRGL_TRANSFER_FROM_HOST);
   }
}

int virgl_renderer_resource_attach_iov(int res_handle, struct iovec *iov,
                                       int num_iovs)
{
   TRACE_FUNC();
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res) {
      /* Both failure exits here return a bare EINVAL, which the guest sees
       * only as ComponentError(22) with no resource id. Name them apart so a
       * rejected attach can be attributed to a missing resource rather than to
       * one that already owns a backing store. */
      virgl_error("attach_iov: res_handle=%d not found (num_iovs=%d)\n",
                  res_handle, num_iovs);
      return EINVAL;
   }

   int ret = virgl_resource_attach_iov(res, iov, num_iovs);
   if (ret) {
      virgl_error("attach_iov: res_handle=%d rejected: ret=%d iov=%p count=%d "
                  "existing_iov=%p existing_count=%d pipe_resource=%p\n",
                  res_handle, ret, (void *)iov, num_iovs, (void *)res->iov,
                  res->iov_count, (void *)res->pipe_resource);
   }
   return ret;
}

void virgl_renderer_resource_detach_iov(int res_handle, struct iovec **iov_p, int *num_iovs_p)
{
   TRACE_FUNC();
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res)
      return;

   if (iov_p)
      *iov_p = (struct iovec *)res->iov;
   if (num_iovs_p)
      *num_iovs_p = res->iov_count;

   virgl_resource_detach_iov(res);
}

int virgl_renderer_create_fence(int client_fence_id, UNUSED uint32_t ctx_id)
{
   TRACE_FUNC();
   const uint32_t fence_id = (uint32_t)client_fence_id;
   if (state.vrend_initialized)
      return vrend_renderer_create_ctx0_fence(fence_id);
   return EINVAL;
}

int virgl_renderer_context_create_fence(uint32_t ctx_id,
                                        uint32_t flags,
                                        uint32_t ring_idx,
                                        uint64_t fence_id)
{
   TRACE_FUNC();
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);
   if (!ctx)
      return -EINVAL;

   assert(state.cbs->version >= 3 && state.cbs->write_context_fence);
   return ctx->submit_fence(ctx, flags, ring_idx, fence_id);
}

void virgl_renderer_context_poll(uint32_t ctx_id)
{
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);
   if (!ctx)
      return;

   ctx->retire_fences(ctx);
}

int virgl_renderer_context_get_poll_fd(uint32_t ctx_id)
{
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);
   if (!ctx)
      return -1;

   return ctx->get_fencing_fd(ctx);
}

void virgl_renderer_force_ctx_0(void)
{
   if (state.vrend_initialized)
      vrend_renderer_force_ctx_0();
}

void virgl_renderer_ctx_attach_resource(int ctx_id, int res_handle)
{
   TRACE_FUNC();
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!ctx || !res)
      return;
   ctx->attach_resource(ctx, res);
}

void virgl_renderer_ctx_detach_resource(int ctx_id, int res_handle)
{
   TRACE_FUNC();
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!ctx || !res)
      return;
   ctx->detach_resource(ctx, res);
}

static int virgl_renderer_resource_get_info_common(
   int res_handle, struct virgl_renderer_resource_info *info)
{
   struct virgl_resource *res = virgl_resource_lookup(res_handle);

   if (!res)
      return EINVAL;
   if (!info)
      return EINVAL;

   info->handle = res_handle;
   info->fd = res->fd;

   /* Blob resources do not necessarily have typed pipe-resource metadata. */
   if (!res->pipe_resource)
      return 0;

   vrend_renderer_resource_get_info(res->pipe_resource,
                                    (struct vrend_renderer_resource_info *)info);

   return 0;
}

int virgl_renderer_resource_get_info(int res_handle,
                                     struct virgl_renderer_resource_info *info)
{
   TRACE_FUNC();
   int ret = virgl_renderer_resource_get_info_common(res_handle, info);

   if (ret)
      return ret;

   if (state.winsys_initialized) {
      return vrend_winsys_get_fourcc_for_texture(info->tex_id,
                                                 info->virgl_format,
                                                 &info->drm_fourcc);
   }

   return 0;
}

int virgl_renderer_resource_get_info_ext(
   int res_handle, struct virgl_renderer_resource_info_ext *info_ext)
{
   TRACE_FUNC();

   if (!info_ext)
      return EINVAL;

   info_ext->version = VIRGL_RENDERER_RESOURCE_INFO_EXT_VERSION;
   info_ext->has_dmabuf_export = false;
   info_ext->planes = 0;
   info_ext->modifiers = 0;
   info_ext->d3d_tex2d = NULL;

   int ret = virgl_renderer_resource_get_info_common(res_handle,
                                                     &info_ext->base);
   if (ret)
      return ret;

   if (state.winsys_initialized) {
      return vrend_winsys_get_fourcc_for_texture(info_ext->base.tex_id,
                                                 info_ext->base.virgl_format,
                                                 &info_ext->base.drm_fourcc);
   }

   return 0;
}

void virgl_renderer_get_cap_set(uint32_t cap_set, uint32_t *max_ver,
                                uint32_t *max_size)
{
   TRACE_FUNC();

   /* this may be called before virgl_renderer_init */
   switch (cap_set) {
   case VIRGL_RENDERER_CAPSET_VIRGL:
   case VIRGL_RENDERER_CAPSET_VIRGL2:
      vrend_renderer_get_cap_set(cap_set, max_ver, max_size);
      break;
   case VIRGL_RENDERER_CAPSET_VENUS:
      *max_ver = 0;
      *max_size = vkr_adapter_get_capset(NULL);
      break;
   case VIRGL_RENDERER_CAPSET_DRM:
      *max_ver = 0;
      *max_size = drm_renderer_capset(NULL);
      break;
   default:
      *max_ver = 0;
      *max_size = 0;
      break;
   }
}

void virgl_renderer_get_rect(int resource_id, struct iovec *iov, unsigned int num_iovs,
                             uint32_t offset, int x, int y, int width, int height)
{
   TRACE_FUNC();
   struct virgl_resource *res = virgl_resource_lookup(resource_id);
   if (!res || !res->pipe_resource)
      return;

   vrend_renderer_get_rect(res->pipe_resource, iov, num_iovs, offset, x, y,
                           width, height);
}


static void ctx0_fence_retire(uint64_t fence_id, UNUSED void *retire_data)
{
   // ctx0 fence_id is created from uint32_t but stored internally as uint64_t,
   // so casting back to uint32_t doesn't result in data loss.
   assert((fence_id >> 32) == 0);
   state.cbs->write_fence(state.cookie, (uint32_t)fence_id);
}

static virgl_renderer_gl_context create_gl_context(int scanout_idx, struct virgl_gl_ctx_param *param)
{
   struct virgl_renderer_gl_ctx_param vparam;

   if (state.winsys_initialized)
      return vrend_winsys_create_context(param);

   vparam.version = 1;
   vparam.shared = param->shared;
   vparam.major_ver = param->major_ver;
   vparam.minor_ver = param->minor_ver;
   return state.cbs->create_gl_context(state.cookie, scanout_idx, &vparam);
}

static void destroy_gl_context(virgl_renderer_gl_context ctx)
{
   if (state.winsys_initialized) {
      vrend_winsys_destroy_context(ctx);
      return;
   }

   state.cbs->destroy_gl_context(state.cookie, ctx);
}

static int make_current(virgl_renderer_gl_context ctx)
{
   if (state.winsys_initialized)
      return vrend_winsys_make_context_current(ctx);

   return state.cbs->make_current(state.cookie, 0, ctx);
}

static int get_drm_fd(void)
{
   if (state.cbs->get_drm_fd)
      return state.cbs->get_drm_fd(state.cookie);

   return -1;
}

static const struct vrend_if_cbs vrend_cbs = {
   ctx0_fence_retire,
   create_gl_context,
   destroy_gl_context,
   make_current,
   get_drm_fd,
};

static int
proxy_renderer_cb_get_server_fd(uint32_t version)
{
   if (state.cbs && state.cbs->version >= 3 && state.cbs->get_server_fd)
      return state.cbs->get_server_fd(state.cookie, version);
   else
      return -1;
}

static const struct proxy_renderer_cbs proxy_cbs = {
   proxy_renderer_cb_get_server_fd,
};

void *virgl_renderer_get_cursor_data(uint32_t resource_id, uint32_t *width, uint32_t *height)
{
   struct virgl_resource *res = virgl_resource_lookup(resource_id);
   if (!res || !res->pipe_resource)
      return NULL;

   vrend_renderer_force_ctx_0();
   return vrend_renderer_get_cursor_contents(res->pipe_resource,
                                             width,
                                             height);
}

static bool
virgl_context_foreach_retire_fences(struct virgl_context *ctx,
                                    UNUSED void* data)
{
   /* vrend contexts are polled explicitly by the caller */
   if (ctx->capset_id != VIRGL_RENDERER_CAPSET_VIRGL &&
       ctx->capset_id != VIRGL_RENDERER_CAPSET_VIRGL2)
   {
      assert(ctx->retire_fences);
      ctx->retire_fences(ctx);
   }
   return true;
}

void virgl_renderer_poll(void)
{
   TRACE_FUNC();
   if (state.vrend_initialized)
      vrend_renderer_poll();

   struct virgl_context_foreach_args args;
   args.callback = virgl_context_foreach_retire_fences;
   virgl_context_foreach(&args);
}

void virgl_renderer_cleanup(UNUSED void *cookie)
{
   TRACE_FUNC();
   if (state.vrend_initialized)
      vrend_renderer_prepare_reset();

   if (state.context_initialized)
      virgl_context_table_cleanup();

   if (state.resource_initialized)
      virgl_resource_table_cleanup();

   if (state.proxy_initialized)
      proxy_renderer_fini();

   if (state.vkr_initialized) {
      vkr_adapter_renderer_fini();
      /* vkr_allocator_init is called on-demand upon the first map */
      vkr_allocator_fini();
   }

   if (state.vrend_initialized)
      vrend_renderer_fini();

   if (state.fence_initialized)
      virgl_fence_table_cleanup();

   if (state.winsys_initialized || state.external_winsys_initialized)
      vrend_winsys_cleanup();

   drm_renderer_fini();

   memset(&state, 0, sizeof(state));
}

int virgl_renderer_init(void *cookie, int flags, struct virgl_renderer_callbacks *cbs)
{
   TRACE_INIT();
   TRACE_FUNC();

   int ret;

   /* VIRGL_RENDERER_THREAD_SYNC is a hint and can be silently ignored */
   if (!has_eventfd() || getenv("VIRGL_DISABLE_MT"))
      flags &= ~VIRGL_RENDERER_THREAD_SYNC;

   if (state.client_initialized && (state.cookie != cookie ||
                                    state.flags != flags ||
                                    state.cbs != cbs))
      return -EBUSY;

   if (!state.client_initialized) {
      if (!cbs ||
          cbs->version < 1 ||
          cbs->version > VIRGL_RENDERER_CALLBACKS_VERSION)
         return -1;

      state.cookie = cookie;
      state.flags = flags;
      state.cbs = cbs;
      state.client_initialized = true;
   }

   if (!state.resource_initialized) {
      const struct virgl_resource_pipe_callbacks *pipe_cbs =
         (flags & VIRGL_RENDERER_NO_VIRGL) ? NULL :
         vrend_renderer_get_pipe_callbacks();

      ret = virgl_resource_table_init(pipe_cbs);
      if (ret)
         goto fail;
      state.resource_initialized = true;
   }

   if (!state.context_initialized) {
      ret = virgl_context_table_init();
      if (ret)
         goto fail;
      state.context_initialized = true;
   }

   if (!state.winsys_initialized && !(flags & VIRGL_RENDERER_NO_VIRGL) &&
       (flags & (VIRGL_RENDERER_USE_EGL | VIRGL_RENDERER_USE_GLX))) {
      int drm_fd = -1;

      if (flags & VIRGL_RENDERER_USE_EGL) {
         if (cbs->version >= 2 && cbs->get_drm_fd)
            drm_fd = cbs->get_drm_fd(cookie);
      }

      ret = vrend_winsys_init(flags, drm_fd);
      if (ret) {
         if (drm_fd >= 0)
            close(drm_fd);
         goto fail;
      }
      state.winsys_initialized = true;
   }

   if (!state.winsys_initialized && !state.external_winsys_initialized &&
       state.cbs && state.cbs->version >= 4 && state.cbs->get_egl_display) {
      void *egl_display = NULL;

      if (!cbs->create_gl_context || !cbs->destroy_gl_context ||
          !cbs->make_current) {
         ret = EINVAL;
         goto fail;
      }

      egl_display = state.cbs->get_egl_display(cookie);

      if (!egl_display) {
         ret = -1;
         goto fail;
      }
      ret = vrend_winsys_init_external(egl_display);

      if (ret) {
         ret = -1;
         goto fail;
      }

      state.external_winsys_initialized = true;
   }

   if (!state.vrend_initialized && !(flags & VIRGL_RENDERER_NO_VIRGL)) {
      uint32_t renderer_flags = 0;

      if (!cookie || !cbs) {
         ret = -1;
         goto fail;
      }

      if (flags & VIRGL_RENDERER_THREAD_SYNC)
         renderer_flags |= VREND_USE_THREAD_SYNC;
      if (flags & VIRGL_RENDERER_ASYNC_FENCE_CB)
         renderer_flags |= VREND_USE_ASYNC_FENCE_CB;
      if (flags & VIRGL_RENDERER_USE_EXTERNAL_BLOB)
         renderer_flags |= VREND_USE_EXTERNAL_BLOB;
      if (flags & VIRGL_RENDERER_USE_VIDEO)
         renderer_flags |= VREND_USE_VIDEO;

      ret = vrend_renderer_init(&vrend_cbs, renderer_flags);
      if (ret)
         goto fail;
      state.vrend_initialized = true;
   }

   if (!state.vkr_initialized && (flags & VIRGL_RENDERER_VENUS)) {
      /* the adapter maps THREAD_SYNC/ASYNC_FENCE_CB itself; upstream 1.3
       * dropped the render-server vkr flag (venus is in-process here) */
      ret = vkr_adapter_renderer_init(flags) ? 0 : EINVAL;
      if (ret)
         goto fail;
      state.vkr_initialized = true;
   }

   if (!state.proxy_initialized && (flags & VIRGL_RENDERER_RENDER_SERVER)) {
      ret = proxy_renderer_init(&proxy_cbs, flags | VIRGL_RENDERER_NO_VIRGL);
      if (ret)
         goto fail;
      state.proxy_initialized = true;
   }

   if ((flags & VIRGL_RENDERER_ASYNC_FENCE_CB) &&
       (flags & VIRGL_RENDERER_DRM)) {
      int drm_fd = -1;

      if (cbs->version >= 2 && cbs->get_drm_fd)
         drm_fd = cbs->get_drm_fd(cookie);

      drm_renderer_init(drm_fd);
   }

   /* Upstream initializes the fence table here; the vendoring dropped the
    * call, leaving virgl_fence_table NULL — the first drm-context submit
    * that exports a fence (drm_timeline_submit_fence -> virgl_fence_set_fd)
    * then dereferenced NULL and killed crosvm right after GEM_SUBMIT. */
   if (!state.fence_initialized) {
      ret = virgl_fence_table_init();
      if (ret) {
         virgl_error("failed to initialize fence table\n");
         goto fail;
      }
      state.fence_initialized = true;
   }

   return 0;

fail:
   virgl_renderer_cleanup(NULL);
   return ret;
}

int virgl_renderer_get_fd_for_texture(uint32_t tex_id, int *fd)
{
   TRACE_FUNC();
   if (state.winsys_initialized)
      return vrend_winsys_get_fd_for_texture(tex_id, fd);
   return -1;
}

int virgl_renderer_get_fd_for_texture2(uint32_t tex_id, int *fd, int *stride, int *offset)
{
   TRACE_FUNC();
   if (state.winsys_initialized)
      return vrend_winsys_get_fd_for_texture2(tex_id, fd, stride, offset);
   return -1;
}

void virgl_renderer_reset(void)
{
   TRACE_FUNC();
   if (state.vrend_initialized)
      vrend_renderer_prepare_reset();

   if (state.context_initialized)
      virgl_context_table_reset();

   if (state.resource_initialized)
      virgl_resource_table_reset();

   if (state.proxy_initialized)
      proxy_renderer_reset();

   if (state.vkr_initialized)
      vkr_adapter_renderer_reset();

   if (state.vrend_initialized)
      vrend_renderer_reset();

   drm_renderer_reset();
}

int virgl_renderer_get_poll_fd(void)
{
   TRACE_FUNC();
   if (state.vrend_initialized)
      return vrend_renderer_get_poll_fd();

   return -1;
}

static
void virgl_null_logger(UNUSED const char *fmt, UNUSED va_list va)
{
}

/* Compatibility layer for the virgl_set_debug_callback function */
static inline void virgl_legacy_logger_wrapper(virgl_debug_callback_type cb,
                                               const char *fmt,
                                               ...)
{
   va_list va;
   va_start(va, fmt);
   cb(fmt, va);
   va_end(va);
}

/* The logger need to be wrapped into a structure to be given as void* */
struct virgl_legacy_logger_holder {
   virgl_debug_callback_type logger;
};

static void virgl_legacy_logger(UNUSED enum virgl_log_level_flags log_level,
                                const char *message,
                                void* user_data)
{
   struct virgl_legacy_logger_holder *log_cb = user_data;
   virgl_legacy_logger_wrapper(log_cb->logger, "%s", message);
}

static struct virgl_legacy_logger_holder legacy_logger = { virgl_null_logger };

virgl_debug_callback_type virgl_set_debug_callback(virgl_debug_callback_type cb)
{
   virgl_debug_callback_type previous_cb = legacy_logger.logger;
   legacy_logger.logger = cb;
   /* The deprecated callback has no level argument and historically received
    * every renderer diagnostic.  Keep that contract; the leveled API used by
    * crosvm controls filtering explicitly through virgl_set_log_level(). */
   virgl_set_log_level(VIRGL_LOG_LEVEL_DEBUG);
   virgl_log_set_handler(virgl_legacy_logger, &legacy_logger, NULL);
   return previous_cb;
}

void virgl_set_log_callback(virgl_log_callback_type cb,
                            void* user_data,
                            virgl_free_data_callback_type free_user_data_cb)
{
   virgl_log_set_handler(cb, user_data, free_user_data_cb);
}

static int virgl_renderer_export_query(void *execute_args, uint32_t execute_size)
{
   struct virgl_resource *res;
   struct virgl_renderer_export_query *export_query = execute_args;
   if (execute_size != sizeof(struct virgl_renderer_export_query))
      return -EINVAL;

   if (export_query->hdr.size != sizeof(struct virgl_renderer_export_query))
      return -EINVAL;

   res = virgl_resource_lookup(export_query->in_resource_id);
   if (!res)
      return -EINVAL;


   if (res->pipe_resource) {
      return vrend_renderer_export_query(res->pipe_resource, export_query);
   } else if (!export_query->in_export_fds) {
      /* Untyped resources are expected to be exported with
       * virgl_renderer_resource_export_blob instead and have no type
       * information.  But when this is called to query (in_export_fds is
       * false) an untyped resource, we should return sane values.
       */
      export_query->out_num_fds = 1;
      export_query->out_fourcc = 0;
      export_query->out_fds[0] = -1;
      export_query->out_strides[0] = 0;
      export_query->out_offsets[0] = 0;
      export_query->out_modifier = DRM_FORMAT_MOD_INVALID;
      return 0;
   } else {
      return -EINVAL;
   }
}

static int virgl_renderer_supported_structures(void *execute_args, uint32_t execute_size)
{
   struct virgl_renderer_supported_structures *supported_structures = execute_args;
   if (execute_size != sizeof(struct virgl_renderer_supported_structures))
      return -EINVAL;

   if (supported_structures->hdr.size != sizeof(struct virgl_renderer_supported_structures))
      return -EINVAL;

   if (supported_structures->in_stype_version == 0) {
      supported_structures->out_supported_structures_mask =
         VIRGL_RENDERER_STRUCTURE_TYPE_EXPORT_QUERY |
         VIRGL_RENDERER_STRUCTURE_TYPE_SUPPORTED_STRUCTURES;
   } else {
      supported_structures->out_supported_structures_mask = 0;
   }

   return 0;
}

int virgl_renderer_execute(void *execute_args, uint32_t execute_size)
{
   TRACE_FUNC();
   struct virgl_renderer_hdr *hdr = execute_args;
   if (hdr->stype_version != 0)
      return -EINVAL;

   switch (hdr->stype) {
      case VIRGL_RENDERER_STRUCTURE_TYPE_SUPPORTED_STRUCTURES:
         return virgl_renderer_supported_structures(execute_args, execute_size);
      case VIRGL_RENDERER_STRUCTURE_TYPE_EXPORT_QUERY:
         return virgl_renderer_export_query(execute_args, execute_size);
      default:
         return -EINVAL;
   }
}

int virgl_renderer_resource_create_blob(const struct virgl_renderer_resource_create_blob_args *args)
{
   TRACE_FUNC();
   struct virgl_resource *res;
   struct virgl_context *ctx;
   struct virgl_context_blob blob = { 0 };
   bool has_host_storage;
   bool has_guest_storage;
   int ret;

   switch (args->blob_mem) {
   case VIRGL_RENDERER_BLOB_MEM_GUEST:
      has_host_storage = false;
      has_guest_storage = true;
      break;
   case VIRGL_RENDERER_BLOB_MEM_HOST3D:
      has_host_storage = true;
      has_guest_storage = false;
      break;
   case VIRGL_RENDERER_BLOB_MEM_HOST3D_GUEST:
      has_host_storage = true;
      has_guest_storage = true;
      break;
   default:
      return -EINVAL;
   }

   /* user resource id must be greater than 0 */
   if (args->res_handle == 0)
      return -EINVAL;

   /* user resource id must be unique */
   if (virgl_resource_lookup(args->res_handle))
      return -EINVAL;

   if (args->size == 0)
      return -EINVAL;
   if (has_guest_storage) {
      const size_t iov_size = vrend_get_iovec_size(args->iovecs, args->num_iovs);
      if (iov_size < args->size)
         return -EINVAL;
   } else {
      if (args->num_iovs)
         return -EINVAL;
   }

   if (!has_host_storage) {
      res = virgl_resource_create_from_iov(args->res_handle,
                                           args->iovecs,
                                           args->num_iovs);
      if (!res)
         return -ENOMEM;

      res->map_info = VIRGL_RENDERER_MAP_CACHE_CACHED;
      return 0;
   }

   ctx = virgl_context_lookup(args->ctx_id);
   if (!ctx)
      return -EINVAL;

   ret = ctx->get_blob(ctx, args->res_handle, args->blob_id, args->size, args->blob_flags, &blob);
   if (ret)
      return ret;

   if (blob.type == VIRGL_RESOURCE_OPAQUE_HANDLE) {
      assert(!(args->blob_flags & VIRGL_RENDERER_BLOB_FLAG_USE_SHAREABLE));
      res = virgl_resource_create_from_opaque_handle(ctx, args->res_handle, blob.u.opaque_handle);
      if (!res)
         return -ENOMEM;
   } else if (blob.type != VIRGL_RESOURCE_FD_INVALID) {
      res = virgl_resource_create_from_fd(args->res_handle,
                                          blob.type,
                                          blob.u.fd,
                                          args->iovecs,
                                          args->num_iovs,
                                          &blob.opaque_fd_metadata);
      if (!res) {
         close(blob.u.fd);
         return -ENOMEM;
      }
   } else {
      res = virgl_resource_create_from_pipe(args->res_handle,
                                            blob.u.pipe_resource,
                                            args->iovecs,
                                            args->num_iovs);
      if (!res) {
         vrend_renderer_resource_destroy((struct vrend_resource *)blob.u.pipe_resource);
         return -ENOMEM;
      }
   }

   res->map_info = blob.map_info;
   res->map_size = args->size;
   res->map_ptr = blob.map_ptr;
   res->fd_offset = blob.fd_offset;
   res->vulkan_info = blob.vulkan_info;

   return 0;
}

int virgl_renderer_resource_map(uint32_t res_handle, void **out_map, uint64_t *out_size)
{
   TRACE_FUNC();
   int ret = 0;
   void *map = NULL;
   uint64_t map_size = 0;
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res || res->mapped)
      return -EINVAL;

   if (res->map_ptr) {
      map = res->map_ptr;
      map_size = res->map_size;
   } else if (res->pipe_resource) {
      ret = vrend_renderer_resource_map(res->pipe_resource, &map, &map_size);
      if (!ret)
         res->map_size = map_size;
   } else {
      switch (res->fd_type) {
      case VIRGL_RESOURCE_FD_DMABUF:
      case VIRGL_RESOURCE_FD_SHM:
         map = mmap(NULL, res->map_size, PROT_WRITE | PROT_READ, MAP_SHARED, res->fd, 0);
         map_size = res->map_size;
         break;
      case VIRGL_RESOURCE_FD_OPAQUE:
         ret = vkr_allocator_resource_map(res, &map, &map_size);
         break;
      default:
         break;
      }
   }

   if (!map || map == MAP_FAILED)
      return -EINVAL;

   res->mapped = map;
   *out_map = map;
   *out_size = map_size;
   return ret;
}

/* Read a resource's host mapping WITHOUT taking it.
 *
 * virgl_renderer_resource_map() is not a query: it refuses a resource that is already mapped,
 * it records res->mapped, and for a dmabuf without a map_ptr it mmaps -- so its partner unmap
 * munmaps. Using that pair to ask "where does this resource live" mutates renderer state and,
 * on a resource the renderer is still using, pulls the mapping out from under it (SIGBUS in
 * vrend_write_to_iovec). Resources that carry a map_ptr -- the drm2kgsl arena BOs -- can answer the
 * question for free, so answer only those and leave everything else to say "I do not know".
 */
int virgl_renderer_resource_get_map_ptr(uint32_t res_handle, void **out_map, uint64_t *out_size)
{
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res || !res->map_ptr)
      return -EINVAL;
   *out_map = res->map_ptr;
   *out_size = res->map_size;
   return 0;
}

/* Hand a context a dma-buf the GUEST allocated, for the blob it is about to be asked to
 * produce.  Takes ownership of fd on success; on failure the caller still owns it.
 *
 * Guest-allocated blob memory has an ordering problem no existing entry point solves: only the
 * VMM can turn the blob's guest iovecs into a dma-buf, and the context needs that dma-buf inside
 * get_blob(), whose signature carries no room for it. So the VMM parks it here first.
 */
int virgl_renderer_resource_set_guest_blob_fd(uint32_t ctx_id, uint64_t blob_id, int fd)
{
   TRACE_FUNC();
   struct virgl_context *ctx = virgl_context_lookup(ctx_id);

   if (!ctx)
      return -EINVAL;
   if (!ctx->set_guest_blob_fd)
      return -ENOTSUP;

   return ctx->set_guest_blob_fd(ctx, blob_id, fd);
}

int virgl_renderer_resource_unmap(uint32_t res_handle)
{
   TRACE_FUNC();
   int ret;
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res || !res->mapped)
      return -EINVAL;

   if (res->map_ptr) {
      ret = 0;
   } else if (res->pipe_resource) {
      ret = vrend_renderer_resource_unmap(res->pipe_resource);
   } else {
      switch (res->fd_type) {
      case VIRGL_RESOURCE_FD_DMABUF:
         ret = munmap(res->mapped, res->map_size);
         break;
      case VIRGL_RESOURCE_FD_OPAQUE:
         ret = vkr_allocator_resource_unmap(res);
         break;
      default:
         ret = -EINVAL;
         break;
      }
   }

   assert(!ret);
   res->mapped = NULL;
   return ret;
}

int virgl_renderer_resource_get_map_info(uint32_t res_handle, uint32_t *map_info)
{
   TRACE_FUNC();
   struct virgl_resource *res = virgl_resource_lookup(res_handle);
   if (!res)
      return -EINVAL;

   if ((res->map_info & VIRGL_RENDERER_MAP_CACHE_MASK) ==
       VIRGL_RENDERER_MAP_CACHE_NONE)
      return -EINVAL;

   *map_info = res->map_info;
   return 0;
}

int
virgl_renderer_resource_export_blob(uint32_t res_id, uint32_t *fd_type, int *fd)
{
   TRACE_FUNC();
   struct virgl_resource *res = virgl_resource_lookup(res_id);
   if (!res)
      return EINVAL;

   switch (virgl_resource_export_fd(res, fd)) {
   case VIRGL_RESOURCE_FD_DMABUF:
      *fd_type = VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF;
      break;
   case VIRGL_RESOURCE_FD_OPAQUE:
      *fd_type = VIRGL_RENDERER_BLOB_FD_TYPE_OPAQUE;
      break;
   case VIRGL_RESOURCE_FD_SHM:
      *fd_type = VIRGL_RENDERER_BLOB_FD_TYPE_SHM;
      break;
   default:
      return EINVAL;
   }

   return 0;
}

int
virgl_renderer_resource_export_display_blob(uint32_t res_id, uint32_t *fd_type, int *fd)
{
#if !defined(__linux__)
   (void)res_id;
   (void)fd_type;
   (void)fd;
   return EINVAL;
#else
   struct virgl_resource *res = virgl_resource_lookup(res_id);
   if (!res)
      return EINVAL;

   int source_fd = -1;
   enum virgl_resource_fd_type source_type = virgl_resource_export_fd(res, &source_fd);
   if (source_type == VIRGL_RESOURCE_FD_DMABUF) {
      *fd_type = VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF;
      *fd = source_fd;
      return 0;
   }
   if (source_type != VIRGL_RESOURCE_FD_SHM || source_fd < 0)
      return EINVAL;

   long page_size = sysconf(_SC_PAGESIZE);
   if (page_size <= 0 || res->map_size == 0 ||
       (res->fd_offset % (uint64_t)page_size) != 0 ||
       (res->map_size % (uint64_t)page_size) != 0) {
      close(source_fd);
      return EINVAL;
   }

   int udmabuf_device = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
   if (udmabuf_device < 0) {
      int ret = errno;
      close(source_fd);
      return ret;
   }
   struct udmabuf_create create = {
      .memfd = (uint32_t)source_fd,
      .flags = UDMABUF_FLAGS_CLOEXEC,
      .offset = res->fd_offset,
      .size = res->map_size,
   };
   int display_fd = ioctl(udmabuf_device, UDMABUF_CREATE, &create);
   int saved_errno = errno;
   close(udmabuf_device);
   close(source_fd);
   if (display_fd < 0)
      return saved_errno;

   *fd_type = VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF;
   *fd = display_fd;
   return 0;
#endif
}

int
virgl_renderer_resource_import_blob(const struct virgl_renderer_resource_import_blob_args *args)
{
   TRACE_FUNC();
   struct virgl_resource *res;

   /* user resource id must be greater than 0 */
   if (args->res_handle == 0)
      return -EINVAL;

   /* user resource id must be unique */
   if (virgl_resource_lookup(args->res_handle))
      return -EINVAL;

   switch (args->blob_mem) {
   case VIRGL_RENDERER_BLOB_MEM_HOST3D:
   case VIRGL_RENDERER_BLOB_MEM_GUEST_VRAM:
      break;
   default:
      return -EINVAL;
   }

   enum virgl_resource_fd_type fd_type = VIRGL_RESOURCE_FD_INVALID;
   switch (args->fd_type) {
   case VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF:
      fd_type = VIRGL_RESOURCE_FD_DMABUF;
      break;
   case VIRGL_RENDERER_BLOB_FD_TYPE_OPAQUE:
      fd_type = VIRGL_RESOURCE_FD_OPAQUE;
      break;
   case VIRGL_RENDERER_BLOB_FD_TYPE_SHM:
      fd_type = VIRGL_RESOURCE_FD_SHM;
      break;
   default:
      return -EINVAL;
   }

   if (args->fd < 0)
      return -EINVAL;
   if (args->size == 0)
      return -EINVAL;

   res = virgl_resource_create_from_fd(args->res_handle,
                                       fd_type,
                                       args->fd,
                                       NULL,
                                       0,
                                       NULL);
   if (!res)
      return -ENOMEM;

   res->map_info = 0;
   res->map_size = args->size;

   return 0;
}

int
virgl_renderer_export_fence(uint32_t client_fence_id, int *fd)
{
   TRACE_FUNC();
   return vrend_renderer_export_ctx0_fence(client_fence_id, fd);
}
