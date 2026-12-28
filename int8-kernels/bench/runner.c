// Standalone test runner used for the int8 kernels. In my notes this file is gemm3_v11.c.
// gemm3_v11.c - H277 (agent gemm, by obl1vn, GPL-3.0): v10 + KEEP-WARM TICKS: env GEMM_TICK_MS=T + GEMM_TICK_LABEL=L: during each GEMM_GAP_MS idle gap, every T ms
// submit (own command buffer + fence) ONE dispatch of the plan, the one with label L (it must only write a buffer that the next rep rewrites before reading it); prints tick count + wall ms.
// Default (no GEMM_TICK_MS) = v10 behaviour. (v10:) gemm3_v10.c - v9 + env GEMM_GAP_MS (CPU sleep of that many ms after each rep's fence, before the next submit; default 0 = v9 behaviour):
// lets the fast hot-spot sensor recover between reps (H275: back-to-back 9-rep chains hit the 90 C guard). (v9:) v8 + plan directive "dispn" (= disp without the barrier after it: for independent work that may overlap the
// next dispatch, e.g. next-layer weight conversion into a second buffer set). (v8:) v7 with MAXB 512 / MAXD 2048 (W4 plans: 6 Q4 buffers per layer, 20 conversion dispatches per layer). (v7:) v6 with the query read fixed: under GEMM_NOTS only the written timestamps (0, 1, nd+1) are read, after the
// fence (v6 waited forever on never-written queries). (v6:) v5 + env GEMM_NOTS=1 (no per-dispatch timestamps, only the chain total) and GEMM_NOBAR=1 (no barriers
// between dispatches: WRONG results, upper-bound probe of barrier/drain cost; all shader loops have fixed or uniform bounds).
// agent gemm, by obl1vn (GPL-3.0). (v5:) v4 with MAXB 256 (32-layer plans). (v4:) v3 + plan directive "bufh NAME FILE BYTES": the buffer goes to a host-visible memory type of a heap WITHOUT
// DEVICE_LOCAL (the 3.6 GiB GTT heap on the PS5 Pro), to test whether weights can live there. (v3:) MAXB 160 / MAXD 512. (v2:) v1 with MAXB 64 / MAXD 128. (v1:) agent gemm, by obl1vn (GPL-3.0). Multi-dispatch "layer" runner: a plan file lists buffers and a chain of
// compute dispatches (3 bindings each: 0 storage, 1 uniform, 2 storage, each NAME or NAME@BYTEOFFSET), all recorded in
// one command buffer with a full compute->compute barrier between dispatches. The chain is repeated GEMM_INNER times per
// submit; per-dispatch GPU timestamps are taken in the last repetition.
//   gemm3 PLAN [REPS]      (REPS default 13: 3 warm-up + 10 timed; REPS=1 + GEMM_INNER=1 for correctness dumps)
// Plan lines:  buf NAME FILE|- BYTES     (FILE loaded, BYTES 0 = file size; "-" = zeroed BYTES)
//              disp LABEL SPV GROUPS B0 B1 B2
//              out NAME FILE              (written after the last submit)
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <time.h>
static double now_ms(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec * 1e3 + s.tv_nsec / 1e6; }
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "FAIL %s = %d (line %d)\n", #x, r_, __LINE__); exit(2); } } while (0)
#define MAXB 512
#define MAXD 2048
static void *slurp(const char *p, long *len) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
  fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
  void *d = malloc(*len); if (fread(d, 1, *len, f) != (size_t)*len) exit(2); fclose(f); return d;
}
static VkDevice dev; static VkPhysicalDeviceMemoryProperties mp;
static int g_hostheap = 0;
static VkBuffer mkbuf(VkDeviceSize sz, VkBufferUsageFlags u, void **map) {
  VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = u };
  VkBuffer b; CK(vkCreateBuffer(dev, &bci, NULL, &b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
  uint32_t mt = UINT32_MAX;
  VkMemoryPropertyFlags pref[2] = { VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT };
  if (g_hostheap)
    for (uint32_t i = 0; i < mp.memoryTypeCount && mt == UINT32_MAX; i++)
      if ((mr.memoryTypeBits & (1u << i)) && !(mp.memoryHeaps[mp.memoryTypes[i].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
          (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        mt = i; fprintf(stderr, "note: buffer in host heap %u (type %u, flags 0x%x)\n", mp.memoryTypes[i].heapIndex, i, mp.memoryTypes[i].propertyFlags); }
  for (int k = 0; k < 2 && mt == UINT32_MAX; k++)
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & pref[k]) == pref[k]) { mt = i; if (k) fprintf(stderr, "note: buffer not device-local\n"); break; }
  if (mt == UINT32_MAX) { fprintf(stderr, "no memory type\n"); exit(2); }
  VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt };
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &mai, NULL, &m)); CK(vkBindBufferMemory(dev, b, m, 0));
  CK(vkMapMemory(dev, m, 0, sz, 0, map)); return b;
}
struct buf { char name[64]; VkBuffer b; void *map; long size; };
struct disp { char label[64]; VkPipeline pipe; VkDescriptorSet ds; uint32_t groups; int nobar; };
static struct buf B[MAXB]; static int nb;
static int findb(const char *spec, long *off) {
  char nm[64]; strncpy(nm, spec, 63); nm[63] = 0; *off = 0;
  char *at = strchr(nm, '@'); if (at) { *at = 0; *off = atol(at + 1); }
  for (int i = 0; i < nb; i++) if (!strcmp(B[i].name, nm)) return i;
  fprintf(stderr, "unknown buffer %s\n", nm); exit(2);
}
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s PLAN [REPS]\n", argv[0]); return 1; }
  int reps = argc > 2 ? atoi(argv[2]) : 13; if (reps > 64) reps = 64; if (reps < 1) reps = 1;
  VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
  VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
  VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
  uint32_t n = 0; CK(vkEnumeratePhysicalDevices(inst, &n, NULL)); VkPhysicalDevice pds[8]; if (n > 8) n = 8; CK(vkEnumeratePhysicalDevices(inst, &n, pds));
  VkPhysicalDevice pd = VK_NULL_HANDLE; VkPhysicalDeviceProperties pp;
  for (uint32_t i = 0; i < n; i++) { vkGetPhysicalDeviceProperties(pds[i], &pp); if (pp.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU || getenv("BENCH_ALLOW_CPU")) { pd = pds[i]; break; } }
  if (!pd) { fprintf(stderr, "no device\n"); return 2; }
  printf("device: %s\n", pp.deviceName);
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL); VkQueueFamilyProperties qp[16]; if (nq > 16) nq = 16;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp); uint32_t qf = UINT32_MAX;
  for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio };
  VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct = VK_TRUE };
  VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderFloat16 = VK_TRUE, .shaderInt8 = VK_TRUE };
  VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f12, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
  CK(vkCreateDevice(pd, &dci, NULL, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);

  VkDescriptorSetLayoutBinding lb[3] = { { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
                                         { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
                                         { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL } };
  VkDescriptorSetLayoutCreateInfo dlci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = lb };
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dlci, NULL, &dsl));
  VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl };
  VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
  VkDescriptorPoolSize ps[2] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * MAXD }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAXD } };
  VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = MAXD, .poolSizeCount = 2, .pPoolSizes = ps };
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

  struct disp D[MAXD]; int nd = 0; char outs[MAXB][2][256]; int no = 0;
  FILE *pf = fopen(argv[1], "r"); if (!pf) { perror(argv[1]); return 2; }
  char line[1024];
  while (fgets(line, sizeof line, pf)) {
    char a[6][256]; int k = sscanf(line, "%255s %255s %255s %255s %255s %255s", a[0], a[1], a[2], a[3], a[4], a[5]);
    if (k <= 0 || a[0][0] == '#') continue;
    if ((!strcmp(a[0], "buf") || !strcmp(a[0], "bufh")) && k >= 4) {
      g_hostheap = !strcmp(a[0], "bufh");
      if (nb >= MAXB) return 2;
      struct buf *x = &B[nb++]; strncpy(x->name, a[1], 63); long sz = atol(a[3]); void *d = NULL; long l = 0;
      if (strcmp(a[2], "-")) { d = slurp(a[2], &l); if (!sz) sz = l; }
      x->size = sz;
      x->b = mkbuf(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &x->map);
      memset(x->map, 0, sz); if (d) { memcpy(x->map, d, l < sz ? l : sz); free(d); }
      printf("buf %s %ld bytes%s\n", x->name, sz, d ? " (loaded)" : "");
    } else if (!strcmp(a[0], "disp") || !strcmp(a[0], "dispn")) {
      char b0[256], b1[256], b2[256]; char lab[64], spv[256]; unsigned g;
      if (sscanf(line, "%*s %63s %255s %u %255s %255s %255s", lab, spv, &g, b0, b1, b2) != 6) { fprintf(stderr, "bad: %s", line); return 2; }
      if (nd >= MAXD) return 2;
      struct disp *x = &D[nd++]; strcpy(x->label, lab); x->groups = g; x->nobar = !strcmp(a[0], "dispn");
      long len; uint32_t *code = slurp(spv, &len);
      VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = len, .pCode = code };
      VkShaderModule sm; CK(vkCreateShaderModule(dev, &smci, NULL, &sm));
      VkComputePipelineCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" } };
      CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &x->pipe));
      VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
      CK(vkAllocateDescriptorSets(dev, &dsai, &x->ds));
      const char *bs[3] = { b0, b1, b2 }; VkDescriptorBufferInfo dbi[3]; VkWriteDescriptorSet w[3];
      for (int i = 0; i < 3; i++) {
        long off; int j = findb(bs[i], &off);
        if (off >= B[j].size) { fprintf(stderr, "offset past end: %s\n", bs[i]); return 2; }
        dbi[i] = (VkDescriptorBufferInfo){ B[j].b, (VkDeviceSize)off, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = x->ds, .dstBinding = i, .descriptorCount = 1,
          .descriptorType = i == 1 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[i] };
      }
      vkUpdateDescriptorSets(dev, 3, w, 0, NULL);
      printf("disp %s %s groups %u [%s %s %s]\n", lab, spv, g, b0, b1, b2);
    } else if (!strcmp(a[0], "out") && k >= 3) {
      strncpy(outs[no][0], a[1], 255); strncpy(outs[no][1], a[2], 255); no++;
    }
  }
  fclose(pf);
  VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf };
  VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
  VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cbai, &cb));
  VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAXD + 2 };
  VkQueryPool qpool; CK(vkCreateQueryPool(dev, &qpci, NULL, &qpool));
  VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));
  int inner = getenv("GEMM_INNER") ? atoi(getenv("GEMM_INNER")) : 1; if (inner < 1) inner = 1;
  const int nobar = getenv("GEMM_NOBAR") && atoi(getenv("GEMM_NOBAR")), nots = getenv("GEMM_NOTS") && atoi(getenv("GEMM_NOTS"));
  if (nobar || nots) printf("note: GEMM_NOBAR=%d GEMM_NOTS=%d\n", nobar, nots);
  const int gapms = getenv("GEMM_GAP_MS") ? atoi(getenv("GEMM_GAP_MS")) : 0; if (gapms > 0) printf("note: GEMM_GAP_MS=%d\n", gapms);
  const int tickms = getenv("GEMM_TICK_MS") ? atoi(getenv("GEMM_TICK_MS")) : 0; const char *ticklab = getenv("GEMM_TICK_LABEL");
  int tickd = -1; VkCommandBuffer cbt = VK_NULL_HANDLE; VkFence fent = VK_NULL_HANDLE; long nticks = 0; double tickwall = 0, tickmax = 0;
  if (tickms > 0) {
    if (gapms <= 0 || !ticklab) { fprintf(stderr, "GEMM_TICK_MS needs GEMM_GAP_MS > 0 and GEMM_TICK_LABEL\n"); return 2; }
    for (int d = 0; d < nd; d++) if (!strcmp(D[d].label, ticklab)) { tickd = d; break; }
    if (tickd < 0) { fprintf(stderr, "tick label %s not in plan\n", ticklab); return 2; }
    CK(vkAllocateCommandBuffers(dev, &cbai, &cbt)); CK(vkCreateFence(dev, &fci, NULL, &fent));
    VkCommandBufferBeginInfo bt = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cbt, &bt));
    vkCmdBindPipeline(cbt, VK_PIPELINE_BIND_POINT_COMPUTE, D[tickd].pipe);
    vkCmdBindDescriptorSets(cbt, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &D[tickd].ds, 0, NULL);
    vkCmdDispatch(cbt, D[tickd].groups, 1, 1); CK(vkEndCommandBuffer(cbt));
    printf("note: GEMM_TICK_MS=%d GEMM_TICK_LABEL=%s (dispatch %d, %u groups)\n", tickms, ticklab, tickd, D[tickd].groups);
  }
  double tot[64], st[64][MAXD];
  VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                         .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT };
  for (int rep = 0; rep < reps; rep++) {
    CK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qpool, 0, MAXD + 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    for (int it = 0; it < inner; it++) {
      if (it == inner - 1) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
      for (int d = 0; d < nd; d++) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, D[d].pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &D[d].ds, 0, NULL);
        vkCmdDispatch(cb, D[d].groups, 1, 1);
        if ((!nobar && !D[d].nobar) || d == nd - 1) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        if (it == inner - 1 && (!nots || d == nd - 1)) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 2 + d);
      }
    }
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    CK(vkResetFences(dev, 1, &fence)); CK(vkQueueSubmit(q, 1, &si, fence));
    CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20ull * 1000 * 1000 * 1000));
    uint64_t ts[MAXD + 2] = {0};
    if (!nots) CK(vkGetQueryPoolResults(dev, qpool, 0, nd + 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    else {
      CK(vkGetQueryPoolResults(dev, qpool, 0, 2, 2 * sizeof ts[0], ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      CK(vkGetQueryPoolResults(dev, qpool, nd + 1, 1, sizeof ts[0], &ts[nd + 1], 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    }
    double per = pp.limits.timestampPeriod / 1e6;
    tot[rep] = (double)(ts[1 + nd] - ts[0]) * per / inner;
    for (int d = 0; d < nd; d++) st[rep][d] = (double)(ts[2 + d] - ts[d ? 1 + d : 1]) * per;
    if (gapms > 0 && rep < reps - 1) {
      const int g = gapms > 2000 ? 2000 : gapms;
      if (tickd < 0) usleep((useconds_t)g * 1000);
      else {
        const double t0 = now_ms();
        while (now_ms() - t0 + tickms <= g) {
          usleep((useconds_t)tickms * 1000);
          const double a = now_ms(); VkSubmitInfo sit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cbt };
          CK(vkResetFences(dev, 1, &fent)); CK(vkQueueSubmit(q, 1, &sit, fent)); CK(vkWaitForFences(dev, 1, &fent, VK_TRUE, 5ull * 1000 * 1000 * 1000));
          const double w = now_ms() - a; nticks++; tickwall += w; if (w > tickmax) tickmax = w;
        }
        const double left = g - (now_ms() - t0); if (left > 0) usleep((useconds_t)(left * 1000));
      }
    }
  }
  if (tickd >= 0) printf("TICKS %ld total, %.1f per gap, wall mean %.3f ms max %.3f ms\n", nticks, reps > 1 ? (double)nticks / (reps - 1) : 0.0, nticks ? tickwall / nticks : 0.0, tickmax);
  int warm = reps > 3 ? 3 : 0, nt = reps - warm;
  double t[64];
  for (int i = 0; i < nt; i++) t[i] = tot[warm + i];
  for (int i = 0; i < nt; i++) for (int j = i + 1; j < nt; j++) if (t[j] < t[i]) { double x = t[i]; t[i] = t[j]; t[j] = x; }
  printf("TIME(chain of %d dispatches, inner %d): best %.4f ms median %.4f ms worst %.4f ms (%d timed, %d warm-up)\n", nd, inner, t[0], t[nt / 2], t[nt - 1], nt, warm);
  for (int d = 0; d < nd && !nots; d++) {
    for (int i = 0; i < nt; i++) t[i] = st[warm + i][d];
    for (int i = 0; i < nt; i++) for (int j = i + 1; j < nt; j++) if (t[j] < t[i]) { double x = t[i]; t[i] = t[j]; t[j] = x; }
    printf("STAGE %-12s median %.4f ms (best %.4f)\n", D[d].label, t[nt / 2], t[0]);
  }
  for (int o = 0; o < no; o++) {
    long off; int j = findb(outs[o][0], &off);
    FILE *f = fopen(outs[o][1], "wb"); if (!f) { perror(outs[o][1]); return 2; } fwrite(B[j].map, 1, B[j].size, f); fclose(f);
  }
  return 0;
}
