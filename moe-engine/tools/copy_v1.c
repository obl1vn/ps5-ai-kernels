// copy_v1.c (H843, agent gemm, by obl1vn, GPL-3.0) - fresh O_DIRECT whole-file copy + O_DIRECT full byte compare.
// usage: copy_v1 cp <src> <dst> <nvme_temp_file|none>
//   src O_RDONLY|O_DIRECT, dst O_WRONLY|O_CREAT|O_EXCL|O_DIRECT (never overwrites), fallocate full size, reader thread + writer (main),
//   ring 4 x 32 MiB; unaligned tail padded to 4 KiB then ftruncate to the exact size; fsync; pause while NVMe >= 75 C until < 68 C (max 300 s).
//   prints: CP ok mib .. wall .. gbs .. rd_s .. wr_s .. fa .. gib_min/med/max .. first4 .. drop_at (first GiB < 0.6 x first-4 median) .. pause_s .. prof (GB/s every 8 GiB)
// usage: copy_v1 cmp <a> <b>   O_DIRECT 32 MiB chunks, a then b timed separately, memcmp -> "CMP ok ..." rc 0 | "CMP BAD ..." rc 8 (size check first)
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CH (32ll << 20)
#define NB 4
#define GIB (1ll << 30)

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int fs = -1;
static int64_t fsize = 0, nch = 0;
static char * buf[NB];
static int64_t blen[NB];
static sem_t sfree, sfull;
static double trd = 0;

// read want bytes at off (want is unaligned only at EOF, buffer and off 4 KiB aligned); returns bytes read
static int64_t rdx(int fd, char * b, int64_t off, int64_t want) {
    int64_t got = 0;
    while (got < want) {
        const int64_t req = ((want - got) + 4095) & ~4095ll;
        const ssize_t r = pread(fd, b + got, (size_t) req, off + got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += r;
    }
    return got;
}

static void * reader(void * arg) {
    (void) arg;
    for (int64_t i = 0; i < nch; i++) {
        sem_wait(&sfree);
        const int s = (int) (i % NB);
        const int64_t off = i * CH;
        int64_t want = fsize - off; if (want > CH) want = CH;
        const double t0 = now();
        const int64_t got = rdx(fs, buf[s], off, want);
        trd += now() - t0;
        blen[s] = (got == want) ? got : -1;
        sem_post(&sfull);
        if (got != want) return NULL;
    }
    return NULL;
}

static int rdtemp(const char * p) {
    if (!p || !strcmp(p, "none")) return 0;
    FILE * f = fopen(p, "r"); if (!f) return 0;
    int v = 0; if (fscanf(f, "%d", &v) != 1) v = 0;
    fclose(f); return v;
}
static int cmpd(const void * a, const void * b) { const double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

static int do_cp(const char * src, const char * dst, const char * tp) {
    fs = open(src, O_RDONLY | O_DIRECT); if (fs < 0) { printf("CP ERR open src: %s\n", strerror(errno)); return 3; }
    struct stat st; if (fstat(fs, &st)) { printf("CP ERR stat src\n"); return 3; }
    fsize = st.st_size; nch = (fsize + CH - 1) / CH;
    if (fsize <= 0) { printf("CP ERR empty src\n"); return 3; }
    const int fd = open(dst, O_WRONLY | O_CREAT | O_EXCL | O_DIRECT, 0644);
    if (fd < 0) { printf("CP ERR open dst: %s\n", strerror(errno)); return 3; }
    const int fa = fallocate(fd, 0, 0, fsize) == 0;
    sem_init(&sfree, 0, NB); sem_init(&sfull, 0, 0);
    pthread_t th; if (pthread_create(&th, NULL, reader, NULL)) { printf("CP ERR thread\n"); return 3; }
    const int64_t ngib = fsize / GIB + 1;
    double * gr = calloc((size_t) ngib + 1, sizeof(double)); int ng = 0;
    const double t0 = now(); double tg = t0, twr = 0; int64_t wrote = 0, nextg = GIB; int pause = 0;
    for (int64_t i = 0; i < nch; i++) {
        sem_wait(&sfull);
        const int s = (int) (i % NB); const int64_t len = blen[s];
        if (len < 0) { printf("CP ERR read at chunk %lld\n", (long long) i); return 4; }
        const int64_t wl = (len + 4095) & ~4095ll;
        if (wl > len) memset(buf[s] + len, 0, (size_t) (wl - len));
        const double w0 = now(); int64_t put = 0;
        while (put < wl) {
            const ssize_t r = pwrite(fd, buf[s] + put, (size_t) (wl - put), i * CH + put);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            put += r;
        }
        twr += now() - w0;
        if (put != wl) { printf("CP ERR write at chunk %lld: %s\n", (long long) i, strerror(errno)); return 5; }
        wrote += len; sem_post(&sfree);
        if (wrote >= nextg) {
            const double t = now(); if (ng <= ngib) gr[ng++] = (double) GIB / 1e9 / (t - tg); tg = t; nextg += GIB;
            if (rdtemp(tp) >= 75000) {
                int k = 0; while (rdtemp(tp) >= 68000 && k < 300) { sleep(1); k++; }
                pause += k; if (k >= 300) { printf("CP ERR nvme hot 300 s\n"); return 6; }
                tg = now();
            }
        }
    }
    pthread_join(th, NULL);
    if (ftruncate(fd, fsize)) { printf("CP ERR ftruncate: %s\n", strerror(errno)); return 5; }
    if (fsync(fd)) { printf("CP ERR fsync: %s\n", strerror(errno)); return 5; }
    close(fd); close(fs);
    const double tw = now() - t0;
    double med = 0, mn = 0, mx = 0, h4 = 0; int drop = -1;
    if (ng > 0) {
        double * sv = malloc(sizeof(double) * (size_t) ng); memcpy(sv, gr, sizeof(double) * (size_t) ng); qsort(sv, (size_t) ng, sizeof(double), cmpd);
        mn = sv[0]; med = sv[(ng - 1) / 2]; mx = sv[ng - 1]; free(sv);
        const int nh = ng < 4 ? ng : 4; double s4[4]; memcpy(s4, gr, sizeof(double) * (size_t) nh); qsort(s4, (size_t) nh, sizeof(double), cmpd); h4 = s4[(nh - 1) / 2];
        for (int g = 4; g < ng; g++) if (gr[g] < 0.6 * h4) { drop = g; break; }
    }
    printf("CP ok mib %lld wall %.2f gbs %.3f rd_s %.2f wr_s %.2f fa %d gib_min %.3f gib_med %.3f gib_max %.3f first4 %.3f drop_at %d pause_s %d prof",
           (long long) (fsize >> 20), tw, fsize / 1e9 / tw, trd, twr, fa, mn, med, mx, h4, drop, pause);
    for (int g = 0; g < ng; g += 8) printf(" %.2f", gr[g]);
    printf("\n");
    return 0;
}

static int do_cmp(const char * a, const char * b) {
    const int fa = open(a, O_RDONLY | O_DIRECT), fb = open(b, O_RDONLY | O_DIRECT);
    if (fa < 0 || fb < 0) { printf("CMP ERR open: %s\n", strerror(errno)); return 3; }
    struct stat sa, sb; if (fstat(fa, &sa) || fstat(fb, &sb)) { printf("CMP ERR stat\n"); return 3; }
    if (sa.st_size != sb.st_size) { printf("CMP BAD size %lld vs %lld\n", (long long) sa.st_size, (long long) sb.st_size); return 8; }
    const int64_t sz = sa.st_size; double ta = 0, tb = 0; int64_t bad = 0, first = -1;
    for (int64_t off = 0; off < sz; off += CH) {
        int64_t want = sz - off; if (want > CH) want = CH;
        const double t0 = now(); const int64_t ga = rdx(fa, buf[0], off, want);
        const double t1 = now(); const int64_t gb = rdx(fb, buf[1], off, want);
        const double t2 = now(); ta += t1 - t0; tb += t2 - t1;
        if (ga != want || gb != want) { printf("CMP ERR short read at %lld (%lld %lld)\n", (long long) off, (long long) ga, (long long) gb); return 4; }
        if (memcmp(buf[0], buf[1], (size_t) want)) { bad++; if (first < 0) first = off / CH; }
    }
    printf("CMP %s mib %lld bad %lld first %lld a_gbs %.3f b_gbs %.3f a_s %.2f b_s %.2f\n", bad ? "BAD" : "ok", (long long) (sz >> 20), (long long) bad, (long long) first,
           sz / 1e9 / (ta > 0 ? ta : 1e-9), sz / 1e9 / (tb > 0 ? tb : 1e-9), ta, tb);
    return bad ? 8 : 0;
}

int main(int argc, char ** argv) {
    for (int i = 0; i < NB; i++) if (posix_memalign((void **) &buf[i], 4096, (size_t) CH)) { printf("ERR alloc\n"); return 2; }
    if (argc == 5 && !strcmp(argv[1], "cp")) return do_cp(argv[2], argv[3], argv[4]);
    if (argc == 4 && !strcmp(argv[1], "cmp")) return do_cmp(argv[2], argv[3]);
    fprintf(stderr, "usage: copy_v1 cp <src> <dst> <nvme_temp|none> | copy_v1 cmp <a> <b>\n");
    return 2;
}
