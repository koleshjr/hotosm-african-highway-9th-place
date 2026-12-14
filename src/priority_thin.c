/* Priority-ordered 8-simple-point grayscale thinning (ridge-crest skeletonization).
 *
 * Uses a 256-entry precomputed digital topology LUT (T8(fg)==1 && T4(bg)==1 && popcount>=2)
 * and a 256-bucket Dial's queue to peel foreground pixels strictly in ascending order of
 * quantized priority (lowest probability removed first -> skeleton converges onto the exact
 * maximum-probability ridge crest while preserving exact 2D topology).
 *
 * Compile: clang -O3 -shared -fPIC priority_thin.c -o libpriority_thin.so
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t IS_SIMPLE[256];
static int LUT_READY = 0;

/* 8-neighbor offsets in clockwise order: NW, N, NE, E, SE, S, SW, W */
static const int DR[8] = {-1, -1, -1,  0,  1,  1,  1,  0};
static const int DC[8] = {-1,  0,  1,  1,  1,  0, -1, -1};

static void init_lut(void) {
    if (LUT_READY) return;
    for (int mask = 0; mask < 256; mask++) {
        int fg[8];
        int n_fg = 0;
        for (int i = 0; i < 8; i++) {
            fg[i] = (mask >> i) & 1;
            n_fg += fg[i];
        }
        /* Keep endpoints (n_fg <= 1) and pure interior pixels (all 4 cardinals fg) */
        int n4_bg = (!fg[1]) + (!fg[3]) + (!fg[5]) + (!fg[7]);
        if (n_fg <= 1 || n4_bg == 0) {
            IS_SIMPLE[mask] = 0;
            continue;
        }

        /* Compute T8(fg): number of 8-connected components of fg in 3x3 ring (excluding center) */
        int vis[8] = {0};
        int t8_fg = 0;
        for (int i = 0; i < 8; i++) {
            if (!fg[i] || vis[i]) continue;
            t8_fg++;
            int q[8], qh = 0, qt = 0;
            q[qt++] = i;
            vis[i] = 1;
            while (qh < qt) {
                int u = q[qh++];
                for (int v = 0; v < 8; v++) {
                    if (!fg[v] || vis[v]) continue;
                    int dr = DR[u] - DR[v];
                    int dc = DC[u] - DC[v];
                    if (dr >= -1 && dr <= 1 && dc >= -1 && dc <= 1) {
                        vis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
        }
        if (t8_fg != 1) {
            IS_SIMPLE[mask] = 0;
            continue;
        }

        /* Compute T4(bg): number of 4-connected components of bg in 3x3 ring touching a cardinal */
        memset(vis, 0, sizeof(vis));
        int t4_bg = 0;
        for (int i = 1; i < 8; i += 2) { /* cardinals only: N=1, E=3, S=5, W=7 */
            if (fg[i] || vis[i]) continue;
            t4_bg++;
            int q[8], qh = 0, qt = 0;
            q[qt++] = i;
            vis[i] = 1;
            while (qh < qt) {
                int u = q[qh++];
                for (int v = 0; v < 8; v++) {
                    if (fg[v] || vis[v]) continue;
                    int adr = DR[u] - DR[v];
                    int adc = DC[u] - DC[v];
                    if (adr < 0) adr = -adr;
                    if (adc < 0) adc = -adc;
                    if (adr + adc == 1) {
                        vis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
        }
        IS_SIMPLE[mask] = (t4_bg == 1) ? 1 : 0;
    }
    LUT_READY = 1;
}

static inline uint8_t get_mask(const uint8_t *fg, int r, int c, int W) {
    int idx = r * W + c;
    uint8_t m = 0;
    if (fg[idx - W - 1]) m |= 1;
    if (fg[idx - W    ]) m |= 2;
    if (fg[idx - W + 1]) m |= 4;
    if (fg[idx     + 1]) m |= 8;
    if (fg[idx + W + 1]) m |= 16;
    if (fg[idx + W    ]) m |= 32;
    if (fg[idx + W - 1]) m |= 64;
    if (fg[idx     - 1]) m |= 128;
    return m;
}

/* Priority-ordered thinning on padded (H x W) arrays where 1px border of fg is 0.
 * fg: uint8[H*W] modified in-place (0 or 1).
 * prio: uint16[H*W] priority 0..1023 (lower peeled first).
 */
void priority_thin_inplace(uint8_t *fg, const uint16_t *prio, int H, int W) {
    init_lut();
    int64_t N = (int64_t)H * (int64_t)W;
    if (H < 3 || W < 3) return;

    int32_t head[1024];
    int32_t tail[1024];
    for (int b = 0; b < 1024; b++) {
        head[b] = -1;
        tail[b] = -1;
    }

    int32_t *next_idx = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    uint8_t *in_q = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    if (!next_idx || !in_q) {
        free(next_idx);
        free(in_q);
        return;
    }

    int min_b = 1024;
    for (int r = 1; r < H - 1; r++) {
        int base = r * W;
        for (int c = 1; c < W - 1; c++) {
            int idx = base + c;
            if (!fg[idx]) continue;
            uint8_t m = get_mask(fg, r, c, W);
            if (IS_SIMPLE[m]) {
                int b = prio[idx];
                if (b < 0) b = 0;
                if (b > 1023) b = 1023;
                next_idx[idx] = -1;
                if (head[b] == -1) {
                    head[b] = idx;
                    tail[b] = idx;
                } else {
                    next_idx[tail[b]] = idx;
                    tail[b] = idx;
                }
                in_q[idx] = 1;
                if (b < min_b) min_b = b;
            }
        }
    }

    int b = min_b;
    while (b < 1024) {
        int idx = head[b];
        if (idx == -1) {
            b++;
            continue;
        }
        head[b] = next_idx[idx];
        if (head[b] == -1) tail[b] = -1;
        in_q[idx] = 0;

        if (!fg[idx]) continue;
        int r = idx / W;
        int c = idx - r * W;
        uint8_t m = get_mask(fg, r, c, W);
        if (!IS_SIMPLE[m]) continue;

        fg[idx] = 0;

        for (int k = 0; k < 8; k++) {
            int nr = r + DR[k];
            int nc = c + DC[k];
            if (nr <= 0 || nr >= H - 1 || nc <= 0 || nc >= W - 1) continue;
            int nidx = nr * W + nc;
            if (!fg[nidx] || in_q[nidx]) continue;
            uint8_t nm = get_mask(fg, nr, nc, W);
            if (IS_SIMPLE[nm]) {
                int nb = prio[nidx];
                if (nb < 0) nb = 0;
                if (nb > 1023) nb = 1023;
                next_idx[nidx] = -1;
                if (head[nb] == -1) {
                    head[nb] = nidx;
                    tail[nb] = nidx;
                } else {
                    next_idx[tail[nb]] = nidx;
                    tail[nb] = nidx;
                }
                in_q[nidx] = 1;
                if (nb < b) b = nb;
            }
        }
    }

    free(next_idx);
    free(in_q);
}
