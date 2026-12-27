/* gguf.c — 最小 GGUF v3 读取器实现 */
#include "gguf.h"
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---------- 小工具：小端读取 ---------- */
typedef struct { const uint8_t *p; const uint8_t *end; } rdr;

static int r_bytes(rdr *r, void *dst, size_t n) {
    if (r->p + n > r->end) return -1;
    memcpy(dst, r->p, n);
    r->p += n;
    return 0;
}
static uint32_t r_u32(rdr *r) { uint32_t v = 0; r_bytes(r, &v, 4); return v; }
static uint64_t r_u64(rdr *r) { uint64_t v = 0; r_bytes(r, &v, 8); return v; }

/* 读 GGUF 字符串：uint64 长度 + 字节（无 NUL） */
static char *r_str(rdr *r) {
    uint64_t n = r_u64(r);
    if (n > (uint64_t)(r->end - r->p)) return NULL;
    char *s = (char *)malloc(n + 1);
    if (!s) return NULL;
    memcpy(s, r->p, n);
    s[n] = '\0';
    r->p += n;
    return s;
}

/* 跳过 value（用于不关心的 KV），返回该 value 的字节数信息 */
static void skip_value(rdr *r, uint32_t type) {
    switch (type) {
        case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: r->p += 1; break;
        case GGUF_T_UINT16: case GGUF_T_INT16: r->p += 2; break;
        case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: r->p += 4; break;
        case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: r->p += 8; break;
        case GGUF_T_STRING: {
            uint64_t n = r_u64(r);
            r->p += n;
            break;
        }
        case GGUF_T_ARRAY: {
            uint32_t et = r_u32(r);
            uint64_t n  = r_u64(r);
            if (et == GGUF_T_STRING) {
                for (uint64_t i = 0; i < n; i++) { uint64_t sl = r_u64(r); r->p += sl; }
            } else {
                static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                r->p += (size_t)n * sz[et];
            }
            break;
        }
    }
    if (r->p > r->end) r->p = r->end;
}

/* 解析一个 value 到 gguf_kv */
static void parse_value(rdr *r, gguf_kv *kv, uint32_t type) {
    kv->type = type;
    switch (type) {
        case GGUF_T_UINT8:  { uint8_t  v; r_bytes(r, &v, 1); kv->val_u64 = v; break; }
        case GGUF_T_INT8:   { int8_t   v; r_bytes(r, &v, 1); kv->val_u64 = (uint64_t)(int64_t)v; break; }
        case GGUF_T_BOOL:   { uint8_t  v; r_bytes(r, &v, 1); kv->val_u64 = v; break; }
        case GGUF_T_UINT16: { uint16_t v; r_bytes(r, &v, 2); kv->val_u64 = v; break; }
        case GGUF_T_INT16:  { int16_t  v; r_bytes(r, &v, 2); kv->val_u64 = (uint64_t)(int64_t)v; break; }
        case GGUF_T_UINT32: { uint32_t v; r_bytes(r, &v, 4); kv->val_u64 = v; break; }
        case GGUF_T_INT32:  { int32_t  v; r_bytes(r, &v, 4); kv->val_u64 = (uint64_t)(int64_t)v; break; }
        case GGUF_T_FLOAT32:{ float    v; r_bytes(r, &v, 4); kv->val_f64 = v; break; }
        case GGUF_T_UINT64: { uint64_t v = r_u64(r); kv->val_u64 = v; break; }
        case GGUF_T_INT64:  { int64_t  v; r_bytes(r, &v, 8); kv->val_u64 = (uint64_t)v; break; }
        case GGUF_T_FLOAT64:{ double   v; r_bytes(r, &v, 8); kv->val_f64 = v; break; }
        case GGUF_T_STRING: kv->val_str = r_str(r); break;
        case GGUF_T_ARRAY: {
            uint32_t et = r_u32(r);
            uint64_t n  = r_u64(r);
            kv->arr_type = et;
            kv->n_arr    = (int)n;
            if (et == GGUF_T_STRING) {
                char **arr = (char **)malloc(sizeof(char *) * (n ? n : 1));
                for (uint64_t i = 0; i < n; i++) arr[i] = r_str(r);
                kv->arr_data = arr;
            } else {
                static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                size_t bytes = (size_t)n * sz[et];
                void *arr = malloc(bytes ? bytes : 1);
                r_bytes(r, arr, bytes);
                kv->arr_data = arr;
            }
            break;
        }
    }
}

int gguf_open(gguf_file *g, const char *path) {
    memset(g, 0, sizeof(*g));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -2; }
    g->map_size = (size_t)st.st_size;
    g->map = (uint8_t *)mmap(NULL, g->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { g->map = NULL; return -3; }

    rdr r = { g->map, g->map + g->map_size };

    uint8_t magic[4];
    if (r_bytes(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) return -4;
    uint32_t ver = r_u32(&r);
    if (ver != 3) return -5;
    g->n_tensors = r_u64(&r);
    g->n_kv      = r_u64(&r);

    g->kv = (gguf_kv *)calloc(g->n_kv ? g->n_kv : 1, sizeof(gguf_kv));
    for (uint64_t i = 0; i < g->n_kv; i++) {
        g->kv[i].key = r_str(&r);
        uint32_t vt = r_u32(&r);
        parse_value(&r, &g->kv[i], vt);
        g->kv[i].n_arr = g->kv[i].n_arr ? g->kv[i].n_arr : -1;
    }

    g->tensors = (gguf_tensor *)calloc(g->n_tensors ? g->n_tensors : 1, sizeof(gguf_tensor));
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        t->name   = r_str(&r);
        t->n_dims = r_u32(&r);
        for (uint32_t d = 0; d < t->n_dims && d < 4; d++) t->ne[d] = r_u64(&r);
        t->type   = r_u32(&r);
        t->offset = r_u64(&r);
    }

    /* data 段按 GGML 默认对齐 32 字节 */
    uint64_t pos = (uint64_t)(r.p - g->map);
    g->data_offset = (pos + 31u) & ~(uint64_t)31u;
    return 0;
}

void gguf_close(gguf_file *g) {
    if (g->map) munmap(g->map, g->map_size);
    if (g->kv) {
        for (uint64_t i = 0; i < g->n_kv; i++) {
            free(g->kv[i].key);
            if (g->kv[i].type == GGUF_T_STRING) free(g->kv[i].val_str);
            if (g->kv[i].arr_type == GGUF_T_STRING && g->kv[i].arr_data) {
                char **a = (char **)g->kv[i].arr_data;
                for (int j = 0; j < g->kv[i].n_arr; j++) free(a[j]);
            }
            free(g->kv[i].arr_data);
        }
        free(g->kv);
    }
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
        free(g->tensors);
    }
    memset(g, 0, sizeof(*g));
}

const gguf_kv *gguf_find_kv(const gguf_file *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    return NULL;
}

uint64_t gguf_get_u64(const gguf_file *g, const char *key, uint64_t def) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    return kv ? kv->val_u64 : def;
}

const char *gguf_get_str(const gguf_file *g, const char *key) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    return (kv && kv->type == GGUF_T_STRING) ? kv->val_str : NULL;
}

uint64_t gguf_arr_len(const gguf_file *g, const char *key) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    return (kv && kv->n_arr > 0) ? (uint64_t)kv->n_arr : 0;
}

const char *gguf_arr_str(const gguf_file *g, const char *key, uint64_t idx) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || !kv->arr_data || kv->arr_type != GGUF_T_STRING) return NULL;
    if (idx >= (uint64_t)kv->n_arr) return NULL;
    return ((char **)kv->arr_data)[idx];
}

const gguf_tensor *gguf_find_tensor(const gguf_file *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

const void *gguf_tensor_data(const gguf_file *g, const gguf_tensor *t) {
    return g->map + g->data_offset + t->offset;
}

/* ---------- ggml 类型表 ---------- */
int ggml_blck_size(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: return 1;
        case GGML_TYPE_Q6_K:     return 256;
        case GGML_TYPE_STQ1_0:   return 256;
    }
    return 0;
}

size_t ggml_type_size(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32:    return 4;
        case GGML_TYPE_F16:    return 2;
        case GGML_TYPE_Q6_K:   return 210;  /* ql128 + qh64 + scales16 + d2 */
        case GGML_TYPE_STQ1_0: return 42;   /* qs32 + sign8 + d2 —— 1.3125 bpw */
    }
    return 0;
}

size_t ggml_row_size(uint32_t type, uint64_t n_per_row) {
    int bs = ggml_blck_size(type);
    if (bs == 0) return 0;
    return (size_t)(n_per_row / (uint64_t)bs) * ggml_type_size(type);
}
