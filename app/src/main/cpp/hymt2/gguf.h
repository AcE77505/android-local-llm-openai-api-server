/* gguf.h — 最小 GGUF v3 读取器，零依赖，纯 C99
 * 只实现 Hy-MT2 1.25-bit 实际用到的部分。所有字段按需惰性读取。
 */
#ifndef GGUF_H
#define GGUF_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

/* GGUF 值类型 */
enum {
    GGUF_T_UINT8 = 0, GGUF_T_INT8 = 1, GGUF_T_UINT16 = 2, GGUF_T_INT16 = 3,
    GGUF_T_UINT32 = 4, GGUF_T_INT32 = 5, GGUF_T_FLOAT32 = 6, GGUF_T_BOOL = 7,
    GGUF_T_STRING = 8, GGUF_T_ARRAY = 9, GGUF_T_UINT64 = 10, GGUF_T_INT64 = 11,
    GGUF_T_FLOAT64 = 12
};

/* ggml 张量类型（仅本模型用到的） */
enum {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_STQ1_0 = 42   /* 关键：官方 1.25-bit 文件里的类型号 */
};

typedef struct {
    char     *key;
    uint32_t  type;
    /* 标量值 */
    uint64_t  val_u64;
    double    val_f64;
    char     *val_str;      /* STRING */
    /* 数组 */
    int       n_arr;        /* 数组元素个数，-1 表示非数组 */
    uint32_t  arr_type;
    void     *arr_data;     /* 原始元素数据（字符串数组存 char**） */
} gguf_kv;

typedef struct {
    char     *name;
    uint32_t  n_dims;
    uint64_t  ne[4];
    uint32_t  type;
    uint64_t  offset;       /* 相对 data 段 */
} gguf_tensor;

typedef struct {
    uint8_t      *map;      /* 整个文件映射 */
    size_t        map_size;
    uint64_t      n_tensors;
    uint64_t      n_kv;
    gguf_kv      *kv;
    gguf_tensor  *tensors;
    uint64_t      data_offset;  /* data 段在文件中的绝对偏移 */
} gguf_file;

/* 打开并解析头部。成功返回 0 */
int  gguf_open(gguf_file *g, const char *path);
void gguf_close(gguf_file *g);

/* 查找 */
const gguf_kv     *gguf_find_kv(const gguf_file *g, const char *key);
uint64_t           gguf_get_u64(const gguf_file *g, const char *key, uint64_t def);
const char        *gguf_get_str(const gguf_file *g, const char *key);

/* 取第 idx 个字符串数组元素 */
const char        *gguf_arr_str(const gguf_file *g, const char *key, uint64_t idx);
uint64_t           gguf_arr_len(const gguf_file *g, const char *key);

/* 取 tensor 数据指针 */
const gguf_tensor *gguf_find_tensor(const gguf_file *g, const char *name);
const void        *gguf_tensor_data(const gguf_file *g, const gguf_tensor *t);

/* 该类型一个 block 覆盖多少个权重、block 多少字节 */
int    ggml_blck_size(uint32_t type);
size_t ggml_type_size(uint32_t type);
size_t ggml_row_size(uint32_t type, uint64_t n_per_row);

#endif
