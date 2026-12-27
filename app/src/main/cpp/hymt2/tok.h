/* tok.h — GPT-2 风格 BPE 分词器（hunyuan-dense 预处理）
 *
 * 必须严格对齐 llama.cpp 的 llm_tokenizer_bpe + LLAMA_VOCAB_PRE_TYPE_HUNYUAN_DENSE，
 * 任何偏离都会导致译文错乱（PR #22836 issue 里报的乱码就是这类问题的典型表现）。
 */
#ifndef TOK_H
#define TOK_H

#include "gguf.h"
#include <stdint.h>
#include <stddef.h>

typedef struct {
    const gguf_file *g;
    int      n_vocab;
    char   **token;        /* id -> 文本 */
    int8_t  *ttype;        /* id -> token_type */
    int      n_merges;
    char   **m_left;       /* merge 左串 */
    char   **m_right;      /* merge 右串 */
    int     *m_rank;       /* merge 优先级（越小越优先） */
    /* 特殊 token */
    int bos, eos, pad, sep;
    int tok_user, tok_assist, tok_eot, tok_endofsentence;
    /* GPT-2 字节 -> unicode 字符（每个字节映射成一个 unicode 码点） */
    uint32_t byte2cp[256];
    char     byte2str[256][5];   /* 预先编码成 UTF-8 字符串 */
} tokenizer;

/* 构建分词器（不复制词表数据，指向 gguf 内存） */
int  tok_init(tokenizer *t, const gguf_file *g);
void tok_free(tokenizer *t);

/* 编码：返回 token 数与 ids 数组（调用者 free） */
int  tok_encode(tokenizer *t, const char *text, int **ids_out);
/* 解码单个 token 为原始字节串（返回写入长度） */
int  tok_decode_token(tokenizer *t, int id, char *out, int outcap);
/* 解码整个序列（跳过特殊 token） */
int  tok_decode(tokenizer *t, const int *ids, int n, char *out, int outcap);

/* 查找 token 文本对应的 id，找不到返回 -1 */
int  tok_find(tokenizer *t, const char *s);

#endif
