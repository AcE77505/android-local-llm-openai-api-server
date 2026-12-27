/* tok.c — GPT-2 BPE 分词器（hunyuan-dense）
 *
 * 设计要点（每一条都对应一个已知的不兼容陷阱）：
 *  1) 字节 -> unicode 映射必须与 GPT-2/llama.cpp 完全一致，否则 Ġ 等标记错位
 *  2) merge 查找必须用哈希，线性搜索 119758 条会慢到不可用
 *  3) 特殊 token（type 3/4）在 decode 时必须跳过，否则译文混杂控制符
 *  4) eos=120020 是 assistant 结束标记，不是句子结束符，生成时需同时考虑 120001
 */
#include "tok.h"
#include <stdlib.h>
#include <string.h>

/* ---------------- 字节 <-> unicode ---------------- */
/* GPT-2 官方 bytes_to_unicode 的可打印字节定义是【三段】，不是两段：
 *   range('!','~'+1)      = 0x21..0x7E
 *   range('¡','¬'+1)      = 0xA1..0xAC   ← 到 0xAC 为止，0xAD 被排除！
 *   range('®','ÿ'+1)      = 0xAE..0xFF
 * 0xAD (SOFT HYPHEN) 属于非打印字节，必须映射到 0x100 起的码点。
 * 之前误用两段 0x21-0x7E / 0xA1-0xFF 会把 0xAD 当成可打印，
 * 导致 U+00AD 查不到 token，进而使含 0xAD 的汉字（语/中…）编码失败。
 */
static void build_byte_encoder(uint32_t *b2cp) {
    int bs[256], n = 0, cs[256], m = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 0x21 && b <= 0x7E) ||
                        (b >= 0xA1 && b <= 0xAC) ||    /* 注意：0xA1..0xAC */
                        (b >= 0xAE && b <= 0xFF);      /* 注意：0xAE..0xFF */
        if (printable) bs[n++] = b; else cs[m++] = b;
    }
    for (int i = 0; i < n; i++) b2cp[bs[i]] = (uint32_t)bs[i];
    for (int i = 0; i < m; i++) b2cp[cs[i]] = 0x100u + (uint32_t)i;
}

static int cp_to_utf8(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F)); return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F)); return 4;
}

static int utf8_next(const unsigned char *s, int len, int *i, uint32_t *cp) {
    if (*i >= len) return 0;
    unsigned c = s[*i];
    if (c < 0x80) { *cp = c; *i += 1; return 1; }
    if ((c & 0xE0) == 0xC0 && *i + 1 < len) { *cp = ((c & 0x1Fu) << 6) | (s[*i+1] & 0x3Fu); *i += 2; return 1; }
    if ((c & 0xF0) == 0xE0 && *i + 2 < len) {
        *cp = ((c & 0x0Fu) << 12) | ((s[*i+1] & 0x3Fu) << 6) | (s[*i+2] & 0x3Fu); *i += 3; return 1;
    }
    if ((c & 0xF8) == 0xF0 && *i + 3 < len) {
        *cp = ((c & 0x07u) << 18) | ((s[*i+1] & 0x3Fu) << 12) | ((s[*i+2] & 0x3Fu) << 6) | (s[*i+3] & 0x3Fu);
        *i += 4; return 1;
    }
    *cp = c; *i += 1; return 1;
}

/* ---------------- merge 哈希表 ---------------- */
typedef struct { char *L, *R; int rank; } mentry;

static uint64_t h2(const char *a, const char *b) {
    uint64_t h = 1469598103934665603ULL;
    for (const char *p = a; *p; p++) { h ^= (unsigned char)*p; h *= 1099511628211ULL; }
    h ^= 0x1Fu; h *= 1099511628211ULL;
    for (const char *p = b; *p; p++) { h ^= (unsigned char)*p; h *= 1099511628211ULL; }
    return h;
}

typedef struct {
    mentry  *tab;
    int     *slot;   /* 开地址，存 1-based 索引 */
    int      cap;    /* 2 的幂 */
    int      cnt;
} mhash;

static int mh_get(const mhash *m, const char *L, const char *R) {
    uint64_t h = h2(L, R);
    int i = (int)(h & (uint64_t)(m->cap - 1));
    for (int probe = 0; probe < m->cap; probe++) {
        int s = m->slot[i];
        if (s == 0) return -1;
        const mentry *e = &m->tab[s - 1];
        if (strcmp(e->L, L) == 0 && strcmp(e->R, R) == 0) return e->rank;
        i = (i + 1) & (m->cap - 1);
    }
    return -1;
}

static void mh_put(mhash *m, char *L, char *R, int rank) {
    uint64_t h = h2(L, R);
    int i = (int)(h & (uint64_t)(m->cap - 1));
    for (int probe = 0; probe < m->cap; probe++) {
        if (m->slot[i] == 0) {
            m->tab[m->cnt].L = L; m->tab[m->cnt].R = R; m->tab[m->cnt].rank = rank;
            m->cnt++;
            m->slot[i] = m->cnt;
            return;
        }
        i = (i + 1) & (m->cap - 1);
    }
}

/* ---------------- 分词器主体 ---------------- */
typedef struct {
    mhash m;
} tok_priv;

static tok_priv g_priv;

int tok_init(tokenizer *t, const gguf_file *g) {
    memset(t, 0, sizeof(*t));
    t->g = g;
    uint64_t n = gguf_arr_len(g, "tokenizer.ggml.tokens");
    if (n == 0) return -1;
    t->n_vocab = (int)n;
    t->token = (char **)calloc((size_t)n, sizeof(char *));
    t->ttype = (int8_t *)calloc((size_t)n, 1);
    for (int i = 0; i < t->n_vocab; i++)
        t->token[i] = (char *)gguf_arr_str(g, "tokenizer.ggml.tokens", (uint64_t)i);

    const gguf_kv *tk = gguf_find_kv(g, "tokenizer.ggml.token_type");
    if (tk && tk->arr_data) {
        const int32_t *a = (const int32_t *)tk->arr_data;
        for (int i = 0; i < t->n_vocab && i < tk->n_arr; i++) t->ttype[i] = (int8_t)a[i];
    }

    t->n_merges = (int)gguf_arr_len(g, "tokenizer.ggml.merges");
    t->m_left  = (char **)calloc((size_t)t->n_merges, sizeof(char *));
    t->m_right = (char **)calloc((size_t)t->n_merges, sizeof(char *));
    t->m_rank  = (int *)calloc((size_t)t->n_merges, sizeof(int));

    int cap = 1;
    while (cap < (t->n_merges + 1) * 2) cap <<= 1;
    g_priv.m.cap  = cap;
    g_priv.m.tab  = (mentry *)calloc((size_t)t->n_merges + 1, sizeof(mentry));
    g_priv.m.slot = (int *)calloc((size_t)cap, sizeof(int));
    g_priv.m.cnt  = 0;

    for (int i = 0; i < t->n_merges; i++) {
        const char *ms = gguf_arr_str(g, "tokenizer.ggml.merges", (uint64_t)i);
        if (!ms) continue;
        const char *sp = strchr(ms, ' ');
        if (!sp) continue;
        size_t ln = (size_t)(sp - ms);
        char *L = (char *)malloc(ln + 1);
        memcpy(L, ms, ln); L[ln] = '\0';
        char *R = strdup(sp + 1);
        t->m_left[i] = L; t->m_right[i] = R; t->m_rank[i] = i;
        mh_put(&g_priv.m, L, R, i);
    }

    t->bos = (int)gguf_get_u64(g, "tokenizer.ggml.bos_token_id", 0);
    t->eos = (int)gguf_get_u64(g, "tokenizer.ggml.eos_token_id", 0);
    t->pad = (int)gguf_get_u64(g, "tokenizer.ggml.padding_token_id", 0);
    t->sep = (int)gguf_get_u64(g, "tokenizer.ggml.seperator_token_id", 0);

    /* 特殊 token：直接扫词表里 type==3/4 的，按内容识别，不硬编码 id */
    for (int i = 0; i < t->n_vocab; i++) {
        const char *s = t->token[i];
        if (!s) continue;
        if (strstr(s, "hy_User"))            t->tok_user = i;
        else if (strstr(s, "hy_Assistant"))  t->tok_assist = i;
        else if (strstr(s, "hy_EOT"))        t->tok_eot = i;
        else if (strstr(s, "hy_end") && strstr(s, "of") && strstr(s, "sentence"))
                                             t->tok_endofsentence = i;
    }

    build_byte_encoder(t->byte2cp);
    for (int b = 0; b < 256; b++) {
        int l = cp_to_utf8(t->byte2cp[b], t->byte2str[b]);
        t->byte2str[b][l] = '\0';
    }
    return 0;
}

void tok_free(tokenizer *t) {
    if (t->m_left)  { for (int i = 0; i < t->n_merges; i++) free(t->m_left[i]); free(t->m_left); }
    if (t->m_right) { for (int i = 0; i < t->n_merges; i++) free(t->m_right[i]); free(t->m_right); }
    free(t->m_rank);
    free(t->token);
    free(t->ttype);
    free(g_priv.m.tab);
    free(g_priv.m.slot);
    memset(&g_priv, 0, sizeof(g_priv));
    memset(t, 0, sizeof(*t));
}

int tok_find(tokenizer *t, const char *s) {
    for (int i = 0; i < t->n_vocab; i++)
        if (t->token[i] && strcmp(t->token[i], s) == 0) return i;
    return -1;
}

/* BPE 一段（已转成 unicode 串的）文本 */
static int bpe_piece(tokenizer *t, const char *u, int un, int *out, int cap) {
    typedef struct { char *s; int next; } sym;
    sym *sy = (sym *)calloc((size_t)un + 1, sizeof(sym));
    int nsym = 0, i = 0;
    while (i < un) {
        int start = i, tmp = i; uint32_t cp;
        utf8_next((const unsigned char *)u, un, &tmp, &cp);
        int clen = tmp - start;
        sy[nsym].s = (char *)malloc((size_t)clen + 1);
        memcpy(sy[nsym].s, u + start, (size_t)clen);
        sy[nsym].s[clen] = '\0';
        sy[nsym].next = nsym + 1;
        nsym++; i = tmp;
    }
    if (nsym > 0) sy[nsym - 1].next = -1;

    for (;;) {
        int best = -1, best_rank = 0x7fffffff;
        /* 同样不能用 k<nsym 做条件配合 k=next 步进：
         * 单符号时 sy[0].next == -1，会导致 k=-1 越界。用 k>=0 即可。 */
        for (int k = (nsym > 0 ? 0 : -1); k >= 0; k = sy[k].next) {
            int nx = sy[k].next;
            if (nx < 0) break;
            int r = mh_get(&g_priv.m, sy[k].s, sy[nx].s);
            if (r >= 0 && r < best_rank) { best_rank = r; best = k; }
        }
        if (best < 0) break;
        int nx = sy[best].next;
        size_t l1 = strlen(sy[best].s), l2 = strlen(sy[nx].s);
        char *m = (char *)malloc(l1 + l2 + 1);
        memcpy(m, sy[best].s, l1);
        memcpy(m + l1, sy[nx].s, l2);
        m[l1 + l2] = '\0';
        free(sy[best].s);
        sy[best].s = m;
        free(sy[nx].s);
        sy[nx].s = NULL;
        sy[best].next = sy[nx].next;
    }

    int nout = 0;
    /* 注意：单符号时 sy[0].next == -1，不能用 k = sy[k].next 作为步进，
     * 否则下一轮 k = -1 会越界读。这里用"先执行再步进"的写法。 */
    for (int k = (nsym > 0 ? 0 : -1); k >= 0; k = sy[k].next) {
        if (!sy[k].s) break;
        int id = tok_find(t, sy[k].s);
        if (id >= 0) { if (nout < cap) out[nout++] = id; }
        else {
            /* 未命中：必须把该符号拆成"单个字节"再各自查表。
             * 注意 GPT-2 的每个码点恰好对应一个原始字节（byte2cp 是双射），
             * 所以这里逐个码点反查即可，不需要也不应该按 UTF-8 解码"字符"，
             * 否则遇到词表里的不完整 UTF-8 前缀 token（如 è¯ = 0xE8 0xAF）
             * 会算出错误的字节数，导致中文被截断。 */
            const char *p = sy[k].s;
            int plen = (int)strlen(sy[k].s), pi = 0;
            while (pi < plen) {
                uint32_t cp; utf8_next((const unsigned char *)p, plen, &pi, &cp);
                int b = -1;
                for (int bb = 0; bb < 256; bb++) if (t->byte2cp[bb] == cp) { b = bb; break; }
                if (b >= 0) {
                    /* 直接用 byte2str 查 id，避免构造临时 C 字符串时有嵌入 NUL 的风险 */
                    int bid = tok_find(t, t->byte2str[b]);
                    if (bid >= 0 && nout < cap) out[nout++] = bid;
                }
            }
        }
    }
    for (int k = 0; k < nsym; k++) free(sy[k].s);
    free(sy);
    return nout;
}

/* 判断一个 unicode 码点类别（用于预切分） */
static int cp_is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) ||   /* 一-龥 */
           (c >= 0x3040 && c <= 0x309F) ||   /* ぀-ゟ 平假名 */
           (c >= 0x30A0 && c <= 0x30FF);     /* ゠-ヿ 片假名 */
}
static int cp_is_space(uint32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* 对一段纯文本做"字节->unicode 串 + 预切分 + BPE"
 * text 是原始 UTF-8 文本，n 是字节数 */
static int bpe_encode_range(tokenizer *t, const char *text, int n, int *out, int cap) {
    const unsigned char *s = (const unsigned char *)text;
    /* 字节 -> unicode 串 */
    char *u = (char *)malloc((size_t)n * 5 + 32);
    size_t un = 0;
    for (int i = 0; i < n; i++) {
        const char *m = t->byte2str[s[i]];
        size_t ml = strlen(m);
        memcpy(u + un, m, ml); un += ml;
    }
    u[un] = '\0';

    int nout = 0;
    int i = 0;
    while (i < (int)un) {
        int start = i, tmp = i; uint32_t cp;
        utf8_next((const unsigned char *)u, un, &tmp, &cp);
        int kind;
        if (cp_is_cjk(cp)) kind = 1;
        else if (cp_is_space(cp)) kind = 2;
        else if (cp >= '0' && cp <= '9') kind = 3;
        else kind = 4;

        int e = tmp;
        int cnt = 1;
        while (e < (int)un) {
            int t2 = e; uint32_t c2;
            utf8_next((const unsigned char *)u, un, &t2, &c2);
            int k2;
            if (cp_is_cjk(c2)) k2 = 1;
            else if (cp_is_space(c2)) k2 = 2;
            else if (c2 >= '0' && c2 <= '9') k2 = 3;
            else k2 = 4;
            if (k2 != kind) break;
            if (kind == 3 && cnt >= 3) break;
            e = t2; cnt++;
        }
        nout += bpe_piece(t, u + start, e - start, out + nout, cap - nout);
        i = e;
    }
    free(u);
    return nout;
}

int tok_encode(tokenizer *t, const char *text, int **ids_out) {
    size_t len = strlen(text);
    const unsigned char *s = (const unsigned char *)text;

    int cap0 = (int)len * 2 + 64;
    int *out = (int *)malloc(sizeof(int) * (size_t)cap0);
    int nout = 0;

    /* ===== 第一步：按特殊 token 切分（对应 llama.cpp tokenizer_st_partition）=====
     * 必须在普通 BPE 之前做，否则 <｜hy_User｜> 会被拆成 5 个普通 token，
     * 模型收不到对话结构标记，会直接输出 eos。 */
    size_t i = 0;
    size_t seg_start = 0;

    /* 收集本模型需要识别的特殊 token：所有 token_type==3 或 4 的 */
    while (i < len) {
        /* 快速筛选：特殊 token 都以 '<' 或 '｜' 开头，或用 <0x 等格式。
         * 这里直接线性扫描所有 type>=3 的 token，词表 818 个，可接受。 */
        int matched_id = -1;
        size_t matched_len = 0;
        for (int v = 0; v < t->n_vocab; v++) {
            if (t->ttype[v] != 3 && t->ttype[v] != 4) continue;
            const char *tk = t->token[v];
            if (!tk) continue;
            size_t tl = strlen(tk);
            if (tl == 0 || i + tl > len) continue;
            if (memcmp(text + i, tk, tl) == 0) {
                if (tl > matched_len) { matched_len = tl; matched_id = v; }
            }
        }
        if (matched_id >= 0) {
            /* 先把前面未处理的原文本做 BPE */
            if (i > seg_start) {
                nout += bpe_encode_range(t, text + seg_start, (int)(i - seg_start), out + nout, cap0 - nout);
                if (nout + 64 >= cap0) { cap0 *= 2; out = (int *)realloc(out, sizeof(int) * (size_t)cap0); }
            }
            out[nout++] = matched_id;
            if (nout + 64 >= cap0) { cap0 *= 2; out = (int *)realloc(out, sizeof(int) * (size_t)cap0); }
            i += matched_len;
            seg_start = i;
        } else {
            i++;
        }
    }
    /* 尾部剩余文本 */
    if (seg_start < len) {
        nout += bpe_encode_range(t, text + seg_start, (int)(len - seg_start), out + nout, cap0 - nout);
    }

    *ids_out = out;
    return nout;
}

int tok_decode_token(tokenizer *t, int id, char *out, int outcap) {
    if (id < 0 || id >= t->n_vocab || !t->token[id]) return 0;
    if (t->ttype[id] == 3 || t->ttype[id] == 4) return 0;   /* 特殊 token 跳过 */
    const char *s = t->token[id];
    int len = (int)strlen(s), i = 0, o = 0;
    while (i < len && o < outcap - 4) {
        uint32_t cp; utf8_next((const unsigned char *)s, len, &i, &cp);
        int b = -1;
        for (int bb = 0; bb < 256; bb++) if (t->byte2cp[bb] == cp) { b = bb; break; }
        if (b >= 0) out[o++] = (char)b;
        else o += cp_to_utf8(cp, out + o);
    }
    return o;
}

int tok_decode(tokenizer *t, const int *ids, int n, char *out, int outcap) {
    int o = 0;
    for (int i = 0; i < n && o < outcap - 8; i++)
        o += tok_decode_token(t, ids[i], out + o, outcap - o);
    if (o < outcap) out[o] = '\0';
    return o;
}
