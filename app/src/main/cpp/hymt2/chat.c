/* chat.c — prompt 构造 */
#include "chat.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

char *chat_build_translate(const char *src_text, const char *target_lang) {
    /* 官方推荐的默认翻译指令（与 README 一致，中文 prompt 用中文语言名） */
    const char *tpl =
        "<｜hy_begin▁of▁sentence｜>"
        "<｜hy_User｜>"
        "将以下文本翻译为%s，注意只需要输出翻译后的结果，不要额外解释：\n\n%s"
        "<｜hy_Assistant｜>";

    size_t need = strlen(tpl) + strlen(target_lang) + strlen(src_text) + 16;
    char *out = (char *)malloc(need);
    if (!out) return NULL;
    snprintf(out, need, tpl, target_lang, src_text);
    return out;
}

int chat_is_stop(int id, int eos, int eot, int endofs) {
    return (id == eos) || (id == eot) || (id == endofs);
}
