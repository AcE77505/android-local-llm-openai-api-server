/* chat.h — 按 GGUF 内嵌 chat template 构造 prompt
 *
 * 模板（hunyuan-dense，从 GGUF 读出）:
 *   <｜hy_begin▁of▁sentence｜>
 *   <｜hy_User｜>{content}
 *   <｜hy_Assistant｜>{content}<｜hy_place▁holder▁no▁2｜>     (assistant 历史)
 *   ...
 *   <｜hy_Assistant｜>                                    (add_generation_prompt)
 *
 * 翻译任务不需要 system，直接单轮 user 即可。
 */
#ifndef CHAT_H
#define CHAT_H

#include "tok.h"

/* 构造单轮翻译 prompt，返回 malloc 的字符串 */
char *chat_build_translate(const char *src_text, const char *target_lang);

/* 生成终止判定：遇到 eos(120020) 或 <hy_end_of_sentence>(120001) 或 <hy_EOT>(120008) */
int chat_is_stop(int id, int eos, int eot, int endofs);

#endif
