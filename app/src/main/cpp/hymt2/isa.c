/* isa.c — ARM ISA 特性运行时探测 */
#include "isa.h"
#include <stdio.h>
#include <string.h>

static isa_caps g_caps;
static int g_ready = 0;

/* 在 Features 行里查找以空格分隔的特性名 */
static int has_feature(const char *line, const char *name) {
    const char *p = line;
    size_t nl = strlen(name);
    while ((p = strstr(p, name)) != NULL) {
        /* 前后必须是空白或行首/行尾，避免 asimd 匹配到 asimddp */
        int ok_before = (p == line) || (p[-1] == ' ' || p[-1] == '\t' || p[-1] == ':');
        char after = p[nl];
        int ok_after = (after == '\0' || after == ' ' || after == '\n' || after == '\t');
        if (ok_before && ok_after) return 1;
        p += nl;
    }
    return 0;
}

const isa_caps *isa_get(void) {
    if (g_ready) return &g_caps;
    memset(&g_caps, 0, sizeof(g_caps));

    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[4096];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "Features", 8) == 0 || strncmp(line, "flags", 5) == 0) {
                g_caps.neon    = has_feature(line, "asimd");
                g_caps.dotprod = has_feature(line, "asimddp");
                g_caps.i8mm    = has_feature(line, "i8mm");
                g_caps.bf16    = has_feature(line, "bf16");
                g_caps.sve     = has_feature(line, "sve");
                g_caps.sve2    = has_feature(line, "sve2");
                break;
            }
        }
        fclose(f);
    }
    g_ready = 1;
    return &g_caps;
}

void isa_dump(const isa_caps *c) {
    if (!c) return;
    fprintf(stderr, "[isa] neon=%d dotprod=%d i8mm=%d bf16=%d sve=%d sve2=%d\n",
            c->neon, c->dotprod, c->i8mm, c->bf16, c->sve, c->sve2);
}
