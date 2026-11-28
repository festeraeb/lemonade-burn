// eval-callback variant for Inkling reference dumps (adapted from the deepseek41 dump tool).
//
// Env:
//   REF_DUMP_DIR       output directory (must exist). Unset -> nothing is dumped.
//   REF_DUMP_KEEP      comma list of base names (tensor name minus the trailing "-<layer slot>").
//   REF_DUMP_ALL=1     keep every named tensor (overrides REF_DUMP_KEEP).
//   REF_DUMP_MAXELEMS  skip tensors larger than this many elements (default 268435456).
//
// Output per tensor name, e.g. ffn_moe_topk-3: <REF_DUMP_DIR>/<name>.bin (float tensors, converted to f32) or
// <name>.i32 (I32 tensors), raw little-endian, plus <name>.meta (one JSON line per appended chunk:
// {"dtype","ne":[4]}). Strided views are packed row by row. A name seen again (later ubatch or decode
// call) is appended to; the first sighting truncates. Views/reshapes (names containing " (") are not dumped.
// Every WANTED tensor that cannot be dumped is reported on stderr as "evalcb: SKIPPED wanted tensor <name>: <why>".
// Layout is ggml memory order (ne0 fastest).
// REF_PROMPT_FILE: if set, that file is read verbatim (no escape processing) and tokenised with
// add_special=false, parse_special=true (identical to ref_logits tokf); -p/-f are ignored.
#include "arg.h"
#include "common.h"
#include "debug.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct dump_cfg {
    std::string dir;
    bool all = false;
    std::set<std::string> keep;
    size_t max_elems = (size_t) 1 << 28;
    std::set<std::string> seen;
    size_t n_dumped = 0, n_skipped = 0;
};

static dump_cfg g_cfg;

static void cfg_init() {
    const char * d = getenv("REF_DUMP_DIR");
    if (d) g_cfg.dir = d;
    const char * a = getenv("REF_DUMP_ALL");
    g_cfg.all = a && a[0] == '1';
    const char * k = getenv("REF_DUMP_KEEP");
    if (k) {
        std::string s = k, cur;
        for (char c : s + ",") {
            if (c == ',') { if (!cur.empty()) g_cfg.keep.insert(cur); cur.clear(); }
            else if (c != ' ' && c != '\n' && c != '\r') cur += c;
        }
    }
    const char * m = getenv("REF_DUMP_MAXELEMS");
    if (m) g_cfg.max_elems = (size_t) strtoull(m, nullptr, 10);
}

static bool my_cb(struct ggml_tensor * t, bool ask, void * ud) {
    (void) ud;
    if (g_cfg.dir.empty()) return true;
    if (t->name[0] == 0 || strstr(t->name, " (")) return ask ? false : true;

    // base = name with a trailing "-<digits>" removed
    char base[128];
    snprintf(base, sizeof base, "%s", t->name);
    char * dash = strrchr(base, '-');
    if (dash && dash[1] >= '0' && dash[1] <= '9') *dash = 0;

    const bool want = g_cfg.all || g_cfg.keep.count(base);
    if (ask) return want;
    if (!want) return true;
#define SKIP(why) do { g_cfg.n_skipped++; fprintf(stderr, "evalcb: SKIPPED wanted tensor %s: %s\n", t->name, why); } while (0)

    const size_t n = (size_t) ggml_nelements(t);
    if (n > g_cfg.max_elems) { SKIP("more than REF_DUMP_MAXELEMS elements"); return true; }
    const bool is_i32 = t->type == GGML_TYPE_I32;
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    const bool is_float = t->type == GGML_TYPE_F32 || (tr && tr->to_float);
    if (!is_i32 && !is_float) { SKIP("dtype is neither float nor i32"); return true; }
    if (t->nb[0] != ggml_type_size(t->type)) { SKIP("elements along dim 0 are not packed"); return true; }

    // Gather rows (strided views such as ffn_moe_topk are packed here), then convert to f32 if needed.
    const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
    const size_t rows = n / (size_t) t->ne[0];
    std::vector<char> packed(row_bytes * rows);
    {
        size_t r = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1, ++r) {
                    const size_t off = (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] + (size_t) i1 * t->nb[1];
                    ggml_backend_tensor_get(t, packed.data() + r * row_bytes, off, row_bytes);
                }
            }
        }
    }

    std::vector<float> f32;
    const void * out = packed.data();
    size_t out_bytes = packed.size();
    if (!is_i32 && t->type != GGML_TYPE_F32) {
        f32.resize(n);
        const size_t row = (size_t) t->ne[0];
        for (size_t r = 0; r < rows; ++r) {
            tr->to_float(packed.data() + r * row_bytes, f32.data() + r * row, (int64_t) row);
        }
        out = f32.data();
        out_bytes = n * sizeof(float);
    }

    std::string name = t->name;
    for (char & c : name) if (c == '/' || c == ' ') c = '_';
    const std::string path = g_cfg.dir + "/" + name + (is_i32 ? ".i32" : ".bin");
    const bool first = g_cfg.seen.insert(name).second;
    FILE * f = fopen(path.c_str(), first ? "wb" : "ab");
    if (!f) { SKIP("cannot open output file"); return true; }
    fwrite(out, 1, out_bytes, f);
    fclose(f);
    // sidecar: one JSON line per appended chunk, in order
    FILE * m = fopen((g_cfg.dir + "/" + name + ".meta").c_str(), first ? "wb" : "ab");
    if (m) {
        fprintf(m, "{\"dtype\":\"%s\",\"ne\":[%lld,%lld,%lld,%lld]}\n", is_i32 ? "i32" : "f32",
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        fclose(m);
    }
    g_cfg.n_dumped++;
    return true;
}

static bool run(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    (void) vocab;
    std::string prompt = params.prompt;
    if (const char * pf = getenv("REF_PROMPT_FILE")) {
        FILE * f = fopen(pf, "rb");
        if (!f) { LOG_ERR("%s : cannot open REF_PROMPT_FILE %s\n", __func__, pf); return false; }
        prompt.clear();
        char buf[65536]; size_t k;
        while ((k = fread(buf, 1, sizeof buf, f)) > 0) prompt.append(buf, k);
        fclose(f);
    }
    // add_special=false, parse_special=true: same as ref_logits tokf (no BOS)
    std::vector<llama_token> tokens = common_tokenize(ctx, prompt, false, true);

    if (tokens.empty()) {
        LOG_ERR("%s : there are not input tokens to process - (try to provide a prompt with '-p')\n", __func__);
        return false;
    }

    LOG_INF("number of input tokens = %zu\n", tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        LOG_INF("  %d\n", tokens[i]);
    }

    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s : failed to eval\n", __func__);
        return false;
    }

    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_debug_cb_user_data cb_data;
    common_params params;

    common_init();
    cfg_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    params.cb_eval = my_cb;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s : failed to init\n", __func__);
        return 1;
    }

    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
        LOG_INF("\n");
    }

    bool OK = run(ctx, params);
    if (!OK) {
        return 1;
    }

    LOG("\n");
    llama_perf_context_print(ctx);
    fprintf(stderr, "evalcb: wrote %zu tensor dumps (%zu distinct names), skipped %zu wanted tensors\n",
            g_cfg.n_dumped, g_cfg.seen.size(), g_cfg.n_skipped);

    llama_backend_free();
    return 0;
}
