// eval-callback variant for Inkling reference dumps (adapted from the deepseek41 dump tool).
//
// Env:
//   REF_DUMP_DIR       output directory (must exist). Unset -> nothing is dumped.
//   REF_DUMP_KEEP      comma list of base names (tensor name minus the trailing "-<layer slot>").
//   REF_DUMP_ALL=1     keep every named tensor (overrides REF_DUMP_KEEP).
//   REF_DUMP_MAXELEMS  skip tensors larger than this many elements (default 268435456).
//
// Output: <REF_DUMP_DIR>/<tensor name>.bin, e.g. ffn_moe_topk-3.bin, raw little-endian.
//   float tensors (f32/f16/bf16/quantized) are converted to f32; I32 tensors are written as raw i32;
//   everything else is skipped. A name seen again (later ubatch or later decode call) is appended to;
//   the first sighting in a process truncates. Views/reshapes (names containing " (") and
//   non-contiguous tensors are skipped. Layout is ggml memory order (ne0 fastest).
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
    size_t n_dumped = 0, n_skipped_noncontig = 0;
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

    const size_t n = (size_t) ggml_nelements(t);
    if (n > g_cfg.max_elems) return true;
    const bool is_i32 = t->type == GGML_TYPE_I32;
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    const bool is_float = t->type == GGML_TYPE_F32 || (tr && tr->to_float);
    if (!is_i32 && !is_float) return true;
    if (!ggml_is_contiguous(t)) { g_cfg.n_skipped_noncontig++; return true; }

    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());

    std::vector<float> f32;
    const void * out = raw.data();
    size_t out_bytes = raw.size();
    if (!is_i32 && t->type != GGML_TYPE_F32) {
        f32.resize(n);
        const size_t row = (size_t) t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
        const size_t rows = n / row;
        for (size_t r = 0; r < rows; ++r) {
            tr->to_float(raw.data() + r * row_bytes, f32.data() + r * row, (int64_t) row);
        }
        out = f32.data();
        out_bytes = n * sizeof(float);
    }

    std::string name = t->name;
    for (char & c : name) if (c == '/' || c == ' ') c = '_';
    std::string path = g_cfg.dir + "/" + name + ".bin";
    const bool first = g_cfg.seen.insert(name).second;
    FILE * f = fopen(path.c_str(), first ? "wb" : "ab");
    if (f) {
        fwrite(out, 1, out_bytes, f);
        fclose(f);
        g_cfg.n_dumped++;
    } else {
        fprintf(stderr, "evalcb: cannot open %s\n", path.c_str());
    }
    return true;
}

static bool run(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const bool add_bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, add_bos, true);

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
    fprintf(stderr, "evalcb: wrote %zu tensor dumps (%zu distinct names), skipped %zu non-contiguous\n",
            g_cfg.n_dumped, g_cfg.seen.size(), g_cfg.n_skipped_noncontig);

    llama_backend_free();
    return 0;
}
