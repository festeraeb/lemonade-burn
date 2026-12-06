// Reference harness around llama.cpp b12973 (libllama), used ONLY to produce reference tokens/logits/taps for the
// lb-qwen4 checks. It is not part of the engine.
//   qwen4_ref tokenize <model> <in1> <out1> [<in2> <out2> ...]
//   qwen4_ref logits   <model> <tokens.u32> <out.f32> [ubatch=32] [tapdir] [tappos...]
// logits: decodes the whole token list as ONE sequence from position 0 (teacher forcing), writes logits for every
// position as f32 [n_tokens][n_vocab]. If tapdir is given, tensors named l_last-<il>, result_norm, hc_mixed-<il>,
// ffn_out-<il> etc. are written as f32 files <tapdir>/<name>.f32 for the tokens listed in tappos (absolute positions).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <set>
#include <fstream>
#include <sstream>

static std::string g_tapdir;
static std::set<int> g_tappos;
static int g_chunk_start = 0;

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (g_tapdir.empty()) return false;
    const char * n = t->name;
    // keep layer-level tensors only
    bool want = strncmp(n, "l_last", 6) == 0 || strncmp(n, "hc_mixed", 8) == 0 || strncmp(n, "hc_inject", 9) == 0 ||
                strncmp(n, "ffn_out", 7) == 0 || strncmp(n, "linear_attn_out", 15) == 0 || strncmp(n, "attn_output", 11) == 0 ||
                strncmp(n, "result_norm", 11) == 0 || strncmp(n, "ple_gate", 8) == 0 || strncmp(n, "ple_conv_out", 12) == 0 ||
                strncmp(n, "ple_embd", 8) == 0 || strncmp(n, "ffn_moe_out", 11) == 0 || strncmp(n, "hc_gate", 7) == 0 ||
                strncmp(n, "ffn_shexp_gated", 15) == 0 || strncmp(n, "model.input_embed", 17) == 0;
    if (!want) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32) return true;
    // layout: ne[0] fast; tokens on the last dim used (ne[1] or ne[2]); we dump per-token slices
    int64_t n_tok = 0; int64_t per = 0;
    if (t->ne[3] == 1 && t->ne[2] > 1 && t->ne[1] > 0) { n_tok = t->ne[2]; per = t->ne[0]*t->ne[1]; }
    else if (t->ne[2] == 1 && t->ne[3] == 1) { n_tok = t->ne[1]; per = t->ne[0]; }
    else if (t->ne[1] == 1 && t->ne[2] == 1) { n_tok = 1; per = t->ne[0]; }
    else { n_tok = t->ne[2]; per = t->ne[0]*t->ne[1]; }
    std::vector<float> buf(ggml_nelements(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    for (int64_t i = 0; i < n_tok; ++i) {
        int pos = g_chunk_start + (int) i;
        if (!g_tappos.count(pos)) continue;
        std::string fn = g_tapdir + "/" + n + ".p" + std::to_string(pos) + ".f32";
        FILE * f = fopen(fn.c_str(), "wb");
        fwrite(buf.data() + i*per, sizeof(float), per, f);
        fclose(f);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage\n"); return 1; }
    std::string mode = argv[1];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (mode == "tokenize") {
        // qwen4_ref tokenize <model> <in1> <out1> [<in2> <out2> ...]
        for (int a = 3; a + 1 < argc; a += 2) {
            std::ifstream in(argv[a], std::ios::binary); std::stringstream ss; ss << in.rdbuf(); std::string text = ss.str();
            std::vector<llama_token> toks(text.size() + 16);
            int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), false, true);
            if (n < 0) { fprintf(stderr, "tokenize fail %d\n", n); return 3; }
            FILE * f = fopen(argv[a+1], "wb"); fwrite(toks.data(), 4, n, f); fclose(f);
            printf("%s: %d tokens\n", argv[a], n);
        }
    } else {
        std::vector<llama_token> toks;
        { FILE * f = fopen(argv[3], "rb"); uint32_t v; while (fread(&v, 4, 1, f) == 1) toks.push_back((llama_token) v); fclose(f); }
        int ub = argc > 5 ? atoi(argv[5]) : 32;
        if (argc > 6) { g_tapdir = argv[6]; for (int i = 7; i < argc; ++i) g_tappos.insert(atoi(argv[i])); }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = toks.size() + 64;
        cp.n_batch = ub; cp.n_ubatch = ub;
        cp.n_threads = 24; cp.n_threads_batch = 24;
        cp.offload_kqv = false; cp.op_offload = false;
        cp.cb_eval = cb_eval;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "ctx failed\n"); return 4; }
        FILE * out = fopen(argv[4], "wb");
        for (size_t s = 0; s < toks.size(); s += ub) {
            int n = (int) std::min<size_t>(ub, toks.size() - s);
            g_chunk_start = (int) s;
            llama_batch b = llama_batch_init(n, 0, 1);
            b.n_tokens = n;
            for (int i = 0; i < n; ++i) { b.token[i] = toks[s+i]; b.pos[i] = (llama_pos)(s+i); b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            int r = llama_decode(ctx, b);
            if (r != 0) { fprintf(stderr, "decode failed %d\n", r); return 5; }
            for (int i = 0; i < n; ++i) fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, out);
            llama_batch_free(b);
            fprintf(stderr, "\r%zu/%zu", s+n, toks.size());
        }
        fclose(out);
        fprintf(stderr, "\n");
        llama_free(ctx);
    }
    llama_model_free(model);
    return 0;
}
