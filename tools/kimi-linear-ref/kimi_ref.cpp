// Reference harness around llama.cpp b12973 (libllama), used ONLY to produce reference tokens/logits/taps for the
// lb-kimi-linear checks (adapted from tools/qwen4-ref). It is not part of the engine.
//   kimi_ref tokenize <model> <in1> <out1> [...]
//   kimi_ref logits   <model> <tokens.u32> <out.f32> [ubatch=32] [tapdir] [tappos...]   CPU backend, one sequence from 0, f32 [n][vocab]
//   taps (named like the graph's cb()): l_out-<il>, kda_out, mla_out, ffn_inp, ffn_moe_out, ffn_shexp, result_norm
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <set>
#include <map>
#include <fstream>
#include <sstream>

static std::string g_tapdir;
static std::set<int> g_tappos;
static int g_chunk_start = 0;

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (g_tapdir.empty()) return false;
    const char * n = t->name;
    // keep layer-level tensors only
    bool want = strncmp(n, "l_out", 5) == 0 || strncmp(n, "kda_out", 7) == 0 || strncmp(n, "mla_out", 7) == 0 || strncmp(n, "ffn_inp", 7) == 0 ||
                strncmp(n, "ffn_moe_out", 11) == 0 || strncmp(n, "ffn_shexp", 9) == 0 || strncmp(n, "result_norm", 11) == 0 || strncmp(n, "model.embed_tokens", 18) == 0 ||
                strncmp(n, "ffn_moe_topk", 12) == 0 || strncmp(n, "ffn_moe_weights", 15) == 0 || strncmp(n, "kda_normed", 10) == 0 || strncmp(n, "attn_norm", 9) == 0;
    if (!want) return false;
    if (ask) return true;
    // a name can repeat within a layer (hc_combine: after the mixer, then after the MoE): number the repeats in graph order
    static std::map<std::string,int> occ; static int occ_chunk = -1;
    if (occ_chunk != g_chunk_start) { occ.clear(); occ_chunk = g_chunk_start; }
    int k = occ[n]++;
    std::string nm = n; if (k > 0) nm += "#" + std::to_string(k);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return true;
    // layout: ne[0] fast; tokens on the last dim used (ne[1] or ne[2]); we dump per-token slices
    int64_t n_tok = 0; int64_t per = 0;
    if (t->ne[3] == 1 && t->ne[2] > 1 && t->ne[1] > 0) { n_tok = t->ne[2]; per = t->ne[0]*t->ne[1]; }
    else if (t->ne[2] == 1 && t->ne[3] == 1) { n_tok = t->ne[1]; per = t->ne[0]; }
    else if (t->ne[1] == 1 && t->ne[2] == 1) { n_tok = 1; per = t->ne[0]; }
    else { n_tok = t->ne[2]; per = t->ne[0]*t->ne[1]; }
    // read the raw bytes (a view may be strided: nbytes covers the strides) and repack to contiguous floats
    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> buf(ggml_nelements(t));
    {
        size_t o = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const char * p = raw.data() + i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0];
            if (t->type == GGML_TYPE_I32) { int32_t v; memcpy(&v, p, 4); buf[o++] = (float) v; }
            else { float v; memcpy(&v, p, 4); buf[o++] = v; }
        }
    }
    for (int64_t i = 0; i < n_tok; ++i) {
        int pos = g_chunk_start + (int) i;
        if (!g_tappos.count(pos)) continue;
        std::string fn = g_tapdir + "/" + nm + ".p" + std::to_string(pos) + ".f32";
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
    } else if (mode == "gen") {
        // kimi_ref gen <model> <prompt.u32> <out.u32> <n_new>: greedy decode, out = prompt + generated ids
        std::vector<llama_token> toks;
        { FILE * f = fopen(argv[3], "rb"); uint32_t v; while (fread(&v, 4, 1, f) == 1) toks.push_back((llama_token) v); fclose(f); }
        int nnew = atoi(argv[5]);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = toks.size() + nnew + 64; cp.n_batch = 32; cp.n_ubatch = 32;
        cp.n_threads = 24; cp.n_threads_batch = 24; cp.offload_kqv = false; cp.op_offload = false;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "ctx failed\n"); return 4; }
        std::vector<llama_token> seq = toks;
        size_t done = 0;
        for (int step = 0; step <= nnew; ++step) {
            size_t n_in = seq.size() - done;
            for (size_t s = 0; s < n_in; s += 32) {
                int n = (int) std::min<size_t>(32, n_in - s);
                llama_batch b = llama_batch_init(n, 0, 1); b.n_tokens = n;
                for (int i = 0; i < n; ++i) { b.token[i] = seq[done+s+i]; b.pos[i] = (llama_pos)(done+s+i); b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = (i == n-1); }
                if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 5; }
                llama_batch_free(b);
            }
            done = seq.size();
            if (step == nnew) break;
            const float * lg = llama_get_logits_ith(ctx, -1);
            int best = 0; for (int v = 1; v < n_vocab; ++v) if (lg[v] > lg[best]) best = v;
            seq.push_back(best);
        }
        FILE * f = fopen(argv[4], "wb"); fwrite(seq.data(), 4, seq.size(), f); fclose(f);
        llama_free(ctx);
    } else {
        std::vector<llama_token> toks;
        { FILE * f = fopen(argv[3], "rb"); uint32_t v; while (fread(&v, 4, 1, f) == 1) toks.push_back((llama_token) v); fclose(f); }
        int ub = argc > 5 ? atoi(argv[5]) : 32;
        if (argc > 6) { g_tapdir = argv[6]; for (int i = 7; i < argc; ++i) g_tappos.insert(atoi(argv[i])); }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = toks.size() + 64;
        cp.n_batch = ub; cp.n_ubatch = ub;
        cp.n_threads = 24; cp.n_threads_batch = 24; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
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
