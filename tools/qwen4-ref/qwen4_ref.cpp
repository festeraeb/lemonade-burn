// Reference harness around llama.cpp b12973 (libllama), used ONLY to produce reference tokens/logits/taps for the
// lb-qwen4 checks. It is not part of the engine.
//   qwen4_ref tokenize <model> <in1> <out1> [<in2> <out2> ...]
//   qwen4_ref mtp      <model> <tokens.u32> <out.f32> [ubatch=32]   MTP (nextn) block logits for every position k: token k paired with the target's
//                      h_nextn row of position k-1 (zeros for k = 0), as common/speculative.cpp does; f32 [n_tokens][n_vocab]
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
    bool want = strncmp(n, "l_last", 6) == 0 || strncmp(n, "hc_mixed", 8) == 0 || strncmp(n, "hc_inject", 9) == 0 ||
                strncmp(n, "ffn_out", 7) == 0 || strncmp(n, "linear_attn_out", 15) == 0 || strncmp(n, "attn_output", 11) == 0 ||
                strncmp(n, "result_norm", 11) == 0 || strncmp(n, "ple_gate", 8) == 0 || strncmp(n, "ple_conv_out", 12) == 0 ||
                strncmp(n, "ple_embd", 8) == 0 || strncmp(n, "ffn_moe_out", 11) == 0 || strncmp(n, "hc_gate", 7) == 0 ||
                strncmp(n, "ffn_shexp_gated", 15) == 0 || strncmp(n, "hc_combine", 10) == 0 || strncmp(n, "ffn_moe_topk", 12) == 0 || strncmp(n, "ffn_moe_weights_norm", 20) == 0 || strncmp(n, "ffn_moe_weights", 15) == 0 || strncmp(n, "model.input_embed", 17) == 0;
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
    mp.load_mtp = (mode == "mtp");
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
    } else if (mode == "mtp") {
        std::vector<llama_token> toks;
        { FILE * f = fopen(argv[3], "rb"); uint32_t v; while (fread(&v, 4, 1, f) == 1) toks.push_back((llama_token) v); fclose(f); }
        int ub = argc > 5 ? atoi(argv[5]) : 32;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = toks.size() + 64; cp.n_batch = ub; cp.n_ubatch = ub;
        cp.n_threads = 24; cp.n_threads_batch = 24;
        cp.offload_kqv = false; cp.op_offload = false;
        llama_context * tgt = llama_init_from_model(model, cp);
        if (!tgt) { fprintf(stderr, "tgt ctx failed\n"); return 4; }
        llama_set_embeddings_nextn(tgt, true, false);
        llama_context_params cm = cp;
        cm.ctx_type = LLAMA_CONTEXT_TYPE_MTP; cm.ctx_other = tgt;
        llama_context * mtp = llama_init_from_model(model, cm);
        if (!mtp) { fprintf(stderr, "mtp ctx failed\n"); return 4; }
        const int nh = llama_model_n_embd_out(model);
        fprintf(stderr, "n_embd_out %d\n", nh);
        FILE * out = fopen(argv[4], "wb");
        std::vector<float> pending(nh, 0.0f);
        for (size_t s0 = 0; s0 < toks.size(); s0 += ub) {
            int n = (int) std::min<size_t>(ub, toks.size() - s0);
            llama_batch b = llama_batch_init(n, 0, 1);
            b.n_tokens = n;
            for (int i = 0; i < n; ++i) { b.token[i] = toks[s0+i]; b.pos[i] = (llama_pos)(s0+i); b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            if (llama_decode(tgt, b) != 0) { fprintf(stderr, "tgt decode failed\n"); return 5; }
            const float * h = llama_get_embeddings_nextn(tgt);
            if (!h) { fprintf(stderr, "no nextn embeddings\n"); return 6; }
            std::vector<float> hcopy(h, h + (size_t) n * nh);
            llama_batch_ext * be = llama_batch_ext_init(mtp);
            for (int i = 0; i < n; ++i) {
                int32_t idx = llama_batch_ext_add_token(be, 0, toks[s0+i]);
                llama_pos ps = (llama_pos)(s0+i);
                llama_batch_ext_set_pos(be, idx, &ps);
                const float * row = i == 0 ? pending.data() : hcopy.data() + (size_t)(i-1) * nh;
                llama_batch_ext_set_embd_state(be, idx, { row, 1, (size_t) nh });
                llama_batch_ext_set_output_logits(be, idx, true);
            }
            if (llama_process(mtp, LLAMA_PROCESS_TYPE_DECODE, be) != 0) { fprintf(stderr, "mtp process failed\n"); return 7; }
            for (int i = 0; i < n; ++i) fwrite(llama_get_logits_ith(mtp, i), 4, n_vocab, out);
            std::memcpy(pending.data(), hcopy.data() + (size_t)(n-1) * nh, nh * sizeof(float));
            llama_batch_ext_free(be);
            llama_batch_free(b);
            fprintf(stderr, "\r%zu/%zu", s0+n, toks.size());
        }
        fclose(out);
        fprintf(stderr, "\n");
        llama_free(mtp); llama_free(tgt);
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
