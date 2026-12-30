// Reference values for lb-vision and lb-qwen4: what llama.cpp makes of a picture, and the logits of a prompt around it.
// mm-dump MMPROJ PICTURE OUT [MODEL PROMPT N_GEN]     PROMPT holds the media marker; MM_NO_FA=1: no flash attention in the tower
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
extern "C" const float * mm_dump_pixels(const mtmd_input_chunk * c, int * nx, int * ny);
static void put(const std::string & f, const void * p, size_t n) { FILE * h = fopen(f.c_str(), "wb"); fwrite(p, 1, n, h); fclose(h); }
static int best(const float * l, int n) { int b = 0; for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }
static bool ev(ggml_tensor * t, bool ask, void * ud) {
    const std::string n = t->name;
    const bool want = n == "inp_pos_emb" || n == "patch_bias" || n.rfind("layer_out-", 0) == 0 || n == "ln1-0" || n == "Qcur_rope-0" || n == "Qcur-0" || n == "attn_out-0" || n == "ffn_inp_normed-0" || n == "ffn_out-0" || n == "norm_b-27";
    if (ask || !want) return want;
    std::vector<char> b(ggml_nbytes(t));
    if (!ggml_is_contiguous(t)) { fprintf(stderr, "%s is not contiguous\n", t->name); return true; }
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    put(std::string((const char *) ud) + "." + n, b.data(), b.size());
    printf("%s [%d,%d,%d] type %d\n", t->name, (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], (int) t->type);
    return true;
}
// the language model: values of every cell, appended pass by pass (OUT.lm.<name>, f32)
static bool ev_lm(ggml_tensor * t, bool ask, void * ud) {
    const std::string n = t->name;
    bool want = n == "model.input_embed" || n == "ple_embd";
    for (const char * p : {"attn_output-", "linear_attn_out-", "ffn_out-", "l_last-", "ffn_moe_topk-"}) want = want || n.rfind(p, 0) == 0;
    if (ask || !want) return want;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return true;
    const std::string f = std::string((const char *) ud) + ".lm." + n;
    static std::vector<std::string> seen;
    bool first = true; for (auto & s : seen) first = first && s != f;
    if (first) seen.push_back(f);
    FILE * h = fopen(f.c_str(), first ? "wb" : "ab");
    std::vector<char> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    for (int64_t k = 0; k < t->ne[3]; k++) for (int64_t j = 0; j < t->ne[2]; j++) for (int64_t i = 0; i < t->ne[1]; i++) fwrite(b.data() + k * t->nb[3] + j * t->nb[2] + i * t->nb[1], 4, t->ne[0], h);
    fclose(h);
    if (first) printf("%s [%d,%d,%d,%d]\n", t->name, (int) t->ne[0], (int) t->ne[1], (int) t->ne[2], (int) t->ne[3]);
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    const std::string out = argv[3];
    const int nt = getenv("MM_THREADS") ? atoi(getenv("MM_THREADS")) : 10;
    ggml_backend_load_all();
    llama_model * model = nullptr;
    if (argc > 4) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0; mp.use_extra_bufts = false;
        // MM_TOPK: a smaller cell budget of the sparse attention, so that a short prompt reaches it (LB_Q4_QSA_TOPK on our side)
        static llama_model_kv_override ov[2] = {};
        if (getenv("MM_TOPK")) {
            ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT; ov[0].val_i64 = atoi(getenv("MM_TOPK")); strcpy(ov[0].key, "qwen4exp.attention.indexer.top_k");
            mp.kv_overrides = ov;
        }
        model = llama_model_load_from_file(argv[4], mp);
        if (!model) return 3;
    }
    auto cp = mtmd_context_params_default();
    cp.use_gpu = false; cp.n_threads = nt; cp.warmup = false; cp.print_timings = false;
    cp.flash_attn_type = getenv("MM_NO_FA") ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (getenv("MM_STEPS")) { cp.cb_eval = ev; cp.cb_eval_user_data = (void *) argv[3]; }
    mtmd_context * ctx = mtmd_init_from_file(argv[1], model, cp);
    if (!ctx) return 4;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    std::string prompt = argc > 5 ? argv[5] : mtmd_default_marker();
    mtmd_input_text t{}; t.text = prompt.c_str(); t.text_len = prompt.size(); t.add_special = false; t.parse_special = true;
    std::vector<const mtmd_bitmap *> bm;
    if (strcmp(argv[2], "-")) {
        auto w = mtmd_helper_bitmap_init_from_file(ctx, argv[2], false, mtmd_helper_init_opt{});
        if (!w.bitmap) return 5;
        bm.push_back(w.bitmap);
        put(out + ".rgb", mtmd_bitmap_get_data(w.bitmap), mtmd_bitmap_get_n_bytes(w.bitmap));
        printf("picture %u x %u\n", mtmd_bitmap_get_nx(w.bitmap), mtmd_bitmap_get_ny(w.bitmap));
    }
    if (mtmd_tokenize(ctx, chunks, &t, bm.data(), bm.size())) return 6;
    llama_context * lctx = nullptr;
    if (model) {
        auto c = llama_context_default_params();
        c.n_ctx = getenv("MM_CTX") ? atoi(getenv("MM_CTX")) : 4096; c.n_batch = 2048; c.n_ubatch = 2048; c.n_threads = c.n_threads_batch = nt;
        c.type_k = c.type_v = GGML_TYPE_F32; c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; c.offload_kqv = false; c.op_offload = false;
        if (getenv("MM_LM_STEPS")) { c.cb_eval = ev_lm; c.cb_eval_user_data = (void *) argv[3]; }
        lctx = llama_init_from_model(model, c);
        if (!lctx) return 7;
    }
    std::string toks;
    llama_pos past = 0;
    const size_t nc = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < nc; i++) {
        const auto * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            int nx, ny; const float * px = mm_dump_pixels(ch, &nx, &ny);
            put(out + ".pix", px, (size_t) nx * ny * 3 * 4);
            const size_t n = mtmd_input_chunk_get_n_tokens(ch);
            printf("resized %d x %d, %zu tokens, %d positions\n", nx, ny, n, mtmd_input_chunk_get_n_pos(ch));
            auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(ctx, ch)) return 8;
            printf("tower %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            float * e = mtmd_get_output_embd(ctx);
            put(out + ".emb", e, n * 2048 * 4);
            for (size_t k = 0; k < n; k++) toks += "-1\n";
            if (lctx && mtmd_helper_decode_image_chunk(ctx, lctx, ch, e, past, 0, 2048, &past, nullptr, nullptr)) return 9;
        } else {
            size_t n; const llama_token * id = mtmd_input_chunk_get_tokens_text(ch, &n);
            for (size_t k = 0; k < n; k++) toks += std::to_string(id[k]) + "\n";
            if (lctx && mtmd_helper_eval_chunk_single(ctx, lctx, ch, past, 0, 2048, i + 1 == nc, &past)) return 10;
        }
        fflush(stdout);
    }
    put(out + ".tok", toks.data(), toks.size());
    if (!lctx) return 0;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int gen = argc > 6 ? atoi(argv[6]) : 1;
    std::vector<float> all;
    std::string g;
    for (int s = 0; s < gen; s++) {
        const float * l = llama_get_logits_ith(lctx, -1);
        all.insert(all.end(), l, l + nv);
        llama_token b = best(l, nv);
        char pc[128]; int k = llama_token_to_piece(llama_model_get_vocab(model), b, pc, sizeof pc, 0, true);
        printf("step %d pos %d: token %d \"%.*s\" %.4f\n", s, past, b, k, pc, l[b]);
        g += std::to_string(b) + "\n";
        if (s + 1 == gen) break;
        llama_batch ba = llama_batch_init(1, 0, 1);
        ba.n_tokens = 1; ba.token[0] = b; ba.pos[0] = past++; ba.n_seq_id[0] = 1; ba.seq_id[0][0] = 0; ba.logits[0] = 1;
        if (llama_decode(lctx, ba)) return 11;
        llama_batch_free(ba);
    }
    put(out + ".logits", all.data(), all.size() * 4);
    put(out + ".gen", g.data(), g.size());
    return 0;
}
