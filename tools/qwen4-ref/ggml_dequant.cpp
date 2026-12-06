// Dump rows of a GGUF tensor dequantised by ggml's own to_float (the reference decoder), for comparison with lb-gguf.
//   ggml_dequant <gguf shard> <tensor> <out.f32> <row> [<row> ...]
// Each row is `ne[0]` floats; for 3-D expert tensors a row index addresses ne[1]*ne[2] rows (flattened).
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: ggml_dequant gguf tensor out row...\n"); return 1; }
    gguf_init_params ip = { /*no_alloc*/ true, nullptr };
    gguf_context * g = gguf_init_from_file(argv[1], ip);
    if (!g) { fprintf(stderr, "open failed\n"); return 2; }
    int64_t id = gguf_find_tensor(g, argv[2]);
    if (id < 0) { fprintf(stderr, "no such tensor\n"); return 3; }
    ggml_type ty = gguf_get_tensor_type(g, id);
    size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    size_t total = gguf_get_tensor_size(g, id);
    // ne[0] from the tensor's row size: need the dimension; read it through a tiny ggml context
    ggml_init_params gp = { 1 << 20, nullptr, true };
    // gguf_init_from_file with no_alloc can also build a ggml context, but we only need ne0: pass it as env
    const char * e = getenv("NE0"); if (!e) { fprintf(stderr, "set NE0\n"); return 4; }
    int64_t ne0 = atoll(e);
    const ggml_type_traits * tr = ggml_get_type_traits(ty);
    size_t rb = ggml_row_size(ty, ne0);
    FILE * f = fopen(argv[1], "rb");
    FILE * out = fopen(argv[3], "wb");
    std::vector<char> raw(rb); std::vector<float> y(ne0);
    for (int a = 4; a < argc; ++a) {
        long r = atol(argv[a]);
        fseek(f, off + (size_t) r * rb, SEEK_SET);
        if (fread(raw.data(), 1, rb, f) != rb) { fprintf(stderr, "short read\n"); return 5; }
        if (ty == GGML_TYPE_F32) memcpy(y.data(), raw.data(), rb); else tr->to_float(raw.data(), y.data(), ne0);
        fwrite(y.data(), 4, ne0, out);
    }
    fclose(out); fclose(f);
    printf("%s type %s ne0 %lld rb %zu total %zu\n", argv[2], ggml_type_name(ty), (long long) ne0, rb, total);
    return 0;
}
