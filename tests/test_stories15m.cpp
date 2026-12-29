// Compares the loaded stories15M weights with values read by numpy.
// The expected values come from tools/print_weight_samples.py.
#include <cstddef>
#include <exception>
#include <filesystem>

#include "check.h"
#include "model.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fputs("usage: test_stories15m stories15M.bin\n", stderr);
        return 2;
    }
    if (!std::filesystem::exists(argv[1])) {
        std::printf("skipped: %s not found\n", argv[1]);
        return 77;
    }

    try {
        const Model m = Model::load(argv[1]);
        const ModelConfig& c = m.config();
        CHECK(c.dim == 288);
        CHECK(c.hidden_dim == 768);
        CHECK(c.n_layers == 6);
        CHECK(c.n_heads == 6);
        CHECK(c.n_kv_heads == 6);
        CHECK(c.vocab_size == 32000);
        CHECK(c.max_seq_len == 256);
        CHECK(c.shared_output);
        CHECK(llama2c_file_size(c) == 60816028);
        CHECK(m.file_size() == 60816028);

        // Exact comparison: nine digits identify a float uniquely.
        const auto check = [](const float* begin, const float* last_part, std::size_t part_size,
                              float first, float second, float last) {
            CHECK(begin[0] == first);
            CHECK(begin[1] == second);
            CHECK(last_part[part_size - 1] == last);
        };
        const ModelWeights& w = m.weights();
        const LayerWeights &a = w.layers.front(), &z = w.layers.back();
        const std::size_t norm = 288, square = 288 * 288, ffn = 768 * 288;
        check(w.token_embedding.f32(), w.token_embedding.f32(), 32000 * 288, -0.0598246455f, -0.0145612434f, -0.0231456961f);
        check(a.attention_norm, z.attention_norm, norm, 0.798294365f, 0.796979129f, 2.2198267f);
        check(a.wq.f32(), z.wq.f32(), square, 0.0396327488f, -0.0631023347f, 0.0315711647f);
        check(a.wk.f32(), z.wk.f32(), square, 0.021850083f, 0.0113122715f, -0.0420507528f);
        check(a.wv.f32(), z.wv.f32(), square, -0.0129404869f, -0.020094391f, 0.00565856695f);
        check(a.wo.f32(), z.wo.f32(), square, 0.00933293067f, -0.0233959947f, 0.0307419151f);
        check(a.ffn_norm, z.ffn_norm, norm, 1.01463759f, 0.970383227f, 1.74310076f);
        check(a.w1.f32(), z.w1.f32(), ffn, -0.0327483192f, -0.0210390948f, -0.010002153f);
        check(a.w2.f32(), z.w2.f32(), ffn, 0.00294736354f, 0.02511926f, 0.0262982901f);
        check(a.w3.f32(), z.w3.f32(), ffn, -0.015980158f, 0.00416930392f, -0.0545479171f);
        check(w.final_norm, w.final_norm, 288, 7.67684889f, 7.1879797f, 6.90942049f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
