#include <mlx/mlx.h>
#include <cstdlib>
#include <cstdio>

namespace mx = mlx::core;
static std::vector<mx::array> arrays;

extern "C" void gpu_init(const mx::float16_t *x, const mx::float16_t *w) try {
    mx::set_default_device(mx::Device::gpu);
    arrays.emplace_back(x, mx::Shape{128, 2048}, mx::float16);
    for (int i = 0; i < 30; ++i)
        arrays.emplace_back(w + i * 4096 * 2048, mx::Shape{4096, 2048}, mx::float16);
    mx::eval(arrays);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    abort();
}

extern "C" void gpu_run(int first, int count, float *out) try {
    std::vector<mx::array> ys;
    ys.reserve(count);
    for (int i = 0; i < count; ++i)
        ys.push_back(mx::matmul(arrays[0], mx::transpose(arrays[first + i + 1])));
    mx::eval(ys);
    if (out) {
        for (auto &y : ys) {
            auto p = y.data<mx::float16_t>();
            for (int i = 0; i < 128 * 4096; ++i) *out++ = p[i];
        }
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    abort();
}
