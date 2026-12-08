#include <cstdint>
#include <cstring>

// Native Qwen grid order: merged block, within-block patch, channel, time,
// patch row, patch column. A still image contributes the same frame twice.
extern "C" void pack_rgb_640x480(const std::uint8_t* rgb,
                                const float* channel_lut,
                                float* out, int threads) {
    constexpr int width = 640;
    constexpr int patch = 16;
    constexpr int plane = patch * patch;
    #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
    for (int group_y = 0; group_y < 15; ++group_y) {
        for (int group_x = 0; group_x < 20; ++group_x) {
            for (int inner_y = 0; inner_y < 2; ++inner_y) {
                for (int inner_x = 0; inner_x < 2; ++inner_x) {
                    const int y = (2 * group_y + inner_y) * patch;
                    const int x = (2 * group_x + inner_x) * patch;
                    const std::uint8_t* top_left = rgb + (y * width + x) * 3;
                    const int patch_index = ((group_y * 20 + group_x) * 2 + inner_y) * 2 + inner_x;
                    for (int channel = 0; channel < 3; ++channel) {
                        float* dest = out + (patch_index * 3 + channel) * 2 * plane;
                        const float* lut = channel_lut + channel * 256;
                        for (int row = 0; row < patch; ++row) {
                            const std::uint8_t* pixel = top_left + row * width * 3 + channel;
                            for (int col = 0; col < patch; ++col) {
                                dest[row * patch + col] = lut[pixel[3 * col]];
                            }
                        }
                        std::memcpy(dest + plane, dest, plane * sizeof(float));
                    }
                }
            }
        }
    }
}
