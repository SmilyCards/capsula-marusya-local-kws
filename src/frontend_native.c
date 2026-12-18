/* Local experimental mel frontend. No mic, network or wake-up actions.
 * fftwf symbols are resolved on the device, which ships libfftw3f.
 * Input: one 640-sample, 16kHz mono int16 frame.
 * Output: 40 floats compatible with make_frontend_fixture.py.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

typedef void *fftwf_plan;
extern fftwf_plan fftwf_plan_dft_r2c_1d(int, float *, float (*)[2], unsigned);
extern void fftwf_execute(const fftwf_plan);
extern void fftwf_destroy_plan(fftwf_plan);

typedef struct {
    float input[2048];
    float spectrum[1025][2];
    float window[640];
    float bank[40][1025];
    int first[40], last[40];
    fftwf_plan plan;
} Frontend;

void *capsula_frontend_create(const float *tables) {
    if (!tables) return NULL;
    Frontend *f = calloc(1, sizeof(*f));
    if (!f) return NULL;
    for (int i = 0; i < 640; ++i) f->window[i] = tables[i];
    for (int m = 0; m < 40; ++m) {
        f->first[m] = 1025;
        f->last[m] = -1;
        for (int k = 0; k < 1025; ++k) {
            float w = tables[640 + m * 1025 + k];
            f->bank[m][k] = w;
            if (w > 0) {
                if (f->first[m] == 1025) f->first[m] = k;
                f->last[m] = k;
            }
        }
        if (f->last[m] < 0) { free(f); return NULL; }
    }
    f->plan = fftwf_plan_dft_r2c_1d(2048, f->input, f->spectrum, 64);
    if (!f->plan) { free(f); return NULL; }
    return f;
}

int capsula_frontend_frame(void *handle, const int16_t *pcm, float *out) {
    Frontend *f = handle;
    if (!f || !pcm || !out) return -1;
    for (int i = 0; i < 640; ++i)
        f->input[i] = (float)pcm[i] * (1.0f / 32768.0f) * f->window[i];
    fftwf_execute(f->plan);
    float power[1025];
    for (int k = 0; k < 1025; ++k) {
        float re = f->spectrum[k][0], im = f->spectrum[k][1];
        power[k] = re * re + im * im;
    }
    for (int m = 0; m < 40; ++m) {
        double sum = 0;
        for (int k = f->first[m]; k <= f->last[m]; ++k)
            sum += (double)power[k] * f->bank[m][k];
        out[m] = (float)(10.0 * log10(sum > 1e-10 ? sum : 1e-10));
    }
    return 0;
}

void capsula_frontend_destroy(void *handle) {
    Frontend *f = handle;
    if (!f) return;
    fftwf_destroy_plan(f->plan);
    free(f);
}
