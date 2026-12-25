#include <torch/extension.h>

#include <ATen/ATen.h>

#include <iostream>
/* std::clamp is only available since c++17 */
template <typename scalar_t>
inline constexpr const scalar_t& clamp(const scalar_t& v, const scalar_t& lo, const scalar_t& hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}


/* binary search on a sorted array to find and clamp the lower bound */
template <typename scalar_t>
inline int32_t lower_bound(const scalar_t *data_ss, int32_t start, int32_t end, scalar_t val) {

    const int32_t ori_start = start;
    const int32_t upper_bound = end - start - 2;
    while (start < end) {
        int64_t mid = start + ((end - start) >> 1);
        if (!(data_ss[mid] >= val)) {
            start = mid + 1;
        }
        else {
            end = mid;
        }
    }
    return clamp(start - ori_start - 1, 0, upper_bound);
}


template <typename scalar_t>
void lut_transform_3d_cpu_forward_impl(
        const int n,
        const scalar_t* __restrict__ data_inp,
        const scalar_t* __restrict__ data_lut,
        const int height,
        const int width,
        const int stride_lut,
        const int num_channels,
        scalar_t* __restrict__ data_col) {

    const scalar_t size_bin = 1.0 / (stride_lut - 1);

    for (int index = 0; index < n; ++index) {

        /* retrieve rgb value of the pixel */
        const scalar_t r = data_inp[index];
        const scalar_t g = data_inp[index + height * width];
        const scalar_t b = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation verticess */
        const int32_t rid = clamp((int32_t)floor(r * (stride_lut - 1)), 0, stride_lut - 2);
        const int32_t gid = clamp((int32_t)floor(g * (stride_lut - 1)), 0, stride_lut - 2);
        const int32_t bid = clamp((int32_t)floor(b * (stride_lut - 1)), 0, stride_lut - 2);

        /* utility variables for indexing */
        const int stride_lut_2 = stride_lut * stride_lut;
        const int stride_lut_3 = stride_lut_2 * stride_lut;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation) */
        const int id000 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id100 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id010 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id110 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id001 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id101 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id011 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);
        const int id111 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);

        /* compute interpolation weights */
        const scalar_t rd = (r - size_bin * rid) / size_bin;
        const scalar_t gd = (g - size_bin * gid) / size_bin;
        const scalar_t bd = (b - size_bin * bid) / size_bin;

        const scalar_t w000 = (1 - rd) * (1 - gd) * (1 - bd);
        const scalar_t w100 = (    rd) * (1 - gd) * (1 - bd);
        const scalar_t w010 = (1 - rd) * (    gd) * (1 - bd);
        const scalar_t w110 = (    rd) * (    gd) * (1 - bd);
        const scalar_t w001 = (1 - rd) * (1 - gd) * (    bd);
        const scalar_t w101 = (    rd) * (1 - gd) * (    bd);
        const scalar_t w011 = (1 - rd) * (    gd) * (    bd);
        const scalar_t w111 = (    rd) * (    gd) * (    bd);

        /* Execute the interpolation */
        for (int i = 0; i < num_channels; ++i) {
            data_col[index + height * width * i] =
                w000 * data_lut[id000 + stride_lut_3 * i] + w100 * data_lut[id100 + stride_lut_3 * i] +
                w010 * data_lut[id010 + stride_lut_3 * i] + w110 * data_lut[id110 + stride_lut_3 * i] +
                w001 * data_lut[id001 + stride_lut_3 * i] + w101 * data_lut[id101 + stride_lut_3 * i] +
                w011 * data_lut[id011 + stride_lut_3 * i] + w111 * data_lut[id111 + stride_lut_3 * i];
        }
    }
}


template <typename scalar_t>
void lut_transform_3d_cpu_backward_impl(
        const int n,
        const scalar_t* __restrict__ grad_output,
        const scalar_t* __restrict__ data_inp,
        const scalar_t* __restrict__ data_lut,
        const int height,
        const int width,
        const int stride_lut,
        const int num_channels,
        scalar_t* __restrict__ grad_inp,
        scalar_t* __restrict__ grad_lut) {

    const scalar_t size_bin = 1.0 / (stride_lut - 1);

    for (int index = 0; index < n; ++index) {

        /* retrieve rgb value of the pixel */
        const scalar_t r = data_inp[index];
        const scalar_t g = data_inp[index + height * width];
        const scalar_t b = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation verticess */
        const int32_t rid = clamp((int32_t)floor(r * (stride_lut - 1)), 0, stride_lut - 2);
        const int32_t gid = clamp((int32_t)floor(g * (stride_lut - 1)), 0, stride_lut - 2);
        const int32_t bid = clamp((int32_t)floor(b * (stride_lut - 1)), 0, stride_lut - 2);

        /* utility variables for indexing */
        const int stride_lut_2 = stride_lut * stride_lut;
        const int stride_lut_3 = stride_lut_2 * stride_lut;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation) */
        const int id000 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id100 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id010 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id110 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id001 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id101 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id011 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);
        const int id111 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);

        /* compute interpolation weights */
        const scalar_t rd = (r - size_bin * rid) / size_bin;
        const scalar_t gd = (g - size_bin * gid) / size_bin;
        const scalar_t bd = (b - size_bin * bid) / size_bin;

        const scalar_t w000 = (1 - rd) * (1 - gd) * (1 - bd);
        const scalar_t w100 = (    rd) * (1 - gd) * (1 - bd);
        const scalar_t w010 = (1 - rd) * (    gd) * (1 - bd);
        const scalar_t w110 = (    rd) * (    gd) * (1 - bd);
        const scalar_t w001 = (1 - rd) * (1 - gd) * (    bd);
        const scalar_t w101 = (    rd) * (1 - gd) * (    bd);
        const scalar_t w011 = (1 - rd) * (    gd) * (    bd);
        const scalar_t w111 = (    rd) * (    gd) * (    bd);

        /* derivatives: w to rd */
        const scalar_t w000_rd = - (1 - gd) * (1 - bd);
        const scalar_t w100_rd =   (1 - gd) * (1 - bd);
        const scalar_t w010_rd = - (    gd) * (1 - bd);
        const scalar_t w110_rd =   (    gd) * (1 - bd);
        const scalar_t w001_rd = - (1 - gd) * (    bd);
        const scalar_t w101_rd =   (1 - gd) * (    bd);
        const scalar_t w011_rd = - (    gd) * (    bd);
        const scalar_t w111_rd =   (    gd) * (    bd);

        /* derivatives: w to gd */
        const scalar_t w000_gd = - (1 - rd) * (1 - bd);
        const scalar_t w100_gd = - (    rd) * (1 - bd);
        const scalar_t w010_gd =   (1 - rd) * (1 - bd);
        const scalar_t w110_gd =   (    rd) * (1 - bd);
        const scalar_t w001_gd = - (1 - rd) * (    bd);
        const scalar_t w101_gd = - (    rd) * (    bd);
        const scalar_t w011_gd =   (1 - rd) * (    bd);
        const scalar_t w111_gd =   (    rd) * (    bd);

        /* derivatives: w to bd */
        const scalar_t w000_bd = - (1 - rd) * (1 - gd);
        const scalar_t w100_bd = - (    rd) * (1 - gd);
        const scalar_t w010_bd = - (1 - rd) * (    gd);
        const scalar_t w110_bd = - (    rd) * (    gd);
        const scalar_t w001_bd =   (1 - rd) * (1 - gd);
        const scalar_t w101_bd =   (    rd) * (1 - gd);
        const scalar_t w011_bd =   (1 - rd) * (    gd);
        const scalar_t w111_bd =   (    rd) * (    gd);

        for (int i = 0; i < num_channels; ++i) {
            scalar_t grad_o_ = grad_output[index + width * height * i];

            /* compute gradient of lut */
            grad_lut[id000 + stride_lut_3 * i] += grad_o_ * w000;
            grad_lut[id100 + stride_lut_3 * i] += grad_o_ * w100;
            grad_lut[id010 + stride_lut_3 * i] += grad_o_ * w010;
            grad_lut[id110 + stride_lut_3 * i] += grad_o_ * w110;
            grad_lut[id001 + stride_lut_3 * i] += grad_o_ * w001;
            grad_lut[id101 + stride_lut_3 * i] += grad_o_ * w101;
            grad_lut[id011 + stride_lut_3 * i] += grad_o_ * w011;
            grad_lut[id111 + stride_lut_3 * i] += grad_o_ * w111;

            /* compute gradient of vertices */
            scalar_t grad_d = 0;
            const scalar_t lut000 = data_lut[id000 + stride_lut_3 * i];
            const scalar_t lut100 = data_lut[id100 + stride_lut_3 * i];
            const scalar_t lut010 = data_lut[id010 + stride_lut_3 * i];
            const scalar_t lut110 = data_lut[id110 + stride_lut_3 * i];
            const scalar_t lut001 = data_lut[id001 + stride_lut_3 * i];
            const scalar_t lut101 = data_lut[id101 + stride_lut_3 * i];
            const scalar_t lut011 = data_lut[id011 + stride_lut_3 * i];
            const scalar_t lut111 = data_lut[id111 + stride_lut_3 * i];
            grad_d = grad_o_ *
                (w000_rd * lut000 + w100_rd * lut100 + w010_rd * lut010 + w110_rd * lut110 +
                 w001_rd * lut001 + w101_rd * lut101 + w011_rd * lut011 + w111_rd * lut111);
            // r
            grad_inp[index] += grad_d * 1 / size_bin;

            grad_d = grad_o_ *
                (w000_gd * lut000 + w100_gd * lut100 + w010_gd * lut010 + w110_gd * lut110 +
                 w001_gd * lut001 + w101_gd * lut101 + w011_gd * lut011 + w111_gd * lut111);
            // g
            grad_inp[index + height * width] += grad_d * 1 / size_bin;

            grad_d = grad_o_ *
                (w000_bd * lut000 + w100_bd * lut100 + w010_bd * lut010 + w110_bd * lut110 +
                 w001_bd * lut001 + w101_bd * lut101 + w011_bd * lut011 + w111_bd * lut111);
            // b
            grad_inp[index + height * width * 2] += grad_d * 1 / size_bin;
        }
    }
}


template <typename scalar_t>
void ailut_transform_3d_cpu_forward_impl(
        const int n,
        const scalar_t* __restrict__ data_inp,
        const scalar_t* __restrict__ data_lut,
        const scalar_t* __restrict__ data_anc,
        const int height,
        const int width,
        const int stride_lut,
        const int num_channels,
        scalar_t* __restrict__ data_col) {

    const static scalar_t eps = 1e-10;

    for (int index = 0; index < n; ++index) {

        /* retrieve rgb value of the pixel */
        const scalar_t r = data_inp[index];
        const scalar_t g = data_inp[index + height * width];
        const scalar_t b = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation verticess */
        const int32_t rid = lower_bound(data_anc, 0, stride_lut, r);
        const int32_t gid = lower_bound(data_anc, stride_lut, stride_lut * 2, g);
        const int32_t bid = lower_bound(data_anc, stride_lut * 2, stride_lut * 3, b);

        /* utility variables for indexing */
        const int stride_lut_2 = stride_lut * stride_lut;
        const int stride_lut_3 = stride_lut_2 * stride_lut;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation) */
        const int id000 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id100 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id010 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id110 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id001 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id101 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id011 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);
        const int id111 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);

        /* compute interpolation weights */
        const scalar_t r0 = data_anc[rid];
        const scalar_t r1 = data_anc[rid + 1];
        const scalar_t g0 = data_anc[gid + stride_lut];
        const scalar_t g1 = data_anc[gid + stride_lut + 1];
        const scalar_t b0 = data_anc[bid + stride_lut * 2];
        const scalar_t b1 = data_anc[bid + stride_lut * 2 + 1];

        const scalar_t rd = (r - r0) / (r1 - r0 + eps);
        const scalar_t gd = (g - g0) / (g1 - g0 + eps);
        const scalar_t bd = (b - b0) / (b1 - b0 + eps);

        const scalar_t w000 = (1 - rd) * (1 - gd) * (1 - bd);
        const scalar_t w100 = (    rd) * (1 - gd) * (1 - bd);
        const scalar_t w010 = (1 - rd) * (    gd) * (1 - bd);
        const scalar_t w110 = (    rd) * (    gd) * (1 - bd);
        const scalar_t w001 = (1 - rd) * (1 - gd) * (    bd);
        const scalar_t w101 = (    rd) * (1 - gd) * (    bd);
        const scalar_t w011 = (1 - rd) * (    gd) * (    bd);
        const scalar_t w111 = (    rd) * (    gd) * (    bd);

        /* Execute the interpolation */
        for (int i = 0; i < num_channels; ++i) {
            data_col[index + height * width * i] =
                w000 * data_lut[id000 + stride_lut_3 * i] + w100 * data_lut[id100 + stride_lut_3 * i] +
                w010 * data_lut[id010 + stride_lut_3 * i] + w110 * data_lut[id110 + stride_lut_3 * i] +
                w001 * data_lut[id001 + stride_lut_3 * i] + w101 * data_lut[id101 + stride_lut_3 * i] +
                w011 * data_lut[id011 + stride_lut_3 * i] + w111 * data_lut[id111 + stride_lut_3 * i];
        }
    }
}


template <typename scalar_t>
void ailut_transform_3d_cpu_backward_impl(
        const int n,
        const scalar_t* __restrict__ grad_output,
        const scalar_t* __restrict__ data_inp,
        const scalar_t* __restrict__ data_lut,
        const scalar_t* __restrict__ data_anc,
        const int height,
        const int width,
        const int stride_lut,
        const int num_channels,
        scalar_t* __restrict__ grad_inp,
        scalar_t* __restrict__ grad_lut,
        scalar_t* __restrict__ grad_ver) {

    const static scalar_t eps = 1e-10;

    for (int index = 0; index < n; ++index) {

        /* retrieve rgb value of the pixel */
        const scalar_t r = data_inp[index];
        const scalar_t g = data_inp[index + height * width];
        const scalar_t b = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation verticess */
        const int32_t rid = lower_bound(data_anc, 0, stride_lut, r);
        const int32_t gid = lower_bound(data_anc, stride_lut, stride_lut * 2, g);
        const int32_t bid = lower_bound(data_anc, stride_lut * 2, stride_lut * 3, b);

        /* utility variables for indexing */
        const int stride_lut_2 = stride_lut * stride_lut;
        const int stride_lut_3 = stride_lut_2 * stride_lut;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation) */
        const int id000 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id100 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid    );
        const int id010 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id110 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid    );
        const int id001 = (rid    ) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id101 = (rid + 1) + stride_lut * (gid    ) + stride_lut_2 * (bid + 1);
        const int id011 = (rid    ) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);
        const int id111 = (rid + 1) + stride_lut * (gid + 1) + stride_lut_2 * (bid + 1);

        /* compute interpolation weights */
        const scalar_t r0 = data_anc[rid];
        const scalar_t r1 = data_anc[rid + 1];
        const scalar_t g0 = data_anc[gid + stride_lut];
        const scalar_t g1 = data_anc[gid + stride_lut + 1];
        const scalar_t b0 = data_anc[bid + stride_lut * 2];
        const scalar_t b1 = data_anc[bid + stride_lut * 2 + 1];

        const scalar_t rd = (r - r0) / (r1 - r0 + eps);
        const scalar_t gd = (g - g0) / (g1 - g0 + eps);
        const scalar_t bd = (b - b0) / (b1 - b0 + eps);

        const scalar_t w000 = (1 - rd) * (1 - gd) * (1 - bd);
        const scalar_t w100 = (    rd) * (1 - gd) * (1 - bd);
        const scalar_t w010 = (1 - rd) * (    gd) * (1 - bd);
        const scalar_t w110 = (    rd) * (    gd) * (1 - bd);
        const scalar_t w001 = (1 - rd) * (1 - gd) * (    bd);
        const scalar_t w101 = (    rd) * (1 - gd) * (    bd);
        const scalar_t w011 = (1 - rd) * (    gd) * (    bd);
        const scalar_t w111 = (    rd) * (    gd) * (    bd);

        /* derivatives: rd to r/r0/r1 */
        const scalar_t rd_r  =          1 / (r1 - r0 + eps);
        const scalar_t rd_r0 = - (1 - rd) / (r1 - r0 + eps);
        const scalar_t rd_r1 = - (    rd) / (r1 - r0 + eps);
        /* derivatives: gd to g/g0/g1 */
        const scalar_t gd_g  =          1 / (g1 - g0 + eps);
        const scalar_t gd_g0 = - (1 - gd) / (g1 - g0 + eps);
        const scalar_t gd_g1 = - (    gd) / (g1 - g0 + eps);
        /* derivatives: bd to b/b0/b1 */
        const scalar_t bd_b =           1 / (b1 - b0 + eps);
        const scalar_t bd_b0 = - (1 - bd) / (b1 - b0 + eps);
        const scalar_t bd_b1 = - (    bd) / (b1 - b0 + eps);

        /* derivatives: w to rd */
        const scalar_t w000_rd = - (1 - gd) * (1 - bd);
        const scalar_t w100_rd =   (1 - gd) * (1 - bd);
        const scalar_t w010_rd = - (    gd) * (1 - bd);
        const scalar_t w110_rd =   (    gd) * (1 - bd);
        const scalar_t w001_rd = - (1 - gd) * (    bd);
        const scalar_t w101_rd =   (1 - gd) * (    bd);
        const scalar_t w011_rd = - (    gd) * (    bd);
        const scalar_t w111_rd =   (    gd) * (    bd);

        /* derivatives: w to gd */
        const scalar_t w000_gd = - (1 - rd) * (1 - bd);
        const scalar_t w100_gd = - (    rd) * (1 - bd);
        const scalar_t w010_gd =   (1 - rd) * (1 - bd);
        const scalar_t w110_gd =   (    rd) * (1 - bd);
        const scalar_t w001_gd = - (1 - rd) * (    bd);
        const scalar_t w101_gd = - (    rd) * (    bd);
        const scalar_t w011_gd =   (1 - rd) * (    bd);
        const scalar_t w111_gd =   (    rd) * (    bd);

        /* derivatives: w to bd */
        const scalar_t w000_bd = - (1 - rd) * (1 - gd);
        const scalar_t w100_bd = - (    rd) * (1 - gd);
        const scalar_t w010_bd = - (1 - rd) * (    gd);
        const scalar_t w110_bd = - (    rd) * (    gd);
        const scalar_t w001_bd =   (1 - rd) * (1 - gd);
        const scalar_t w101_bd =   (    rd) * (1 - gd);
        const scalar_t w011_bd =   (1 - rd) * (    gd);
        const scalar_t w111_bd =   (    rd) * (    gd);

        for (int i = 0; i < num_channels; ++i) {
            scalar_t grad_o_ = grad_output[index + width * height * i];

            /* compute gradient of lut */
            grad_lut[id000 + stride_lut_3 * i] += grad_o_ * w000;
            grad_lut[id100 + stride_lut_3 * i] += grad_o_ * w100;
            grad_lut[id010 + stride_lut_3 * i] += grad_o_ * w010;
            grad_lut[id110 + stride_lut_3 * i] += grad_o_ * w110;
            grad_lut[id001 + stride_lut_3 * i] += grad_o_ * w001;
            grad_lut[id101 + stride_lut_3 * i] += grad_o_ * w101;
            grad_lut[id011 + stride_lut_3 * i] += grad_o_ * w011;
            grad_lut[id111 + stride_lut_3 * i] += grad_o_ * w111;

            /* compute gradient of vertices */
            scalar_t grad_d = 0;
            const scalar_t lut000 = data_lut[id000 + stride_lut_3 * i];
            const scalar_t lut100 = data_lut[id100 + stride_lut_3 * i];
            const scalar_t lut010 = data_lut[id010 + stride_lut_3 * i];
            const scalar_t lut110 = data_lut[id110 + stride_lut_3 * i];
            const scalar_t lut001 = data_lut[id001 + stride_lut_3 * i];
            const scalar_t lut101 = data_lut[id101 + stride_lut_3 * i];
            const scalar_t lut011 = data_lut[id011 + stride_lut_3 * i];
            const scalar_t lut111 = data_lut[id111 + stride_lut_3 * i];
            grad_d = grad_o_ *
                (w000_rd * lut000 + w100_rd * lut100 + w010_rd * lut010 + w110_rd * lut110 +
                 w001_rd * lut001 + w101_rd * lut101 + w011_rd * lut011 + w111_rd * lut111);
            // r0/r1
            grad_ver[rid    ] += grad_d * rd_r0;
            grad_ver[rid + 1] += grad_d * rd_r1;
            // r
            grad_inp[index] += grad_d * rd_r;

            grad_d = grad_o_ *
                (w000_gd * lut000 + w100_gd * lut100 + w010_gd * lut010 + w110_gd * lut110 +
                 w001_gd * lut001 + w101_gd * lut101 + w011_gd * lut011 + w111_gd * lut111);
            // g0/g1
            grad_ver[stride_lut + gid    ] += grad_d * gd_g0;
            grad_ver[stride_lut + gid + 1] += grad_d * gd_g1;
            // g
            grad_inp[index + height * width] += grad_d * gd_g;

            grad_d = grad_o_ *
                (w000_bd * lut000 + w100_bd * lut100 + w010_bd * lut010 + w110_bd * lut110 +
                 w001_bd * lut001 + w101_bd * lut101 + w011_bd * lut011 + w111_bd * lut111);
            // b0/b1
            grad_ver[stride_lut * 2 + bid    ] += grad_d * bd_b0;
            grad_ver[stride_lut * 2 + bid + 1] += grad_d * bd_b1;
            // b
            grad_inp[index + height * width * 2] += grad_d * bd_b;
        }
    }
}


template <typename scalar_t>
void poslut_transform_3d_cpu_forward_impl(
        const int n,
        const scalar_t* __restrict__ data_inp,
        const scalar_t* __restrict__ data_lut,
        const scalar_t* __restrict__ data_ver,
        const int height,
        const int width,
        const int stride_c,
        const int stride_h,
        const int stride_w,
        const int num_channels,
        scalar_t* __restrict__ data_col) {

    const static scalar_t eps = 1e-10;

    const scalar_t size_bin_x = 1.0 / (stride_w - 1);
    const scalar_t size_bin_y = 1.0 / (stride_h - 1);

    for (int index = 0; index < n; ++index) {

        /* retrieve (x, y, c) value of the pixel, data_inp (3, h, w) */
        const scalar_t x = data_inp[index];
        const scalar_t y = data_inp[index + height * width];
        const scalar_t c = data_inp[index + height * width * 2];


        /* retrieve index of the interpolation verticess, data_ver (d_h, d_w, d_c) */
        const int32_t xid = clamp((int32_t)floor(x * (stride_w - 1)), 0, stride_w - 2);
        const int32_t yid = clamp((int32_t)floor(y * (stride_h - 1)), 0, stride_h - 2);
        const int stride_ver_2 = stride_w * stride_c;
        const int32_t cid_00 = lower_bound(data_ver, (yid    ) * stride_ver_2 + (xid    ) * stride_c, (yid    ) * stride_ver_2 + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_01 = lower_bound(data_ver, (yid    ) * stride_ver_2 + (xid + 1) * stride_c, (yid    ) * stride_ver_2 + (xid + 1) * stride_c + stride_c, c);
        const int32_t cid_10 = lower_bound(data_ver, (yid + 1) * stride_ver_2 + (xid    ) * stride_c, (yid + 1) * stride_ver_2 + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_11 = lower_bound(data_ver, (yid + 1) * stride_ver_2 + (xid + 1) * stride_c, (yid + 1) * stride_ver_2 + (xid + 1) * stride_c + stride_c, c);


        /* utility variables for indexing */
        const int stride_lut_2 = stride_h * stride_w;
        const int stride_lut_3 = stride_c * stride_lut_2;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation), lut (c_lut, d_c, d_h, d_w) */
        const int id000 = stride_lut_2 * (cid_00    ) + stride_w * (yid    ) + (xid    );
        const int id100 = stride_lut_2 * (cid_00 + 1) + stride_w * (yid    ) + (xid    );
        const int id010 = stride_lut_2 * (cid_10    ) + stride_w * (yid + 1) + (xid    );
        const int id110 = stride_lut_2 * (cid_10 + 1) + stride_w * (yid + 1) + (xid    );
        const int id001 = stride_lut_2 * (cid_01    ) + stride_w * (yid    ) + (xid + 1);
        const int id101 = stride_lut_2 * (cid_01 + 1) + stride_w * (yid    ) + (xid + 1);
        const int id011 = stride_lut_2 * (cid_11    ) + stride_w * (yid + 1) + (xid + 1);
        const int id111 = stride_lut_2 * (cid_11 + 1) + stride_w * (yid + 1) + (xid + 1);


        /* compute interpolation weights */
        const scalar_t xd = (x - size_bin_x * xid) / size_bin_x;
        const scalar_t yd = (y - size_bin_y * yid) / size_bin_y;

        // data_ver (d_h, d_w, d_c)
        const scalar_t c0_00 = data_ver[(yid    ) * stride_ver_2 + (xid    ) * stride_c + cid_00];
        const scalar_t c1_00 = data_ver[(yid    ) * stride_ver_2 + (xid    ) * stride_c + cid_00 + 1];
        const scalar_t c0_01 = data_ver[(yid    ) * stride_ver_2 + (xid + 1) * stride_c + cid_01];
        const scalar_t c1_01 = data_ver[(yid    ) * stride_ver_2 + (xid + 1) * stride_c + cid_01 + 1];
        const scalar_t c0_10 = data_ver[(yid + 1) * stride_ver_2 + (xid    ) * stride_c + cid_10];
        const scalar_t c1_10 = data_ver[(yid + 1) * stride_ver_2 + (xid    ) * stride_c + cid_10 + 1];
        const scalar_t c0_11 = data_ver[(yid + 1) * stride_ver_2 + (xid + 1) * stride_c + cid_11];
        const scalar_t c1_11 = data_ver[(yid + 1) * stride_ver_2 + (xid + 1) * stride_c + cid_11 + 1];

        const scalar_t cd_00 = (c - c0_00) / (c1_00 - c0_00 + eps);
        const scalar_t cd_01 = (c - c0_01) / (c1_01 - c0_01 + eps);
        const scalar_t cd_10 = (c - c0_10) / (c1_10 - c0_10 + eps);
        const scalar_t cd_11 = (c - c0_11) / (c1_11 - c0_11 + eps);

        const scalar_t w000 = (1 - cd_00) * (1 - yd) * (1 - xd);
        const scalar_t w100 = (    cd_00) * (1 - yd) * (1 - xd);
        const scalar_t w010 = (1 - cd_10) * (    yd) * (1 - xd);
        const scalar_t w110 = (    cd_10) * (    yd) * (1 - xd);
        const scalar_t w001 = (1 - cd_01) * (1 - yd) * (    xd);
        const scalar_t w101 = (    cd_01) * (1 - yd) * (    xd);
        const scalar_t w011 = (1 - cd_11) * (    yd) * (    xd);
        const scalar_t w111 = (    cd_11) * (    yd) * (    xd);

        /* Execute the interpolation */
        for (int i = 0; i < num_channels; ++i) {
            data_col[index + height * width * i] =
                w000 * data_lut[id000 + stride_lut_3 * i] + w100 * data_lut[id100 + stride_lut_3 * i] +
                w010 * data_lut[id010 + stride_lut_3 * i] + w110 * data_lut[id110 + stride_lut_3 * i] +
                w001 * data_lut[id001 + stride_lut_3 * i] + w101 * data_lut[id101 + stride_lut_3 * i] +
                w011 * data_lut[id011 + stride_lut_3 * i] + w111 * data_lut[id111 + stride_lut_3 * i];
        }
    }
}


template <typename scalar_t>
void poslut_transform_3d_cpu_backward_impl(
        const int n,
        const scalar_t* __restrict__ grad_output,
        const scalar_t* __restrict__ data_inp,
        const scalar_t* __restrict__ data_lut,
        const scalar_t* __restrict__ data_ver,
        const int height,
        const int width,
        const int stride_c,
        const int stride_h,
        const int stride_w,
        const int num_channels,
        scalar_t* __restrict__ grad_inp,
        scalar_t* __restrict__ grad_lut,
        scalar_t* __restrict__ grad_ver) {

    const static scalar_t eps = 1e-10;

    const scalar_t size_bin_x = 1.0 / (stride_w - 1);
    const scalar_t size_bin_y = 1.0 / (stride_h - 1);

    for (int index = 0; index < n; ++index) {

        /* retrieve (x, y, c) value of the pixel, data_inp (3, h, w) */
        const scalar_t x = data_inp[index];
        const scalar_t y = data_inp[index + height * width];
        const scalar_t c = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation vertices, data_ver (d_h, d_w, d_c) */
        const int32_t xid = clamp((int32_t)floor(x * (stride_w - 1)), 0, stride_w - 2);
        const int32_t yid = clamp((int32_t)floor(y * (stride_h - 1)), 0, stride_h - 2);
        const int stride_ver_2 = stride_w * stride_c;
        const int32_t cid_00 = lower_bound(data_ver, (yid    ) * stride_ver_2 + (xid    ) * stride_c, (yid    ) * stride_ver_2 + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_01 = lower_bound(data_ver, (yid    ) * stride_ver_2 + (xid + 1) * stride_c, (yid    ) * stride_ver_2 + (xid + 1) * stride_c + stride_c, c);
        const int32_t cid_10 = lower_bound(data_ver, (yid + 1) * stride_ver_2 + (xid    ) * stride_c, (yid + 1) * stride_ver_2 + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_11 = lower_bound(data_ver, (yid + 1) * stride_ver_2 + (xid + 1) * stride_c, (yid + 1) * stride_ver_2 + (xid + 1) * stride_c + stride_c, c);

        /* utility variables for indexing */
        const int stride_lut_2 = stride_h * stride_w;
        const int stride_lut_3 = stride_c * stride_lut_2;

        /* retrieve the interpolation vertices (number of 8 in case of trilinear interpolation), lut (c_lut, d_c, d_h, d_w) */
        const int id000 = stride_lut_2 * (cid_00    ) + stride_w * (yid    ) + (xid    );
        const int id100 = stride_lut_2 * (cid_00 + 1) + stride_w * (yid    ) + (xid    );
        const int id010 = stride_lut_2 * (cid_10    ) + stride_w * (yid + 1) + (xid    );
        const int id110 = stride_lut_2 * (cid_10 + 1) + stride_w * (yid + 1) + (xid    );
        const int id001 = stride_lut_2 * (cid_01    ) + stride_w * (yid    ) + (xid + 1);
        const int id101 = stride_lut_2 * (cid_01 + 1) + stride_w * (yid    ) + (xid + 1);
        const int id011 = stride_lut_2 * (cid_11    ) + stride_w * (yid + 1) + (xid + 1);
        const int id111 = stride_lut_2 * (cid_11 + 1) + stride_w * (yid + 1) + (xid + 1);

        /* compute interpolation weights */
        const scalar_t xd = (x - size_bin_x * xid) / size_bin_x;
        const scalar_t yd = (y - size_bin_y * yid) / size_bin_y;

        // data_ver (d_h, d_w, d_c)
        const scalar_t c0_00 = data_ver[(yid    ) * stride_ver_2 + (xid    ) * stride_c + cid_00];
        const scalar_t c1_00 = data_ver[(yid    ) * stride_ver_2 + (xid    ) * stride_c + cid_00 + 1];
        const scalar_t c0_01 = data_ver[(yid    ) * stride_ver_2 + (xid + 1) * stride_c + cid_01];
        const scalar_t c1_01 = data_ver[(yid    ) * stride_ver_2 + (xid + 1) * stride_c + cid_01 + 1];
        const scalar_t c0_10 = data_ver[(yid + 1) * stride_ver_2 + (xid    ) * stride_c + cid_10];
        const scalar_t c1_10 = data_ver[(yid + 1) * stride_ver_2 + (xid    ) * stride_c + cid_10 + 1];
        const scalar_t c0_11 = data_ver[(yid + 1) * stride_ver_2 + (xid + 1) * stride_c + cid_11];
        const scalar_t c1_11 = data_ver[(yid + 1) * stride_ver_2 + (xid + 1) * stride_c + cid_11 + 1];

        const scalar_t cd_00 = (c - c0_00) / (c1_00 - c0_00 + eps);
        const scalar_t cd_01 = (c - c0_01) / (c1_01 - c0_01 + eps);
        const scalar_t cd_10 = (c - c0_10) / (c1_10 - c0_10 + eps);
        const scalar_t cd_11 = (c - c0_11) / (c1_11 - c0_11 + eps);

        const scalar_t w000 = (1 - cd_00) * (1 - yd) * (1 - xd);
        const scalar_t w100 = (    cd_00) * (1 - yd) * (1 - xd);
        const scalar_t w010 = (1 - cd_10) * (    yd) * (1 - xd);
        const scalar_t w110 = (    cd_10) * (    yd) * (1 - xd);
        const scalar_t w001 = (1 - cd_01) * (1 - yd) * (    xd);
        const scalar_t w101 = (    cd_01) * (1 - yd) * (    xd);
        const scalar_t w011 = (1 - cd_11) * (    yd) * (    xd);
        const scalar_t w111 = (    cd_11) * (    yd) * (    xd);

        /* derivatives: cd to c/c0/c1 */
        // 00
        const scalar_t cd_c_00  =             1 / (c1_00 - c0_00 + eps);
        const scalar_t cd_c0_00 = - (1 - cd_00) / (c1_00 - c0_00 + eps);
        const scalar_t cd_c1_00 = - (    cd_00) / (c1_00 - c0_00 + eps);
        // 01
        const scalar_t cd_c_01  =             1 / (c1_01 - c0_01 + eps);
        const scalar_t cd_c0_01 = - (1 - cd_01) / (c1_01 - c0_01 + eps);
        const scalar_t cd_c1_01 = - (    cd_01) / (c1_01 - c0_01 + eps);
        // 10
        const scalar_t cd_c_10  =             1 / (c1_10 - c0_10 + eps);
        const scalar_t cd_c0_10 = - (1 - cd_10) / (c1_10 - c0_10 + eps);
        const scalar_t cd_c1_10 = - (    cd_10) / (c1_10 - c0_10 + eps);
        // 11
        const scalar_t cd_c_11  =             1 / (c1_11 - c0_11 + eps);
        const scalar_t cd_c0_11 = - (1 - cd_11) / (c1_11 - c0_11 + eps);
        const scalar_t cd_c1_11 = - (    cd_11) / (c1_11 - c0_11 + eps);

        /* derivatives: w to cd */
        const scalar_t w000_cd = - (1 - yd) * (1 - xd);
        const scalar_t w100_cd =   (1 - yd) * (1 - xd);
        const scalar_t w010_cd = - (    yd) * (1 - xd);
        const scalar_t w110_cd =   (    yd) * (1 - xd);
        const scalar_t w001_cd = - (1 - yd) * (    xd);
        const scalar_t w101_cd =   (1 - yd) * (    xd);
        const scalar_t w011_cd = - (    yd) * (    xd);
        const scalar_t w111_cd =   (    yd) * (    xd);

        /* derivatives: w to yd */
        const scalar_t w000_yd = - (1 - cd_00) * (1 - xd);
        const scalar_t w100_yd = - (    cd_00) * (1 - xd);
        const scalar_t w010_yd =   (1 - cd_10) * (1 - xd);
        const scalar_t w110_yd =   (    cd_10) * (1 - xd);
        const scalar_t w001_yd = - (1 - cd_01) * (    xd);
        const scalar_t w101_yd = - (    cd_01) * (    xd);
        const scalar_t w011_yd =   (1 - cd_11) * (    xd);
        const scalar_t w111_yd =   (    cd_11) * (    xd);

        /* derivatives: w to xd */
        const scalar_t w000_xd = - (1 - cd_00) * (1 - yd);
        const scalar_t w100_xd = - (    cd_00) * (1 - yd);
        const scalar_t w010_xd = - (1 - cd_10) * (    yd);
        const scalar_t w110_xd = - (    cd_10) * (    yd);
        const scalar_t w001_xd =   (1 - cd_01) * (1 - yd);
        const scalar_t w101_xd =   (    cd_01) * (1 - yd);
        const scalar_t w011_xd =   (1 - cd_11) * (    yd);
        const scalar_t w111_xd =   (    cd_11) * (    yd);

        for (int i = 0; i < num_channels; ++i) {
            // grad_output
            scalar_t grad_o_ = grad_output[index + height * width * i];

            /* compute gradient of lut */
            grad_lut[id000 + stride_lut_3 * i] += grad_o_ * w000;
            grad_lut[id100 + stride_lut_3 * i] += grad_o_ * w100;
            grad_lut[id010 + stride_lut_3 * i] += grad_o_ * w010;
            grad_lut[id110 + stride_lut_3 * i] += grad_o_ * w110;
            grad_lut[id001 + stride_lut_3 * i] += grad_o_ * w001;
            grad_lut[id101 + stride_lut_3 * i] += grad_o_ * w101;
            grad_lut[id011 + stride_lut_3 * i] += grad_o_ * w011;
            grad_lut[id111 + stride_lut_3 * i] += grad_o_ * w111;

            /* retrieve LUT values */
            const scalar_t lut000 = data_lut[id000 + stride_lut_3 * i];
            const scalar_t lut100 = data_lut[id100 + stride_lut_3 * i];
            const scalar_t lut010 = data_lut[id010 + stride_lut_3 * i];
            const scalar_t lut110 = data_lut[id110 + stride_lut_3 * i];
            const scalar_t lut001 = data_lut[id001 + stride_lut_3 * i];
            const scalar_t lut101 = data_lut[id101 + stride_lut_3 * i];
            const scalar_t lut011 = data_lut[id011 + stride_lut_3 * i];
            const scalar_t lut111 = data_lut[id111 + stride_lut_3 * i];

            /* compute gradient contributions for each corner's cd */
            const scalar_t grad_cd_00 = grad_o_ * (w000_cd * lut000 + w100_cd * lut100);
            const scalar_t grad_cd_01 = grad_o_ * (w001_cd * lut001 + w101_cd * lut101);
            const scalar_t grad_cd_10 = grad_o_ * (w010_cd * lut010 + w110_cd * lut110);
            const scalar_t grad_cd_11 = grad_o_ * (w011_cd * lut011 + w111_cd * lut111);

            /* compute gradient for input coordinate c */
            grad_inp[index + height * width * 2] +=
                grad_cd_00 * cd_c_00 +
                grad_cd_01 * cd_c_01 +
                grad_cd_10 * cd_c_10 +
                grad_cd_11 * cd_c_11;

            /* compute gradient for vertices */
            // 00
            grad_ver[(yid    ) * stride_ver_2 + (xid    ) * stride_c + cid_00    ] += grad_cd_00 * cd_c0_00;
            grad_ver[(yid    ) * stride_ver_2 + (xid    ) * stride_c + cid_00 + 1] += grad_cd_00 * cd_c1_00;

            // 01
            grad_ver[(yid    ) * stride_ver_2 + (xid + 1) * stride_c + cid_01    ] += grad_cd_01 * cd_c0_01;
            grad_ver[(yid    ) * stride_ver_2 + (xid + 1) * stride_c + cid_01 + 1] += grad_cd_01 * cd_c1_01;

            // 10
            grad_ver[(yid + 1) * stride_ver_2 + (xid    ) * stride_c + cid_10    ] += grad_cd_10 * cd_c0_10;
            grad_ver[(yid + 1) * stride_ver_2 + (xid    ) * stride_c + cid_10 + 1] += grad_cd_10 * cd_c1_10;

            // 11
            grad_ver[(yid + 1) * stride_ver_2 + (xid + 1) * stride_c + cid_11    ] += grad_cd_11 * cd_c0_11;
            grad_ver[(yid + 1) * stride_ver_2 + (xid + 1) * stride_c + cid_11 + 1] += grad_cd_11 * cd_c1_11;

            /* compute gradient for y and x coordinates */
            scalar_t grad_yd = grad_o_ *
                (w000_yd * lut000 + w100_yd * lut100 +
                 w010_yd * lut010 + w110_yd * lut110 +
                 w001_yd * lut001 + w101_yd * lut101 +
                 w011_yd * lut011 + w111_yd * lut111);
            grad_inp[index + height * width    ] += grad_yd * (1.0 / size_bin_y);

            scalar_t grad_xd = grad_o_ *
                (w000_xd * lut000 + w100_xd * lut100 +
                 w010_xd * lut010 + w110_xd * lut110 +
                 w001_xd * lut001 + w101_xd * lut101 +
                 w011_xd * lut011 + w111_xd * lut111);
            grad_inp[index                    ] += grad_xd * (1.0 / size_bin_x);
        }
    }
}


template <typename scalar_t>
void adalut_transform_3d_cpu_forward_impl(
        const int n,
        const scalar_t* __restrict__ data_inp,    // (3, h, w)
        const scalar_t* __restrict__ data_lut,    // (c_lut, d_c, d_h, d_w)
        const scalar_t* __restrict__ data_ver_y,  // (w, d_c, d_h)
        const scalar_t* __restrict__ data_ver_x,  // (h, d_c, d_w)
        const scalar_t* __restrict__ data_ver_c,  // (h, d_w, d_c)
        const int height,
        const int width,
        const int stride_c,
        const int stride_h,
        const int stride_w,
        const int num_channels,
        scalar_t* __restrict__ data_col) {

    const static scalar_t eps = 1e-10;

    for (int index = 0; index < n; ++index) {

        /* retrieve (x, y, c) value of the pixel, data_inp (3, h, w) */
        const scalar_t x = data_inp[index];
        const scalar_t y = data_inp[index + height * width];
        const scalar_t c = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation vertices */
        const int32_t yid = clamp((int32_t)floor(y * (stride_h - 1)), 0, stride_h - 2);
        const int32_t xid = clamp((int32_t)floor(x * (stride_w - 1)), 0, stride_w - 2);
        const int32_t cid = clamp((int32_t)floor(c * (stride_c - 1)), 0, stride_c - 2);

        const int stride_ver_yc = stride_h * stride_c;
        const int stride_ver_xc = stride_w * stride_c;
        // height  data_ver_y (d_w, d_c, d_h)
        const int32_t yid_x0c0 = lower_bound(data_ver_y, (xid    ) * stride_ver_yc + (cid    ) * stride_h, (xid    ) * stride_ver_yc + (cid    ) * stride_h + stride_h, y);
        const int32_t yid_x0c1 = lower_bound(data_ver_y, (xid    ) * stride_ver_yc + (cid + 1) * stride_h, (xid    ) * stride_ver_yc + (cid + 1) * stride_h + stride_h, y);
        const int32_t yid_x1c0 = lower_bound(data_ver_y, (xid + 1) * stride_ver_yc + (cid    ) * stride_h, (xid + 1) * stride_ver_yc + (cid    ) * stride_h + stride_h, y);
        const int32_t yid_x1c1 = lower_bound(data_ver_y, (xid + 1) * stride_ver_yc + (cid + 1) * stride_h, (xid + 1) * stride_ver_yc + (cid + 1) * stride_h + stride_h, y);
        // width   data_ver_x (d_h, d_c, d_w)
        const int32_t xid_y0c0 = lower_bound(data_ver_x, (yid    ) * stride_ver_xc + (cid    ) * stride_w, (yid    ) * stride_ver_xc + (cid    ) * stride_w + stride_w, x);
        const int32_t xid_y0c1 = lower_bound(data_ver_x, (yid    ) * stride_ver_xc + (cid + 1) * stride_w, (yid    ) * stride_ver_xc + (cid + 1) * stride_w + stride_w, x);
        const int32_t xid_y1c0 = lower_bound(data_ver_x, (yid + 1) * stride_ver_xc + (cid    ) * stride_w, (yid + 1) * stride_ver_xc + (cid    ) * stride_w + stride_w, x);
        const int32_t xid_y1c1 = lower_bound(data_ver_x, (yid + 1) * stride_ver_xc + (cid + 1) * stride_w, (yid + 1) * stride_ver_xc + (cid + 1) * stride_w + stride_w, x);
        // color   data_ver_c (d_h, d_w, d_c)
        const int32_t cid_y0x0 = lower_bound(data_ver_c, (yid    ) * stride_ver_xc + (xid    ) * stride_c, (yid    ) * stride_ver_xc + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_y0x1 = lower_bound(data_ver_c, (yid    ) * stride_ver_xc + (xid + 1) * stride_c, (yid    ) * stride_ver_xc + (xid + 1) * stride_c + stride_c, c);
        const int32_t cid_y1x0 = lower_bound(data_ver_c, (yid + 1) * stride_ver_xc + (xid    ) * stride_c, (yid + 1) * stride_ver_xc + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_y1x1 = lower_bound(data_ver_c, (yid + 1) * stride_ver_xc + (xid + 1) * stride_c, (yid + 1) * stride_ver_xc + (xid + 1) * stride_c + stride_c, c);


        /* utility variables for indexing */
        const int stride_lut_2 = stride_h * stride_w;
        const int stride_lut_3 = stride_c * stride_lut_2;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation), lut (c_lut, d_c, d_h, d_w) */
        const int id_y0x0c0 = stride_lut_2 * (cid_y0x0    ) + stride_w * (yid_x0c0    ) + (xid_y0c0    );
        const int id_y0x0c1 = stride_lut_2 * (cid_y0x0 + 1) + stride_w * (yid_x0c1    ) + (xid_y0c1    );
        const int id_y1x0c0 = stride_lut_2 * (cid_y1x0    ) + stride_w * (yid_x0c0 + 1) + (xid_y1c0    );
        const int id_y1x0c1 = stride_lut_2 * (cid_y1x0 + 1) + stride_w * (yid_x0c1 + 1) + (xid_y1c1    );
        const int id_y0x1c0 = stride_lut_2 * (cid_y0x1    ) + stride_w * (yid_x1c0    ) + (xid_y0c0 + 1);
        const int id_y0x1c1 = stride_lut_2 * (cid_y0x1 + 1) + stride_w * (yid_x1c1    ) + (xid_y0c1 + 1);
        const int id_y1x1c0 = stride_lut_2 * (cid_y1x1    ) + stride_w * (yid_x1c0 + 1) + (xid_y1c0 + 1);
        const int id_y1x1c1 = stride_lut_2 * (cid_y1x1 + 1) + stride_w * (yid_x1c1 + 1) + (xid_y1c1 + 1);

        /* compute interpolation weights */
        // y  (d_w, d_c, d_h)
        const scalar_t y0_x0c0 = data_ver_y[(xid_y0c0    ) * stride_ver_yc + (cid_y0x0    ) * stride_h + yid_x0c0];
        const scalar_t y1_x0c0 = data_ver_y[(xid_y1c0    ) * stride_ver_yc + (cid_y1x0    ) * stride_h + yid_x0c0 + 1];
        const scalar_t y0_x0c1 = data_ver_y[(xid_y0c1    ) * stride_ver_yc + (cid_y0x0 + 1) * stride_h + yid_x0c1];
        const scalar_t y1_x0c1 = data_ver_y[(xid_y1c1    ) * stride_ver_yc + (cid_y1x0 + 1) * stride_h + yid_x0c1 + 1];
        const scalar_t y0_x1c0 = data_ver_y[(xid_y0c0 + 1) * stride_ver_yc + (cid_y0x1    ) * stride_h + yid_x1c0];
        const scalar_t y1_x1c0 = data_ver_y[(xid_y1c0 + 1) * stride_ver_yc + (cid_y1x1    ) * stride_h + yid_x1c0 + 1];
        const scalar_t y0_x1c1 = data_ver_y[(xid_y0c1 + 1) * stride_ver_yc + (cid_y0x1 + 1) * stride_h + yid_x1c1];
        const scalar_t y1_x1c1 = data_ver_y[(xid_y1c1 + 1) * stride_ver_yc + (cid_y1x1 + 1) * stride_h + yid_x1c1 + 1];
        // x  (d_h, d_c, d_w)
        const scalar_t x0_y0c0 = data_ver_x[(yid_x0c0    ) * stride_ver_xc + (cid_y0x0    ) * stride_w + xid_y0c0];
        const scalar_t x1_y0c0 = data_ver_x[(yid_x1c0    ) * stride_ver_xc + (cid_y0x1    ) * stride_w + xid_y0c0 + 1];
        const scalar_t x0_y0c1 = data_ver_x[(yid_x0c1    ) * stride_ver_xc + (cid_y0x0 + 1) * stride_w + xid_y0c1];
        const scalar_t x1_y0c1 = data_ver_x[(yid_x1c1    ) * stride_ver_xc + (cid_y0x1 + 1) * stride_w + xid_y0c1 + 1];
        const scalar_t x0_y1c0 = data_ver_x[(yid_x0c0 + 1) * stride_ver_xc + (cid_y1x0    ) * stride_w + xid_y1c0];
        const scalar_t x1_y1c0 = data_ver_x[(yid_x1c0 + 1) * stride_ver_xc + (cid_y1x1    ) * stride_w + xid_y1c0 + 1];
        const scalar_t x0_y1c1 = data_ver_x[(yid_x0c1 + 1) * stride_ver_xc + (cid_y1x0 + 1) * stride_w + xid_y1c1];
        const scalar_t x1_y1c1 = data_ver_x[(yid_x1c1 + 1) * stride_ver_xc + (cid_y1x1 + 1) * stride_w + xid_y1c1 + 1];
        // c  (d_h, d_w, d_c)
        const scalar_t c0_y0x0 = data_ver_c[(yid_x0c0    ) * stride_ver_xc + (xid_y0c0    ) * stride_c + cid_y0x0];
        const scalar_t c1_y0x0 = data_ver_c[(yid_x0c1    ) * stride_ver_xc + (xid_y0c1    ) * stride_c + cid_y0x0 + 1];
        const scalar_t c0_y0x1 = data_ver_c[(yid_x1c0    ) * stride_ver_xc + (xid_y0c0 + 1) * stride_c + cid_y0x1];
        const scalar_t c1_y0x1 = data_ver_c[(yid_x1c1    ) * stride_ver_xc + (xid_y0c1 + 1) * stride_c + cid_y0x1 + 1];
        const scalar_t c0_y1x0 = data_ver_c[(yid_x0c0 + 1) * stride_ver_xc + (xid_y1c0    ) * stride_c + cid_y1x0];
        const scalar_t c1_y1x0 = data_ver_c[(yid_x0c1 + 1) * stride_ver_xc + (xid_y1c1    ) * stride_c + cid_y1x0 + 1];
        const scalar_t c0_y1x1 = data_ver_c[(yid_x1c0 + 1) * stride_ver_xc + (xid_y1c0 + 1) * stride_c + cid_y1x1];
        const scalar_t c1_y1x1 = data_ver_c[(yid_x1c1 + 1) * stride_ver_xc + (xid_y1c1 + 1) * stride_c + cid_y1x1 + 1];

        const scalar_t yd_x0c0 = (y - y0_x0c0) / (y1_x0c0 - y0_x0c0 + eps);
        const scalar_t yd_x0c1 = (y - y0_x0c1) / (y1_x0c1 - y0_x0c1 + eps);
        const scalar_t yd_x1c0 = (y - y0_x1c0) / (y1_x1c0 - y0_x1c0 + eps);
        const scalar_t yd_x1c1 = (y - y0_x1c1) / (y1_x1c1 - y0_x1c1 + eps);

        const scalar_t xd_y0c0 = (x - x0_y0c0) / (x1_y0c0 - x0_y0c0 + eps);
        const scalar_t xd_y0c1 = (x - x0_y0c1) / (x1_y0c1 - x0_y0c1 + eps);
        const scalar_t xd_y1c0 = (x - x0_y1c0) / (x1_y1c0 - x0_y1c0 + eps);
        const scalar_t xd_y1c1 = (x - x0_y1c1) / (x1_y1c1 - x0_y1c1 + eps);

        const scalar_t cd_y0x0 = (c - c0_y0x0) / (c1_y0x0 - c0_y0x0 + eps);
        const scalar_t cd_y0x1 = (c - c0_y0x1) / (c1_y0x1 - c0_y0x1 + eps);
        const scalar_t cd_y1x0 = (c - c0_y1x0) / (c1_y1x0 - c0_y1x0 + eps);
        const scalar_t cd_y1x1 = (c - c0_y1x1) / (c1_y1x1 - c0_y1x1 + eps);


        const scalar_t w_y0x0c0 = (1 - yd_x0c0) * (1 - xd_y0c0) * (1 - cd_y0x0);
        const scalar_t w_y0x0c1 = (1 - yd_x0c1) * (1 - xd_y0c1) * (    cd_y0x0);
        const scalar_t w_y0x1c0 = (1 - yd_x1c0) * (    xd_y0c0) * (1 - cd_y0x1);
        const scalar_t w_y0x1c1 = (1 - yd_x1c1) * (    xd_y0c1) * (    cd_y0x1);
        const scalar_t w_y1x0c0 = (    yd_x0c0) * (1 - xd_y1c0) * (1 - cd_y1x0);
        const scalar_t w_y1x0c1 = (    yd_x0c1) * (1 - xd_y1c1) * (    cd_y1x0);
        const scalar_t w_y1x1c0 = (    yd_x1c0) * (    xd_y1c0) * (1 - cd_y1x1);
        const scalar_t w_y1x1c1 = (    yd_x1c1) * (    xd_y1c1) * (    cd_y1x1);

        /* Execute the interpolation */
        for (int i = 0; i < num_channels; ++i) {
            data_col[index + height * width * i] =
                w_y0x0c0 * data_lut[id_y0x0c0 + stride_lut_3 * i] + w_y0x0c1 * data_lut[id_y0x0c1 + stride_lut_3 * i] +
                w_y0x1c0 * data_lut[id_y0x1c0 + stride_lut_3 * i] + w_y0x1c1 * data_lut[id_y0x1c1 + stride_lut_3 * i] +
                w_y1x0c0 * data_lut[id_y1x0c0 + stride_lut_3 * i] + w_y1x0c1 * data_lut[id_y1x0c1 + stride_lut_3 * i] +
                w_y1x1c0 * data_lut[id_y1x1c0 + stride_lut_3 * i] + w_y1x1c1 * data_lut[id_y1x1c1 + stride_lut_3 * i];
        }
    }
}


template <typename scalar_t>
void adalut_transform_3d_cpu_backward_impl(
        const int n,
        const scalar_t* __restrict__ grad_output,
        const scalar_t* __restrict__ data_inp,    // (3, h, w)
        const scalar_t* __restrict__ data_lut,    // (c_lut, d_c, d_h, d_w)
        const scalar_t* __restrict__ data_ver_y,  // (d_w, d_c, d_h)
        const scalar_t* __restrict__ data_ver_x,  // (d_h, d_c, d_w)
        const scalar_t* __restrict__ data_ver_c,  // (d_h, d_w, d_c)
        const int height,
        const int width,
        const int stride_c,
        const int stride_h,
        const int stride_w,
        const int num_channels,
        scalar_t* __restrict__ grad_inp,
        scalar_t* __restrict__ grad_lut,
        scalar_t* __restrict__ grad_ver_y,
        scalar_t* __restrict__ grad_ver_x,
        scalar_t* __restrict__ grad_ver_c) {

    const static scalar_t eps = 1e-10;

    for (int index = 0; index < n; ++index) {

        /* retrieve (x, y, c) value of the pixel, data_inp (3, h, w) */
        const scalar_t x = data_inp[index];
        const scalar_t y = data_inp[index + height * width];
        const scalar_t c = data_inp[index + height * width * 2];

        /* retrieve index of the interpolation verticess */
        const int32_t yid = clamp((int32_t)floor(y * (stride_h - 1)), 0, stride_h - 2);
        const int32_t xid = clamp((int32_t)floor(x * (stride_w - 1)), 0, stride_w - 2);
        const int32_t cid = clamp((int32_t)floor(c * (stride_c - 1)), 0, stride_c - 2);

        const int stride_ver_yc = stride_h * stride_c;
        const int stride_ver_xc = stride_w * stride_c;
        // height  data_ver_y (d_w, d_c, d_h)
        const int32_t yid_x0c0 = lower_bound(data_ver_y, (xid    ) * stride_ver_yc + (cid    ) * stride_h, (xid    ) * stride_ver_yc + (cid    ) * stride_h + stride_h, y);
        const int32_t yid_x0c1 = lower_bound(data_ver_y, (xid    ) * stride_ver_yc + (cid + 1) * stride_h, (xid    ) * stride_ver_yc + (cid + 1) * stride_h + stride_h, y);
        const int32_t yid_x1c0 = lower_bound(data_ver_y, (xid + 1) * stride_ver_yc + (cid    ) * stride_h, (xid + 1) * stride_ver_yc + (cid    ) * stride_h + stride_h, y);
        const int32_t yid_x1c1 = lower_bound(data_ver_y, (xid + 1) * stride_ver_yc + (cid + 1) * stride_h, (xid + 1) * stride_ver_yc + (cid + 1) * stride_h + stride_h, y);
        // width   data_ver_x (d_h, d_c, d_w)
        const int32_t xid_y0c0 = lower_bound(data_ver_x, (yid    ) * stride_ver_xc + (cid    ) * stride_w, (yid    ) * stride_ver_xc + (cid    ) * stride_w + stride_w, x);
        const int32_t xid_y0c1 = lower_bound(data_ver_x, (yid    ) * stride_ver_xc + (cid + 1) * stride_w, (yid    ) * stride_ver_xc + (cid + 1) * stride_w + stride_w, x);
        const int32_t xid_y1c0 = lower_bound(data_ver_x, (yid + 1) * stride_ver_xc + (cid    ) * stride_w, (yid + 1) * stride_ver_xc + (cid    ) * stride_w + stride_w, x);
        const int32_t xid_y1c1 = lower_bound(data_ver_x, (yid + 1) * stride_ver_xc + (cid + 1) * stride_w, (yid + 1) * stride_ver_xc + (cid + 1) * stride_w + stride_w, x);
        // color   data_ver_c (d_h, d_w, d_c)
        const int32_t cid_y0x0 = lower_bound(data_ver_c, (yid    ) * stride_ver_xc + (xid    ) * stride_c, (yid    ) * stride_ver_xc + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_y0x1 = lower_bound(data_ver_c, (yid    ) * stride_ver_xc + (xid + 1) * stride_c, (yid    ) * stride_ver_xc + (xid + 1) * stride_c + stride_c, c);
        const int32_t cid_y1x0 = lower_bound(data_ver_c, (yid + 1) * stride_ver_xc + (xid    ) * stride_c, (yid + 1) * stride_ver_xc + (xid    ) * stride_c + stride_c, c);
        const int32_t cid_y1x1 = lower_bound(data_ver_c, (yid + 1) * stride_ver_xc + (xid + 1) * stride_c, (yid + 1) * stride_ver_xc + (xid + 1) * stride_c + stride_c, c);


        /* utility variables for indexing */
        const int stride_lut_2 = stride_h * stride_w;
        const int stride_lut_3 = stride_c * stride_lut_2;

        /* retrieve the interpolation verticess (number of 8 in case of trilinear interpolation), lut (c_lut, d_c, d_h, d_w) */
        const int id_y0x0c0 = stride_lut_2 * (cid_y0x0    ) + stride_w * (yid_x0c0    ) + (xid_y0c0    );
        const int id_y0x0c1 = stride_lut_2 * (cid_y0x0 + 1) + stride_w * (yid_x0c1    ) + (xid_y0c1    );
        const int id_y1x0c0 = stride_lut_2 * (cid_y1x0    ) + stride_w * (yid_x0c0 + 1) + (xid_y1c0    );
        const int id_y1x0c1 = stride_lut_2 * (cid_y1x0 + 1) + stride_w * (yid_x0c1 + 1) + (xid_y1c1    );
        const int id_y0x1c0 = stride_lut_2 * (cid_y0x1    ) + stride_w * (yid_x1c0    ) + (xid_y0c0 + 1);
        const int id_y0x1c1 = stride_lut_2 * (cid_y0x1 + 1) + stride_w * (yid_x1c1    ) + (xid_y0c1 + 1);
        const int id_y1x1c0 = stride_lut_2 * (cid_y1x1    ) + stride_w * (yid_x1c0 + 1) + (xid_y1c0 + 1);
        const int id_y1x1c1 = stride_lut_2 * (cid_y1x1 + 1) + stride_w * (yid_x1c1 + 1) + (xid_y1c1 + 1);

        /* compute interpolation weights */
        // y  (d_w, d_c, d_h)
        const scalar_t y0_x0c0 = data_ver_y[(xid_y0c0    ) * stride_ver_yc + (cid_y0x0    ) * stride_h + yid_x0c0];
        const scalar_t y1_x0c0 = data_ver_y[(xid_y1c0    ) * stride_ver_yc + (cid_y1x0    ) * stride_h + yid_x0c0 + 1];
        const scalar_t y0_x0c1 = data_ver_y[(xid_y0c1    ) * stride_ver_yc + (cid_y0x0 + 1) * stride_h + yid_x0c1];
        const scalar_t y1_x0c1 = data_ver_y[(xid_y1c1    ) * stride_ver_yc + (cid_y1x0 + 1) * stride_h + yid_x0c1 + 1];
        const scalar_t y0_x1c0 = data_ver_y[(xid_y0c0 + 1) * stride_ver_yc + (cid_y0x1    ) * stride_h + yid_x1c0];
        const scalar_t y1_x1c0 = data_ver_y[(xid_y1c0 + 1) * stride_ver_yc + (cid_y1x1    ) * stride_h + yid_x1c0 + 1];
        const scalar_t y0_x1c1 = data_ver_y[(xid_y0c1 + 1) * stride_ver_yc + (cid_y0x1 + 1) * stride_h + yid_x1c1];
        const scalar_t y1_x1c1 = data_ver_y[(xid_y1c1 + 1) * stride_ver_yc + (cid_y1x1 + 1) * stride_h + yid_x1c1 + 1];
        // x  (d_h, d_c, d_w)
        const scalar_t x0_y0c0 = data_ver_x[(yid_x0c0    ) * stride_ver_xc + (cid_y0x0    ) * stride_w + xid_y0c0];
        const scalar_t x1_y0c0 = data_ver_x[(yid_x1c0    ) * stride_ver_xc + (cid_y0x1    ) * stride_w + xid_y0c0 + 1];
        const scalar_t x0_y0c1 = data_ver_x[(yid_x0c1    ) * stride_ver_xc + (cid_y0x0 + 1) * stride_w + xid_y0c1];
        const scalar_t x1_y0c1 = data_ver_x[(yid_x1c1    ) * stride_ver_xc + (cid_y0x1 + 1) * stride_w + xid_y0c1 + 1];
        const scalar_t x0_y1c0 = data_ver_x[(yid_x0c0 + 1) * stride_ver_xc + (cid_y1x0    ) * stride_w + xid_y1c0];
        const scalar_t x1_y1c0 = data_ver_x[(yid_x1c0 + 1) * stride_ver_xc + (cid_y1x1    ) * stride_w + xid_y1c0 + 1];
        const scalar_t x0_y1c1 = data_ver_x[(yid_x0c1 + 1) * stride_ver_xc + (cid_y1x0 + 1) * stride_w + xid_y1c1];
        const scalar_t x1_y1c1 = data_ver_x[(yid_x1c1 + 1) * stride_ver_xc + (cid_y1x1 + 1) * stride_w + xid_y1c1 + 1];
        // c  (d_h, d_w, d_c)
        const scalar_t c0_y0x0 = data_ver_c[(yid_x0c0    ) * stride_ver_xc + (xid_y0c0    ) * stride_c + cid_y0x0];
        const scalar_t c1_y0x0 = data_ver_c[(yid_x0c1    ) * stride_ver_xc + (xid_y0c1    ) * stride_c + cid_y0x0 + 1];
        const scalar_t c0_y0x1 = data_ver_c[(yid_x1c0    ) * stride_ver_xc + (xid_y0c0 + 1) * stride_c + cid_y0x1];
        const scalar_t c1_y0x1 = data_ver_c[(yid_x1c1    ) * stride_ver_xc + (xid_y0c1 + 1) * stride_c + cid_y0x1 + 1];
        const scalar_t c0_y1x0 = data_ver_c[(yid_x0c0 + 1) * stride_ver_xc + (xid_y1c0    ) * stride_c + cid_y1x0];
        const scalar_t c1_y1x0 = data_ver_c[(yid_x0c1 + 1) * stride_ver_xc + (xid_y1c1    ) * stride_c + cid_y1x0 + 1];
        const scalar_t c0_y1x1 = data_ver_c[(yid_x1c0 + 1) * stride_ver_xc + (xid_y1c0 + 1) * stride_c + cid_y1x1];
        const scalar_t c1_y1x1 = data_ver_c[(yid_x1c1 + 1) * stride_ver_xc + (xid_y1c1 + 1) * stride_c + cid_y1x1 + 1];

        const scalar_t yd_x0c0 = (y - y0_x0c0) / (y1_x0c0 - y0_x0c0 + eps);
        const scalar_t yd_x0c1 = (y - y0_x0c1) / (y1_x0c1 - y0_x0c1 + eps);
        const scalar_t yd_x1c0 = (y - y0_x1c0) / (y1_x1c0 - y0_x1c0 + eps);
        const scalar_t yd_x1c1 = (y - y0_x1c1) / (y1_x1c1 - y0_x1c1 + eps);

        const scalar_t xd_y0c0 = (x - x0_y0c0) / (x1_y0c0 - x0_y0c0 + eps);
        const scalar_t xd_y0c1 = (x - x0_y0c1) / (x1_y0c1 - x0_y0c1 + eps);
        const scalar_t xd_y1c0 = (x - x0_y1c0) / (x1_y1c0 - x0_y1c0 + eps);
        const scalar_t xd_y1c1 = (x - x0_y1c1) / (x1_y1c1 - x0_y1c1 + eps);

        const scalar_t cd_y0x0 = (c - c0_y0x0) / (c1_y0x0 - c0_y0x0 + eps);
        const scalar_t cd_y0x1 = (c - c0_y0x1) / (c1_y0x1 - c0_y0x1 + eps);
        const scalar_t cd_y1x0 = (c - c0_y1x0) / (c1_y1x0 - c0_y1x0 + eps);
        const scalar_t cd_y1x1 = (c - c0_y1x1) / (c1_y1x1 - c0_y1x1 + eps);


        const scalar_t w_y0x0c0 = (1 - yd_x0c0) * (1 - xd_y0c0) * (1 - cd_y0x0);
        const scalar_t w_y0x0c1 = (1 - yd_x0c1) * (1 - xd_y0c1) * (    cd_y0x0);
        const scalar_t w_y0x1c0 = (1 - yd_x1c0) * (    xd_y0c0) * (1 - cd_y0x1);
        const scalar_t w_y0x1c1 = (1 - yd_x1c1) * (    xd_y0c1) * (    cd_y0x1);
        const scalar_t w_y1x0c0 = (    yd_x0c0) * (1 - xd_y1c0) * (1 - cd_y1x0);
        const scalar_t w_y1x0c1 = (    yd_x0c1) * (1 - xd_y1c1) * (    cd_y1x0);
        const scalar_t w_y1x1c0 = (    yd_x1c0) * (    xd_y1c0) * (1 - cd_y1x1);
        const scalar_t w_y1x1c1 = (    yd_x1c1) * (    xd_y1c1) * (    cd_y1x1);

        /* derivatives: yd to y/y0/y1 */
        // x0c0
        const scalar_t yd_y_x0c0  =               1 / (y1_x0c0 - y0_x0c0 + eps);
        const scalar_t yd_y0_x0c0 = - (1 - yd_x0c0) / (y1_x0c0 - y0_x0c0 + eps);
        const scalar_t yd_y1_x0c0 = - (    yd_x0c0) / (y1_x0c0 - y0_x0c0 + eps);
        // x0c1
        const scalar_t yd_y_x0c1  =               1 / (y1_x0c1 - y0_x0c1 + eps);
        const scalar_t yd_y0_x0c1 = - (1 - yd_x0c1) / (y1_x0c1 - y0_x0c1 + eps);
        const scalar_t yd_y1_x0c1 = - (    yd_x0c1) / (y1_x0c1 - y0_x0c1 + eps);
        // x1c0
        const scalar_t yd_y_x1c0  =               1 / (y1_x1c0 - y0_x1c0 + eps);
        const scalar_t yd_y0_x1c0 = - (1 - yd_x1c0) / (y1_x1c0 - y0_x1c0 + eps);
        const scalar_t yd_y1_x1c0 = - (    yd_x1c0) / (y1_x1c0 - y0_x1c0 + eps);
        // x1c1
        const scalar_t yd_y_x1c1  =               1 / (y1_x1c1 - y0_x1c1 + eps);
        const scalar_t yd_y0_x1c1 = - (1 - yd_x1c1) / (y1_x1c1 - y0_x1c1 + eps);
        const scalar_t yd_y1_x1c1 = - (    yd_x1c1) / (y1_x1c1 - y0_x1c1 + eps);

        /* derivatives: xd to x/x0/x1 */
        // y0c0
        const scalar_t xd_x_y0c0  =               1 / (x1_y0c0 - x0_y0c0 + eps);
        const scalar_t xd_x0_y0c0 = - (1 - xd_y0c0) / (x1_y0c0 - x0_y0c0 + eps);
        const scalar_t xd_x1_y0c0 = - (    xd_y0c0) / (x1_y0c0 - x0_y0c0 + eps);
        // y0c1
        const scalar_t xd_x_y0c1  =               1 / (x1_y0c1 - x0_y0c1 + eps);
        const scalar_t xd_x0_y0c1 = - (1 - xd_y0c1) / (x1_y0c1 - x0_y0c1 + eps);
        const scalar_t xd_x1_y0c1 = - (    xd_y0c1) / (x1_y0c1 - x0_y0c1 + eps);
        // y1c0
        const scalar_t xd_x_y1c0  =               1 / (x1_y1c0 - x0_y1c0 + eps);
        const scalar_t xd_x0_y1c0 = - (1 - xd_y1c0) / (x1_y1c0 - x0_y1c0 + eps);
        const scalar_t xd_x1_y1c0 = - (    xd_y1c0) / (x1_y1c0 - x0_y1c0 + eps);
        // y1c1
        const scalar_t xd_x_y1c1  =               1 / (x1_y1c1 - x0_y1c1 + eps);
        const scalar_t xd_x0_y1c1 = - (1 - xd_y1c1) / (x1_y1c1 - x0_y1c1 + eps);
        const scalar_t xd_x1_y1c1 = - (    xd_y1c1) / (x1_y1c1 - x0_y1c1 + eps);

        /* derivatives: cd to c/c0/c1 */
        // y0x0
        const scalar_t cd_c_y0x0  =               1 / (c1_y0x0 - c0_y0x0 + eps);
        const scalar_t cd_c0_y0x0 = - (1 - cd_y0x0) / (c1_y0x0 - c0_y0x0 + eps);
        const scalar_t cd_c1_y0x0 = - (    cd_y0x0) / (c1_y0x0 - c0_y0x0 + eps);
        // y0x1
        const scalar_t cd_c_y0x1  =               1 / (c1_y0x1 - c0_y0x1 + eps);
        const scalar_t cd_c0_y0x1 = - (1 - cd_y0x1) / (c1_y0x1 - c0_y0x1 + eps);
        const scalar_t cd_c1_y0x1 = - (    cd_y0x1) / (c1_y0x1 - c0_y0x1 + eps);
        // y1x0
        const scalar_t cd_c_y1x0  =               1 / (c1_y1x0 - c0_y1x0 + eps);
        const scalar_t cd_c0_y1x0 = - (1 - cd_y1x0) / (c1_y1x0 - c0_y1x0 + eps);
        const scalar_t cd_c1_y1x0 = - (    cd_y1x0) / (c1_y1x0 - c0_y1x0 + eps);
        // y1x1
        const scalar_t cd_c_y1x1  =               1 / (c1_y1x1 - c0_y1x1 + eps);
        const scalar_t cd_c0_y1x1 = - (1 - cd_y1x1) / (c1_y1x1 - c0_y1x1 + eps);
        const scalar_t cd_c1_y1x1 = - (    cd_y1x1) / (c1_y1x1 - c0_y1x1 + eps);

        /* derivatives: w to yd */
        const scalar_t w_y0x0c0_yd = - (1 - cd_y0x0) * (1 - xd_y0c0);
        const scalar_t w_y0x0c1_yd = - (    cd_y0x0) * (1 - xd_y0c1);
        const scalar_t w_y1x0c0_yd =   (1 - cd_y1x0) * (1 - xd_y1c0);
        const scalar_t w_y1x0c1_yd =   (    cd_y1x0) * (1 - xd_y1c1);
        const scalar_t w_y0x1c0_yd = - (1 - cd_y0x1) * (    xd_y0c0);
        const scalar_t w_y0x1c1_yd = - (    cd_y0x1) * (    xd_y0c1);
        const scalar_t w_y1x1c0_yd =   (1 - cd_y1x1) * (    xd_y1c0);
        const scalar_t w_y1x1c1_yd =   (    cd_y1x1) * (    xd_y1c1);
        /* derivatives: w to xd */
        const scalar_t w_y0x0c0_xd = - (1 - cd_y0x0) * (1 - yd_x0c0);
        const scalar_t w_y0x0c1_xd = - (    cd_y0x0) * (1 - yd_x0c1);
        const scalar_t w_y1x0c0_xd = - (1 - cd_y1x0) * (    yd_x0c0);
        const scalar_t w_y1x0c1_xd = - (    cd_y1x0) * (    yd_x0c1);
        const scalar_t w_y0x1c0_xd =   (1 - cd_y0x1) * (1 - yd_x1c0);
        const scalar_t w_y0x1c1_xd =   (    cd_y0x1) * (1 - yd_x1c1);
        const scalar_t w_y1x1c0_xd =   (1 - cd_y1x1) * (    yd_x1c0);
        const scalar_t w_y1x1c1_xd =   (    cd_y1x1) * (    yd_x1c1);
        /* derivatives: w to cd */
        const scalar_t w_y0x0c0_cd = - (1 - yd_x0c0) * (1 - xd_y0c0);
        const scalar_t w_y0x0c1_cd =   (1 - yd_x0c1) * (1 - xd_y0c1);
        const scalar_t w_y1x0c0_cd = - (    yd_x0c0) * (1 - xd_y1c0);
        const scalar_t w_y1x0c1_cd =   (    yd_x0c1) * (1 - xd_y1c1);
        const scalar_t w_y0x1c0_cd = - (1 - yd_x1c0) * (    xd_y0c0);
        const scalar_t w_y0x1c1_cd =   (1 - yd_x1c1) * (    xd_y0c1);
        const scalar_t w_y1x1c0_cd = - (    yd_x1c0) * (    xd_y1c0);
        const scalar_t w_y1x1c1_cd =   (    yd_x1c1) * (    xd_y1c1);

        for (int i = 0; i < num_channels; ++i) {
            // grad_output
            scalar_t grad_o_ = grad_output[index + height * width * i];

            /* compute gradient of lut */
            grad_lut[id_y0x0c0 + stride_lut_3 * i] += grad_o_ * w_y0x0c0;
            grad_lut[id_y1x0c0 + stride_lut_3 * i] += grad_o_ * w_y1x0c0;
            grad_lut[id_y0x1c0 + stride_lut_3 * i] += grad_o_ * w_y0x1c0;
            grad_lut[id_y1x1c0 + stride_lut_3 * i] += grad_o_ * w_y1x1c0;
            grad_lut[id_y0x0c1 + stride_lut_3 * i] += grad_o_ * w_y0x0c1;
            grad_lut[id_y1x0c1 + stride_lut_3 * i] += grad_o_ * w_y1x0c1;
            grad_lut[id_y0x1c1 + stride_lut_3 * i] += grad_o_ * w_y0x1c1;
            grad_lut[id_y1x1c1 + stride_lut_3 * i] += grad_o_ * w_y1x1c1;

            /* retrieve LUT values */
            const scalar_t lut_y0x0c0 = data_lut[id_y0x0c0 + stride_lut_3 * i];
            const scalar_t lut_y1x0c0 = data_lut[id_y1x0c0 + stride_lut_3 * i];
            const scalar_t lut_y0x1c0 = data_lut[id_y0x1c0 + stride_lut_3 * i];
            const scalar_t lut_y1x1c0 = data_lut[id_y1x1c0 + stride_lut_3 * i];
            const scalar_t lut_y0x0c1 = data_lut[id_y0x0c1 + stride_lut_3 * i];
            const scalar_t lut_y1x0c1 = data_lut[id_y1x0c1 + stride_lut_3 * i];
            const scalar_t lut_y0x1c1 = data_lut[id_y0x1c1 + stride_lut_3 * i];
            const scalar_t lut_y1x1c1 = data_lut[id_y1x1c1 + stride_lut_3 * i];

            /* compute gradient contributions for each corner's */
            // yd
            const scalar_t grad_yd_x0c0 = grad_o_ * (w_y0x0c0_yd * lut_y0x0c0 + w_y1x0c0_yd * lut_y1x0c0);
            const scalar_t grad_yd_x0c1 = grad_o_ * (w_y0x0c1_yd * lut_y0x0c1 + w_y1x0c1_yd * lut_y1x0c1);
            const scalar_t grad_yd_x1c0 = grad_o_ * (w_y0x1c0_yd * lut_y0x1c0 + w_y1x1c0_yd * lut_y1x1c0);
            const scalar_t grad_yd_x1c1 = grad_o_ * (w_y0x1c1_yd * lut_y0x1c1 + w_y1x1c1_yd * lut_y1x1c1);
            // xd
            const scalar_t grad_xd_y0c0 = grad_o_ * (w_y0x0c0_xd * lut_y0x0c0 + w_y0x1c0_xd * lut_y0x1c0);
            const scalar_t grad_xd_y0c1 = grad_o_ * (w_y0x0c1_xd * lut_y0x0c1 + w_y0x1c1_xd * lut_y0x1c1);
            const scalar_t grad_xd_y1c0 = grad_o_ * (w_y1x0c0_xd * lut_y1x0c0 + w_y1x1c0_xd * lut_y1x1c0);
            const scalar_t grad_xd_y1c1 = grad_o_ * (w_y1x0c1_xd * lut_y1x0c1 + w_y1x1c1_xd * lut_y1x1c1);
            // cd
            const scalar_t grad_cd_y0x0 = grad_o_ * (w_y0x0c0_cd * lut_y0x0c0 + w_y0x0c1_cd * lut_y0x0c1);
            const scalar_t grad_cd_y0x1 = grad_o_ * (w_y0x1c0_cd * lut_y0x1c0 + w_y0x1c1_cd * lut_y0x1c1);
            const scalar_t grad_cd_y1x0 = grad_o_ * (w_y1x0c0_cd * lut_y1x0c0 + w_y1x0c1_cd * lut_y1x0c1);
            const scalar_t grad_cd_y1x1 = grad_o_ * (w_y1x1c0_cd * lut_y1x1c0 + w_y1x1c1_cd * lut_y1x1c1);

            /* compute gradient for input coordinate*/
            // y
            grad_inp[index + height * width    ] +=
                grad_yd_x0c0 * yd_y_x0c0 +
                grad_yd_x0c1 * yd_y_x0c1 +
                grad_yd_x1c0 * yd_y_x1c0 +
                grad_yd_x1c1 * yd_y_x1c1;
            // x
            grad_inp[index                     ] +=
                grad_xd_y0c0 * xd_x_y0c0 +
                grad_xd_y0c1 * xd_x_y0c1 +
                grad_xd_y1c0 * xd_x_y1c0 +
                grad_xd_y1c1 * xd_x_y1c1;
            // c
            grad_inp[index + height * width * 2] +=
                grad_cd_y0x0 * cd_c_y0x0 +
                grad_cd_y0x1 * cd_c_y0x1 +
                grad_cd_y1x0 * cd_c_y1x0 +
                grad_cd_y1x1 * cd_c_y1x1;

            /* compute gradient for vertices */
            // y  [w, c, h]
            grad_ver_y[(xid_y0c0    ) * stride_ver_yc + (cid_y0x0    ) * stride_h + yid_x0c0    ] += grad_yd_x0c0 * yd_y0_x0c0;
            grad_ver_y[(xid_y1c0    ) * stride_ver_yc + (cid_y1x0    ) * stride_h + yid_x0c0 + 1] += grad_yd_x0c0 * yd_y1_x0c0;
            grad_ver_y[(xid_y0c1    ) * stride_ver_yc + (cid_y0x0 + 1) * stride_h + yid_x0c1    ] += grad_yd_x0c1 * yd_y0_x0c1;
            grad_ver_y[(xid_y1c1    ) * stride_ver_yc + (cid_y1x0 + 1) * stride_h + yid_x0c1 + 1] += grad_yd_x0c1 * yd_y1_x0c1;
            grad_ver_y[(xid_y0c0 + 1) * stride_ver_yc + (cid_y0x1    ) * stride_h + yid_x1c0    ] += grad_yd_x1c0 * yd_y0_x1c0;
            grad_ver_y[(xid_y1c0 + 1) * stride_ver_yc + (cid_y1x1    ) * stride_h + yid_x1c0 + 1] += grad_yd_x1c0 * yd_y1_x1c0;
            grad_ver_y[(xid_y0c1 + 1) * stride_ver_yc + (cid_y0x1 + 1) * stride_h + yid_x1c1    ] += grad_yd_x1c1 * yd_y0_x1c1;
            grad_ver_y[(xid_y1c1 + 1) * stride_ver_yc + (cid_y1x1 + 1) * stride_h + yid_x1c1 + 1] += grad_yd_x1c1 * yd_y1_x1c1;
            // x  [h, c, w]
            grad_ver_x[(yid_x0c0    ) * stride_ver_xc + (cid_y0x0    ) * stride_w + xid_y0c0    ] += grad_xd_y0c0 * xd_x0_y0c0;
            grad_ver_x[(yid_x1c0    ) * stride_ver_xc + (cid_y0x1    ) * stride_w + xid_y0c0 + 1] += grad_xd_y0c0 * xd_x1_y0c0;
            grad_ver_x[(yid_x0c1    ) * stride_ver_xc + (cid_y0x0 + 1) * stride_w + xid_y0c1    ] += grad_xd_y0c1 * xd_x0_y0c1;
            grad_ver_x[(yid_x1c1    ) * stride_ver_xc + (cid_y0x1 + 1) * stride_w + xid_y0c1 + 1] += grad_xd_y0c1 * xd_x1_y0c1;
            grad_ver_x[(yid_x0c0 + 1) * stride_ver_xc + (cid_y1x0    ) * stride_w + xid_y1c0    ] += grad_xd_y1c0 * xd_x0_y1c0;
            grad_ver_x[(yid_x1c0 + 1) * stride_ver_xc + (cid_y1x1    ) * stride_w + xid_y1c0 + 1] += grad_xd_y1c0 * xd_x1_y1c0;
            grad_ver_x[(yid_x0c1 + 1) * stride_ver_xc + (cid_y1x0 + 1) * stride_w + xid_y1c1    ] += grad_xd_y1c1 * xd_x0_y1c1;
            grad_ver_x[(yid_x1c1 + 1) * stride_ver_xc + (cid_y1x1 + 1) * stride_w + xid_y1c1 + 1] += grad_xd_y1c1 * xd_x1_y1c1;
            // c  [h, w, c]
            grad_ver_c[(yid_x0c0    ) * stride_ver_xc + (xid_y0c0    ) * stride_c + cid_y0x0    ] += grad_cd_y0x0 * cd_c0_y0x0;
            grad_ver_c[(yid_x0c1    ) * stride_ver_xc + (xid_y0c1    ) * stride_c + cid_y0x0 + 1] += grad_cd_y0x0 * cd_c1_y0x0;
            grad_ver_c[(yid_x1c0    ) * stride_ver_xc + (xid_y0c0 + 1) * stride_c + cid_y0x1    ] += grad_cd_y0x1 * cd_c0_y0x1;
            grad_ver_c[(yid_x1c1    ) * stride_ver_xc + (xid_y0c1 + 1) * stride_c + cid_y0x1 + 1] += grad_cd_y0x1 * cd_c1_y0x1;
            grad_ver_c[(yid_x0c0 + 1) * stride_ver_xc + (xid_y1c0    ) * stride_c + cid_y1x0    ] += grad_cd_y1x0 * cd_c0_y1x0;
            grad_ver_c[(yid_x0c1 + 1) * stride_ver_xc + (xid_y1c1    ) * stride_c + cid_y1x0 + 1] += grad_cd_y1x0 * cd_c1_y1x0;
            grad_ver_c[(yid_x1c0 + 1) * stride_ver_xc + (xid_y1c0 + 1) * stride_c + cid_y1x1    ] += grad_cd_y1x1 * cd_c0_y1x1;
            grad_ver_c[(yid_x1c1 + 1) * stride_ver_xc + (xid_y1c1 + 1) * stride_c + cid_y1x1 + 1] += grad_cd_y1x1 * cd_c1_y1x1;
        }
    }
}



void lut_transform_cpu_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor output) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_lut   = lut.size(2);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "lut_transform_cpu_forward", ([&] {
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                scalar_t *data_col = output[elt].data_ptr<scalar_t>();

                lut_transform_3d_cpu_forward_impl(
                    num_kernels, data_inp, data_lut,
                    height, width, stride_lut, num_channels,
                    data_col);
            }));
    }
}


void lut_transform_cpu_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_lut   = lut.size(2);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "lut_transform_cpu_backward", ([&] {
                const scalar_t *grad_out = grad_output[elt].data_ptr<scalar_t>();
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                scalar_t *grad_inp_  = grad_inp[elt].data_ptr<scalar_t>();
                scalar_t *grad_lut_ = grad_lut[elt].data_ptr<scalar_t>();

                lut_transform_3d_cpu_backward_impl(
                    num_kernels, grad_out, data_inp, data_lut,
                    height, width, stride_lut, num_channels,
                    grad_inp_, grad_lut_);
            }));
    }
}


void ailut_transform_cpu_forward(
    const torch::Tensor &input,     // (b, c_img, h, w)
    const torch::Tensor &lut,       // (b, c_lut, d, d, d)
    const torch::Tensor &vertices,  // (b, c_lut, d)
    torch::Tensor output) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_lut   = lut.size(2);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "ailut_transform_cpu_forward", ([&] {
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                const scalar_t *data_anc = vertices[elt].data_ptr<scalar_t>();
                scalar_t *data_col = output[elt].data_ptr<scalar_t>();

                ailut_transform_3d_cpu_forward_impl(
                    num_kernels, data_inp, data_lut, data_anc,
                    height, width, stride_lut, num_channels,
                    data_col);
            }));
    }
}


void ailut_transform_cpu_backward(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut, const torch::Tensor &vertices,
    torch::Tensor grad_inp, torch::Tensor grad_lut, torch::Tensor grad_ver) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_lut   = lut.size(2);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "ailut_transform_cpu_backward", ([&] {
                const scalar_t *grad_out = grad_output[elt].data_ptr<scalar_t>();
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                const scalar_t *data_anc = vertices[elt].data_ptr<scalar_t>();
                scalar_t *grad_inp_  = grad_inp[elt].data_ptr<scalar_t>();
                scalar_t *grad_lut_ = grad_lut[elt].data_ptr<scalar_t>();
                scalar_t *grad_ver_ = grad_ver[elt].data_ptr<scalar_t>();

                ailut_transform_3d_cpu_backward_impl(
                    num_kernels, grad_out, data_inp, data_lut, data_anc,
                    height, width, stride_lut, num_channels,
                    grad_inp_, grad_lut_, grad_ver_);
            }));
    }
}

void poslut_transform_cpu_forward(
    const torch::Tensor &input,     // (b, 3, h, w)  3: coord_w, coord_h, color_value
    const torch::Tensor &lut,       // (b, c_lut, d_c, d_h, d_w)
    const torch::Tensor &vertices,  // (b, d_h, d_w, d_c)
    torch::Tensor output) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_c   = lut.size(2);
    int stride_h   = lut.size(3);
    int stride_w   = lut.size(4);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "poslut_transform_cpu_forward", ([&] {
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver = vertices[elt].data_ptr<scalar_t>();
                scalar_t *data_col = output[elt].data_ptr<scalar_t>();

                poslut_transform_3d_cpu_forward_impl(
                    num_kernels, data_inp, data_lut, data_ver,
                    height, width, stride_c, stride_h, stride_w, num_channels,
                    data_col);
            }));
    }
}


void poslut_transform_cpu_backward(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut, const torch::Tensor &vertices,
    torch::Tensor grad_inp, torch::Tensor grad_lut, torch::Tensor grad_ver) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_c   = lut.size(2);
    int stride_h   = lut.size(3);
    int stride_w   = lut.size(4);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "poslut_transform_cpu_backward", ([&] {
                const scalar_t *grad_out = grad_output[elt].data_ptr<scalar_t>();
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver = vertices[elt].data_ptr<scalar_t>();
                scalar_t *grad_inp_  = grad_inp[elt].data_ptr<scalar_t>();
                scalar_t *grad_lut_ = grad_lut[elt].data_ptr<scalar_t>();
                scalar_t *grad_ver_ = grad_ver[elt].data_ptr<scalar_t>();

                poslut_transform_3d_cpu_backward_impl(
                    num_kernels, grad_out, data_inp, data_lut, data_ver,
                    height, width, stride_c, stride_h, stride_w, num_channels,
                    grad_inp_, grad_lut_, grad_ver_);
            }));
    }
}

void adalut_transform_cpu_forward(
    const torch::Tensor &input,       // (b, 3, h, w)  3: coord_w, coord_h, color_value
    const torch::Tensor &lut,         // (b, c_lut, d_c, d_h, d_w)
    const torch::Tensor &vertices_y,  // (b, d_w, d_c, d_h)
    const torch::Tensor &vertices_x,  // (b, d_h, d_c, d_w)
    const torch::Tensor &vertices_c,  // (b, d_h, d_w, d_c)
    torch::Tensor output) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_c     = lut.size(2);
    int stride_h     = lut.size(3);
    int stride_w     = lut.size(4);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "adalut_transform_cpu_forward", ([&] {
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver_y = vertices_y[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver_x = vertices_x[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver_c = vertices_c[elt].data_ptr<scalar_t>();
                scalar_t *data_col = output[elt].data_ptr<scalar_t>();
                adalut_transform_3d_cpu_forward_impl(
                    num_kernels, data_inp, data_lut, data_ver_y, data_ver_x, data_ver_c,
                    height, width, stride_c, stride_h, stride_w, num_channels,
                    data_col);
            }));
    }
}

void adalut_transform_cpu_backward(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y, const torch::Tensor &vertices_x, const torch::Tensor &vertices_c,
    torch::Tensor grad_inp, torch::Tensor grad_lut,
    torch::Tensor grad_ver_y, torch::Tensor grad_ver_x, torch::Tensor grad_ver_c) {

    /* retrieve some meta-information of the input tensors */
    int batch_size = input.size(0);
    int height     = input.size(2);
    int width      = input.size(3);

    int num_channels = lut.size(1);
    int stride_c   = lut.size(2);
    int stride_h   = lut.size(3);
    int stride_w   = lut.size(4);

    int num_kernels = height * width;

    for (int elt = 0; elt < batch_size; ++elt) {
        AT_DISPATCH_FLOATING_TYPES(
            input.scalar_type(), "adalut_transform_cpu_backward", ([&] {
                const scalar_t *grad_out = grad_output[elt].data_ptr<scalar_t>();
                const scalar_t *data_inp = input[elt].data_ptr<scalar_t>();
                const scalar_t *data_lut = lut[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver_y_ = vertices_y[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver_x_ = vertices_x[elt].data_ptr<scalar_t>();
                const scalar_t *data_ver_c_ = vertices_c[elt].data_ptr<scalar_t>();
                scalar_t *grad_inp_  = grad_inp[elt].data_ptr<scalar_t>();
                scalar_t *grad_lut_ = grad_lut[elt].data_ptr<scalar_t>();
                scalar_t *grad_ver_y_ = grad_ver_y[elt].data_ptr<scalar_t>();
                scalar_t *grad_ver_x_ = grad_ver_x[elt].data_ptr<scalar_t>();
                scalar_t *grad_ver_c_ = grad_ver_c[elt].data_ptr<scalar_t>();

                adalut_transform_3d_cpu_backward_impl(
                    num_kernels, grad_out, data_inp, data_lut, data_ver_y_, data_ver_x_, data_ver_c_,
                    height, width, stride_c, stride_h, stride_w, num_channels,
                    grad_inp_, grad_lut_, grad_ver_y_, grad_ver_x_, grad_ver_c_);
            }));
    }
}