#include <torch/extension.h>

/* CUDA Forward Declarations */

void LutTransformForwardCUDAKernelLauncher(
    const torch::Tensor &input, const torch::Tensor &lut, torch::Tensor output);


void LutTransformBackwardCUDAKernelLauncher(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut, torch::Tensor grad_inp, torch::Tensor grad_lut);


void AiLutTransformForwardCUDAKernelLauncher(
    const torch::Tensor &input, const torch::Tensor &lut,
    const torch::Tensor &vertices, torch::Tensor output);


void AiLutTransformBackwardCUDAKernelLauncher(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut, const torch::Tensor &vertices,
    torch::Tensor grad_inp, torch::Tensor grad_lut, torch::Tensor grad_ver);


void PosLutTransformForwardCUDAKernelLauncher(
    const torch::Tensor &input, const torch::Tensor &lut,
    const torch::Tensor &vertices, torch::Tensor output);


void PosLutTransformBackwardCUDAKernelLauncher(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut, const torch::Tensor &vertices,
    torch::Tensor grad_inp, torch::Tensor grad_lut, torch::Tensor grad_ver);


void AdaLutTransformForwardCUDAKernelLauncher(
    const torch::Tensor &input, const torch::Tensor &lut,
    const torch::Tensor &vertices_y, const torch::Tensor &vertices_x, const torch::Tensor &vertices_c, torch::Tensor output);


void AdaLutTransformBackwardCUDAKernelLauncher(
    const torch::Tensor &grad_output, const torch::Tensor &input,
    const torch::Tensor &lut, const torch::Tensor &vertices_y, const torch::Tensor &vertices_x, const torch::Tensor &vertices_c,
    torch::Tensor grad_inp, torch::Tensor grad_lut, torch::Tensor grad_ver_y, torch::Tensor grad_ver_x, torch::Tensor grad_ver_c);


void lut_transform_cuda_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor output) {

    LutTransformForwardCUDAKernelLauncher(input, lut, output);
}


void lut_transform_cuda_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut) {

    LutTransformBackwardCUDAKernelLauncher(
        grad_output, input, lut, grad_inp, grad_lut);
}


void ailut_transform_cuda_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor output) {

    AiLutTransformForwardCUDAKernelLauncher(input, lut, vertices, output);
}


void ailut_transform_cuda_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver) {

    AiLutTransformBackwardCUDAKernelLauncher(
        grad_output, input, lut, vertices, grad_inp, grad_lut, grad_ver);
}


void poslut_transform_cuda_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor output) {

    PosLutTransformForwardCUDAKernelLauncher(input, lut, vertices, output);
}


void poslut_transform_cuda_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver) {

    PosLutTransformBackwardCUDAKernelLauncher(
        grad_output, input, lut, vertices, grad_inp, grad_lut, grad_ver);
}


void adalut_transform_cuda_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y,
    const torch::Tensor &vertices_x,
    const torch::Tensor &vertices_c,
    torch::Tensor output) {

    AdaLutTransformForwardCUDAKernelLauncher(input, lut, vertices_y, vertices_x, vertices_c, output);
}


void adalut_transform_cuda_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y,
    const torch::Tensor &vertices_x,
    const torch::Tensor &vertices_c,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver_y,
    torch::Tensor grad_ver_x,
    torch::Tensor grad_ver_c) {

    AdaLutTransformBackwardCUDAKernelLauncher(
        grad_output, input, lut, vertices_y, vertices_x, vertices_c, grad_inp, grad_lut, grad_ver_y, grad_ver_x, grad_ver_c);
}


void lut_transform_cpu_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor output);


void lut_transform_cpu_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut);


void ailut_transform_cpu_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor output);


void ailut_transform_cpu_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver);


void poslut_transform_cpu_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor output);


void poslut_transform_cpu_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver);


void adalut_transform_cpu_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y,
    const torch::Tensor &vertices_x,
    const torch::Tensor &vertices_c,
    torch::Tensor output);


void adalut_transform_cpu_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y,
    const torch::Tensor &vertices_x,
    const torch::Tensor &vertices_c,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver_y,
    torch::Tensor grad_ver_x,
    torch::Tensor grad_ver_c);


/* C++ Interfaces */
#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)


void lut_transform_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor output) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(output);

        lut_transform_cuda_forward(input, lut, output);
    } else {
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(output);

        lut_transform_cpu_forward(input, lut, output);
    }
}


void lut_transform_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(grad_output);
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(grad_inp);
        CHECK_INPUT(grad_lut);

        lut_transform_cuda_backward(grad_output, input, lut, grad_inp, grad_lut);
    } else {
        CHECK_CONTIGUOUS(grad_output);
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(grad_inp);
        CHECK_CONTIGUOUS(grad_lut);

        lut_transform_cpu_backward(grad_output, input, lut, grad_inp, grad_lut);
    }
}


void ailut_transform_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor output) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(vertices);
        CHECK_INPUT(output);

        ailut_transform_cuda_forward(input, lut, vertices, output);
    } else {
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(vertices);
        CHECK_CONTIGUOUS(output);

        ailut_transform_cpu_forward(input, lut, vertices, output);
    }
}


void ailut_transform_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(grad_output);
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(vertices);
        CHECK_INPUT(grad_inp);
        CHECK_INPUT(grad_lut);
        CHECK_INPUT(grad_ver);

        ailut_transform_cuda_backward(grad_output, input, lut, vertices, grad_inp, grad_lut, grad_ver);
    } else {
        CHECK_CONTIGUOUS(grad_output);
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(vertices);
        CHECK_CONTIGUOUS(grad_inp);
        CHECK_CONTIGUOUS(grad_lut);
        CHECK_CONTIGUOUS(grad_ver);

        ailut_transform_cpu_backward(grad_output, input, lut, vertices, grad_inp, grad_lut, grad_ver);
    }
}


void poslut_transform_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor output) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(vertices);
        CHECK_INPUT(output);

        poslut_transform_cuda_forward(input, lut, vertices, output);
    } else {
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(vertices);
        CHECK_CONTIGUOUS(output);

        poslut_transform_cpu_forward(input, lut, vertices, output);
    }
}


void poslut_transform_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(grad_output);
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(vertices);
        CHECK_INPUT(grad_inp);
        CHECK_INPUT(grad_lut);
        CHECK_INPUT(grad_ver);

        poslut_transform_cuda_backward(grad_output, input, lut, vertices, grad_inp, grad_lut, grad_ver);
    } else {
        CHECK_CONTIGUOUS(grad_output);
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(vertices);
        CHECK_CONTIGUOUS(grad_inp);
        CHECK_CONTIGUOUS(grad_lut);
        CHECK_CONTIGUOUS(grad_ver);

        poslut_transform_cpu_backward(grad_output, input, lut, vertices, grad_inp, grad_lut, grad_ver);
    }
}

void adalut_transform_forward(
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y,
    const torch::Tensor &vertices_x,
    const torch::Tensor &vertices_c,
    torch::Tensor output) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(vertices_y);
        CHECK_INPUT(vertices_x);
        CHECK_INPUT(vertices_c);
        CHECK_INPUT(output);

        adalut_transform_cuda_forward(input, lut, vertices_y, vertices_x, vertices_c, output);
    } else {
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(vertices_y);
        CHECK_CONTIGUOUS(vertices_x);
        CHECK_CONTIGUOUS(vertices_c);
        CHECK_CONTIGUOUS(output);

        adalut_transform_cpu_forward(input, lut, vertices_y, vertices_x, vertices_c, output);
    }
}


void adalut_transform_backward(
    const torch::Tensor &grad_output,
    const torch::Tensor &input,
    const torch::Tensor &lut,
    const torch::Tensor &vertices_y,
    const torch::Tensor &vertices_x,
    const torch::Tensor &vertices_c,
    torch::Tensor grad_inp,
    torch::Tensor grad_lut,
    torch::Tensor grad_ver_y,
    torch::Tensor grad_ver_x,
    torch::Tensor grad_ver_c) {

    if (input.device().is_cuda()) {
        CHECK_INPUT(grad_output);
        CHECK_INPUT(input);
        CHECK_INPUT(lut);
        CHECK_INPUT(vertices_y);
        CHECK_INPUT(vertices_x);
        CHECK_INPUT(vertices_c);
        CHECK_INPUT(grad_inp);
        CHECK_INPUT(grad_lut);
        CHECK_INPUT(grad_ver_y);
        CHECK_INPUT(grad_ver_x);
        CHECK_INPUT(grad_ver_c);

        adalut_transform_cuda_backward(grad_output, input, lut, vertices_y, vertices_x, vertices_c, grad_inp, grad_lut, grad_ver_y, grad_ver_x, grad_ver_c);
    } else {
        CHECK_CONTIGUOUS(grad_output);
        CHECK_CONTIGUOUS(input);
        CHECK_CONTIGUOUS(lut);
        CHECK_CONTIGUOUS(vertices_y);
        CHECK_CONTIGUOUS(vertices_x);
        CHECK_CONTIGUOUS(vertices_c);
        CHECK_CONTIGUOUS(grad_inp);
        CHECK_CONTIGUOUS(grad_lut);
        CHECK_CONTIGUOUS(grad_ver_y);
        CHECK_CONTIGUOUS(grad_ver_x);
        CHECK_CONTIGUOUS(grad_ver_c);

        adalut_transform_cpu_backward(grad_output, input, lut, vertices_y, vertices_x, vertices_c, grad_inp, grad_lut, grad_ver_y, grad_ver_x, grad_ver_c);
    }
}

/* Interfaces Binding */
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lut_cforward", &lut_transform_forward, "Lut-Transform forward");
  m.def("lut_cbackward", &lut_transform_backward, "Lut-Transform backward");
  m.def("ailut_cforward", &ailut_transform_forward, "AiLut-Transform forward");
  m.def("ailut_cbackward", &ailut_transform_backward, "AiLut-Transform backward");
  m.def("poslut_cforward", &poslut_transform_forward, "PosLut-Transform forward");
  m.def("poslut_cbackward", &poslut_transform_backward, "PosLut-Transform backward");
  m.def("adalut_cforward", &adalut_transform_forward, "AdaLut-Transform forward");
  m.def("adalut_cbackward", &adalut_transform_backward, "AdaLut-Transform backward");
}

