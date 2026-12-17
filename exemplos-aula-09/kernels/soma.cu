// Soma vetorial: uma thread por elemento.

#include <torch/extension.h>

// Cada thread acha o seu lugar e soma um elemento.
// i = (bloco * threads_por_bloco) + thread_dentro_do_bloco
// O if descarta as threads que sobram no último bloco.
__global__ void soma_kernel(const float* a, const float* b, float* c, int n) {
    int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// Roda na CPU: confere os tensores, lança o kernel e espera a GPU.
torch::Tensor soma(torch::Tensor a, torch::Tensor b) {
    // Sem isso o ponteiro não aponta para a memória da placa.
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a e b precisam estar na GPU");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "tensores contíguos");
    TORCH_CHECK(a.sizes() == b.sizes(), "mesmo formato");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "float32");

    auto c = torch::empty_like(a);  // c nasce na GPU, mesmo formato de a, sem preencher
    int n = a.numel();               // total de elementos do vetor
    int threads = 256;               // threads por bloco
    int blocos = (n + threads - 1) / threads;  // arredonda para cobrir o resto

    // <<<blocos, threads>>> é a grade. O Python segue sem esperar.
    soma_kernel<<<blocos, threads>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);

    // Segura a CPU até a fila da GPU esvaziar, senão c volta incompleto.
    cudaDeviceSynchronize();
    return c;
}

// O notebook chama soma(a, b) e recebe c.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("soma", &soma, "c = a + b");
}
