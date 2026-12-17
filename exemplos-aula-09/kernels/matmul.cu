// Matmul ingênuo: uma thread escreve um elemento de C.
// O laço em k lê A e B na memória global, sem memória compartilhada.

#include <torch/extension.h>

// Cada thread fica com uma posição (linha, coluna) de C.
__global__ void matmul_kernel(const float* a, const float* b, float* c, int n) {
    // x anda na coluna, y anda na linha. A conta é a mesma da soma, nos dois eixos.
    int coluna = (blockIdx.x * blockDim.x) + threadIdx.x;
    int linha = (blockIdx.y * blockDim.y) + threadIdx.y;

    // O último bloco passa de N quando a matriz não fecha 16×16.
    if (linha >= n || coluna >= n) {
        return;
    }

    // Produto da linha de A pela coluna de B. Cada passo relê a memória global.
    float acc = 0.f;
    for (int k = 0; k < n; ++k) {
        acc += a[linha * n + k] * b[k * n + coluna];
    }
    c[linha * n + coluna] = acc;
}

// Roda na CPU: confere as matrizes, lança a grade e espera a GPU.
torch::Tensor matmul(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a e b precisam estar na GPU");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "tensores contíguos");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "float32");
    TORCH_CHECK(a.dim() == 2 && a.sizes() == b.sizes(), "duas matrizes N x N");
    TORCH_CHECK(a.size(0) == a.size(1), "matriz quadrada");

    auto c = torch::empty_like(a);  // C nasce na GPU, mesmo formato de A, sem preencher
    int n = a.size(0);               // lado N da matriz quadrada
    dim3 threads(16, 16);            // bloco 16×16
    dim3 blocos((n + 15) / 16, (n + 15) / 16);  // arredonda para cima nos dois eixos
    matmul_kernel<<<blocos, threads>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);

    // Sem esta espera o Python leria C antes do kernel terminar.
    cudaDeviceSynchronize();
    return c;
}

// O notebook chama matmul(a, b) e recebe C.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul", &matmul, "C = A @ B, uma thread por saída");
}
