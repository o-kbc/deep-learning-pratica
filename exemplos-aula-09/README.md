# Aula 09: aceleração em hardware e portabilidade mobile

| Pasta | Conteúdo |
|---|---|
| `aceleracao/aceleracao.ipynb` | CPU × GPU com e sem a cópia, cronômetro sincronizado, FP32 × FP16. |
| `portabilidade/portabilidade.ipynb` | Exportar um bloco leve para ONNX, `if` que congela no grafo, INT8 que encolhe a Linear e `ConvInteger` que o runtime recusa. |
| `kernels/kernels.ipynb` | `soma.cu` (uma thread por elemento) e `matmul.cu` (ingênuo contra o cuBLAS). |

Ordem sugerida: `aceleracao`, `kernels`, `portabilidade`. A aceleração mede o efeito do kernel; a portabilidade pergunta se o celular tem esse kernel.

Os notebooks já estão executados (com as saídas). Continuam a aula 06 (MobileNet) e a aula 07 (quantização, pruning, esparsidade): menos FLOPs e menos bits só viram tempo quando o hardware executa o operador certo.

## Dependências

```bash
pip install torch matplotlib onnx onnxruntime jupyter
```

O notebook de hardware usa GPU NVIDIA se houver (CUDA). Sem GPU, ele avisa e segue. O de kernels compila `soma.cu` e `matmul.cu` com o `nvcc` (a primeira vez leva cerca de um minuto). O de portabilidade roda em CPU. Os `.onnx` gerados estão no `.gitignore`.

## Referências

Os artigos citados nos notebooks estão em [`REFERENCIAS.md`](../REFERENCIAS.md), na raiz do repositório.
