# Aula 06: convoluções separáveis, depth-wise e MobileNet

| Notebook | Conteúdo |
|---|---|
| `convolucoes_leves/convolucoes_leves.ipynb` | Convolução normal, separável por canais de entrada (`groups`), separável + 1×1, depth-wise separable. Experimento com o `load_digits` (0 contra 1) comparando pesos, multiplicações, tempo e curvas de treino de redes minúsculas. Código do Squeeze-and-Excitation. |
| `se/animacao_se.mp4` | Animação do Squeeze-and-Excitation: os canais R, G, B como "detectores de cor", squeeze, excitation, scale e por que cada imagem recebe volumes diferentes. |
| `mobilenet/mobilenet.ipynb` | Como funcionam a MobileNet V1, V2 e V3. MobileNetV3-small pré-treinada: `torchsummary`, onde ficam as depth-wise e os SE. Explicabilidade usando os pesos das camadas SE. |

Ordem: `convolucoes_leves`, depois o vídeo do SE, depois `mobilenet`. Os notebooks já estão executados (com as saídas).

## Dependências

```bash
pip install torch torchvision scikit-learn matplotlib pillow torchsummary jupyter
```

O notebook da MobileNet baixa os pesos pré-treinados (~10 MB) na primeira execução. As imagens de exemplo estão em `mobilenet/imagens/`.

## Material extra (não usado em aula)

Vídeos de animação sobre os mesmos assuntos: `separaveis/animacao_separaveis.mp4`, `depthwise/animacao_depthwise.mp4` e `mobilenet/animacao_mobilenet.mp4`.

## Referências

Os artigos citados nos notebooks estão em [`REFERENCIAS.md`](../REFERENCIAS.md), na raiz do repositório.
