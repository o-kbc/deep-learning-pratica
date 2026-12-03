# Aula 04 — Segmentação, Transformers e ViT

Para cada assunto há **um notebook** e **um vídeo** de animação. Assista ao vídeo antes de abrir o notebook: as figuras do notebook são quadros da animação.

| Assunto | Vídeo (assista primeiro) | Notebook |
|---|---|---|
| Segmentação (U-Net, IoU/Dice) | `segmentacao/animacao_segmentacao.mp4` | `segmentacao/segmentacao.ipynb` |
| Transformers (auto-atenção) | `transformers/animacao_transformers.mp4` | `transformers/transformers.ipynb` |
| ViT (Vision Transformer) | `vit/animacao_vit.mp4` | `vit/vit.ipynb` |
| **Extra:** ViTs modernos (DeiT, Swin, MAE, DINO, I-JEPA) | `vit_moderno/animacao_vit_moderno.mp4` | `vit_moderno/vit_moderno.ipynb` |

Ordem sugerida: segmentação → transformers → ViT → (extra) ViTs modernos. O ViT reaproveita o bloco do notebook de Transformers; o extra reaproveita o ViT. O notebook extra treina DINO e I-JEPA em miniatura no MNIST (~10 min na CPU).

## Dependências

```bash
pip install numpy matplotlib pillow torch torchvision jupyter
```

## Estrutura

- `*/dados_*.py`: dados e funções em numpy puro usados pelos notebooks (os mesmos que geraram as animações)
- `*/figuras/`: quadros da animação referenciados nos notebooks

Os notebooks já estão executados (com as saídas). Os de ViT e segmentação baixam pesos/dados na primeira execução (MNIST ~10 MB; LRASPP ~13 MB).

## Referências

Os artigos citados nos notebooks estão em [`REFERENCIAS.md`](../REFERENCIAS.md), na raiz do repositório.
