"""Dados da animação/notebook de ViTs modernos (DINO e I-JEPA). numpy puro; reaproveita o foguete do ViT."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vit"))
import numpy as np
import dados_vit as V

IMG = V.foguete()
G = V.G                              # 4x4 patches
ALVOS = [6, 7, 10, 11]               # patches (0-based) escondidos no exemplo do I-JEPA: o miolo do foguete
CONTEXTO = [i for i in range(V.NP) if i not in ALVOS]
K = 6                                # nº de "protótipos" (saídas) no exemplo do DINO


def visao(img, y, x, tam, saida=64):
    """Recorta um quadrado (y, x, tam) e amplia para saida x saida (vizinho mais próximo)."""
    idx = (np.arange(saida) * tam // saida)
    return img[y:y + tam][idx][:, x:x + tam][:, idx]


def softmax(z, t=1.0):
    e = np.exp((z - z.max()) / t)
    return e / e.sum()


# DINO: saídas (logits) de professor e aluno para duas visões do mesmo foguete
LOGITS_PROF = np.array([0.2, 3.0, 0.5, -0.3, 0.9, 0.1])
LOGITS_ALUNO0 = np.array([1.4, 0.6, 1.9, 0.9, 0.2, 1.1])


def prob_prof(t=0.4):
    return softmax(LOGITS_PROF, t)          # sharpening: temperatura baixa deixa a distribuição "pontuda"


def prob_aluno(prog, t=1.0):
    """Aluno no início do treino -> vai se aproximando do professor (prog de 0 a 1)."""
    return softmax((1 - prog) * LOGITS_ALUNO0 + prog * LOGITS_PROF, t)


# I-JEPA: representações (vetores) por patch
def repr_alvo():
    """Representações-alvo (16 x 8) do 'encoder alvo' (vê a imagem completa). Ilustrativas."""
    e = V.embeddings_patches(IMG)
    viz = np.zeros_like(e)
    for i in range(V.NP):
        r, c = divmod(i, G)
        vs = [(r + dr) * G + (c + dc) for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)] if 0 <= r + dr < G and 0 <= c + dc < G]
        viz[i] = e[vs].mean(0)
    return 0.6 * e + 0.4 * viz


def repr_prevista(prog, seed=3):
    """O que o preditor prevê para os patches-alvo: começa errado e se aproxima do alvo."""
    alvo = repr_alvo()[ALVOS]
    ruido = np.random.default_rng(seed).normal(0, 1.2 * np.abs(alvo).mean() * 2, alvo.shape)
    return alvo + (1 - prog) * ruido
