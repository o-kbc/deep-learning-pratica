"""Dados do exemplo de Transformers (numpy puro), usados na animação e no notebook.

Frase: "o gato comeu o peixe porque ele tinha fome"  ->  quem é "ele"?

Para que a explicação seja visual, as consultas (Q) e chaves (K) são vetores 2D
escolhidos "a mão" (como se fossem aprendidos). Os valores (V) são cores RGB:
assim a saída da atenção (uma mistura ponderada dos V) vira uma cor misturada.
Todo o resto (produto escalar, softmax, soma ponderada) é calculado de verdade.
"""
import numpy as np

TOKENS = ["o", "gato", "comeu", "o", "peixe", "porque", "ele", "tinha", "fome"]
N = len(TOKENS)
D_EMB = 6

# O que cada palavra "oferece" (K) e "procura" (Q), como ângulos de vetores 2D unitários
_ang_k = [200, 0, 120, 200, 60, 250, 260, 120, 80]
_ang_q = [20, 120, 10, 55, 150, 120, 0, 0, 120]
K = np.array([[np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))] for a in _ang_k])
Q = np.array([[np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))] for a in _ang_q])

# Valores (V): uma cor por palavra (substantivos quentes, verbos vermelhos, ...)
V = np.array([(0.55, 0.55, 0.65), (1.00, 0.60, 0.10), (0.90, 0.15, 0.20), (0.55, 0.55, 0.65),
              (0.15, 0.55, 1.00), (0.60, 0.40, 0.80), (0.10, 0.90, 0.80), (0.90, 0.25, 0.45),
              (0.80, 0.90, 0.20)])

TEMP = 4.0          # "força" do produto escalar
DIST = 0.15         # penalidade por distância (palavras próximas se enxergam melhor)


def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def embeddings(seed=0):
    """Embeddings 'de mentirinha' (N x D_EMB), fixos, para ilustrar."""
    return np.random.default_rng(seed).uniform(-1, 1, (N, D_EMB))


def pos_encoding(n=N, d=D_EMB, base=30):
    """Codificação posicional senoidal (Vaswani et al., 2017): ondas de seno/cosseno de frequências diferentes.

    O artigo usa base=10000. Aqui usamos base=30 só porque temos 9 posições e 6 dimensões: com 10000
    quase todas as linhas ficariam constantes e a periodicidade não apareceria no desenho.
    """
    pe = np.zeros((n, d))
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    pe[:, 0::2] = np.sin(pos / base ** (i / d))
    pe[:, 1::2] = np.cos(pos / base ** (i / d))
    return pe


def scores(head=0):
    """Pontuações (N x N): linha i = o quanto a palavra i olha para cada palavra j."""
    idx = np.arange(N)
    dist = np.abs(idx[:, None] - idx[None, :])
    if head == 0:                                   # cabeça 1: "sujeito / objeto" (Q·K)
        return TEMP * (Q @ K.T) - DIST * dist
    if head == 1:                                   # cabeça 2: olha a palavra anterior
        return -2.5 * np.abs(idx[None, :] - (idx[:, None] - 1))
    return -3.0 * dist                              # cabeça 3: olha a si mesma


def atencao(head=0):
    return softmax(scores(head))


def saida(head=0):
    """Saída da atenção: para cada palavra, soma dos V ponderada pelos pesos."""
    return atencao(head) @ V


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    for h in range(3):
        print("cabeça", h + 1); print(atencao(h))
