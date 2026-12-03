"""Dados sintéticos (numpy puro) usados na animação e no notebook de segmentação.

A "foto" é uma cena pequena (24x32 pixels) com céu, sol, grama, casa e árvore.
Como a cena é desenhada por nós, conhecemos a máscara verdadeira (ground truth).
"""
import numpy as np

CLASSES = ["céu", "grama", "casa", "árvore", "sol"]
CORES = np.array([(70, 130, 230), (60, 190, 90), (240, 150, 60), (20, 110, 60),
                  (255, 230, 50)], dtype=np.uint8)                                  # cor de cada classe na máscara
# Partes desenhadas na "foto" (parede, telhado e porta têm cores diferentes na foto, mas são todas "casa")
PARTES = ["céu", "grama", "parede", "telhado", "árvore", "sol", "porta"]
PARTE_PARA_CLASSE = np.array([0, 1, 2, 2, 3, 4, 2])
_BASE = np.array([(135, 190, 240), (80, 160, 70), (225, 205, 165), (175, 65, 55),
                  (35, 105, 50), (255, 225, 80), (110, 70, 40)], dtype=float)      # cor "de foto" de cada classe
H, W = 24, 32


def partes():
    """Matriz (24,32) com a PARTE de cada pixel (7 partes: parede, telhado, porta ... separadas)."""
    m = np.zeros((H, W), dtype=int)                       # 0 = céu
    yy, xx = np.mgrid[0:H, 0:W]
    m[yy >= 16] = 1                                       # grama
    m[(yy - 4) ** 2 + (xx - 27) ** 2 <= 3.2 ** 2] = 5     # sol
    m[(yy >= 11) & (yy <= 19) & (xx >= 6) & (xx <= 16)] = 2   # parede
    for y in range(6, 11):                                # telhado (triângulo)
        half = (y - 5) * 2
        m[y, 11 - half:11 + half + 1] = 3
    m[(yy >= 15) & (yy <= 19) & (xx >= 10) & (xx <= 12)] = 6  # porta
    m[(yy - 11) ** 2 + (xx - 24) ** 2 <= 3.6 ** 2] = 4    # copa da árvore
    m[14:20, 24:26] = 4                                   # tronco
    return m


def mascara():
    """Máscara verdadeira: matriz (24,32) com o número da classe (0..4) de cada pixel. Casa = 1 classe só."""
    return PARTE_PARA_CLASSE[partes()]


def imagem(m=None, seed=0):
    """Imagem RGB (24,32,3) com cara de foto: cor de cada parte + gradiente + ruído."""
    m = partes() if m is None else m
    rng = np.random.default_rng(seed)
    img = _BASE[m].copy()
    grad = np.linspace(1.1, 0.85, m.shape[0])[:, None, None]
    img = img * grad + rng.normal(0, 9, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def colorir(m):
    """Máscara (h,w) -> imagem RGB usando a paleta de classes."""
    return CORES[m]


def reduzir(m, f):
    """Reduz a máscara por um fator f (voto da maioria em cada bloco f x f)."""
    h, w = m.shape
    out = np.zeros((h // f, w // f), dtype=int)
    for i in range(h // f):
        for j in range(w // f):
            out[i, j] = np.bincount(m[i * f:(i + 1) * f, j * f:(j + 1) * f].ravel(), minlength=len(CLASSES)).argmax()
    return out


def ampliar(m, f):
    """Amplia por repetição de pixels (vizinho mais próximo), como faz um decoder simples."""
    return np.kron(m, np.ones((f, f), dtype=int))


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return (a & b).sum() / u if u else 1.0


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def probabilidades(m, seed=1, forca=3.0):
    """Probabilidades 'de mentirinha' (h,w,5): um classificador razoável, mas não perfeito."""
    rng = np.random.default_rng(seed)
    logits = forca * np.eye(len(CLASSES))[m] + rng.normal(0, 1.0, m.shape + (len(CLASSES),))
    return softmax(logits)


def dilatar(b, n=1):
    """Dilatação morfológica: cada pixel ligado 'engorda' n pixels (vizinhança em cruz)."""
    b = b.astype(bool)
    for _ in range(n):
        o = b.copy()
        o[1:] |= b[:-1]; o[:-1] |= b[1:]; o[:, 1:] |= b[:, :-1]; o[:, :-1] |= b[:, 1:]
        b = o
    return b


def erodir(b, n=1):
    """Erosão morfológica: o objeto 'emagrece' n pixels (a borda da imagem não conta como fundo)."""
    b = b.astype(bool)
    for _ in range(n):
        o = b.copy()
        o[1:] &= b[:-1]; o[:-1] &= b[1:]; o[:, 1:] &= b[:, :-1]; o[:, :-1] &= b[:, 1:]
        b = o
    return b


def contorno(b, n=1):
    """Gradiente morfológico de UMA classe (máscara binária): dilatação - erosão."""
    return dilatar(b, n) & ~erodir(b, n)


def borda(m, n=1):
    """Mapa de bordas de uma máscara de classes: junta o contorno (dilatação - erosão) de cada classe."""
    out = np.zeros(m.shape, dtype=bool)
    for c in np.unique(m):
        out |= contorno(m == c, n)
    return out


def pesos_borda(m, w=5.0, n=1):
    """Mapa de pesos da loss: 1 no interior dos objetos, w nas bordas."""
    return 1.0 + (w - 1.0) * borda(m, n)


# ---------------- NMS (Non-Maximum Suppression) ----------------
# Candidatos de um detector sobre a nossa cena: (x1, y1, x2, y2, score), em pixels da imagem 32x24.
# Vários candidatos sobrepostos para o MESMO objeto (casa, árvore, sol) + 1 falso positivo de score baixo.
CAIXAS = np.array([
    (2, 5, 20, 20, 0.95), (3, 6, 19, 19, 0.88), (1, 4, 21, 21, 0.75), (4, 6, 18, 19, 0.60),   # A-D: casa
    (20, 7, 29, 20, 0.90), (21, 8, 28, 19, 0.70),                                              # E-F: árvore
    (24, 1, 31, 8, 0.85),                                                                      # G: sol
    (0, 0, 6, 5, 0.20)], dtype=float)                                                          # H: falso positivo
NOMES_CAIXAS = list("ABCDEFGH")


def iou_caixas(a, b):
    """IoU entre duas caixas (x1, y1, x2, y2): interseção ÷ união, em áreas."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])            # canto superior esquerdo da interseção
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])            # canto inferior direito da interseção
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)          # se não se tocam, a área é 0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def nms_passos(caixas=CAIXAS, limiar_score=0.3, limiar_iou=0.5):
    """Executa o NMS registrando cada passo (usado pela animação).

    Devolve (descartadas_por_score, passos); cada passo = dict(escolhida, ious {idx: IoU}, suprimidas [idx]).
    """
    scores = caixas[:, 4]
    descartadas = [i for i in range(len(caixas)) if scores[i] < limiar_score]
    restantes = sorted([i for i in range(len(caixas)) if scores[i] >= limiar_score], key=lambda i: -scores[i])
    passos = []
    while restantes:
        melhor = restantes.pop(0)                                         # a de maior score
        ious = {i: iou_caixas(caixas[melhor], caixas[i]) for i in restantes}
        suprimidas = [i for i, v in ious.items() if v > limiar_iou]       # muito sobrepostas: descarta
        restantes = [i for i in restantes if i not in suprimidas]
        passos.append(dict(escolhida=melhor, ious=ious, suprimidas=suprimidas))
    return descartadas, passos


# ---------------- Upscaling (aumentar a resolução) ----------------
def upscale_vizinho(x, f=2):
    """Vizinho mais próximo: cada pixel é repetido f x f vezes (sem parâmetros)."""
    return np.kron(x, np.ones((f, f)))


def upscale_bilinear(x, f=2):
    """Bilinear: cada pixel novo é a média ponderada dos 4 vizinhos mais próximos (sem parâmetros).
    Mesma convenção do PyTorch (align_corners=False)."""
    h, w = x.shape
    ys = np.clip((np.arange(h * f) + 0.5) / f - 0.5, 0, h - 1)      # posição de cada pixel novo, em coordenadas da entrada
    xs = np.clip((np.arange(w * f) + 0.5) / f - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)       # vizinho de cima/esquerda
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)     # vizinho de baixo/direita
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]                   # pesos: quão perto de cada vizinho
    return (x[y0][:, x0] * (1 - wy) * (1 - wx) + x[y0][:, x1] * (1 - wy) * wx +
            x[y1][:, x0] * wy * (1 - wx) + x[y1][:, x1] * wy * wx)


def conv_transposta(x, k, stride=2):
    """Convolução transposta ('deconvolução'): cada pixel da entrada 'carimba' (valor x kernel) na saída;
    carimbos que se sobrepõem são somados. O kernel k é aprendido na rede real."""
    h, w = x.shape
    kh, kw = k.shape
    saida = np.zeros(((h - 1) * stride + kh, (w - 1) * stride + kw))
    for i in range(h):
        for j in range(w):
            saida[i * stride:i * stride + kh, j * stride:j * stride + kw] += x[i, j] * k
    return saida


# Exemplo usado na animação: entrada 4x4 e um kernel 2x2 "aprendido"
ENTRADA_UP = np.array([[1, 2, 4, 3], [2, 5, 6, 2], [3, 6, 8, 4], [1, 3, 5, 2]], dtype=float)
KERNEL_UP = np.array([[1.0, 0.6], [0.6, 0.3]])
