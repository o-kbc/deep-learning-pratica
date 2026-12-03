"""Dados do exemplo de ViT (numpy puro): um foguete 64x64 desenhado por código."""
import numpy as np

IMG = 64
PATCH = 16
G = IMG // PATCH            # 4 x 4 patches
NP = G * G                  # 16 patches
D = 8                       # dimensão do embedding (de brincadeira; ViT-Base usa 768)
CLASSES = ["foguete", "avião", "míssil", "pássaro", "balão"]
LOGITS = np.array([4.3, 2.0, 1.6, 0.2, -0.4])


def foguete(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:IMG, 0:IMG].astype(float)
    img = np.zeros((IMG, IMG, 3))
    img[:] = np.array([12, 18, 50]) + (yy[..., None] / IMG) * np.array([18, 10, 30])      # céu noturno
    estrelas = rng.random((IMG, IMG)) > 0.985
    img[estrelas] = (230, 230, 255)
    cx = 32
    # corpo (elipse alongada)
    corpo = ((xx - cx) / 9.0) ** 2 + ((yy - 30) / 22.0) ** 2 <= 1
    img[corpo] = (235, 235, 245)
    img[corpo & (xx > cx + 3)] = (200, 205, 225)                                            # sombra lateral
    img[corpo & (yy < 14)] = (230, 60, 60)                                                  # nariz vermelho
    # janela
    jan = (xx - cx) ** 2 + (yy - 30) ** 2 <= 16
    img[((xx - cx) ** 2 + (yy - 30) ** 2 <= 22)] = (70, 80, 110)
    img[jan] = (120, 200, 255)
    # aletas
    for lado in (-1, 1):
        aleta = (lado * (xx - cx) >= 8) & (lado * (xx - cx) <= 8 + (yy - 38) * 0.7) & (yy >= 38) & (yy <= 50)
        img[aleta] = (230, 60, 60)
    # chama
    chama = ((xx - cx) / 5.0) ** 2 + ((yy - 55) / 7.0) ** 2 <= 1
    img[chama & (yy > 50)] = (255, 160, 40)
    img[((xx - cx) / 2.5) ** 2 + ((yy - 54) / 4.0) ** 2 <= 1] = (255, 240, 120)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def patches(img):
    """(64,64,3) -> (16,16,16,3): 16 patches de 16x16x3, em ordem de leitura (linha por linha)."""
    p = img.reshape(G, PATCH, G, PATCH, 3).swapaxes(1, 2)
    return p.reshape(NP, PATCH, PATCH, 3)


def achatar(p):
    """Cada patch vira uma lista de 16*16*3 = 768 números."""
    return p.reshape(len(p), -1)


def projecao(seed=0):
    """Matriz da projeção linear (768 -> D), aqui sorteada (no ViT real ela é aprendida)."""
    return np.random.default_rng(seed).normal(0, 1, (PATCH * PATCH * 3, D)) / np.sqrt(PATCH * PATCH * 3 / 4)


def embeddings_patches(img):
    x = achatar(patches(img)).astype(float) / 255 - 0.5
    return x @ projecao()


def pos_embedding(n=NP + 1, d=D, base=100):
    """Embedding de posição SENOIDAL (n, d): ondas de seno/cosseno de frequências diferentes (periódico).

    O ViT original APRENDE essa tabela (começa aleatória); a versão senoidal é uma alternativa fixa
    (usada, por exemplo, no MAE). Aqui usamos base=100 (em vez de 10000) só para as ondas ficarem
    visíveis em apenas 17 posições.
    """
    pe = np.zeros((n, d))
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    pe[:, 0::2] = np.sin(pos / base ** (i / d))
    pe[:, 1::2] = np.cos(pos / base ** (i / d))
    return pe


def objeto_por_patch(img):
    """Fração de pixels do patch que NÃO são céu (usada para ilustrar para onde o [CLS] olha)."""
    p = patches(img).astype(float)
    ceu = (p[..., 2] > 40) & (p[..., 0] < 40)
    return 1 - ceu.mean(axis=(1, 2))


def atencao_cls(img, temp=7.0):
    """Atenção 'ilustrativa' do token [CLS] sobre os 16 patches: mais peso onde há objeto."""
    o = objeto_por_patch(img)
    e = np.exp(temp * (o - o.max()))
    return e / e.sum()


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()
