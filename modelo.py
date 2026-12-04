# -*- coding: utf-8 -*-
"""Modelo Executor MoE: um transformador "decoder-only" em que cada bloco tem
uma camada de Mistura de Especialistas (MoE, do inglês Mixture of Experts).

Em vez de uma única rede grande tratando todos os tokens do mesmo jeito,
existem vários "experts" (pequenas redes) e um "roteador" que escolhe, para
cada token, os k experts mais adequados. Assim o modelo cresce em capacidade
sem crescer proporcionalmente no custo de cada token.

Camadas de cada bloco (da entrada para a saída):
    normalização -> atenção (os tokens "olham" os anteriores)
    normalização -> MoE (roteador + experts + 1 expert compartilhado)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tokenizador import BOS, EOS, PAD, VOCAB, Tokenizador


class RoPE(nn.Module):
    """Codificação rotativa de posição: permite treinar com tamanhos de texto
    diferentes em cada fase (64 -> 128 -> 256 tokens) sem mudar o modelo."""

    def __init__(self, dim_cabeca, max_seq=4096):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim_cabeca, 2).float() / dim_cabeca))
        t = torch.arange(max_seq).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x):
        # x: (lote, cabeças, tokens, dim_cabeça)
        T = x.shape[2]
        cos = self.cos[:T].to(x.dtype)[None, None]
        sin = self.sin[:T].to(x.dtype)[None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        saida = torch.empty_like(x)
        saida[..., 0::2] = x1 * cos - x2 * sin
        saida[..., 1::2] = x1 * sin + x2 * cos
        return saida


class Atencao(nn.Module):
    """Atenção com várias cabeças e máscara causal (só olha o passado)."""

    def __init__(self, cfg):
        super().__init__()
        dim = cfg["dim"]
        self.cabecas = cfg["cabecas"]
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(cfg["dropout"])
        self.rope = RoPE(dim // self.cabecas, max_seq=int(cfg.get("contexto_max", 4096)))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.cabecas, C // self.cabecas).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.drop(self.proj(y))


class Expert(nn.Module):
    """Uma pequena rede (entrada -> oculta -> saída)."""

    def __init__(self, cfg):
        super().__init__()
        self.e1 = nn.Linear(cfg["dim"], cfg["dim_ff"])
        self.e2 = nn.Linear(cfg["dim_ff"], cfg["dim"])
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        return self.drop(self.e2(F.gelu(self.e1(x))))


class MoE(nn.Module):
    """Roteador + N experts. Para cada token, só os k melhores experts trabalham.
    Há também um expert compartilhado, sempre ativo, que estabiliza o treino."""

    def __init__(self, cfg):
        super().__init__()
        self.n_experts = cfg["experts"]
        self.top_k = cfg["experts_por_token"]
        self.roteador = nn.Linear(cfg["dim"], self.n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(cfg) for _ in range(self.n_experts)])
        self.compartilhado = Expert(cfg)
        self.ultima_distribuicao = None   # uso de cada expert (só para diagnóstico)

    def forward(self, x):
        B, T, C = x.shape
        xf = x.reshape(-1, C)                              # (N, C)
        N = xf.shape[0]
        probs = self.roteador(xf).softmax(dim=-1)          # (N, E)
        top_p, top_i = probs.topk(self.top_k, dim=-1)      # (N, k)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        # Perda auxiliar: espalha os tokens entre os experts (evita que só
        # alguns experts sejam usados e o resto fique "morto").
        contagem = torch.zeros(self.n_experts, device=xf.device)
        contagem.scatter_add_(0, top_i.reshape(-1), torch.ones(top_i.numel(), device=xf.device))
        frac = contagem / (N * self.top_k)                 # fração enviada a cada expert
        self.ultima_distribuicao = frac.detach()
        aux = self.n_experts * (frac * probs.mean(dim=0)).sum()

        saida = torch.zeros_like(xf)
        for e, expert in enumerate(self.experts):
            sel = top_i == e                              # (N, k)
            mascara = sel.any(dim=-1)                     # (N,)
            if not bool(mascara.any()):
                continue
            idx = mascara.nonzero(as_tuple=True)[0]
            peso = (top_p * sel.to(top_p.dtype)).sum(dim=-1)[idx].unsqueeze(-1)
            saida.index_add_(0, idx, expert(xf[idx]) * peso)

        saida = saida + self.compartilhado(xf)            # expert sempre ativo
        return saida.view(B, T, C), aux


class Bloco(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg["dim"]
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Atencao(cfg)
        self.norm2 = nn.LayerNorm(dim)
        self.moe = MoE(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        y, aux = self.moe(self.norm2(x))
        x = x + y
        return x, aux


class ModeloMoE(nn.Module):
    def __init__(self, cfg, aux_coef=0.01, vocab=VOCAB):
        super().__init__()
        self.top_k = cfg["experts_por_token"]
        self.aux_coef = aux_coef
        self.emb = nn.Embedding(vocab, cfg["dim"])
        self.blocos = nn.ModuleList([Bloco(cfg) for _ in range(cfg["camadas"])])
        self.norm_final = nn.LayerNorm(cfg["dim"])
        self.saida = nn.Linear(cfg["dim"], vocab, bias=False)
        self.saida.weight = self.emb.weight     # amarra entrada e saída (menos parâmetros)
        self.ultima_perda_lm = None
        self.ultima_aux = None
        self.apply(self._iniciar)

    def _iniciar(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, alvos=None, pesos=None, checkpointar=False):
        """pesos (opcional): 1 nas posições em que o modelo é cobrado e 0 nas
        demais (linhas do usuário e linhas de resultado).
        checkpointar: refaz os cálculos no lugar de guardar todos eles, para
        caber textos longos (16K/32K) na memória da placa de vídeo."""
        x = self.emb(idx)
        aux_total = 0.0
        for bloco in self.blocos:
            if checkpointar and self.training:
                x, aux = checkpoint(bloco, x, use_reentrant=False)
            else:
                x, aux = bloco(x)
            aux_total = aux_total + aux
        x = self.norm_final(x)
        logits = self.saida(x)
        if alvos is None:
            return logits, None
        n_blocos = max(1, len(self.blocos))
        por_token = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), alvos.reshape(-1),
                                    reduction="none")
        if pesos is None:
            perda_lm = por_token.mean()
        else:
            p = pesos.reshape(-1).to(por_token.dtype)
            perda_lm = (por_token * p).sum() / p.sum().clamp(min=1.0)
        perda = perda_lm + self.aux_coef * aux_total / n_blocos
        self.ultima_perda_lm = perda_lm.detach()
        self.ultima_aux = (aux_total / n_blocos).detach()
        return logits, perda


def contar_parametros(modelo):
    """Devolve (total, ativos por token). No MoE, só uma parte dos experts
    trabalha em cada token, por isso os dois números são diferentes."""
    total = sum(p.numel() for p in modelo.parameters())
    if not modelo.blocos:
        return total, total
    por_expert = sum(p.numel() for p in modelo.blocos[0].moe.experts[0].parameters())
    n = len(modelo.blocos)
    todos_experts = por_expert * len(modelo.blocos[0].moe.experts) * n
    ativos = total - todos_experts + por_expert * modelo.top_k * n
    return total, ativos


@torch.no_grad()
def gerar(modelo, ids, max_novos=200, temperatura=0.8, top_k=40, parar_em=(), device=None):
    """Continua a sequência de tokens 'ids' até o fim de texto, até gerar
    max_novos tokens ou até o texto conter uma das strings de 'parar_em'."""
    modelo.eval()
    tok = Tokenizador()
    ids = list(ids)
    n_inicial = len(ids)
    for _ in range(max_novos):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits, _ = modelo(x)
        logits = logits[0, -1].float() / max(1e-5, temperatura)
        logits[BOS] = float("-inf")
        logits[PAD] = float("-inf")
        if top_k and top_k > 0:
            corte = torch.topk(logits, min(top_k, logits.numel())).values[-1]
            logits[logits < corte] = float("-inf")
        prox = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))
        if prox == EOS:
            break
        ids.append(prox)
        if parar_em and any(p in tok.decodificar(ids[n_inicial:]) for p in parar_em):
            break
    return ids
