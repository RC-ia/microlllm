# -*- coding: utf-8 -*-
"""Conversa com o modelo treinado. Dê duplo clique em CONVERSAR.bat.

Quando o modelo emite <pesquisar>consulta</pesquisar>, a consulta é enviada à
fonte de informações (pesquisa.py) e a resposta é devolvida ao modelo, que
continua a partir dela. O conhecimento fica fora do modelo.
"""
import sys
import os
import re

RAIZ = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch

from tokenizador import Tokenizador, BOS, VOCAB
from modelo import ModeloMoE, gerar
import pesquisa
from treinar import carregar_config, dispositivo, PASTA_CKPT

ABRE, FECHA = "<pesquisar>", "</pesquisar>"
NOVO_TURNO = "\nUsuario:"     # se o modelo tentar escrever como usuário, a resposta acabou
ACAO_RE = re.compile(r"<acao>(.*?)</acao>\s*<objeto>(.*?)</objeto>")


def _cortar_em(ids, marcador, desde, tok):
    """Corta a lista de tokens na 1ª ocorrência do marcador a partir de 'desde'."""
    padrao = tok.codificar(marcador)
    for i in range(desde, len(ids) - len(padrao) + 1):
        if ids[i:i + len(padrao)] == padrao:
            return ids[:i]
    return ids


def carregar_modelo(cfg, device):
    caminho = os.path.join(PASTA_CKPT, "ultimo.pt")
    if not os.path.exists(caminho):
        return None
    ck = torch.load(caminho, map_location=device, weights_only=False)
    if ck.get("modelo_cfg") != dict(cfg["modelo"]):
        print("AVISO: o config.json mudou depois do treino. Rode TREINAR.bat antes de conversar.")
        return None
    modelo = ModeloMoE(cfg["modelo"], float(cfg["treino"]["aux_experts"]), VOCAB).to(device)
    try:
        modelo.load_state_dict(ck["modelo"])
    except RuntimeError:
        print("AVISO: o modelo salvo é de uma versão anterior (o vocabulário mudou).")
        print("Rode TREINAR.bat para treinar de novo antes de conversar.")
        return None
    modelo.eval()
    return modelo, ck.get("fase", "?")


def responder(modelo, tok, cfg, historico, msg, device, eco=True):
    """Responde a uma mensagem do usuário, fazendo as pesquisas que o modelo
    pedir. Devolve (novo histórico em tokens, texto gerado pelo modelo)."""
    g = cfg["geracao"]
    seq_max = max(int(f["seq"]) for f in cfg["fases"].values())
    prefixo = "\n" if historico else ""
    ids = [BOS] + list(historico) + tok.codificar(f"{prefixo}Usuario: {msg}\nExecutor:")
    cortado = len(ids) > 2 * seq_max
    ids = ids[-2 * seq_max:]
    n_prompt = len(ids)
    pesquisas = 0
    while True:
        novos = gerar(modelo, ids, int(g["max_tokens"]), float(g["temperatura"]), int(g["top_k"]),
                      parar_em=[FECHA, NOVO_TURNO], device=device)
        texto = tok.decodificar(novos[len(ids):])
        ids = novos
        if ABRE in texto and texto.rstrip().endswith(FECHA) and pesquisas < int(g["max_pesquisas"]):
            consulta = texto.split(ABRE, 1)[1].split(FECHA, 1)[0].strip()
            pesquisas += 1
            resultado = pesquisa.pesquisar(consulta)
            if eco:
                print(f"   [pesquisa] {consulta}")
                print(f"   [resultado] {resultado}")
            ids = ids + tok.codificar(f"\nResultado: {resultado}\nExecutor:")
            continue
        break
    ids = _cortar_em(ids, NOVO_TURNO, n_prompt, tok)
    novoHistorico = ids if cortado else ids[1:]
    return novoHistorico, tok.decodificar(ids[n_prompt:])


def exibir(texto):
    """Mostra a resposta com um único rótulo 'Executor:' e as linhas
    seguintes alinhadas como continuação, não como falas novas."""
    linhas = []
    for linha in texto.split("\n"):
        linha = linha.strip()
        if not linha or ABRE in linha or linha.startswith("Resultado:"):
            continue    # pesquisa e resultado já foram mostrados na hora
        linha = re.sub(r"^Executor:\s*", "", linha)
        acoes = ACAO_RE.findall(linha)
        resto = ACAO_RE.sub("", linha).strip()
        if resto:
            linhas.append(resto)
        for verbo, objeto in acoes:
            linhas.append(f"-> ação: {verbo} | {objeto}")
    if not linhas:
        return
    print(f"Executor: {linhas[0]}")
    for linha in linhas[1:]:
        print(f"          {linha}")


def conversar():
    cfg = carregar_config()
    device = dispositivo()
    r = carregar_modelo(cfg, device)
    if r is None:
        print("\nNão encontrei um modelo treinado. Rode TREINAR.bat primeiro (opção Automático).")
        return
    modelo, fase = r
    tok = Tokenizador()
    print("\n" + "=" * 60)
    print(f"  CONVERSA - Modelo Executor MoE (treinado até a {fase})")
    print("=" * 60)
    print("  Digite um pedido ou pergunta e tecle Enter.")
    print("  Comandos: /limpar (começa outra conversa) | /sair")
    print("  Sugestões: 'olá', 'ligue a luz da cozinha', 'qual é a capital da França?',")
    print("              'como está o tempo em Curitiba hoje?', 'me lembre de tomar água às 15h'")
    historico = []   # tokens da conversa até agora
    while True:
        try:
            msg = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg.lower() in ("/sair", "sair", "tchau"):
            break
        if msg.lower() == "/limpar":
            historico = []
            print("  (conversa limpa)")
            continue
        historico, saida = responder(modelo, tok, cfg, historico, msg, device)
        exibir(saida)


if __name__ == "__main__":
    conversar()
