# -*- coding: utf-8 -*-
"""Leitura dos textos de treino.

Coloque arquivos .txt na pasta da fase (pode ter subpastas). Cada exemplo deve
ser separado do seguinte por uma linha em branco. Exemplo:

    Usuario: ligue a luz da cozinha
    Executor: Ok, liguei a luz da cozinha.
    <acao>ligar</acao> <objeto>luz da cozinha</objeto>

    Usuario: qual é a capital da França?
    Executor: <pesquisar>capital da França</pesquisar>
    Resultado: A capital da França é Paris.
    Executor: A capital da França é Paris.

O modelo só é COBRADO no que é dele:
  - as linhas do usuário ("Usuario: ...") não contam;
  - as linhas "Resultado: ..." (que vêm da fonte de dados) não contam;
  - o marcador "Executor:" também não (quem o escreve é o programa).
Assim ele aprende a transformar o pedido em pesquisa/ação e a responder a
partir do resultado, sem gastar parâmetros decorando o conteúdo do resultado.

Um pequeno pedaço (validacao_frac) é separado para medir se o modelo está
aprendendo com textos que ele nunca viu.
"""
import os
import glob
import random

import torch

from tokenizador import BOS, EOS, PAD


class Sequencia:
    """Textos já convertidos em números, em três listas do mesmo tamanho:
    ids   - os tokens, na ordem em que o modelo os lê;
    alvos - o que o modelo deve prever em cada posição;
    pesos - 1 onde o modelo é cobrado pelo alvo e 0 onde não é."""

    def __init__(self, ids, alvos, pesos):
        self.ids = torch.as_tensor(ids, dtype=torch.long)
        self.alvos = torch.as_tensor(alvos, dtype=torch.long)
        self.pesos = torch.as_tensor(pesos, dtype=torch.float)

    @classmethod
    def de_tokens(cls, ids):
        """Sequência em que todos os tokens são cobrados (alvo = próximo token)."""
        ids = [int(i) for i in ids]
        return cls(ids, ids[1:] + [EOS], [1.0] * len(ids))

    @classmethod
    def concat(cls, sequencias):
        """Junta várias sequências numa só (entradas, alvos e pesos)."""
        return cls(
            torch.cat([s.ids for s in sequencias]),
            torch.cat([s.alvos for s in sequencias]),
            torch.cat([s.pesos for s in sequencias]),
        )

    def __len__(self):
        return self.ids.numel()

    def numel(self):
        return self.ids.numel()

    def to(self, device):
        self.ids = self.ids.to(device)
        self.alvos = self.alvos.to(device)
        self.pesos = self.pesos.to(device)
        return self

    def janelas(self, inicios, tam):
        """Devolve (entrada, alvos, pesos) das janelas de 'tam' tokens que
        começam em cada índice de 'inicios'."""
        def fatiar(t):
            return torch.stack([t[i:i + tam] for i in inicios])
        return fatiar(self.ids), fatiar(self.alvos), fatiar(self.pesos)

    def cobrados(self):
        """Quantos tokens, no total, o modelo é cobrado."""
        return float(self.pesos.sum())


def listar_txt(pasta):
    """Todos os .txt da pasta e das subpastas, em ordem alfabética."""
    return sorted(glob.glob(os.path.join(pasta, "**", "*.txt"), recursive=True))


def ler_documentos(pasta):
    docs = []
    for arq in listar_txt(pasta):
        with open(arq, "r", encoding="utf-8", errors="replace") as f:
            texto = f.read().replace("\r\n", "\n")
        for parte in texto.split("\n\n"):
            parte = parte.strip()
            if parte:
                docs.append(parte)
    return docs


def codificar_documento(doc, tok):
    """Converte um exemplo em (ids, alvos, pesos)."""
    ids, do_executor = [], []

    def add(texto, treinavel):
        t = tok.codificar(texto)
        ids.extend(t)
        do_executor.extend([treinavel] * len(t))

    anterior_eh_executor = False
    for k, linha in enumerate(doc.split("\n")):
        if linha.startswith("Usuario:"):
            tipo = "usuario"
        elif linha.startswith("Resultado:"):
            tipo = "resultado"
        elif linha.startswith("Executor:"):
            tipo = "marcador"
        else:
            tipo = "executor"          # respostas, ações e listas são do Executor
        if k > 0:
            # A quebra de linha fecha a linha anterior. O modelo só precisa
            # gerá-la quando a próxima linha também for dele.
            add("\n", anterior_eh_executor and tipo in ("executor", "marcador"))
        if tipo == "marcador":
            add("Executor:", False)    # o marcador é escrito pelo programa
            add(linha[len("Executor:"):], True)
        else:
            add(linha, tipo == "executor")
        anterior_eh_executor = tipo in ("executor", "marcador")

    n = len(ids)
    alvos = ids[1:] + [EOS]
    pesos = [1.0 if do_executor[i + 1] else 0.0 for i in range(n - 1)] + [0.0]
    for i in range(n):
        # No fim de cada resposta, o modelo aprende a parar (fim de texto).
        if do_executor[i] and not (i + 1 < n and do_executor[i + 1]):
            alvos[i] = EOS
            pesos[i] = 1.0
    return ids, alvos, pesos


def codificar_documentos(docs, tok):
    ids, alvos, pesos = [], [], []
    for d in docs:
        d_ids, d_alvos, d_pesos = codificar_documento(d, tok)
        if not d_ids:
            continue
        ids.append(BOS)                      # o início nunca é cobrado
        alvos.append(d_ids[0])
        pesos.append(0.0)
        ids.extend(d_ids)
        alvos.extend(d_alvos)
        pesos.extend(d_pesos)
        ids.append(EOS)
        alvos.append(BOS)
        pesos.append(0.0)
    return Sequencia(ids, alvos, pesos)


def carregar_fase(pasta, tok, frac_val=0.02):
    """Lê a pasta da fase e devolve None (se vazia) ou um dicionário com os
    textos de treino e de validação já convertidos em um fluxo contínuo."""
    docs = ler_documentos(pasta)
    if not docs:
        return None
    random.Random(0).shuffle(docs)              # separa a validação sem viés de ordem
    n_val = int(len(docs) * frac_val)
    val, treino = (docs[-n_val:], docs[:-n_val]) if n_val >= 1 else ([], docs)
    return {
        "treino": codificar_documentos(treino, tok),
        "val": codificar_documentos(val, tok),
        "n_docs": len(docs),
        "n_val": len(val),
    }


def codificar_exemplo(doc, tok):
    """Um documento vira uma amostra independente: (ids, alvos, pesos) com BOS
    no início. É o formato usado nas fases 2 e 3 (mensagem por mensagem)."""
    ids, alvos, pesos = codificar_documento(doc, tok)
    return [BOS] + ids, [ids[0]] + alvos, [0.0] + pesos


def carregar_fase_exemplos(pasta, tok, frac_val=0.02):
    """Como carregar_fase, mas devolve os documentos separados (uma amostra
    por mensagem, sem misturar mensagens diferentes numa mesma janela)."""
    docs = ler_documentos(pasta)
    if not docs:
        return None
    random.Random(0).shuffle(docs)
    n_val = int(len(docs) * frac_val)
    val, treino = (docs[-n_val:], docs[:-n_val]) if n_val >= 1 else ([], docs)
    return {
        "treino": [codificar_exemplo(d, tok) for d in treino],
        "val": [codificar_exemplo(d, tok) for d in val],
        "n_docs": len(docs),
        "n_val": len(val),
    }


def montar_lote(itens, tam):
    """Empilha amostras de tamanhos diferentes, completando com PAD no fim.
    O preenchimento não entra na conta da perda (peso 0)."""
    x = torch.full((len(itens), tam), PAD, dtype=torch.long)
    y = torch.full((len(itens), tam), PAD, dtype=torch.long)
    p = torch.zeros((len(itens), tam), dtype=torch.float)
    for k, (ids, alvos, pesos) in enumerate(itens):
        n = len(ids)
        x[k, :n] = torch.tensor(ids, dtype=torch.long)
        y[k, :n] = torch.tensor(alvos, dtype=torch.long)
        p[k, :n] = torch.tensor(pesos, dtype=torch.float)
    return x, y, p
