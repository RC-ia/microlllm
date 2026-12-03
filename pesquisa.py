# -*- coding: utf-8 -*-
"""Fonte de informações do Executor.

O modelo NÃO guarda conhecimentos: quando precisa de um dado, ele emite
<pesquisar>consulta</pesquisar> e quem responde é a função pesquisar() daqui.

Abaixo há um exemplo simples, baseado no arquivo dados/base_exemplo.json.
Para usar uma busca de verdade (Google, Bing, Wikipedia, um banco próprio...)
troque o corpo da função pesquisar() por uma chamada à sua API. O contrato é:
recebe a consulta (texto) e devolve a resposta (texto).

O parâmetro 'contexto' só é usado pelo gerador de exemplos, para variar a hora
e a data durante o treino. Na conversa real ele vem vazio.
"""
import os
import re
import json
import unicodedata
import datetime

RAIZ = os.path.dirname(os.path.abspath(__file__))

DIAS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
         "agosto", "setembro", "outubro", "novembro", "dezembro"]

_BASE = None

_DIA_TXT = dict(zip(["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"],
                    ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]))


def base():
    """Carrega (uma única vez) os dados de exemplo."""
    global _BASE
    if _BASE is None:
        caminho = os.path.join(RAIZ, "dados", "base_exemplo.json")
        if os.path.exists(caminho):
            with open(caminho, "r", encoding="utf-8") as f:
                _BASE = json.load(f)
        else:
            _BASE = {}
    return _BASE


def nome_data(d):
    return f"{DIAS[d.weekday()]}, {d.day} de {MESES[d.month - 1]} de {d.year}"


def _norm(s):
    """Minúsculas e sem acentos, para comparar textos."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c)).strip()


def pesquisar(consulta, contexto=None):
    contexto = contexto or {}
    q = _norm(consulta)
    dados = base()

    if "hora" in q:
        if "hora" in contexto:
            h, m = contexto["hora"]
        else:
            agora = datetime.datetime.now()
            h, m = agora.hour, agora.minute
        return f"Agora são {h}h{m:02d}."

    if "data" in q:
        d = contexto.get("data") or datetime.date.today()
        return f"Hoje é {nome_data(d)}."

    m = re.search(r"tempo em (.+?)\s+(hoje|amanha)$", q)
    if m and dados.get("tempo"):
        cidade = next((c for c in dados["tempo"] if _norm(c) == m.group(1)), None)
        if cidade:
            info = dados["tempo"][cidade][m.group(2)]
            quando = "amanhã" if m.group(2) == "amanha" else m.group(2)
            return f"{cidade} {quando}: {info['condicao']}, {info['temperatura']} graus."

    if "capital" in q and dados.get("capitais"):
        pais = next((p for p in dados["capitais"] if _norm(p) in q), None)
        if pais:
            artigo, capital = dados["capitais"][pais]
            return f"A capital {artigo} é {capital}."

    m = re.search(r"sala livre (\S+)\s+(?:as\s+)?(\d{1,2})h", q)
    if m and dados.get("salas"):
        dia, hora = m.group(1), int(m.group(2))
        dia_txt = _DIA_TXT.get(dia, dia)       # devolve o acento: 'sabado' -> 'sábado'
        for sala, dias in dados["salas"].items():
            if hora in dias.get(dia, []):
                return f"{sala} está livre {dia_txt} às {hora}h."
        return f"Nenhuma sala livre {dia_txt} às {hora}h."

    # Perguntas abertas ("o que é X?", "para que serve X?"): só sabem responder
    # os assuntos que estão cadastrados em dados/base_exemplo.json.
    for tema, predicado in dados.get("definicoes", {}).items():
        if _norm(tema) in q:
            return f"{tema[0].upper() + tema[1:]} {predicado}."

    return "Nada encontrado sobre esse assunto."
