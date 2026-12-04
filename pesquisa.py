# -*- coding: utf-8 -*-
"""Fonte de informações do Executor.

O modelo NÃO guarda conhecimentos: quando precisa de um dado, ele emite
<pesquisar>consulta</pesquisar> e quem responde é a função pesquisar() daqui.

Os resultados abaixo imitam trechos de uma fonte real: título, duas ou três
frases e indicação de origem. Assim o texto de treino e o texto que a função
devolve na conversa têm o mesmo formato. Para usar uma busca de verdade
(Google, Bing, Wikipedia, um banco próprio...), troque o corpo de pesquisar()
por uma chamada à sua API, mantendo o retorno em texto.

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
_DIA_TXT = dict(zip(["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"],
                    ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]))

_BASE = None


def base():
    """Carrega (uma única vez) os dados de demonstração."""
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

    if "hora" in q and ("atual" in q or "que horas" in q or "horas sao" in q or q.strip() == "hora"):
        if "hora" in contexto:
            h, m = contexto["hora"]
        else:
            agora = datetime.datetime.now()
            h, m = agora.hour, agora.minute
        return (f"Relógio do sistema - hora local. São {h}h{m:02d} neste momento. "
                f"Horário sincronizado com o servidor de tempo.")

    if "data" in q:
        d = contexto.get("data") or datetime.date.today()
        return (f"Calendário - data de hoje. Hoje é {nome_data(d)}. "
                f"Consulta feita no calendário do sistema.")

    m = re.search(r"tempo em (.+?)\s+(hoje|amanha)$", q)
    if m and dados.get("tempo"):
        cidade = next((c for c in dados["tempo"] if _norm(c) == m.group(1)), None)
        if cidade:
            info = dados["tempo"][cidade][m.group(2)]
            quando = "amanhã" if m.group(2) == "amanha" else m.group(2)
            minima = info.get("minima", max(0, info["temperatura"] - 6))
            vento = info.get("vento", "moderado")
            return (f"Previsão do tempo - {cidade} ({quando}). {info['condicao'].capitalize()} durante o dia, "
                    f"com máxima de {info['temperatura']} graus e mínima de {minima} graus. "
                    f"Vento {vento}. Fonte: serviço meteorológico.")

    if "capital" in q and dados.get("capitais"):
        pais = next((p for p in dados["capitais"] if _norm(p) in q), None)
        if pais:
            artigo, capital = dados["capitais"][pais]
            return (f"Enciclopédia - {pais}. A capital {artigo} é {capital}. "
                    f"A cidade é o centro administrativo e concentra os principais órgãos do governo. "
                    f"Fonte: enciclopédia.")

    m = re.search(r"sala livre (\S+)\s+(?:as\s+)?(\d{1,2})h", q)
    if m and dados.get("salas"):
        dia, hora = m.group(1), int(m.group(2))
        dia_txt = _DIA_TXT.get(dia, dia)       # devolve o acento: 'sabado' -> 'sábado'
        for sala, dias in dados["salas"].items():
            if hora in dias.get(dia, []):
                numero = sala.split()[-1]
                capacidade = 10 + int(numero) * 5 if numero.isdigit() else 20
                return (f"Agenda de salas - {dia_txt}. {sala} está livre {dia_txt} às {hora}h. "
                        f"Capacidade para {capacidade} pessoas. Fonte: sistema de agendamento.")
        return (f"Agenda de salas - {dia_txt}. Nenhuma sala livre {dia_txt} às {hora}h. "
                f"Há horários disponíveis em outros dias. Fonte: sistema de agendamento.")

    # Perguntas abertas ("o que é X?", "para que serve X?").
    for tema, predicado in dados.get("definicoes", {}).items():
        if _norm(tema) in q:
            nome = tema[0].upper() + tema[1:]
            return (f"Artigo de referência - {tema}. {nome} {predicado}. "
                    f"A descrição aparece em textos introdutórios sobre o assunto. Fonte: enciclopédia.")

    return ("Nenhum resultado relevante encontrado para essa consulta. "
            "Verifique a ortografia ou tente outras palavras.")
