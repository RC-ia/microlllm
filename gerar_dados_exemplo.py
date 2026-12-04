# -*- coding: utf-8 -*-
"""Gera textos de exemplo para as fases, caso as pastas estejam vazias.

Formato de cada exemplo (separado do próximo por uma linha em branco):

    Usuario: ...
    Executor: <pesquisar>consulta</pesquisar>
    Resultado: ...          <- quem responde é a fonte de dados (pesquisa.py)
    Executor: resposta final
    <acao>verbo</acao> <objeto>objeto</objeto>

Importante: todos os "fatos" destes exemplos (tempo, capitais, salas, definições)
são SORTEADOS na hora, com nomes inventados. Assim o modelo não consegue
decorar: para acertar a resposta, ele é obrigado a copiar da linha "Resultado:".
O modelo aprende o procedimento (transformar o pedido em pesquisa -> ler o
resultado -> responder com ele), que é o que interessa.

Você pode apagar os arquivos exemplo_fase*.txt e colocar os seus próprios .txt
nas pastas dados/fase1, dados/fase2 e dados/fase3.
"""
import os
import json
import random
import datetime

import pesquisa
import texto_base

RAIZ = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS = os.path.join(RAIZ, "dados")
ARQ_BASE = os.path.join(PASTA_DADOS, "base_exemplo.json")

# verbo -> forma "você <verbo>" (imperativo/subjuntivo)
ACOES = {
    "ligar": "ligue", "desligar": "desligue", "abrir": "abra", "fechar": "feche",
    "tocar": "toque", "parar": "pare", "agendar": "agende", "criar": "crie",
    "apagar": "apague", "buscar": "busque", "enviar": "envie", "reservar": "reserve",
}
# verbo -> "eu <verbo>" no passado
PASSADO = {
    "ligar": "liguei", "desligar": "desliguei", "abrir": "abri", "fechar": "fechei",
    "tocar": "estou tocando", "parar": "parei", "agendar": "agendei", "criar": "criei",
    "apagar": "apaguei", "buscar": "busquei", "enviar": "enviei", "reservar": "reservei",
}
VERBOS_OBJETO = ["ligar", "desligar", "abrir", "fechar", "tocar", "parar"]
OBJETOS = {  # objeto -> artigo
    "luz": "a", "porta": "a", "janela": "a", "música": "a", "tv": "a", "cafeteira": "a",
    "lembrete": "o", "compromisso": "o", "ventilador": "o", "alarme": "o", "ar condicionado": "o",
    "aquecedor": "o", "rádio": "o", "portão": "o", "computador": "o",
}
OBJETOS_VERBO = {  # quais objetos fazem sentido com cada verbo
    "ligar": ["luz", "tv", "ventilador", "alarme", "ar condicionado", "cafeteira", "aquecedor", "rádio", "computador"],
    "desligar": ["luz", "tv", "ventilador", "alarme", "ar condicionado", "cafeteira", "aquecedor", "rádio", "computador"],
    "abrir": ["porta", "janela", "portão"],
    "fechar": ["porta", "janela", "portão"],
    "tocar": ["música", "rádio"],
    "parar": ["música", "rádio"],
}
COMODOS = {  # cômodo -> artigo
    "cozinha": "a", "sala": "a", "quarto": "o", "banheiro": "o",
    "garagem": "a", "escritório": "o", "varanda": "a", "corredor": "o",
    "sala de jantar": "a", "lavanderia": "a", "terraço": "o",
}
SAUDACOES = {
    "oi": ["oi!", "olá!", "oi, tudo bem?", "oi, em que posso ajudar?"],
    "olá": ["olá!", "oi!", "olá, em que posso ajudar?"],
    "bom dia": ["bom dia!", "bom dia, em que posso ajudar?", "bom dia! tudo pronto por aqui."],
    "boa tarde": ["boa tarde!", "boa tarde, em que posso ajudar?"],
    "boa noite": ["boa noite!", "boa noite, em que posso ajudar?"],
    "tchau": ["tchau, até já!", "tchau!"],
    "até logo": ["até logo!", "até mais!"],
    "até mais": ["até mais!", "até logo!"],
}
CIDADES = ["Lisboa", "São Paulo", "Rio de Janeiro", "Curitiba", "Porto", "Belo Horizonte",
           "Recife", "Salvador", "Coimbra", "Brasília", "Fortaleza", "Manaus", "Florianópolis", "Natal"]
# Países e capitais INVENTADOS: em cada exemplo a capital é sorteada de novo.
PAISES_FICTICIOS = [
    ("Zulândia", "da Zulândia"), ("Brandom", "de Brandom"), ("Kaitônia", "de Kaitônia"),
    ("Velmora", "de Velmora"), ("Pluvina", "de Pluvina"), ("Ostrávia", "de Ostrávia"),
    ("Garândia", "de Garândia"), ("Nefrópolis", "de Nefrópolis"), ("Dunamar", "de Dunamar"),
    ("Sorvea", "de Sorvea"),
]
CAPITAIS_FICTICIAS = ["Jorvane", "Milsbao", "Trevala", "Onduna", "Pirqué", "Solvânia", "Brenhof", "Aldera"]
DIAS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
DIAS_CHAVE = ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"]
CONDICOES = ["sol", "nublado", "chuva", "parcialmente nublado", "garoa", "vento forte"]
FRASE_TEMPO = {
    "sol": "fará sol", "nublado": "o céu estará nublado", "chuva": "choverá",
    "parcialmente nublado": "o céu estará parcialmente nublado", "garoa": "haverá garoa",
    "vento forte": "haverá vento forte",
}
TAREFAS = ["tomar água", "ligar para a Ana", "comprar pão", "estudar", "tomar o remédio",
           "pagar a conta de luz", "tirar o lixo", "regar as plantas", "chamar o médico", "ler o relatório"]
PESSOAS = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Fábio", "Gabriela", "Heitor",
           "Inês", "João", "Luísa", "Marcos", "Nívea", "Otávio", "Paula", "Rafael"]
ASSUNTOS = ["reunião da equipe", "reunião de projeto", "apresentação de resultados", "treinamento",
            "reunião com o cliente", "visita ao fornecedor", "balanço do trimestre",
            "planejamento da semana", "treinamento de segurança"]
INTROS = ["Bom dia!", "Boa tarde!", "Boa noite!", "Olá!", "Opa!", ""]

# Perguntas abertas sobre assuntos inventados.
SILABAS = ["ba", "be", "bi", "bo", "bu", "da", "de", "di", "do", "du", "fa", "fe", "fi", "fo", "fu",
           "ga", "ge", "gi", "go", "gu", "ka", "ke", "ki", "ko", "ku", "la", "le", "li", "lo", "lu",
           "ma", "me", "mi", "mo", "mu", "na", "ne", "ni", "no", "nu", "pa", "pe", "pi", "po", "pu",
           "ra", "re", "ri", "ro", "ru", "sa", "se", "si", "so", "su", "ta", "te", "ti", "to", "tu",
           "va", "ve", "vi", "vo", "vu", "za", "ze", "zi", "zo", "zu"]
ABERTAS = [  # (modelo da pergunta, modelo da consulta, tipo de fato)
    ("o que é {t}?", "o que é {t}", "def"),
    ("o que significa {t}?", "o que é {t}", "def"),
    ("você sabe o que é {t}?", "o que é {t}", "def"),
    ("me explique o que é {t}.", "o que é {t}", "def"),
    ("para que serve {t}?", "para que serve {t}", "uso"),
    ("me diga para que serve {t}.", "para que serve {t}", "uso"),
    ("quem foi {p}?", "quem foi {p}", "pessoa"),
    ("quem é {p}?", "quem é {p}", "pessoa"),
    ("qual é a capital de {n}?", "capital de {n}", "capital"),
]
DEFINICOES = ["uma ferramenta de jardinagem", "um prato típico do litoral", "um tecido usado em roupas de inverno",
              "um esporte praticado em equipe", "uma planta medicinal das montanhas", "um instrumento musical de cordas",
              "um estilo de dança urbana", "uma técnica de pintura", "uma ferramenta de cozinha", "um jogo de tabuleiro",
              "um tipo de barco a vela", "uma obra de arte moderna", "uma festa tradicional do interior",
              "um sistema de irrigação", "um curso de formação profissional", "uma peça de teatro infantil"]
USOS = ["organizar arquivos", "medir a umidade do ar", "afiar lápis", "transportar carga", "iluminar ambientes",
        "regar plantas", "selar embalagens", "limpar janelas", "armazenar grãos", "marcar compromissos",
        "aquecer ambientes", "transmitir sons"]
PESSOAS_DESC = ["um inventor do século passado", "uma pintora famosa", "um explorador dos mares do sul",
                "uma cientista premiada", "um escritor de contos", "uma cantora de música tradicional",
                "um arquiteto de pontes", "uma médica de uma cidade pequena", "um jogador de um esporte esquecido",
                "uma professora de uma vila de pescadores"]
TEMAS_TEXTO = ["história natural", "tecnologia", "cozinha", "geografia", "economia doméstica",
               "educação", "saúde", "transportes", "cultura", "meio ambiente"]
AREAS_USO = ["limpeza", "escritório", "cozinha", "jardim", "oficina", "escola"]
LOCAIS_PESSOA = ["em uma cidade pequena", "na capital", "no interior do país", "em uma vila de pescadores"]
NAO_ENCONTRADO = ("Nenhum resultado relevante encontrado para essa consulta. Verifique a ortografia ou tente outras palavras.",
                  "Não encontrei essa informação agora. Posso tentar de outra forma?")


def criar_base(semente=7):
    """Cria os dados de demonstração que a fonte de pesquisa (pesquisa.py) usa
    na conversa: tempo, capitais, salas e algumas definições."""
    rnd = random.Random(semente)
    return {
        "tempo": {c: {q: {"condicao": rnd.choice(CONDICOES),
                          "temperatura": (t := rnd.randint(10, 35)),
                          "minima": t - rnd.randint(4, 8),
                          "vento": rnd.choice(["calmo", "moderado", "forte"])}
                      for q in ("hoje", "amanha")} for c in CIDADES},
        "capitais": {"Brasil": ["do Brasil", "Brasília"], "Portugal": ["de Portugal", "Lisboa"],
                     "França": ["da França", "Paris"], "Japão": ["do Japão", "Tóquio"],
                     "Itália": ["da Itália", "Roma"], "Espanha": ["da Espanha", "Madrid"],
                     "Argentina": ["da Argentina", "Buenos Aires"], "Chile": ["do Chile", "Santiago"],
                     "Estados Unidos": ["dos Estados Unidos", "Washington"], "Alemanha": ["da Alemanha", "Berlim"],
                     "Inglaterra": ["da Inglaterra", "Londres"], "Canadá": ["do Canadá", "Ottawa"]},
        "salas": {f"Sala {i}": {d: sorted(rnd.sample(range(8, 19), rnd.randint(3, 8))) for d in DIAS_CHAVE}
                  for i in (1, 2, 3, 4)},
        "definicoes": {
            "python": "é uma linguagem de programação",
            "fotossíntese": "é o processo pelo qual as plantas produzem alimento usando a luz do sol",
            "algoritmo": "é uma sequência finita de passos para resolver um problema",
        },
    }


# ---------- utilidades ----------

def _acao(pares):
    """pares: lista de (verbo, objeto) -> linhas de ação."""
    return "\n".join(f"<acao>{v}</acao> <objeto>{o}</objeto>" for v, o in pares)


def _pesquisa(consulta, contexto=None, resultado=None):
    """Devolve a linha de pesquisa do Executor e a linha de Resultado."""
    if resultado is None:
        resultado = pesquisa.pesquisar(consulta, contexto)
    return f"Executor: <pesquisar>{consulta}</pesquisar>", f"Resultado: {resultado}"


def _tempo(rnd):
    """Tempo sorteado na hora, para obrigar a copiar do resultado."""
    t = rnd.randint(10, 35)
    return {"condicao": rnd.choice(CONDICOES), "temperatura": t,
            "minima": t - rnd.randint(4, 8), "vento": rnd.choice(["calmo", "moderado", "forte"])}


def _resultado_tempo(cidade, quando, info):
    return (f"Previsão do tempo - {cidade} ({quando}). {info['condicao'].capitalize()} durante o dia, "
            f"com máxima de {info['temperatura']} graus e mínima de {info['minima']} graus. "
            f"Vento {info['vento']}. Fonte: serviço meteorológico.")


def _frase_tempo(info):
    return (f"a previsão é de {info['condicao']}, com máxima de {info['temperatura']} graus "
            f"e mínima de {info['minima']} graus. O vento deve ficar {info['vento']}")


def _alvo(obj, comodo=None):
    """'a luz', 'o ventilador', 'a luz da cozinha'..."""
    s = f"{OBJETOS[obj]} {obj}"
    if comodo:
        s += f" d{'a' if COMODOS[comodo] == 'a' else 'o'} {comodo}"
    return s


def _acao_aleatoria(rnd):
    """Uma ação com sentido: (verbo, objeto, cômodo, texto do alvo, objeto da tag)."""
    v = rnd.choice(VERBOS_OBJETO)
    obj = rnd.choice(OBJETOS_VERBO[v])
    comodo = rnd.choice(list(COMODOS)) if (obj != "música" and rnd.random() < 0.6) else None
    return v, obj, comodo, _alvo(obj, comodo), obj + (f" {comodo}" if comodo else "")


def _intro(rnd):
    return rnd.choice(INTROS)


def _palavra(rnd):
    return "".join(rnd.choice(SILABAS) for _ in range(3))


def _capital_ficticia(rnd):
    """Devolve (consulta, resultado, resposta). Capital e população sorteados na hora."""
    nome, artigo = rnd.choice(PAISES_FICTICIOS)
    capital = rnd.choice(CAPITAIS_FICTICIAS)
    populacao = rnd.choice(["120 mil", "260 mil", "430 mil", "780 mil", "1,2 milhão"])
    resultado = (f"Enciclopédia - {nome}. A capital {artigo} é {capital}. "
                 f"A cidade concentra os órgãos administrativos e tem cerca de {populacao} habitantes. "
                 f"Fonte: enciclopédia.")
    resposta = (f"A capital {artigo} é {capital}. Segundo a referência consultada, "
                f"{capital} é o centro administrativo de {nome}, com cerca de {populacao} habitantes.")
    return f"capital {artigo}", resultado, resposta


def _sala(rnd, dia, h):
    """Devolve (consulta, resultado). A sala e a capacidade são sorteadas na hora."""
    consulta = f"sala livre {dia} {h}h"
    if rnd.random() < 0.25:
        return consulta, (f"Agenda de salas - {dia}. Nenhuma sala livre {dia} às {h}h. "
                          f"Há horários disponíveis em outros dias. Fonte: sistema de agendamento.")
    numero = rnd.randint(1, 4)
    capacidade = 10 + numero * 5
    return consulta, (f"Agenda de salas - {dia}. Sala {numero} está livre {dia} às {h}h. "
                      f"Capacidade para {capacidade} pessoas. Fonte: sistema de agendamento.")


def _aberta(rnd):
    """Uma pergunta aberta sobre um assunto inventado. O resultado imita um
    trecho de enciclopédia/manual e a resposta é mais elaborada, mas continua
    copiando do resultado os fatos sorteados na hora.
    Devolve (pergunta, consulta, resultado, resposta)."""
    pergunta_t, consulta_t, tipo = rnd.choice(ABERTAS)
    t, p, (n, _) = _palavra(rnd), _palavra(rnd), rnd.choice(PAISES_FICTICIOS)
    v = {"t": t, "T": t.capitalize(), "p": p, "P": p.capitalize(), "n": n}
    if tipo == "def":
        definicao, tema = rnd.choice(DEFINICOES), rnd.choice(TEMAS_TEXTO)
        resultado = (f"Artigo de referência - {v['T']}. {v['T']} é {definicao}. "
                     f"A descrição aparece em textos introdutórios sobre {tema}. Fonte: enciclopédia.")
        resposta = (f"Segundo a referência consultada, {v['T']} é {definicao}. "
                    f"Esse termo aparece com frequência em textos sobre {tema}.")
    elif tipo == "uso":
        uso, area = rnd.choice(USOS), rnd.choice(AREAS_USO)
        resultado = (f"Guia prático - {v['T']}. {v['T']} serve para {uso}. "
                     f"É comum em tarefas de {area}. Fonte: manual de uso.")
        resposta = (f"A referência diz que {v['T']} serve para {uso}. "
                    f"É comum encontrá-lo em tarefas de {area}.")
    elif tipo == "pessoa":
        desc, local = rnd.choice(PESSOAS_DESC), rnd.choice(LOCAIS_PESSOA)
        resultado = (f"Biografia - {v['P']}. {v['P']} foi {desc}. Viveu {local}. "
                     f"Fonte: dicionário biográfico.")
        resposta = f"Segundo a biografia consultada, {v['P']} foi {desc} e viveu {local}."
    else:
        capital, populacao = rnd.choice(CAPITAIS_FICTICIAS), rnd.choice(["90 mil", "310 mil", "720 mil"])
        resultado = (f"Enciclopédia - {n}. A capital de {n} é {capital}. "
                     f"A cidade tem cerca de {populacao} habitantes. Fonte: enciclopédia.")
        resposta = (f"A capital de {n} é {capital}. A referência informa que a cidade "
                    f"tem cerca de {populacao} habitantes.")
    if rnd.random() < 0.3:                     # às vezes a fonte não sabe
        return pergunta_t.format(**v), consulta_t.format(**v), NAO_ENCONTRADO[0], NAO_ENCONTRADO[1]
    return pergunta_t.format(**v), consulta_t.format(**v), resultado, resposta


# ---------- fase 1: palavras pequenas ----------

def fase1(rnd, n):
    """Fase 1: textos corridos e longos, sem marcadores nem chamadas.
    Cada documento fica entre 20K e 32K tokens, para formar a base da
    linguagem antes de entrar no formato de executor das fases 2 e 3."""
    return [texto_base.gerar_documento(rnd) for _ in range(n)]


# ---------- fase 2: texto aumentado ----------

def fase2(rnd, n):
    docs = []
    for _ in range(n):
        tipo = rnd.choices(["acao", "pesquisa", "lembrete", "correcao", "aberta"],
                           weights=[4, 4, 2, 1, 3])[0]
        if tipo == "acao":
            v, obj, comodo, alvo, tag = _acao_aleatoria(rnd)
            pedido = rnd.choice([
                f"por favor, {ACOES[v]} {alvo}",
                f"pode {v} {alvo}?",
                f"você pode {v} {alvo}, por favor?",
                f"quero que você {ACOES[v]} {alvo}",
                f"preciso que você {ACOES[v]} {alvo}",
                f"{ACOES[v].capitalize()} {alvo}, por favor",
                f"preciso que você {ACOES[v]} {alvo} agora, se possível",
            ])
            confirm = rnd.choice([
                f"Claro. {PASSADO[v].capitalize()} {alvo} como você pediu.",
                f"Pronto: {PASSADO[v]} {alvo} agora mesmo.",
                f"Feito. {PASSADO[v].capitalize()} {alvo}. Se precisar de mais alguma coisa, é só dizer.",
                f"Já cuidei disso: {PASSADO[v]} {alvo}.",
            ])
            docs.append(f"Usuario: {pedido}\nExecutor: {confirm}\n{_acao([(v, tag)])}")
        elif tipo == "lembrete":
            tarefa, h = rnd.choice(TAREFAS), rnd.randrange(7, 22)
            pedido = rnd.choice([
                f"me lembre de {tarefa} às {h}h",
                f"crie um lembrete para {tarefa} às {h}h",
                f"para eu não esquecer: me lembre de {tarefa} às {h}h, por favor",
            ])
            confirm = f"Ok, criei um lembrete para {tarefa} às {h}h."
            docs.append(f"Usuario: {pedido}\nExecutor: {confirm}\n"
                        f"{_acao([('criar', f'lembrete {tarefa} {h}h')])}")
        elif tipo == "correcao":
            v, obj, comodo, alvo, tag = _acao_aleatoria(rnd)
            v2 = {"ligar": "desligar", "desligar": "ligar", "abrir": "fechar",
                  "fechar": "abrir", "tocar": "parar", "parar": "tocar"}[v]
            docs.append(
                f"Usuario: {v} {alvo}\nExecutor: Claro. {PASSADO[v].capitalize()} {alvo} como você pediu.\n{_acao([(v, tag)])}"
                f"\nUsuario: na verdade, {ACOES[v2]} {alvo}, por favor."
                f"\nExecutor: Sem problemas, mudei de ideia e {PASSADO[v2]} {alvo}.\n{_acao([(v2, tag)])}")
        elif tipo == "aberta":
            pergunta, consulta, resultado, resposta = _aberta(rnd)
            linha_p, linha_r = _pesquisa(consulta, resultado=resultado)
            docs.append(f"Usuario: {pergunta}\n{linha_p}\n{linha_r}\nExecutor: {resposta}")
        else:
            k = rnd.choice(["capital", "tempo", "hora", "data", "sala"])
            ctx, resultado = None, None
            if k == "capital":
                consulta, resultado, final = _capital_ficticia(rnd)
                pergunta = rnd.choice([f"qual é a {consulta}?", f"qual a {consulta}?",
                                       f"me diga a {consulta}.", f"você sabe qual é a {consulta}?"])
            elif k == "tempo":
                c, q = rnd.choice(CIDADES), rnd.choice(["hoje", "amanhã"])
                info = _tempo(rnd)
                pergunta = rnd.choice([f"como está o tempo em {c} {q}?", f"qual é a previsão do tempo em {c} {q}?",
                                       f"me diga como estará o tempo em {c} {q}, por favor."])
                consulta = f"tempo em {c} {q}"
                resultado = _resultado_tempo(c, q, info)
                final = f"Em {c}, {q}, {_frase_tempo(info)}."
            elif k == "hora":
                h, m = rnd.randrange(24), rnd.randrange(60)
                pergunta = rnd.choice(["que horas são?", "me diga a hora, por favor.", "pode me dizer que horas são?"])
                consulta, ctx = "hora atual", {"hora": (h, m)}
                final = f"Agora são {h}h{m:02d}, conforme o relógio do sistema."
            elif k == "data":
                d = datetime.date(2026, rnd.randint(1, 12), rnd.randint(1, 28))
                pergunta = rnd.choice(["que dia é hoje?", "qual é a data de hoje?", "me diga a data de hoje, por favor."])
                consulta, ctx = "data de hoje", {"data": d}
                final = f"Hoje é {pesquisa.nome_data(d)}, de acordo com o calendário consultado."
            else:
                dia, h = rnd.choice(DIAS), rnd.randrange(8, 19)
                pergunta = f"tem alguma sala livre {dia} às {h}h?"
                consulta, resultado = _sala(rnd, dia, h)
                if "Nenhuma" in resultado:
                    final = "Não há nenhuma sala livre nesse horário. Posso procurar outro dia ou outro horário."
                else:
                    sala = resultado.split(". ")[1].split(" está livre")[0]
                    capacidade = resultado.split("Capacidade para ")[1].split(" pessoas")[0]
                    final = (f"A {sala} está livre {dia} às {h}h, com capacidade para {capacidade} pessoas. "
                             f"Posso reservar agora, se quiser.")
            linha_p, linha_r = _pesquisa(consulta, ctx, resultado)
            docs.append(f"Usuario: {pergunta}\n{linha_p}\n{linha_r}\nExecutor: {final}")
    return docs


# ---------- fase 3: texto bem elaborado ----------

CONDICIONAIS = [
    ("chuva", "Se estiver chovendo, crie um lembrete para eu levar o guarda-chuva.",
     ("criar", "lembrete levar guarda-chuva"),
     "Como a previsão é de chuva, criei o lembrete do guarda-chuva.",
     "Como a previsão não é de chuva, não precisa do lembrete."),
    ("sol", "Se fizer sol, agende uma caminhada no parque às 10h.",
     ("agendar", "caminhada no parque 10h"),
     "Como a previsão é de sol, agendei a caminhada no parque.",
     "Como a previsão não é de sol, deixei a caminhada para outro dia."),
    ("nublado", "Se estiver nublado, crie um lembrete para eu levar um casaco.",
     ("criar", "lembrete levar casaco"),
     "Como a previsão é de céu nublado, criei o lembrete do casaco.",
     "Como a previsão não é de céu nublado, não precisa do casaco."),
    ("vento forte", "Se estiver ventando forte, feche todas as janelas.",
     ("fechar", "todas as janelas"),
     "Como a previsão é de vento forte, fechei todas as janelas.",
     "Como a previsão não é de vento forte, deixei as janelas como estão."),
]

PLANOS = [
    ("organizar uma festa de aniversário no sábado",
     ["definir a lista de convidados", "encomendar o bolo", "decorar a casa", "confirmar os convidados"],
     "lembrete festa de aniversário sábado"),
    ("fazer uma viagem no fim de semana",
     ["arrumar a mala", "checar os documentos", "abastecer o carro", "programar o alarme"],
     "lembrete viagem fim de semana"),
    ("preparar uma apresentação para o trabalho",
     ["reunir os dados", "montar os slides", "ensaiar a fala", "enviar para a equipe"],
     "lembrete apresentação trabalho"),
    ("fazer a feira da semana",
     ["verificar a despensa", "montar a lista de compras", "ir ao mercado", "guardar as compras"],
     "lembrete feira da semana"),
]

ABERTAS_INTRO = ["Estou com uma dúvida:", "Pode me ajudar? Eu queria saber:", "Uma pergunta rápida:",
                 "Para o meu trabalho, preciso saber:", "Já que você está aí:"]


def fase3(rnd, n):
    docs = []
    for _ in range(n):
        tipo = rnd.choices(
            ["condicional", "reuniao", "composta", "nao_encontrado", "tres_acoes", "seguimento", "plano", "aberta"],
            weights=[3, 3, 3, 1, 2, 2, 1, 3])[0]
        if tipo == "condicional":
            cond, pedido_cond, par, sim, nao = rnd.choice(CONDICIONAIS)
            c, q = rnd.choice(CIDADES), rnd.choice(["hoje", "amanhã"])
            info = _tempo(rnd)
            usuario = (f"{_intro(rnd)} Antes de sair, preciso saber como estará o tempo em {c} {q}. "
                       f"{pedido_cond}").strip()
            linha_p, linha_r = _pesquisa(f"tempo em {c} {q}", resultado=_resultado_tempo(c, q, info))
            resumo = f"Em {c}, {q}, {_frase_tempo(info)}."
            if cond in info["condicao"]:
                executor = f"{resumo} {sim}\n{_acao([par])}"
            else:
                executor = f"{resumo} {nao}"
            docs.append(f"Usuario: {usuario}\n{linha_p}\n{linha_r}\nExecutor: {executor}")
        elif tipo == "reuniao":
            pessoa, assunto = rnd.choice(PESSOAS), rnd.choice(ASSUNTOS)
            dia = rnd.choice(DIAS)
            h = rnd.randrange(9, 18)
            consulta, resultado = _sala(rnd, dia, h)
            linha_p, linha_r = _pesquisa(consulta, resultado=resultado)
            usuario = (f"{_intro(rnd)} Preciso marcar um compromisso: {assunto}, {dia} às {h}h. "
                       f"Verifique se há sala livre, avise {pessoa} e crie um lembrete.").strip()
            if "Nenhuma" in resultado:
                executor = f"Não há sala livre {dia} às {h}h. Posso procurar outro horário ou outro dia?"
            else:
                sala = resultado.split(". ")[1].split(" está livre")[0]
                executor = (f"{sala} está livre {dia} às {h}h. Vou reservar a sala, avisar {pessoa} e criar o lembrete.\n"
                            + _acao([("reservar", f"{sala} {dia} {h}h"),
                                     ("enviar", f"mensagem {pessoa} {assunto} {dia} {h}h"),
                                     ("criar", f"lembrete {assunto} {dia} {h}h")]))
            docs.append(f"Usuario: {usuario}\n{linha_p}\n{linha_r}\nExecutor: {executor}")
        elif tipo == "composta":
            # duas perguntas encadeadas: uma delas sempre é aberta (assunto inventado)
            c, q = rnd.choice(CIDADES), rnd.choice(["hoje", "amanhã"])
            info = _tempo(rnd)
            r_tempo = _resultado_tempo(c, q, info)
            p2, r2 = _pesquisa(f"tempo em {c} {q}", resultado=r_tempo)
            frase_tempo = f"Em {c}, {q}, {_frase_tempo(info)}."
            if rnd.random() < 0.5:
                consulta, resultado, resposta_capital = _capital_ficticia(rnd)
                p1, r1 = _pesquisa(consulta, resultado=resultado)
                pais = consulta.split("capital ")[1]
                usuario = rnd.choice([
                    f"Preciso de duas informações: qual é a capital {pais} e como está o tempo em {c} {q}.",
                    f"Me diga duas coisas: a capital {pais} e o tempo em {c} {q}.",
                    f"Qual é a capital {pais}? E aproveitando, como está o tempo em {c} {q}?",
                ])
                final = f"{resposta_capital} {frase_tempo}"
            else:
                pergunta_a, consulta_a, resultado_a, resposta_a = _aberta(rnd)
                p1, r1 = _pesquisa(consulta_a, resultado=resultado_a)
                usuario = f"{rnd.choice(ABERTAS_INTRO)} {pergunta_a} E aproveitando, como está o tempo em {c} {q}?"
                final = f"{resposta_a} {frase_tempo}"
            docs.append(f"Usuario: {usuario}\n{p1}\n{r1}\n{p2}\n{r2}\nExecutor: {final}")
        elif tipo in ("nao_encontrado", "aberta"):
            pergunta, consulta, resultado, resposta = _aberta(rnd)
            if tipo == "nao_encontrado":
                resultado, resposta = NAO_ENCONTRADO
            linha_p, linha_r = _pesquisa(consulta, resultado=resultado)
            usuario = f"{rnd.choice(ABERTAS_INTRO)} {pergunta}"
            docs.append(f"Usuario: {usuario}\n{linha_p}\n{linha_r}\nExecutor: {resposta}")
        elif tipo == "tres_acoes":
            acoes, usados = [], set()
            while len(acoes) < 3:
                a = _acao_aleatoria(rnd)
                if (a[1], a[2]) not in usados:          # mesmo objeto no mesmo cômodo, só uma vez
                    usados.add((a[1], a[2]))
                    acoes.append(a)
            pedidos = [f"{ACOES[v]} {alvo}" for v, _, _, alvo, _ in acoes]
            abertura = rnd.choice(["Vou sair, então faça o seguinte:", "Quando eu terminar de jantar:",
                                   "Antes que eu esqueça:", "Preciso de três coisas:"])
            usuario = f"{_intro(rnd)} {abertura} {pedidos[0]}, {pedidos[1]} e {pedidos[2]}.".strip()
            confirm = "Pronto. Concluí as três tarefas: " + "; ".join(
                f"{PASSADO[v]} {alvo}" for v, _, _, alvo, _ in acoes) + "."
            docs.append(f"Usuario: {usuario}\nExecutor: {confirm}\n{_acao([(v, tag) for v, _, _, _, tag in acoes])}")
        elif tipo == "seguimento":
            v, obj, comodo, alvo, tag = _acao_aleatoria(rnd)
            if rnd.random() < 0.5:
                c2 = rnd.choice([c for c in COMODOS if c != comodo])
                alvo2 = _alvo(obj, c2)
                docs.append(
                    f"Usuario: {v} {alvo}\nExecutor: Claro. {PASSADO[v].capitalize()} {alvo} como você pediu.\n{_acao([(v, tag)])}"
                    f"\nUsuario: e {alvo2} também, por favor."
                    f"\nExecutor: Feito. {PASSADO[v].capitalize()} {alvo2} também.\n{_acao([(v, f'{obj} {c2}')])}")
            else:
                v2 = {"ligar": "desligar", "desligar": "ligar", "abrir": "fechar",
                      "fechar": "abrir", "tocar": "parar", "parar": "tocar"}[v]
                docs.append(
                    f"Usuario: {v} {alvo}\nExecutor: Claro. {PASSADO[v].capitalize()} {alvo} como você pediu.\n{_acao([(v, tag)])}"
                    f"\nUsuario: na verdade, {ACOES[v2]} {alvo}, por favor."
                    f"\nExecutor: Sem problemas, mudei de ideia e {PASSADO[v2]} {alvo}.\n{_acao([(v2, tag)])}")
        else:
            objetivo, passos, lembrete = rnd.choice(PLANOS)
            usuario = rnd.choice([f"Quero {objetivo}. O que devo fazer?",
                                  f"Preciso {objetivo}. Pode montar um plano?",
                                  f"Me ajude a {objetivo}: quais são os passos?"])
            lista = "\n".join(f"{i}. {p.capitalize()}." for i, p in enumerate(passos, 1))
            executor = f"Vou montar um plano:\n{lista}\n{_acao([('criar', lembrete)])}"
            docs.append(f"Usuario: {usuario}\nExecutor: {executor}")
    return docs


GERADORES = {"fase1": fase1, "fase2": fase2, "fase3": fase3}
N_EXEMPLOS = {"fase1": 150, "fase2": 12000, "fase3": 6000}


def garantir_base():
    if not os.path.exists(ARQ_BASE):
        os.makedirs(PASTA_DADOS, exist_ok=True)
        with open(ARQ_BASE, "w", encoding="utf-8") as f:
            json.dump(criar_base(), f, ensure_ascii=False, indent=2)
        pesquisa._BASE = None


def gerar_fase(nome, pasta, n=None):
    """Escreve exemplo_<nome>.txt na pasta da fase e devolve o caminho."""
    garantir_base()
    os.makedirs(pasta, exist_ok=True)
    if nome not in GERADORES:
        print(f"   Não há gerador de exemplo para '{nome}': coloque seus .txt em {pasta}")
        return None
    try:
        semente = 1000 + int(nome.replace("fase", ""))
    except ValueError:
        semente = 1000
    rnd = random.Random(semente)
    docs = GERADORES[nome](rnd, n or N_EXEMPLOS.get(nome, 3000))
    caminho = os.path.join(pasta, f"exemplo_{nome}.txt")
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(docs) + "\n")
    print(f"   {len(docs):,} exemplos escritos em {os.path.relpath(caminho, RAIZ)}")
    return caminho
