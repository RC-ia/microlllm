# -*- coding: utf-8 -*-
"""Prova fixa: uma lista de pedidos que o modelo tem de acertar.

A prova é feita sem sorteio (sempre a resposta mais provável) e confere:
  - se o modelo transforma o pedido na pesquisa certa;
  - se ele gera a ação certa;
  - se a resposta final usa a informação que a fonte de dados devolveu
    (e não algo decorado).
Os fatos dos textos de treino são todos sorteados, então um modelo que só
decorou não consegue acertar a parte da resposta.

Roda sozinha no fim do treino automático, ou pela opção "Fazer a prova" do menu."""
import sys
import os

RAIZ = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import conversar  # noqa: E402
import pesquisa  # noqa: E402
from tokenizador import Tokenizador  # noqa: E402
from treinar import carregar_config, dispositivo  # noqa: E402


def _capital(pais):
    return pesquisa.base()["capitais"][pais][1]


def _tempo(cidade, quando):
    info = pesquisa.base()["tempo"][cidade][quando]
    # Confere dois fatos copiados da fonte: a condição e a temperatura máxima.
    return [info["condicao"], f"máxima de {info['temperatura']} graus"]


def _hora():
    return pesquisa.pesquisar("hora atual").replace("Agora são ", "").rstrip(".")


def _sala(consulta):
    r = pesquisa.pesquisar(consulta)
    return r.split(" está")[0] if "está" in r else "sala livre"


def _definicao(tema):
    return pesquisa.pesquisar(f"o que é {tema}").rstrip(".")


# (pedido, pesquisa esperada, resposta final esperada, ações esperadas)
ITENS = [
    ("ligue a luz da cozinha", None, None, ["<acao>ligar</acao> <objeto>luz cozinha</objeto>"]),
    ("abra a porta do quarto", None, None, ["<acao>abrir</acao> <objeto>porta quarto</objeto>"]),
    ("me lembre de tomar água às 15h", None, None, ["<acao>criar</acao> <objeto>lembrete tomar água 15h</objeto>"]),
    ("qual é a capital da França?", "capital da França",
     lambda: [_capital("França"), "centro administrativo"], None),
    ("qual é a capital do Japão?", "capital do Japão",
     lambda: [_capital("Japão"), "centro administrativo"], None),
    ("como está o tempo em Curitiba hoje?", "tempo em Curitiba hoje", lambda: _tempo("Curitiba", "hoje"), None),
    ("como está o tempo em Recife amanhã?", "tempo em Recife amanhã", lambda: _tempo("Recife", "amanha"), None),
    ("que horas são?", "hora atual", _hora, None),
    ("tem alguma sala livre sexta às 14h?", "sala livre sexta 14h", lambda: _sala("sala livre sexta 14h"), None),
    ("o que é python?", "o que é python", lambda: _definicao("python"), None),
    ("o que é algoritmo?", "o que é algoritmo", lambda: _definicao("algoritmo"), None),
    ("para que serve um parafuso?", "para que serve um parafuso", "Não encontrei", None),
    ("quanto está o dólar hoje?", "cotação do dólar hoje", "Não encontrei", None),
    ("Preciso de duas informações: qual é a capital da Espanha e como está o tempo em Natal hoje.",
     "capital da Espanha", lambda: _capital("Espanha"), None),
    ("Bom dia! Antes de sair, preciso saber como estará o tempo em Porto amanhã. "
     "Se estiver chovendo, crie um lembrete para eu levar o guarda-chuva.",
     "tempo em Porto amanhã", None, None),
    ("Vou sair, então faça o seguinte: desligue o ventilador da sala, feche a janela do quarto "
     "e ligue a tv da cozinha.", None, None,
     ["<acao>desligar</acao> <objeto>ventilador sala</objeto>",
      "<acao>fechar</acao> <objeto>janela quarto</objeto>",
      "<acao>ligar</acao> <objeto>tv cozinha</objeto>"]),
]


def fazer_prova(cfg=None, eco=True):
    """Faz a prova e devolve (acertos, total), ou None se não houver modelo."""
    cfg = cfg or carregar_config()
    device = dispositivo()
    r = conversar.carregar_modelo(cfg, device)
    if r is None:
        print("\nProva: não encontrei um modelo treinado. Rode o treino primeiro.")
        return None
    modelo, fase = r
    tok = Tokenizador()
    # sem sorteio, para a prova dar sempre o mesmo resultado
    cfg_prova = dict(cfg, geracao=dict(cfg["geracao"], top_k=1, max_tokens=160))
    if eco:
        print(f"\n===== PROVA FIXA (modelo treinado até a {fase}, sem sorteio) =====")
    acertos, falhas = 0, []
    for pedido, pesquisa_esp, resposta_esp, acoes_esp in ITENS:
        _, saida = conversar.responder(modelo, tok, cfg_prova, [], pedido, device, eco=False)
        gerado = saida.split("\nResultado:")[0]                       # o que veio antes do 1º resultado
        final = saida.split("\nResultado:")[-1].split("Executor:", 1)[-1]   # a resposta final
        erros = []
        if pesquisa_esp and f"<pesquisar>{pesquisa_esp}</pesquisar>" not in gerado:
            erros.append(f"pesquisa esperada: {pesquisa_esp}")
        for acao in acoes_esp or []:
            if acao not in saida:
                erros.append(f"ação esperada: {acao}")
        if resposta_esp:
            esperado = resposta_esp() if callable(resposta_esp) else resposta_esp
            partes = esperado if isinstance(esperado, (list, tuple)) else [esperado]
            for parte in partes:
                if parte.lower() not in final.lower():
                    erros.append(f"a resposta deveria conter: {parte}")
        if erros:
            falhas.append((pedido, erros, saida))
        else:
            acertos += 1
        if eco:
            print(f"  [{'OK' if not erros else 'FALHOU'}] {pedido}")
    if eco:
        print(f"\nProva fixa: {acertos} de {len(ITENS)} pedidos certos.")
        for pedido, erros, saida in falhas:
            print(f"\n  Pedido: {pedido}")
            for e in erros:
                print(f"    - {e}")
            print(f"    Resposta do modelo: {saida.strip()[:220].replace(chr(10), ' ⏎ ')}")
    return acertos, len(ITENS)


if __name__ == "__main__":
    fazer_prova()
