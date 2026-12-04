# -*- coding: utf-8 -*-
"""Treinador do Modelo Executor MoE - sem flags e sem linha de comando.

Como usar: dê duplo clique em TREINAR.bat e escolha a fase no menu.
Todos os ajustes (tamanho do modelo, passos, lote...) ficam em config.json.

O treino é contínuo: cada fase começa a partir do modelo da fase anterior, e se
o treino for interrompido (Ctrl+C, queda de energia...) basta rodar de novo
que ele continua de onde parou.
"""
import sys
import os
import json
import time
import math
import random
import shutil

RAIZ = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch

from tokenizador import Tokenizador, VOCAB
from modelo import ModeloMoE, contar_parametros
from dados import carregar_fase, carregar_fase_exemplos, listar_txt, Sequencia, montar_lote
import gerar_dados_exemplo

ARQ_CONFIG = os.path.join(RAIZ, "config.json")
PASTA_CKPT = os.path.join(RAIZ, "checkpoints")
PASTA_LOGS = os.path.join(RAIZ, "logs")
ARQ_STATUS = os.path.join(PASTA_CKPT, "status.json")
ARQ_HISTORICO = os.path.join(PASTA_LOGS, "historico.csv")

CONFIG_PADRAO = {
    # "menu" = mostra as opções ao abrir TREINAR.bat
    # "automatico" = treina as fases na ordem, sem perguntar nada (útil no Kaggle)
    "modo": "menu",
    "modelo": {
        "dim": 256,
        "camadas": 6,
        "cabecas": 8,
        "experts": 8,
        "experts_por_token": 2,
        "dim_ff": 320,
        "dropout": 0.0,
        "contexto_max": 32768,
    },
    "treino": {
        "lr": 3e-4,
        "beta1": 0.9,
        "beta2": 0.95,
        "peso_decay": 0.1,
        "aquecimento": 100,
        "grad_clip": 1.0,
        "aux_experts": 0.01,
        "precisao_mista": False,
        "acumulo": 1,
        "semente": 42,
        "validacao_frac": 0.02,
        "log_cada": 50,
        "val_cada": 200,
        "val_max_janelas": 64,
        "salvar_cada": 100,
        "passos_extra": 300,
        "revisao_frac": 0.25,
    },
    "fases": {
        "fase1": {"nome": "Base de texto longo (sem chamadas)", "pasta": "dados/fase1",
                  "passos": 600, "lote": 4, "seq": 4096, "lr": 3e-4, "checkpointar": True},
        "fase2": {"nome": "Texto aumentado", "pasta": "dados/fase2", "passos": 1500, "lote": 8,
                  "seq": 1024, "lr": 4e-4, "amostragem": "mensagens"},
        "fase3": {"nome": "Texto bem elaborado", "pasta": "dados/fase3", "passos": 1200, "lote": 4,
                  "seq": 2304, "lr": 3e-4, "amostragem": "mensagens"},
    },
    "geracao": {
        "temperatura": 0.3,
        "top_k": 40,
        "max_tokens": 200,
        "max_pesquisas": 3,
    },
}


# ---------- configuração ----------

def mesclar(padrao, cfg):
    """Preenche chaves que faltam no config.json com os valores padrão."""
    out = dict(padrao)
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = mesclar(out[k], v)
        else:
            out[k] = v
    return out


def carregar_config():
    if not os.path.exists(ARQ_CONFIG):
        with open(ARQ_CONFIG, "w", encoding="utf-8") as f:
            json.dump(CONFIG_PADRAO, f, indent=2, ensure_ascii=False)
        return json.loads(json.dumps(CONFIG_PADRAO))
    try:
        with open(ARQ_CONFIG, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as e:
        print(f"ERRO: o arquivo config.json tem um erro de formatação: {e}")
        print("Apague o config.json para que ele seja recriado com os valores padrão.")
        sys.exit(1)
    return mesclar(CONFIG_PADRAO, cfg)


_DISPOSITIVO = None


def dispositivo():
    global _DISPOSITIVO
    if _DISPOSITIVO is None:
        if torch.cuda.is_available():
            _DISPOSITIVO = torch.device("cuda")
        else:
            print("AVISO: GPU não encontrada. O treino vai rodar no processador (bem mais lento).")
            _DISPOSITIVO = torch.device("cpu")
    return _DISPOSITIVO


def lr_em(passo, fase, cfg_t):
    """Taxa de aprendizado do passo: sobe no aquecimento, depois desce suavemente."""
    base = float(fase.get("lr", cfg_t["lr"]))
    minimo = base * 0.1
    total = int(fase["passos"])
    aquec = max(1, min(int(cfg_t["aquecimento"]), total // 10))
    if passo < aquec:
        return base * (passo + 1) / aquec
    if passo >= total:
        return minimo
    prog = (passo - aquec) / max(1, total - aquec)
    return minimo + 0.5 * (base - minimo) * (1.0 + math.cos(math.pi * prog))


def _tempo(seg):
    seg = int(seg)
    return f"{seg}s" if seg < 60 else f"{seg // 60}min {seg % 60:02d}s"


# ---------- checkpoints ----------

def caminho_ckpt(nome):
    return os.path.join(PASTA_CKPT, f"{nome}.pt")


def ler_status():
    try:
        with open(ARQ_STATUS, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def gravar_status(nome, dados):
    st = ler_status()
    st[nome] = dados
    with open(ARQ_STATUS, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)


def gravar_historico(nome, passo, perda, val):
    os.makedirs(PASTA_LOGS, exist_ok=True)
    novo = not os.path.exists(ARQ_HISTORICO)
    with open(ARQ_HISTORICO, "a", encoding="utf-8") as f:
        if novo:
            f.write("fase,passo,perda_treino,perda_validacao\n")
        v = "" if val is None else f"{val:.4f}"
        f.write(f"{nome},{passo},{perda:.4f},{v}\n")


def atualizar_ultimo(cfg):
    """ultimo.pt = cópia do checkpoint da fase mais avançada que já tem treino."""
    for nome in reversed(list(cfg["fases"])):
        if os.path.exists(caminho_ckpt(nome)):
            shutil.copyfile(caminho_ckpt(nome), os.path.join(PASTA_CKPT, "ultimo.pt"))
            return


def salvar(nome, modelo, otim, scaler, passo, passos, historico, melhor_val, cfg, perda_val=None):
    estado = {
        "modelo": modelo.state_dict(),
        "otimizador": otim.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "fase": nome,
        "passo": passo,
        "passos": passos,
        "historico": historico,
        "melhor_val": melhor_val,
        "modelo_cfg": dict(cfg["modelo"]),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    caminho = caminho_ckpt(nome)
    os.makedirs(PASTA_CKPT, exist_ok=True)
    tmp = caminho + ".tmp"
    torch.save(estado, tmp)
    os.replace(tmp, caminho)
    gravar_status(nome, {
        "passo": passo, "passos": passos, "perda_validacao": perda_val,
        "concluida": passo >= passos, "atualizado": time.strftime("%d/%m/%Y %H:%M"),
    })
    atualizar_ultimo(cfg)


def carregar_pesos(modelo, ck):
    try:
        modelo.load_state_dict(ck["modelo"])
    except RuntimeError:
        print("ERRO: o checkpoint salvo não combina com esta versão do modelo (o vocabulário mudou).")
        print("Apague a pasta 'checkpoints' e treine de novo.")
        sys.exit(1)


def conferir_modelo(ck, cfg):
    if ck.get("modelo_cfg") != dict(cfg["modelo"]):
        print("ERRO: o tamanho do modelo em config.json (parte \"modelo\") é diferente do que")
        print("foi usado quando este treino começou. Para começar do zero com o novo tamanho,")
        print("apague a pasta 'checkpoints'.")
        sys.exit(1)


# ---------- um passo de treino ----------

def novo_otimizador(modelo, cfg_t):
    decai, nao_decai = [], []
    for p in modelo.parameters():
        (decai if p.dim() >= 2 else nao_decai).append(p)
    grupos = [{"params": decai, "weight_decay": float(cfg_t["peso_decay"])},
              {"params": nao_decai, "weight_decay": 0.0}]
    return torch.optim.AdamW(grupos, lr=float(cfg_t["lr"]),
                             betas=(float(cfg_t["beta1"]), float(cfg_t["beta2"])))


def passo_treino(modelo, otim, scaler, texto, lote, seq, acumulo, clip, device, checkpointar=False):
    modelo.train()
    otim.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(acumulo):
        inicios = torch.randint(0, texto.numel() - seq - 1, (lote,)).tolist()
        x, y, p = texto.janelas(inicios, seq)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            _, perda = modelo(x, y, p, checkpointar=checkpointar)
        scaler.scale(perda / acumulo).backward()
        total += float(perda.item())
    scaler.unscale_(otim)
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), clip)
    scaler.step(otim)
    scaler.update()
    return total / acumulo


@torch.no_grad()
def validar(modelo, texto, lote, seq, device, max_janelas=64):
    """Perda (só nos tokens cobrados) em textos que o modelo nunca viu.
    Devolve None se não houver textos de validação."""
    if texto.numel() < seq + 2:
        return None
    modelo.eval()
    n = min(max_janelas, (texto.numel() - 1) // seq)
    inicios = [i * seq for i in range(n)]
    x, y, p = texto.janelas(inicios, seq)
    soma = peso_total = 0.0
    for k in range(0, n, lote):
        modelo(x[k:k + lote], y[k:k + lote], p[k:k + lote])
        w = float(p[k:k + lote].sum())          # peso da janela = tokens cobrados nela
        soma += float(modelo.ultima_perda_lm.item()) * w
        peso_total += w
    return soma / peso_total if peso_total > 0 else None


def passo_treino_exemplos(modelo, otim, scaler, exemplos, lote, seq, acumulo, clip, device,
                          checkpointar=False, rnd=None):
    """Passo de treino no modo 'mensagens': cada amostra é um documento inteiro
    (uma mensagem ou uma conversa de turnos), com preenchimento no fim."""
    modelo.train()
    otim.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(acumulo):
        escolhas = [exemplos[rnd.randrange(len(exemplos))] for _ in range(lote)]
        x, y, p = montar_lote(escolhas, seq)
        x, y, p = x.to(device), y.to(device), p.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            _, perda = modelo(x, y, p, checkpointar=checkpointar)
        scaler.scale(perda / acumulo).backward()
        total += float(perda.item())
    scaler.unscale_(otim)
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), clip)
    scaler.step(otim)
    scaler.update()
    return total / acumulo


@torch.no_grad()
def validar_exemplos(modelo, exemplos, lote, seq, device, max_exemplos=64):
    """Perda de validação no modo 'mensagens'."""
    if not exemplos:
        return None
    modelo.eval()
    amostra = exemplos[:max_exemplos]
    soma = peso_total = 0.0
    for k in range(0, len(amostra), lote):
        x, y, p = montar_lote(amostra[k:k + lote], seq)
        x, y, p = x.to(device), y.to(device), p.to(device)
        modelo(x, y, p)
        w = float(p.sum())
        soma += float(modelo.ultima_perda_lm.item()) * w
        peso_total += w
    return soma / peso_total if peso_total > 0 else None


@torch.no_grad()
def _uso_do_lote(modelo, x):
    modelo(x)
    fracs = torch.stack([b.moe.ultima_distribuicao for b in modelo.blocos]).mean(0)
    return fracs.tolist()


@torch.no_grad()
def uso_dos_experts(modelo, texto, seq, device):
    """Fração dos tokens enviada a cada expert (média das camadas)."""
    modelo.eval()
    if texto.numel() > 200000:
        texto = Sequencia.de_tokens(texto.ids[:200000].tolist()).to(device)
    n = min(16, max(1, (texto.numel() - seq - 1) // max(1, seq)))
    inicios = torch.linspace(0, texto.numel() - seq - 1, n).long().tolist()
    x, _, _ = texto.janelas(inicios, seq)
    return _uso_do_lote(modelo, x)


@torch.no_grad()
def uso_dos_experts_exemplos(modelo, exemplos, seq, device):
    modelo.eval()
    x, _, _ = montar_lote(exemplos[:16], seq)
    return _uso_do_lote(modelo, x.to(device))
    fracs = torch.stack([b.moe.ultima_distribuicao for b in modelo.blocos]).mean(0)
    return fracs.tolist()


# ---------- treino de uma fase ----------

def treinar_fase(cfg, nome, interativo=True):
    fases = list(cfg["fases"])
    fase = cfg["fases"][nome]
    cfg_t = cfg["treino"]

    pasta_dados = os.path.join(RAIZ, fase["pasta"])
    os.makedirs(pasta_dados, exist_ok=True)
    if not listar_txt(pasta_dados):
        print(f"\nA pasta {fase['pasta']} ainda não tem textos. Gerando textos de exemplo...")
        if gerar_dados_exemplo.gerar_fase(nome, pasta_dados) is None:
            print(f"ERRO: coloque arquivos .txt em {fase['pasta']} para treinar esta fase.")
            return "erro"

    tok = Tokenizador()
    lote, seq = int(fase["lote"]), int(fase["seq"])
    amostragem = str(fase.get("amostragem", "texto")).strip().lower()

    tok = Tokenizador()
    if amostragem == "mensagens":
        bruto = carregar_fase_exemplos(pasta_dados, tok, float(cfg_t["validacao_frac"]))
        treino_ok = [i for i in bruto["treino"] if len(i[0]) <= seq]
        val_ok = [i for i in bruto["val"] if len(i[0]) <= seq]
        descartados = len(bruto["treino"]) - len(treino_ok)
        dados = {"treino": treino_ok, "val": val_ok, "n_docs": bruto["n_docs"], "n_val": bruto["n_val"]}
        print(f"\n=== {nome.upper()}: {fase['nome']} ===")
        print(f"Textos: {dados['n_docs']:,} mensagens | treino: {len(treino_ok):,} "
              f"| validação: {len(val_ok):,}")
        if descartados:
            print(f"({descartados:,} mensagens maiores que a janela de {seq} tokens foram descartadas)")
        tokens = sum(len(i[0]) for i in treino_ok)
        cobrados = sum(sum(p) for _, _, p in treino_ok)
        print(f"Cada mensagem é uma amostra separada, preenchida no fim até {seq} tokens.")
        print(f"O modelo é cobrado em {cobrados:,.0f} de {tokens:,} tokens "
              f"({100 * cobrados / max(1, tokens):.0f}%): só as respostas do Executor.")
        if not treino_ok:
            print(f"ERRO: nenhuma mensagem cabe em {seq} tokens. Aumente 'seq' no config.json.")
            return "erro"
    else:
        dados = carregar_fase(pasta_dados, tok, float(cfg_t["validacao_frac"]))
        print(f"\n=== {nome.upper()}: {fase['nome']} ===")
        print(f"Textos: {dados['n_docs']:,} exemplos | tokens de treino: {dados['treino'].numel():,} "
              f"| tokens de validação: {dados['val'].numel():,}")
        cobrados = dados["treino"].cobrados()
        print(f"O modelo é cobrado em {cobrados:,.0f} deles "
              f"({100 * cobrados / max(1, dados['treino'].numel()):.0f}%): só as respostas do Executor.")

    # Revisão: em parte dos passos, o modelo relê os textos das fases anteriores.
    # Sem isso, a fase nova acabava apagando o que só as fases antigas ensinavam.
    frac_rev = float(cfg_t.get("revisao_frac", 0.0))
    revisao = None
    if frac_rev > 0 and fases.index(nome) > 0:
        partes = []
        for anterior in fases[:fases.index(nome)]:
            pasta_ant = os.path.join(RAIZ, cfg["fases"][anterior]["pasta"])
            if listar_txt(pasta_ant):
                partes.append(carregar_fase(pasta_ant, tok, 0.0)["treino"])
        if partes:
            revisao = Sequencia.concat(partes)
            print(f"Revisão: {frac_rev:.0%} dos passos usam os textos das fases anteriores "
                  f"({revisao.numel():,} tokens), para o modelo não esquecê-los.")

    device = dispositivo()
    random.seed(int(cfg_t["semente"]))
    torch.manual_seed(int(cfg_t["semente"]))
    modelo = ModeloMoE(cfg["modelo"], float(cfg_t["aux_experts"]), VOCAB).to(device)
    otim = novo_otimizador(modelo, cfg_t)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg_t["precisao_mista"]) and device.type == "cuda")
    passo, historico, melhor_val = 0, [], float("inf")

    caminho = caminho_ckpt(nome)
    if os.path.exists(caminho):
        # Já há treino desta fase: continuar de onde parou.
        ck = torch.load(caminho, map_location=device, weights_only=False)
        conferir_modelo(ck, cfg)
        carregar_pesos(modelo, ck)
        otim.load_state_dict(ck["otimizador"])
        if ck.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        passo = int(ck["passo"])
        historico = ck.get("historico", [])
        melhor_val = float(ck.get("melhor_val", float("inf")))
        if ck.get("rng_torch") is not None:
            torch.set_rng_state(ck["rng_torch"].cpu())
        if ck.get("rng_cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng_cuda"]])
        print(f"Continuando de onde parou: passo {passo} de {fase['passos']}.")
        if passo >= int(fase["passos"]):
            if not interativo:
                print("Fase já concluída. Pulando.")
                return "concluida"
            extra = int(cfg_t["passos_extra"])
            r = input(f"Esta fase já foi concluída ({passo} passos). "
                      f"Treinar mais {extra} passos com os textos atuais? (s/n): ")
            if r.strip().lower() not in ("s", "sim"):
                return "concluida"
    else:
        # Primeira vez nesta fase: começar a partir da fase anterior já treinada.
        anterior = next((n for n in reversed(fases[:fases.index(nome)]) if os.path.exists(caminho_ckpt(n))), None)
        if anterior:
            ck = torch.load(caminho_ckpt(anterior), map_location=device, weights_only=False)
            conferir_modelo(ck, cfg)
            carregar_pesos(modelo, ck)
            print(f"Começando a partir do modelo já treinado na {anterior} (treinamento contínuo).")
        elif fases.index(nome) > 0 and interativo:
            r = input(f"As fases anteriores ainda não foram treinadas. O ideal é treinar na ordem "
                      f"({' -> '.join(fases)}).\nTreinar a {nome} do zero mesmo assim? (s/n): ")
            if r.strip().lower() not in ("s", "sim"):
                return "cancelado"

    if amostragem != "mensagens" and dados["treino"].numel() < seq + 2:
        print(f"ERRO: os textos desta fase são poucos demais para uma sequência de {seq} tokens. "
              f"Adicione mais textos em {fase['pasta']}.")
        return "erro"
    alvo_passos = int(fase["passos"])
    fim = alvo_passos if passo < alvo_passos else passo + int(cfg_t["passos_extra"])

    total, ativos = contar_parametros(modelo)
    print(f"Modelo: {total:,} parâmetros no total | {ativos:,} ativos por token")
    if amostragem == "mensagens":
        print(f"Dispositivo: {device} | lote {lote} mensagens, até {seq} tokens cada | passos: {passo} -> {fim}\n")
    else:
        print(f"Dispositivo: {device} | lote {lote} x sequência de {seq} tokens | passos: {passo} -> {fim}\n")

    if amostragem == "mensagens":
        tokens_t, tokens_v = dados["treino"], dados["val"]
    else:
        tokens_t = dados["treino"].to(device)
        tokens_v = dados["val"].to(device)
    tokens_rev = revisao.to(device) if revisao is not None and revisao.numel() >= seq + 2 else None
    log_cada, val_cada, salvar_cada = int(cfg_t["log_cada"]), int(cfg_t["val_cada"]), int(cfg_t["salvar_cada"])
    t0, ref = time.time(), passo
    perdas, desde_val = [], []
    val = None

    try:
        while passo < fim:
            lr = lr_em(passo, fase, cfg_t)
            for g in otim.param_groups:
                g["lr"] = lr
            if tokens_rev is not None and random.random() < frac_rev:
                perda = passo_treino(modelo, otim, scaler, tokens_rev, lote, seq, int(cfg_t["acumulo"]),
                                     float(cfg_t["grad_clip"]), device, bool(fase.get("checkpointar", False)))
            elif amostragem == "mensagens":
                perda = passo_treino_exemplos(modelo, otim, scaler, tokens_t, lote, seq, int(cfg_t["acumulo"]),
                                              float(cfg_t["grad_clip"]), device,
                                              bool(fase.get("checkpointar", False)), rnd=random)
            else:
                perda = passo_treino(modelo, otim, scaler, tokens_t, lote, seq, int(cfg_t["acumulo"]),
                                     float(cfg_t["grad_clip"]), device, bool(fase.get("checkpointar", False)))
            perdas.append(perda)
            desde_val.append(perda)
            passo += 1

            if passo % log_cada == 0 or passo == fim:
                dt = time.time() - t0
                vel = (passo - ref) / dt if dt > 0 else 0.0
                falta = (fim - passo) / vel if vel > 0 else 0.0
                print(f"  passo {passo:>5}/{fim} | perda {sum(perdas) / len(perdas):.3f} | lr {lr:.1e} "
                      f"| {vel:.2f} passos/s | falta {_tempo(falta)}")
                perdas = []

            if passo % val_cada == 0 or passo == fim:
                if amostragem == "mensagens":
                    val = validar_exemplos(modelo, tokens_v, lote, seq, device, int(cfg_t["val_max_janelas"]))
                else:
                    val = validar(modelo, tokens_v, lote, seq, device, int(cfg_t["val_max_janelas"]))
                media = sum(desde_val) / len(desde_val) if desde_val else float("nan")
                desde_val = []
                melhor_val = min(melhor_val, val) if val is not None else melhor_val
                historico.append({"passo": passo, "perda_treino": media, "perda_validacao": val})
                gravar_historico(nome, passo, media, val)
                if val is not None:
                    print(f"  -> perda de validação: {val:.3f}")
                salvar(nome, modelo, otim, scaler, passo, alvo_passos, historico, melhor_val, cfg, val)

            elif passo % salvar_cada == 0:
                salvar(nome, modelo, otim, scaler, passo, alvo_passos, historico, melhor_val, cfg, val)
    except KeyboardInterrupt:
        print("\nInterrompido. Salvando o progresso antes de sair...")
        salvar(nome, modelo, otim, scaler, passo, alvo_passos, historico, melhor_val, cfg, val)
        print("Salvo. Rode novamente para continuar deste ponto.")
        return "interrompido"

    if amostragem == "mensagens":
        uso = uso_dos_experts_exemplos(modelo, tokens_t, seq, device)
    else:
        uso = uso_dos_experts(modelo, tokens_t, seq, device)
    print("\nUso dos experts (fração dos tokens enviada a cada expert, média das camadas):")
    print("  " + "  ".join(f"e{i}:{u * 100:.0f}%" for i, u in enumerate(uso)))
    if val is not None:
        print(f"\nFase {nome} concluída! Perda de validação: {val:.3f} (melhor: {melhor_val:.3f})")
    else:
        print(f"\nFase {nome} concluída! Perda de treino: {sum(desde_val) / max(1, len(desde_val)):.3f}")
    return "ok"


def treinar_tudo(cfg):
    fases = list(cfg["fases"])
    print(f"\nModo automático: treina na ordem ({' -> '.join(fases)}), continuando de onde parou.")
    for nome in fases:
        r = treinar_fase(cfg, nome, interativo=False)
        if r in ("interrompido", "erro"):
            return r
    resumo_final(cfg)
    try:
        import prova
        prova.fazer_prova(cfg)
    except Exception as e:                      # a prova é só um diagnóstico: não pode derrubar o treino
        print(f"\n(A prova fixa não pôde ser feita: {e})")
    return "ok"


# ---------- menu ----------

def _situacao(s):
    if not s:
        return "ainda não treinada"
    if s.get("concluida"):
        v = s.get("perda_validacao")
        extra = f", validação {v:.3f}" if isinstance(v, (int, float)) else ""
        return f"concluída ({s['passo']} passos{extra})"
    return f"em andamento ({s['passo']} de {s['passos']} passos)"


def resumo_final(cfg):
    st = ler_status()
    print("\n" + "=" * 60)
    print("  RESUMO")
    print("=" * 60)
    for nome in cfg["fases"]:
        s = st.get(nome)
        if s:
            print(f"  {nome}: {_situacao(s)}")
    print("\n  Para conversar com o modelo, dê duplo clique em CONVERSAR.bat")


def status_detalhado(cfg):
    st = ler_status()
    print("\n" + "-" * 60)
    for nome in cfg["fases"]:
        f = cfg["fases"][nome]
        print(f"{nome} - {f['nome']}")
        print(f"   textos: {len(listar_txt(os.path.join(RAIZ, f['pasta'])))} arquivo(s) em {f['pasta']}")
        print(f"   planejado: {f['passos']} passos, lote {f['lote']}, sequência {f['seq']}, lr {f.get('lr', cfg['treino']['lr'])}")
        s = st.get(nome)
        print(f"   situação: {_situacao(s)}" + (f" (salvo em {s['atualizado']})" if s else ""))
        print(f"   checkpoint: {'sim' if os.path.exists(caminho_ckpt(nome)) else 'não'}")
    print("-" * 60)
    print(f"Histórico de perdas: {os.path.relpath(ARQ_HISTORICO, RAIZ)}")


def main():
    cfg = carregar_config()
    os.makedirs(PASTA_CKPT, exist_ok=True)
    os.makedirs(PASTA_LOGS, exist_ok=True)
    fases = list(cfg["fases"])
    device = dispositivo()
    total, ativos = contar_parametros(ModeloMoE(cfg["modelo"], 1.0, VOCAB))

    # Tag de modo automático: sem menu e sem precisar digitar opção alguma.
    # No Kaggle também entra automatico só pelo fato de estar em /kaggle/working.
    modo = str(cfg.get("modo", "menu")).strip().lower()
    if modo.startswith("auto") or os.path.isdir("/kaggle/working"):
        print("Modo automático ativado (chave 'modo' do config.json). Treinando as fases na ordem...")
        treinar_tudo(cfg)
        return

    while True:
        st = ler_status()
        print("\n" + "=" * 60)
        print("  TREINADOR - Modelo Executor MoE")
        print("=" * 60)
        print(f"  Modelo: {total:,} parâmetros no total ({ativos:,} ativos por token) | {device}")
        print("  Textos: " + " | ".join(
            f"{n}: {len(listar_txt(os.path.join(RAIZ, cfg['fases'][n]['pasta'])))} arquivo(s)" for n in fases))
        print()
        for i, nome in enumerate(fases, 1):
            print(f"  [{i}] {nome}: {cfg['fases'][nome]['nome']} - {_situacao(st.get(nome))}")
        print(f"  [{len(fases) + 1}] Automático: treina as fases na ordem, pulando as já concluídas")
        print(f"  [{len(fases) + 2}] Status detalhado")
        print(f"  [{len(fases) + 3}] Fazer a prova fixa (confere o que o modelo aprendeu)")
        print("  [0] Sair")
        try:
            escolha = input("\n  Escolha uma opção e tecle Enter: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if escolha in ("0", ""):
            return
        if escolha.isdigit() and 1 <= int(escolha) <= len(fases):
            try:
                treinar_fase(cfg, fases[int(escolha) - 1], interativo=True)
            except KeyboardInterrupt:
                print("\nCancelado.")
        elif escolha == str(len(fases) + 1):
            try:
                treinar_tudo(cfg)
            except KeyboardInterrupt:
                print("\nCancelado.")
        elif escolha == str(len(fases) + 2):
            status_detalhado(cfg)
        elif escolha == str(len(fases) + 3):
            import prova
            prova.fazer_prova(cfg)
        else:
            print("  Opção inválida. Tente de novo.")


if __name__ == "__main__":
    main()
