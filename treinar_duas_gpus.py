# -*- coding: utf-8 -*-
"""Executa o treinador atual com DDP em duas GPUs.

Inicie com:
  python -m torch.distributed.run --standalone --nproc_per_node=2 treinar_duas_gpus.py

O lote configurado é global e arredondado para cima ao múltiplo de 2 mais
próximo, quando necessário. Cada GPU recebe metade do lote global efetivo.
"""
import builtins
import math
import os
import random

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import treinar


def main():
    world_size = int(os.environ.get("WORLD_SIZE", "2"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size != 2:
        raise RuntimeError(f"Esperadas exatamente 2 GPUs/processos; recebidos {world_size}.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        raise RuntimeError("Este modo requer duas GPUs CUDA visíveis para o PyTorch.")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    try:
        if rank != 0:
            # Só o processo principal exibe o menu e o progresso.
            builtins.print = lambda *args, **kwargs: None

        modelo_original = treinar.ModeloMoE

        class ModeloDDP(DistributedDataParallel):
            """Preserva a interface do modelo usada pelo treinador e checkpoints."""
            def __getattr__(self, nome):
                try:
                    return super().__getattr__(nome)
                except AttributeError:
                    return getattr(self.module, nome)

            def state_dict(self, *args, **kwargs):
                return self.module.state_dict(*args, **kwargs)

            def load_state_dict(self, state_dict, strict=True, assign=False):
                try:
                    return self.module.load_state_dict(state_dict, strict=strict, assign=assign)
                except TypeError:  # Compatibilidade com versões antigas do PyTorch.
                    return self.module.load_state_dict(state_dict, strict=strict)

        def criar_modelo(*args, **kwargs):
            base = modelo_original(*args, **kwargs).to(torch.device("cuda", local_rank))
            # O MoE executa experts condicionalmente: um rank pode não usar
            # determinado expert em um passo, então o DDP precisa detectar isso.
            return ModeloDDP(base, device_ids=[local_rank], output_device=local_rank,
                             find_unused_parameters=True)

        treinar.ModeloMoE = criar_modelo

        salvar_original = treinar.salvar
        treinar.salvar = lambda *args, **kwargs: salvar_original(*args, **kwargs) if rank == 0 else None
        historico_original = treinar.gravar_historico
        treinar.gravar_historico = lambda *args, **kwargs: historico_original(*args, **kwargs) if rank == 0 else None

        config_original = treinar.carregar_config
        def carregar_config_duas_gpus():
            cfg = config_original()
            cfg["modo"] = "automatico"
            for nome, fase in cfg["fases"].items():
                lote_configurado = int(fase["lote"])
                if lote_configurado < 1:
                    raise ValueError(f"{nome}: o lote deve ser pelo menos 1.")
                # Garante lote local igual para os dois ranks. Ex.: lote 1 -> lote global 2.
                lote_global = math.ceil(lote_configurado / world_size) * world_size
                fase["lote"] = lote_global
                if rank == 0 and lote_global != lote_configurado:
                    print(f"{nome}: lote {lote_configurado} arredondado para {lote_global} "
                          "para dividir igualmente entre as GPUs.")
            return cfg
        treinar.carregar_config = carregar_config_duas_gpus

        contador = 0
        def semente_por_rank():
            nonlocal contador
            semente = 42000 + contador * world_size + rank
            random.seed(semente)
            torch.manual_seed(semente)
            torch.cuda.manual_seed_all(semente)
            contador += 1

        passo_texto_original = treinar.passo_treino
        def passo_texto_distribuido(modelo, otim, scaler, texto, lote, seq, acumulo, clip,
                                    device, checkpointar=False):
            semente_por_rank()
            return passo_texto_original(modelo, otim, scaler, texto, lote // world_size,
                                        seq, acumulo, clip, device, checkpointar)
        treinar.passo_treino = passo_texto_distribuido

        passo_exemplos_original = treinar.passo_treino_exemplos
        def passo_exemplos_distribuido(modelo, otim, scaler, exemplos, lote, seq, acumulo,
                                       clip, device, checkpointar=False, rnd=None):
            semente_por_rank()
            return passo_exemplos_original(modelo, otim, scaler, exemplos,
                                           lote // world_size, seq, acumulo, clip,
                                           device, checkpointar, rnd=rnd)
        treinar.passo_treino_exemplos = passo_exemplos_distribuido

        treinar.main()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
