# -*- coding: utf-8 -*-
"""Executa o treinador existente com DDP em duas GPUs.

Inicie com:
  python -m torch.distributed.run --standalone --nproc_per_node=2 treinar_duas_gpus.py

O valor de lote configurado continua sendo o lote global e é dividido igualmente
entre as duas GPUs. Cada processo recebe dados diferentes; o DDP sincroniza os
gradientes em cada passo.
"""
import builtins
import os
import random

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import treinar


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("Este modo requer duas GPUs CUDA visíveis para o PyTorch.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "2"))
    if world_size != 2:
        raise RuntimeError(f"Esperadas exatamente 2 GPUs/processos; recebidos {world_size}.")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    if rank != 0:
        # Somente o processo principal mostra o menu, progresso e diagnósticos.
        builtins.print = lambda *args, **kwargs: None

    modelo_original = treinar.ModeloMoE

    class ModeloDDP(DistributedDataParallel):
        """DDP com interface transparente para o treinador e checkpoints antigos."""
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
        return ModeloDDP(base, device_ids=[local_rank], output_device=local_rank)

    treinar.ModeloMoE = criar_modelo

    salvar_original = treinar.salvar
    treinar.salvar = lambda *args, **kwargs: salvar_original(*args, **kwargs) if rank == 0 else None
    historico_original = treinar.gravar_historico
    treinar.gravar_historico = lambda *args, **kwargs: historico_original(*args, **kwargs) if rank == 0 else None

    config_original = treinar.carregar_config
    def carregar_config_automatico():
        cfg = config_original()
        cfg["modo"] = "automatico"
        for nome, fase in cfg["fases"].items():
            lote = int(fase["lote"])
            if lote < world_size or lote % world_size:
                raise ValueError(
                    f"{nome}: o lote global ({lote}) precisa ser divisível por {world_size}."
                )
        return cfg
    treinar.carregar_config = carregar_config_automatico

    passo_original = treinar.passo_treino
    contador = 0
    def passo_distribuido(modelo, otim, scaler, texto, lote, seq, acumulo, clip, device, checkpointar=False):
        nonlocal contador
        # Sementes diferentes garantem janelas distintas em cada GPU e em cada passo.
        semente = 42000 + contador * world_size + rank
        random.seed(semente)
        torch.manual_seed(semente)
        torch.cuda.manual_seed_all(semente)
        contador += 1
        return passo_original(modelo, otim, scaler, texto, lote // world_size, seq,
                              acumulo, clip, device, checkpointar)
    treinar.passo_treino = passo_distribuido

    try:
        treinar.main()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
