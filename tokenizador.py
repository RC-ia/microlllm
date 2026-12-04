# -*- coding: utf-8 -*-
"""Tokenizador por bytes.

Cada byte do texto (em UTF-8) vira um token (0 a 255). Mais dois tokens
especiais: início de texto (256) e fim de texto (257).

Por que bytes? Porque o vocabulário é sempre o mesmo, em todas as fases.
Assim o modelo consegue continuar treinando (fase 1 -> 2 -> 3, ou com novos
textos) sem nunca precisar "reaprender" um tokenizador novo.
"""

BOS = 256   # início de texto
EOS = 257   # fim de texto
PAD = 258   # preenchimento (não é texto; só completa o tamanho da amostra)
VOCAB = 259


class Tokenizador:
    def codificar(self, texto):
        """Texto -> lista de ids de tokens."""
        return list(texto.encode("utf-8"))

    def decodificar(self, ids):
        """Lista de ids -> texto (tokens especiais são ignorados; o de fim
        de texto vira quebra de linha)."""
        dados = bytearray()
        for i in ids:
            i = int(i)
            if 0 <= i < 256:
                dados.append(i)
            elif i == EOS:
                dados.extend(b"\n")
        return dados.decode("utf-8", errors="replace")
