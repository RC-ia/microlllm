# -*- coding: utf-8 -*-
"""Gera os textos longos da fase 1: prosa corrida em português, sem marcadores
e sem chamadas (nada de <pesquisar>, <acao> ou <objeto>).

Cada documento tem de 20 mil a 32 mil tokens (no nosso tokenizador, 1 token =
1 byte UTF-8). A ideia é dar ao modelo uma base diversa e razoavelmente
coerente: um mesmo personagem, uma mesma cidade, uma sequência de cenas que
andam da manhã até a noite. Os fatos são inventados e variam de documento
para documento; o objetivo é a linguagem, não decorar informações.

Os parágrafos são separados por uma quebra de linha simples, nunca por linha
em branco, porque uma linha em branco separa documentos diferentes.
"""
import random

NOMES = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Fábio", "Gabriela", "Heitor", "Inês",
         "João", "Luísa", "Marcos", "Nívea", "Otávio", "Paula", "Rafael", "Sofia", "Tiago"]
CIDADES = ["Lisboa", "São Paulo", "Curitiba", "Porto", "Recife", "Belo Horizonte", "Coimbra",
           "Brasília", "Salvador", "Fortaleza", "Manaus", "Florianópolis", "Natal", "Rio de Janeiro"]
COMODOS = [("na cozinha", "da cozinha"), ("na sala", "da sala"), ("no quarto", "do quarto"),
           ("no banheiro", "do banheiro"), ("na garagem", "da garagem"), ("no escritório", "do escritório"),
           ("na varanda", "da varanda"), ("no corredor", "do corredor")]
OBJETOS = ["caderno", "guarda-chuva", "chave", "garrafa", "livro", "celular", "casaco", "sombrinha",
           "pano", "escova", "sacola", "caneta", "rádio", "tigela", "panela", "toalha", "almofada"]
BEBIDAS = ["café", "chá", "leite", "suco de laranja", "água com limão"]
COMIDAS = ["pão com manteiga", "ovos mexidos", "sopa de legumes", "arroz com feijão",
           "salada de tomate", "bolo de cenoura", "peixe assado", "massa com molho"]
# Frases invariáveis (sem concordância de gênero) para não gerar erros como
# "a toalha era branco".
ADJETIVOS = ["sem pressa", "com calma", "com cuidado", "com vagar", "sem sobressaltos",
             "com atenção", "de forma tranquila", "com discrição", "em silêncio"]
TEMPOS = ["limpo", "nublado", "chuvoso", "claro", "com nuvens esparsas", "ventoso"]
DIAS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
ASSUNTOS = ["o tempo", "o trabalho", "a viagem", "a feira", "os livros", "a vizinhança", "o jantar"]
CORES = ["azul", "verde", "rosa", "laranja", "cinza", "creme", "caramelo", "vinho"]

# Cada cena: uma abertura e várias frases. Os marcadores entre chaves são
# preenchidos com os dados do documento (personagem, cidade, hora etc.).
CENAS = {
    "manhã": {
        "aberturas": [
            "O dia começou cedo em {cidade}.",
            "A manhã chegou sem pressa à casa de {nome}.",
            "Era {dia} e o relógio ainda marcava {h}h quando {nome} despertou.",
        ],
        "frases": [
            "{nome} acordou às {h}h com o som do despertador.",
            "A casa ainda estava em silêncio e a luz entrava pela janela do quarto.",
            "Antes de levantar, olhou pela janela e viu o céu {tempo}.",
            "No banheiro, lavou o rosto e escovou os dentes sem pressa.",
            "A água estava fria, mas o dia prometia seguir {adj}.",
            "Na cozinha, preparou {bebida} e sentou-se à mesa.",
            "O cheiro de {comida} vinha da panela deixada na noite anterior.",
            "Leu duas mensagens no celular e guardou o aparelho no bolso.",
            "A rua lá fora começava a encher-se de gente.",
            "Ao sair do quarto, conferiu se a porta estava trancada.",
            "O {obj} estava sobre a mesa, exatamente onde havia ficado.",
            "A toalha da mesa era de cor {cor} e estava bem passada.",
            "Pegou o {obj} e colocou-o na sacola ao lado da cadeira.",
            "A manhã avançava e os ruídos da rua ficavam mais claros.",
            "Antes de sair, ainda tomou um gole de {bebida}.",
        ],
    },
    "casa": {
        "aberturas": [
            "A casa tinha um jeito calmo naquela hora.",
            "{comodo}, os objetos estavam no lugar de sempre.",
            "Antes de sair, {nome} deu uma volta pela casa.",
        ],
        "frases": [
            "A luz do corredor ainda estava acesa e foi apagada ao passar.",
            "Na cozinha, a torneira gotejava um pouco.",
            "A janela {comodo_de} ficou aberta por alguns minutos.",
            "O {obj} estava sobre a mesa, ao lado de um caderno.",
            "{nome} guardou o {obj} no armário e fechou a porta devagar.",
            "O tapete da entrada tinha sido sacudido na véspera.",
            "Uma cadeira estava encostada à parede, esperando ser usada.",
            "No quarto, a cama ainda tinha a colcha amassada.",
            "O rádio tocava baixinho, sem atrapalhar os pensamentos.",
            "A varanda recebia um pouco de sol e as plantas pareciam felizes.",
            "Na garagem, a bicicleta estava encostada à parede.",
            "{nome} passou a mão pela mesa para tirar o pó.",
            "Havia uma garrafa de {bebida} na geladeira, ainda fechada.",
            "A porta {comodo_de} rangeu um pouco ao ser fechada.",
        ],
    },
    "rua": {
        "aberturas": [
            "Na rua, o dia já estava em movimento.",
            "A calçada estava {tempo} e as pessoas caminhavam depressa.",
            "Ao sair de casa, {nome} olhou para os dois lados da rua.",
        ],
        "frases": [
            "O ônibus já estava parado na esquina.",
            "{nome} cumprimentou {pessoa}, que caminhava na mesma direção.",
            "As lojas ainda estavam abrindo as portas.",
            "O semáforo ficou vermelho por mais tempo do que o normal.",
            "A calçada estava úmida e o céu estava {tempo}.",
            "Um cachorro pequeno correu pela frente e parou junto à árvore.",
            "A padaria exalava um cheiro forte de pão recém-feito.",
            "Alguém deixou uma sacola junto à porta de uma loja.",
            "O vento movia as folhas das árvores na praça.",
            "Ao passar pelo mercado, {nome} lembrou da lista de compras.",
            "A bicicleta de {pessoa} estava encostada ao poste.",
            "O trânsito andava devagar, mas sem engarrafamento.",
            "Na esquina, um carteiro separava cartas numa pasta {cor}.",
            "O dia seguia {adj}, sem pressa e sem sobressaltos.",
        ],
    },
    "trabalho": {
        "aberturas": [
            "No escritório, a manhã começou com poucas conversas.",
            "A mesa de {nome} já estava pronta quando a jornada começou.",
            "O ambiente de trabalho estava {adj} naquela manhã.",
        ],
        "frases": [
            "O computador já estava ligado quando {nome} chegou.",
            "{pessoa} perguntou sobre o relatório da semana.",
            "{nome} abriu o documento e leu as primeiras linhas com atenção.",
            "A reunião começou às {h}h e terminou pouco depois.",
            "Anotações foram feitas no caderno {cor} sobre a mesa.",
            "Um colega trouxe cafezinho para todos na sala.",
            "A impressora ficou parada por alguns minutos.",
            "{nome} respondeu duas mensagens e voltou ao documento.",
            "A janela dava para o pátio, onde algumas pessoas conversavam.",
            "O plano da semana foi revisado linha por linha.",
            "{pessoa} sugeriu mudar a ordem das tarefas.",
            "Ao meio-dia, a luz do escritório ficou mais fraca.",
            "Antes de encerrar, {nome} salvou o arquivo e fechou o programa.",
            "O dia de trabalho terminou sem grandes novidades.",
        ],
    },
    "almoço": {
        "aberturas": [
            "O almoço foi simples e tranquilo.",
            "Às {h}h, {nome} parou para comer.",
            "A cozinha encheu-se de cheiro de {comida}.",
        ],
        "frases": [
            "Para o almoço, {nome} preparou {comida}.",
            "A receita pedia {obj} e um pouco de sal.",
            "O prato ficou pronto e o cheiro tomou conta da cozinha.",
            "Sentou-se à mesa e comeu devagar, sem pressa.",
            "{pessoa} telefonou enquanto a sobremesa estava na geladeira.",
            "A mesa estava posta com o prato {cor} e talheres limpos.",
            "Sobrou um pouco de {comida}, que foi guardado na geladeira.",
            "Bebeu {bebida} e limpou a boca com o guardanapo.",
            "A louça ficou na pia por alguns minutos.",
            "Depois de comer, lavou as mãos e voltou ao trabalho.",
            "A colher ainda estava apoiada na borda do prato.",
            "A conversa durante a refeição girou em torno de {assunto}.",
        ],
    },
    "compras": {
        "aberturas": [
            "Na feira, as bancas estavam cheias de gente.",
            "{nome} precisava comprar algumas coisas para a semana.",
            "O mercado estava movimentado naquela tarde.",
        ],
        "frases": [
            "As frutas estavam expostas em caixas baixas.",
            "{nome} escolheu {obj} e colocou na cesta.",
            "O vendedor disse que o preço havia mudado naquela semana.",
            "Pagou com dinheiro e guardou o troco no bolso.",
            "A sacola ficou pesada, mas ainda dava para carregar.",
            "{pessoa} estava na fila do pão e acenou de longe.",
            "Havia uma placa com o preço do dia escrita a mão.",
            "Escolheu também uma garrafa de {bebida} para levar para casa.",
            "As maçanetas da porta eram {cor} e brilhavam.",
            "Na saída, conferiu o recibo antes de guardá-lo.",
            "A rua estava {tempo} e as pessoas caminhavam com cuidado.",
        ],
    },
    "tarde": {
        "aberturas": [
            "A tarde passou sem pressa.",
            "Depois do almoço, {nome} saiu para dar uma volta.",
            "O céu da tarde estava {tempo} e a luz baixava devagar.",
        ],
        "frases": [
            "{nome} caminhou até o parque e sentou-se num banco.",
            "Algumas pessoas passeavam com cachorros pela alameda.",
            "O céu continuava {tempo} e a luz baixava devagar.",
            "Na volta, passou pela livraria e folheou um livro.",
            "Um pássaro pousou no muro e ficou olhando para a rua.",
            "{pessoa} apareceu com um {obj} na mão.",
            "A conversa durou alguns minutos e terminou com um sorriso.",
            "O banco estava quente por causa do sol da tarde.",
            "Na praça, uma criança brincava perto da fonte.",
            "{nome} leu algumas páginas e guardou o livro na sacola.",
            "O relógio marcava {h}h quando a caminhada terminou.",
        ],
    },
    "conversa": {
        "aberturas": [
            "A conversa do dia foi curta, mas agradável.",
            "Mais tarde, {nome} falou com {pessoa} sobre {assunto}.",
            "Havia assuntos pendentes para conversar.",
        ],
        "frases": [
            "{nome} perguntou a {pessoa} se o tempo ia mudar.",
            "{pessoa} respondeu que ainda não sabia.",
            "Os dois conversaram sobre {assunto} por alguns minutos.",
            "A conversa terminou com um combinado para o dia seguinte.",
            "{nome} contou que tinha encontrado um {obj} na rua.",
            "{pessoa} achou que valia a pena guardar.",
            "Ficou combinado que a resposta viria no dia seguinte.",
            "A conversa foi interrompida pelo som do telefone.",
            "Depois da pausa, o assunto voltou a {assunto}.",
            "Ambos concordaram que o dia havia sido {adj}.",
        ],
    },
    "noite": {
        "aberturas": [
            "Ao anoitecer, as luzes da rua se acenderam.",
            "A noite chegou depressa em {cidade}.",
            "Às {h}h, a casa já estava silenciosa.",
        ],
        "frases": [
            "Em casa, {nome} jantou {comida} e leu algumas páginas de um livro.",
            "A televisão ficou ligada por um tempo, sem muita atenção.",
            "Antes de dormir, conferiu as portas e apagou as luzes.",
            "O quarto ficou silencioso e a noite parecia longa.",
            "A janela {comodo_de} foi fechada por causa do vento.",
            "O {obj} foi deixado na mesa para o dia seguinte.",
            "{nome} escreveu uma anotação no caderno {cor}.",
            "A casa inteira estava {adj} naquela hora.",
            "Ao deitar, ainda pensou em {assunto} por alguns instantes.",
            "O despertador foi ajustado para as {h}h.",
            "Lá fora, a rua ficou quase vazia.",
        ],
    },
}

ORDEM = ["manhã", "casa", "rua", "trabalho", "almoço", "compras", "tarde", "conversa", "noite"]
CONECTIVOS = ["Depois disso,", "Enquanto isso,", "Mais tarde,", "Antes de continuar,",
              "Ao mesmo tempo,", "Em seguida,", "Um pouco depois,", "Dali a alguns minutos,"]


def gerar_documento(rnd, alvo=24000):
    """Gera um texto corrido de aproximadamente 'alvo' caracteres
    (uns 20K a 32K tokens)."""
    nome = rnd.choice(NOMES)
    cidade = rnd.choice(CIDADES)
    dia = rnd.choice(DIAS)
    tempo = rnd.choice(TEMPOS)
    adj = rnd.choice(ADJETIVOS)
    cor = rnd.choice(CORES)
    ctx = {"nome": nome, "cidade": cidade, "dia": dia, "tempo": tempo,
           "adj": adj, "cor": cor, "bebida": rnd.choice(BEBIDAS),
           "comida": rnd.choice(COMIDAS), "assunto": rnd.choice(ASSUNTOS)}

    paragrafos = [f"Um dia comum em {cidade}, um {dia} qualquer."]
    usadas = set()                 # evita repetir a mesma frase no documento
    cena_i = 0
    while len("\n".join(paragrafos)) < alvo:
        tema = ORDEM[cena_i % len(ORDEM)]
        cena = CENAS[tema]
        ctx["h"] = 6 + (cena_i % 16)
        ctx["comodo"], ctx["comodo_de"] = rnd.choice(COMODOS)
        ctx["obj"] = rnd.choice(OBJETOS)
        ctx["pessoa"] = rnd.choice([p for p in NOMES if p != nome])
        pool = cena["frases"]
        k = min(rnd.randint(9, 15), len(pool))
        indices = sorted(rnd.sample(range(len(pool)), k))    # mantém a ordem da cena
        frases = [rnd.choice(cena["aberturas"]).format(**ctx)]
        for i in indices:
            frase = pool[i].format(**ctx)
            if frase in usadas:
                continue
            usadas.add(frase)
            if len(frases) > 0 and len(frases) % 4 == 0:
                primeira = frase.split()[0].strip(".,")
                ja_tem_conectivo = frase.lower().startswith(("antes de ", "depois ", "ao ", "em seguida",
                                                             "mais ", "dali ", "enquanto ", "um pouco "))
                if (primeira not in NOMES and primeira not in CIDADES and primeira not in DIAS
                        and not ja_tem_conectivo):
                    frase = rnd.choice(CONECTIVOS) + " " + frase[0].lower() + frase[1:]
            frases.append(frase)
        if frases:
            paragrafos.append("\n".join(frases))
        cena_i += 1
    return "\n".join(paragrafos)
