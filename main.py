#!/usr/bin/env python3
"""
==============================================================================
  Compilador RPN → ARMv7 Assembly (IEEE 754 / VFP)
  Fase 1 - Commit 1: Analisador Léxico baseado em AFD
==============================================================================

  Restrições acadêmicas:
    - ZERO expressões regulares (regex proibido)
    - ZERO cálculos no host (apenas tradução para Assembly)
    - Lexer implementado como Autômato Finito Determinístico (AFD)
    - Cada estado do AFD é uma função isolada
    - Regra de Maximal Munch aplicada (ex: '/' vs '//')

  Autor: Engenheiro de Compiladores
  Alvo:  CPUlator ARMv7 DE1-SoC (v16.1)
==============================================================================
"""

import sys
import json
import os


# ============================================================================
#  CONSTANTES — Tipos de Token
# ============================================================================

TIPO_NUMERO        = "NUMERO"
TIPO_OPERADOR      = "OPERADOR"
TIPO_ABRE_PAREN    = "ABRE_PAREN"
TIPO_FECHA_PAREN   = "FECHA_PAREN"
TIPO_IDENTIFICADOR = "IDENTIFICADOR"
TIPO_EOF           = "EOF"


# ============================================================================
#  CLASSE TOKEN
# ============================================================================

class Token:
    """
    Representa uma unidade léxica (token) extraída da entrada.

    Atributos:
        tipo   (str): Categoria do token (NUMERO, OPERADOR, etc.)
        valor  (str): Lexema original extraído da fonte
        linha  (int): Linha onde o token inicia (base 1)
        coluna (int): Coluna onde o token inicia (base 1)
    """

    __slots__ = ('tipo', 'valor', 'linha', 'coluna')

    def __init__(self, tipo: str, valor: str, linha: int, coluna: int):
        self.tipo   = tipo
        self.valor  = valor
        self.linha  = linha
        self.coluna = coluna

    # -- Serialização --------------------------------------------------------

    def to_dict(self) -> dict:
        """Converte o token para dicionário (serialização JSON)."""
        return {
            "tipo":   self.tipo,
            "valor":  self.valor,
            "linha":  self.linha,
            "coluna": self.coluna
        }

    def __repr__(self) -> str:
        return f"Token({self.tipo}, '{self.valor}', L{self.linha}:C{self.coluna})"


# ============================================================================
#  CLASSE DE ERRO LÉXICO
# ============================================================================

class ErroLexico(Exception):
    """Exceção lançada quando o AFD encontra entrada inválida."""

    def __init__(self, mensagem: str, linha: int, coluna: int):
        self.linha  = linha
        self.coluna = coluna
        super().__init__(f"Erro Léxico [L{linha}:C{coluna}]: {mensagem}")


# ============================================================================
#  FUNÇÕES AUXILIARES (sem regex — comparações diretas de caractere)
# ============================================================================

def _eh_digito(ch: str) -> bool:
    """Retorna True se ch ∈ [0-9]. Sem regex."""
    return '0' <= ch <= '9'


def _eh_letra_maiuscula(ch: str) -> bool:
    """Retorna True se ch ∈ [A-Z]. Sem regex."""
    return 'A' <= ch <= 'Z'


def _eh_espaco(ch: str) -> bool:
    """Retorna True se ch é espaço, tab, ou carriage return. Sem regex."""
    return ch == ' ' or ch == '\t' or ch == '\r'


# ============================================================================
#  ESTADOS DO AFD — Cada estado é uma função isolada
# ============================================================================
#
#  Diagrama do Autômato:
#
#   ┌──────────────────────────────────────────────────────────────────┐
#   │                      ESTADO_INICIAL                             │
#   │  (consome espaços/quebras de linha, despacha por caractere)     │
#   └──┬──────┬──────┬──────┬────────┬──────────┬──────────┬─────────┘
#      │      │      │      │        │          │          │
#    dígito  '('   ')'  +−*%^      '/'      A−Z        outro
#      │      │      │      │        │          │          │
#      ▼      ▼      ▼      ▼        ▼          ▼          ▼
#   INTEIRO  emit  emit   emit   DIVISÃO   IDENTIFIC.   ERRO
#      │                                       │
#    '.'                                     A−Z→loop
#      │                                    outro→emit
#      ▼
#    PONTO
#      │
#    dígito
#      │
#      ▼
#    REAL
#      │
#    dígito→loop
#    outro→emit
#
#   DIVISÃO:
#     '/' → emit '//' (Maximal Munch)
#     outro → emit '/'
#

def estado_inicial(fonte: str, pos: int, linha: int, coluna: int):
    """
    Estado q0 do AFD — ponto de entrada para cada ciclo de reconhecimento.

    Responsabilidades:
      1. Consumir espaços em branco e quebras de linha (não geram token)
      2. Identificar o caractere atual e despachar para o estado correto
      3. Emitir tokens de caractere único (parênteses, operadores simples)

    Args:
        fonte:  String completa do código-fonte
        pos:    Posição (índice) atual na string
        linha:  Linha atual (base 1)
        coluna: Coluna atual (base 1)

    Returns:
        Tupla (Token, nova_pos, nova_linha, nova_coluna)

    Raises:
        ErroLexico: Se encontrar caractere não reconhecido pelo AFD
    """
    tamanho = len(fonte)

    # ── Consumir espaços e quebras de linha ──────────────────────────
    while pos < tamanho:
        ch = fonte[pos]
        if ch == '\n':
            linha  += 1
            coluna  = 1
            pos    += 1
        elif _eh_espaco(ch):
            coluna += 1
            pos    += 1
        else:
            break

    # ── Verificar fim da entrada (EOF) ───────────────────────────────
    if pos >= tamanho:
        return (Token(TIPO_EOF, "", linha, coluna), pos, linha, coluna)

    ch = fonte[pos]

    # ── Despacho por caractere ───────────────────────────────────────

    # Parêntese de abertura
    if ch == '(':
        token = Token(TIPO_ABRE_PAREN, "(", linha, coluna)
        return (token, pos + 1, linha, coluna + 1)

    # Parêntese de fechamento
    if ch == ')':
        token = Token(TIPO_FECHA_PAREN, ")", linha, coluna)
        return (token, pos + 1, linha, coluna + 1)

    # Dígito → transição para estado_inteiro
    if _eh_digito(ch):
        return estado_inteiro(fonte, pos, linha, coluna)

    # Operadores de caractere único: + - * % ^
    if ch == '+' or ch == '-' or ch == '*' or ch == '%' or ch == '^':
        token = Token(TIPO_OPERADOR, ch, linha, coluna)
        return (token, pos + 1, linha, coluna + 1)

    # Barra → transição para estado_divisao (Maximal Munch: / vs //)
    if ch == '/':
        return estado_divisao(fonte, pos, linha, coluna)

    # Letra maiúscula → transição para estado_identificador
    if _eh_letra_maiuscula(ch):
        return estado_identificador(fonte, pos, linha, coluna)

    # ── Caractere não reconhecido → erro léxico ──────────────────────
    raise ErroLexico(f"Caractere inesperado: '{ch}' (ord={ord(ch)})", linha, coluna)


def estado_inteiro(fonte: str, pos: int, linha: int, coluna: int):
    """
    Estado q1 — Leitura da parte inteira de um número.

    Transições:
      - dígito [0-9] → permanece em estado_inteiro (loop)
      - ponto '.'     → transição para estado_ponto
      - qualquer outro → aceita, emite NUMERO (inteiro)

    Aplica Maximal Munch: consome o máximo de dígitos possível.
    """
    inicio_pos = pos
    inicio_col = coluna
    tamanho    = len(fonte)

    # Loop: consumir dígitos consecutivos
    while pos < tamanho and _eh_digito(fonte[pos]):
        pos    += 1
        coluna += 1

    # Transição para parte fracionária?
    if pos < tamanho and fonte[pos] == '.':
        return estado_ponto(fonte, pos, linha, coluna, inicio_pos, inicio_col)

    # Estado de aceitação: emitir número inteiro
    lexema = fonte[inicio_pos:pos]
    token  = Token(TIPO_NUMERO, lexema, linha, inicio_col)
    return (token, pos, linha, coluna)


def estado_ponto(fonte: str, pos: int, linha: int, coluna: int,
                 inicio_pos: int, inicio_col: int):
    """
    Estado q2 — Ponto decimal encontrado após parte inteira.

    Este é um estado intermediário (não-aceitador). O AFD EXIGE que
    haja ao menos um dígito após o ponto para formar um número real
    válido (ex: "3." é inválido, "3.0" é válido).

    Transições:
      - dígito → transição para estado_real
      - outro  → erro léxico (ponto sem parte fracionária)
    """
    pos    += 1    # consumir o '.'
    coluna += 1

    if pos >= len(fonte) or not _eh_digito(fonte[pos]):
        raise ErroLexico(
            "Esperado dígito após ponto decimal (ex: '3.0', não '3.')",
            linha, coluna
        )

    return estado_real(fonte, pos, linha, coluna, inicio_pos, inicio_col)


def estado_real(fonte: str, pos: int, linha: int, coluna: int,
                inicio_pos: int, inicio_col: int):
    """
    Estado q3 — Leitura da parte fracionária de um número real.

    Transições:
      - dígito [0-9] → permanece em estado_real (loop)
      - qualquer outro → aceita, emite NUMERO (real)

    O lexema final abrange desde inicio_pos (primeiro dígito da parte
    inteira) até a posição atual, incluindo o ponto decimal.
    """
    tamanho = len(fonte)

    # Loop: consumir dígitos da parte fracionária
    while pos < tamanho and _eh_digito(fonte[pos]):
        pos    += 1
        coluna += 1

    # Estado de aceitação: emitir número real
    lexema = fonte[inicio_pos:pos]
    token  = Token(TIPO_NUMERO, lexema, linha, inicio_col)
    return (token, pos, linha, coluna)


def estado_divisao(fonte: str, pos: int, linha: int, coluna: int):
    """
    Estado q4 — Aplica MAXIMAL MUNCH para operador de divisão.

    Este estado é o exemplo canônico de Maximal Munch neste compilador:
    ao encontrar '/', o AFD "olha adiante" (lookahead de 1 caractere)
    para decidir se o token é '/' (divisão real) ou '//' (divisão inteira).

    Transições:
      - '/' → aceita, emite OPERADOR '//' (máxima extensão)
      - outro → aceita, emite OPERADOR '/'
    """
    inicio_col = coluna
    pos    += 1    # consumir primeiro '/'
    coluna += 1

    # Lookahead: verificar segundo '/'
    if pos < len(fonte) and fonte[pos] == '/':
        token = Token(TIPO_OPERADOR, "//", linha, inicio_col)
        return (token, pos + 1, linha, coluna + 1)

    # Token simples: apenas '/'
    token = Token(TIPO_OPERADOR, "/", linha, inicio_col)
    return (token, pos, linha, coluna)


def estado_identificador(fonte: str, pos: int, linha: int, coluna: int):
    """
    Estado q5 — Leitura de identificadores (sequências de letras maiúsculas).

    Identificadores válidos nesta linguagem RPN:
      - Nomes de variáveis de memória (ex: MEM, RESULT, X, TOTAL)
      - Palavras-chave especiais: MEM, RES

    Transições:
      - letra maiúscula [A-Z] → permanece em estado_identificador (loop)
      - qualquer outro         → aceita, emite IDENTIFICADOR

    Nota: A distinção entre variável e comando (MEM/RES) será feita
    na fase de parsing (Commit 2/3), NÃO no léxico.
    """
    inicio_pos = pos
    inicio_col = coluna
    tamanho    = len(fonte)

    # Loop: consumir letras maiúsculas consecutivas
    while pos < tamanho and _eh_letra_maiuscula(fonte[pos]):
        pos    += 1
        coluna += 1

    # Estado de aceitação: emitir identificador
    lexema = fonte[inicio_pos:pos]
    token  = Token(TIPO_IDENTIFICADOR, lexema, linha, inicio_col)
    return (token, pos, linha, coluna)


# ============================================================================
#  ANALISADOR LÉXICO — Orquestrador do AFD
# ============================================================================

def parseExpressao(fonte: str) -> list:
    """
    Executa a análise léxica completa sobre a string de entrada.

    Orquestra o AFD chamando estado_inicial() repetidamente em loop.
    O ciclo se encerra quando estado_inicial() retorna um token EOF.

    Args:
        fonte: String contendo a(s) expressão(ões) RPN

    Returns:
        Lista de objetos Token (o último é sempre TIPO_EOF)

    Raises:
        ErroLexico: Propagado dos estados do AFD se entrada inválida
    """
    tokens = []
    pos    = 0
    linha  = 1
    coluna = 1

    while True:
        resultado = estado_inicial(fonte, pos, linha, coluna)
        token, pos, linha, coluna = resultado
        tokens.append(token)

        if token.tipo == TIPO_EOF:
            break

    return tokens


# ============================================================================
#  FUNÇÕES DE I/O
# ============================================================================

def lerArquivo(caminho: str) -> str:
    """
    Lê o arquivo de entrada contendo expressões RPN.

    Args:
        caminho: Caminho para o arquivo .txt de entrada

    Returns:
        Conteúdo completo do arquivo como string UTF-8

    Raises:
        FileNotFoundError: Arquivo não existe no caminho especificado
        ValueError:        Arquivo existe mas está vazio
    """
    if not os.path.isfile(caminho):
        raise FileNotFoundError(f"Arquivo não encontrado: '{caminho}'")

    with open(caminho, 'r', encoding='utf-8') as f:
        conteudo = f.read()

    if not conteudo.strip():
        raise ValueError(f"Arquivo vazio: '{caminho}'")

    return conteudo


def salvarTokens(tokens: list, caminho_json: str, caminho_txt: str):
    """
    Persiste o fluxo de tokens em dois formatos:
      1. JSON estruturado (para consumo programático nos Commits 2/3)
      2. TXT tabular legível (para depuração e verificação humana)

    Args:
        tokens:       Lista de objetos Token
        caminho_json: Caminho do arquivo .json de saída
        caminho_txt:  Caminho do arquivo .txt de saída
    """
    # ── Salvar JSON ──────────────────────────────────────────────────
    dados_json = [t.to_dict() for t in tokens]
    with open(caminho_json, 'w', encoding='utf-8') as f:
        json.dump(dados_json, f, indent=2, ensure_ascii=False)

    # ── Salvar TXT tabular ───────────────────────────────────────────
    with open(caminho_txt, 'w', encoding='utf-8') as f:
        f.write("=" * 65 + "\n")
        f.write("  FLUXO DE TOKENS — Analisador Léxico (AFD)\n")
        f.write("=" * 65 + "\n\n")

        f.write(f"{'#':<6}{'TIPO':<20}{'LEXEMA':<15}{'POSICAO':<12}\n")
        f.write("-" * 53 + "\n")

        for i, t in enumerate(tokens):
            pos_str = f"L{t.linha}:C{t.coluna}"
            valor_display = t.valor if t.valor else "(vazio)"
            f.write(f"{i:<6}{t.tipo:<20}{valor_display:<15}{pos_str:<12}\n")

        f.write("-" * 53 + "\n")
        f.write(f"Total de tokens: {len(tokens)}\n")


def exibirTokens(tokens: list):
    """Exibe o fluxo de tokens no console de forma formatada."""
    print()
    print("=" * 65)
    print("  FLUXO DE TOKENS — Analisador Léxico (AFD)")
    print("=" * 65)
    print()
    print(f"{'#':<6}{'TIPO':<20}{'LEXEMA':<15}{'POSICAO':<12}")
    print("-" * 53)

    for i, t in enumerate(tokens):
        pos_str = f"L{t.linha}:C{t.coluna}"
        valor_display = t.valor if t.valor else "(vazio)"
        print(f"{i:<6}{t.tipo:<20}{valor_display:<15}{pos_str:<12}")

    print("-" * 53)
    print(f"Total de tokens: {len(tokens)}")
    print()


# ============================================================================
#  PONTO DE ENTRADA — Interface de Linha de Comando (CLI)
# ============================================================================

def main():
    """
    Função principal. Orquestra o pipeline do Commit 1:
      1. Leitura do arquivo de entrada via CLI (sys.argv)
      2. Análise léxica completa (AFD)
      3. Persistência e exibição do fluxo de tokens
    """
    # ── Validar argumentos CLI ───────────────────────────────────────
    if len(sys.argv) < 2:
        print("╔══════════════════════════════════════════════════════╗")
        print("║  Compilador RPN → ARMv7 Assembly                    ║")
        print("║  Uso: python compilador_rpn.py <arquivo_entrada.txt>║")
        print("║  Ex:  python compilador_rpn.py expressoes.txt       ║")
        print("╚══════════════════════════════════════════════════════╝")
        sys.exit(1)

    caminho_entrada = sys.argv[1]

    # Derivar nomes dos arquivos de saída a partir do nome de entrada
    nome_base   = os.path.splitext(os.path.basename(caminho_entrada))[0]
    dir_saida   = os.path.dirname(caminho_entrada) or "."
    caminho_json = os.path.join(dir_saida, f"{nome_base}_tokens.json")
    caminho_txt  = os.path.join(dir_saida, f"{nome_base}_tokens.txt")

    try:
        # ── Etapa 1: Leitura ─────────────────────────────────────────
        print(f"\n[1/3] Lendo arquivo: {caminho_entrada}")
        fonte = lerArquivo(caminho_entrada)
        print(f"      {len(fonte)} caracteres lidos, "
              f"{fonte.count(chr(10)) + 1} linha(s) detectada(s).")

        # ── Etapa 2: Análise Léxica (AFD) ────────────────────────────
        print("[2/3] Executando análise léxica (AFD)...")
        tokens = parseExpressao(fonte)
        n_tokens = len(tokens) - 1   # descontar EOF
        print(f"      {n_tokens} tokens reconhecidos + EOF.")

        # ── Etapa 3: Saída ───────────────────────────────────────────
        print(f"[3/3] Salvando tokens:")
        print(f"      → {caminho_json}")
        print(f"      → {caminho_txt}")
        salvarTokens(tokens, caminho_json, caminho_txt)
        exibirTokens(tokens)

        print("═══ Commit 1 concluído com sucesso. ═══\n")

    except ErroLexico as e:
        print(f"\n✖ {e}", file=sys.stderr)
        sys.exit(2)
    except FileNotFoundError as e:
        print(f"\n✖ {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"\n✖ {e}", file=sys.stderr)
        sys.exit(1)


# ── Execução ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()