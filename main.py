import urllib.request
from pathlib import Path

import cv2 as cv
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.components.containers.keypoint import NormalizedKeypoint

# variaveis
VERDE, AMARELO, MARROM, LARANJA, BRANCO, PRETO = (0, 200, 0), (0, 230, 255), (30, 70, 160), (0, 140, 255), (255, 255, 255), (0, 0, 0) #BGR
JANELA = "diagnostico de folhas"
LADO = 80
MODELO = Path("magic_touch.tflite")
URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/latest/magic_touch.tflite")
LIMITE_SAUDAVEL = 85 # % minima de verde para a folha ser saudavel
LIMITE_AMARELO = 15
LIMITE_MANCHAS = 8

def parece_folha(frame, objeto):
    """ Melhorar a detecção de objetos no centro da mira do magic touch para não identificar qualquer objeto e contornar ele.
        Vamos limitar o tamanho do objeto que o magic touch identifica e passar a cor esperada de uma folha
    """
    tom, saturacao, brilho = cv.split(cv.cvtColor(frame, cv.COLOR_BGR2HSV))
    cor_de_folha = objeto & ((tom <= 90) | (tom >= 165)) & (saturacao >= 40) & (brilho >= 40)
    return cor_de_folha.sum() >= 0.75 * objeto.sum()

def escrever(img, texto, posicao, tamanho = 0.8, cor = BRANCO, grossura=2):
    """ cv.putText com contorno preto para facil leitura"""

    for c, g in ((PRETO, grossura + 3), (cor, grossura)):
        cv.putText(img, texto, posicao, cv.FONT_HERSHEY_SIMPLEX, tamanho, c, g, cv.LINE_AA)

def desenhar_mira(frame, altura, largura):
    centro = (largura // 2, altura //2)
    for cor, grossura in ((PRETO, 4), (BRANCO, 2)):
        cv.circle(frame, centro, 30, cor, grossura)
        cv.line(frame, (cx - 30, cy),(cx + 30, cy), cor, grossura)
        cv.line(frame, (cx, cy - 30),(cx, cy + 30), cor, grossura)

def desenhar_painel(frame, p_verde, p_amarelo, p_mancha):
    """ Caixa com nota de saúde (% de verde) e uma barra para cada cor."""
    frame[10:140, 10:310] //= 3 # escurece o fundo da caixa, divide os numeros por 3, numeros menores são pixels mais escuros, dando efeito de escuro transparente

    if p_verde >= LIMITE_SAUDAVEL:
        nota_cor = VERDE
    elif p_verde >= 50:
        nota_cor = AMARELO
    else:
        nota_cor = LARANJA

    escrever(frame, "SAUDE DA FOLHA", (20, 38), 0.65)
    escrever(frame, f"{p_verde:.0f}%", (220, 40), 0.9, nota_cor, 2)
    linhas = (("Verde", p_verde, VERDE), ("Amarelo", p_amarelo, AMARELO), ("Manchas", p_mancha, MARROM))
    for i, (nome, porcentagem, cor) in enumerate(linhas):
        y = 58 + i * 26
        escrever(frame, f"{nome} {porcentagem:.0f}%", (20, y + 13), 0.5)
        cv.rectangle(frame, (150, y), (150 + int(1.5 * porcentagem), y + 14), cor, -1)
        cv.rectangle(frame, (150, y), (300, y + 14), BRANCO, 1)

def diagnosticar(p_verde, p_amarelo, p_mancha):
    """Condicional em cima da porcentagem da fração de cor da folha"""
    if p_verde >= LIMITE_SAUDAVEL and p_mancha < LIMITE_MANCHAS:
        return [("Folha saudavel!", VERDE)]
    avisos = []
    if p_amarelo >= LIMITE_AMARELO:
        avisos.append(("Amarelando: possível falta de nutriente", AMARELO))
    if p_mancha >= LIMITE_MANCHAS: 
        avisos.append(("Manchas: possível doença, fungo ou folha seca", LARANJA))
    return avisos or [("Quase saudavel: fique de olho", BRANCO)]

# Baixa o modelo para não ter que baixar ~6mb toda vez
if not MODELO.exists():
    print("Baixando o modelo magic touch")
    urllib.request.urlretrieve(URL_MODELO, MODELO)
# configuração do segmentador: para cada pixel um número de 0 a 1
opcoes = vision.InteractiveSegmenterLegacyOptions(base_options=BaseOptions(model_asset_path=str(MODELO)), output_confidence_masks=True)

# Mira da IA(centro da tela) para recortar o objeto
Regiao = vision.InteractiveSegmenterLegacyRegionOfInterest
mira = Regiao(format=Regiao.Format.KEYPOINT, keypoint=NormalizedKeypoint(x=0.5, y=0.5))


cam = cv.VideoCapture(0)
mostrar_mapa = True

with vision.InteractiveSegmenterLegacy.create_from_options(opcoes) as recortador:
    while True:

        ok, frame = cam.read()

        if not ok:
            print("Nenhum frame encontrado")

        # inverte a imagem
        frame = cv.flip(frame,1)

        # variaveis
        altura, largura = frame.shape[:2] # o frame.shape nos retorna x, y e cores; quando fazemos [:2] pegamos só o x e y e agregamos a altura e largura
        centro = (largura // 2, altura // 2)
        cx, cy = centro # é o mesmo que centro[0](cx) e centro[1](cy)

        # mediapipe trabalha com RGB: salvamos o frame convertido de BGR para RGB na variavel
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = recortador.segment(imagem, mira) # Segmenta(recorta) a folha que está na mira(image já em RGB)
        # numera de 0 a 1 cada pixel do frame e o que for maior que 0.5 é identificado como folha
        confianca = resultado.confidence_masks[0].numpy_view()[:, :, 0]
        folha = confianca > 0.5
        total = folha.sum()

        tamanho = folha.mean() * 100 # a fração da imagem inteira que o objeto ocupa
        if 1 <= tamanho <= 80 and parece_folha(frame, folha): # aqui identificamos se o objeto ocupa de 1% a 80% da imagem e se parece uma folha(pela cor)
            # Mapeia as cores convertendo BGR para HSV
            tom, saturacao, brilho = cv.split(cv.cvtColor(frame, cv.COLOR_BGR2HSV))
            verde = folha & (tom >= 35) & (tom <=90) & (saturacao >= 40) & (brilho >= 40)
            amarelo = folha & (tom >= 20) & (tom < 35) & (saturacao >= 60) & (brilho >= 80)
            mancha = folha & ~verde & ~amarelo 

            # Mede a proporção das cores dentro do recorte da folha 
            p_verde = 100 * verde.sum() / total
            p_amarelo = 100 * amarelo.sum() / total
            p_mancha = 100 * mancha.sum() / total

            # Pinta o mapa colocando 40% do frame + 60% da pintura
            if mostrar_mapa:
                pintura = frame.copy()
                pintura[verde] = VERDE
                pintura[amarelo] = AMARELO
                pintura[mancha] = MARROM
                frame = cv.addWeighted(frame, 0.4, pintura, 0.6, 0)

            # Desenha o contorno branco da folha(objeto)
            contornos, _ = cv.findContours(folha.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            cv.drawContours(frame, contornos, -1, BRANCO, 2)
            desenhar_painel(frame, p_verde, p_amarelo, p_mancha)
            avisos = diagnosticar(p_verde, p_amarelo, p_mancha)
            for i, (texto, cor) in enumerate(avisos):
                escrever(frame, texto, (20, altura - 50 - 34 * i), 0.8, cor, 2)
        else: 
            escrever(frame, "Aponte uma folha para a mira", ((largura // 2) - 150, 30))

        # desenho da mira
        desenhar_mira(frame, altura, largura)
        
        cv.imshow(JANELA, frame)

        tecla = cv.waitKey(1) & 0xff
        if tecla == ord('q'):
            break
        if tecla == ord('m'):
            mostrar_mapa = not mostrar_mapa

cam.release()
cv.destroyAllWindows()