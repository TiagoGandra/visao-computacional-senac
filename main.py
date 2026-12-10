import urllib.request
from pathlib import Path

import cv2 as cv
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.components.containers.keypoint import NormalizedKeypoint

# variaveis
BRANCO = (255, 255, 255)
VERDE, AMARELO, MARROM = (0, 200, 0), (0, 230, 255), (30, 70, 160)
JANELA = "diagnostico de folhas"
LADO = 80
MODELO = Path("magic_touch.tflite")
URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/interactive_segmenter/magic_touch/float32/latest/magic_touch.tflite")

# Baixa o modelo para não ter que baixar ~6mb toda vez
if not MODELO.exists():
    print("Baixando o modelo magic touch")
    urllib.request.urlretrieve(URL_MODELO, MODELO)
opcoes = vision.InteractiveSegmenterLegacyOptions(base_options=BaseOptions(model_asset_path=str(MODELO)), output_confidence_masks=True)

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
        quadrado = np.zeros((altura, largura), dtype=bool)
        quadrado[cy - LADO:cy + LADO, cx - LADO:cx + LADO] = True

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = recortador.segment(imagem, mira)
        confianca = resultado.confidence_masks[0].numpy_view()[:, :, 0]
        cv.imshow("Mascara da IA", confianca)

        # Mapeia as cores convertendo BGR(RGB) para HSV
        tom, saturacao, brilho = cv.split(cv.cvtColor(frame, cv.COLOR_BGR2HSV))
        verde = (tom >= 35) & (tom <=90) & (saturacao >= 40) & (brilho >= 40)
        amarelo = quadrado & (tom >= 20) & (tom < 35) & (saturacao >= 60) & (brilho >= 80)
        mancha = quadrado & ~verde & ~amarelo 

        # Mede a proporção das cores no frame 
        total = quadrado.sum()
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


        # desenho da mira, titulo superior e mapeamento das cores no quadrado
        cv.circle(frame, centro, 30, BRANCO, 2)
        cv.line(frame, (cx - 30, cy),(cx + 30, cy), BRANCO, 2)
        cv.line(frame, (cx, cy - 30),(cx, cy + 30), BRANCO, 2)
        cv.putText(frame, "Aponte uma folha para a mira", ((largura // 2) - 150, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, BRANCO, 2)
        # probabilidade de ser verde:
        texto = f"Verde: {p_verde:.0f}% Amarelo: {p_amarelo:.0f}% Manchas: {p_mancha:.0f}%"
        cv.putText(frame, texto, (20, 400), cv.FONT_HERSHEY_SIMPLEX, 0.7, BRANCO, 2)
        cv.imshow(JANELA, frame)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break
        if cv.waitKey(1) & 0xFF == ord('m'):
            mostrar_mapa = not mostrar_mapa

cam.release()
cv.destroyAllWindows()