import cv2 as cv
import numpy as np
import mediapipe as mp

# variaveis
BRANCO = (255, 255, 255)
JANELA = "diagnostico de folhas"
LADO = 80

cam = cv.VideoCapture(0)

while True:

    ok, frame = cam.read()

    if not ok:
        print("Nenhum frame encontrado")

    # inverte a imagem
    frame = cv.flip(frame,1)

    # variaveis
    altura, largura = frame.shape[:2] # o frame.shape nos retorna x, y e cores; quando fazemos [:2] pegamos só o x e y e agregamos a altura e largura
    centro = (largura // 2, altura // 2)
    cx, cy = centro

    # mede o verde no meio
    regiao = frame[cy - LADO:cy + LADO, cx - LADO:cx + LADO]
    tom, saturacao, brilho = cv.split(cv.cvtColor(regiao, cv.COLOR_BGR2HSV))
    verde = (tom >= 35) & (tom <=90) & (saturacao >= 40) & (brilho >= 40)
    p_verde = 100* verde.mean()


    # desenho da mira e escrita na tela
    cv.circle(frame, centro, 30, BRANCO, 2)
    cv.line(frame, (centro[0] - 30, centro[1]),(centro[0] + 30, centro[1]), BRANCO, 2)
    cv.line(frame, (centro[0], centro[1] - 30),(centro[0], centro[1] + 30), BRANCO, 2)
    cv.putText(frame, "Aponte uma folha para a mira", ((largura // 2) - 150, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, BRANCO, 2)
    # probabilidade de ser verde:
    cv.putText(frame, f"Verde: {p_verde:.0f}%", (20, altura // 2), cv.FONT_HERSHEY_SIMPLEX, 0.8, BRANCO, 2)

    cv.imshow(JANELA, frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv.destroyAllWindows()