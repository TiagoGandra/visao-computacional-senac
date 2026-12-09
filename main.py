import cv2 as cv
import numpy as np
import mediapipe as mp

# variaveis
BRANCO = (255, 255, 255)
JANELA = "diagnostico de folhas"
frame = None

def clicou(evento, x, y, flags, parametro):
    if evento == cv.EVENT_LBUTTONDOWN:
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        h, s, v = hsv[y, x]
        print(f"x={x} y={y}  ->  H={h}  S={s}  V={v}")

cam = cv.VideoCapture(0)
cv.namedWindow(JANELA)
cv.setMouseCallback(JANELA, clicou)

while True:

    ok, frame = cam.read()

    if not ok:
        print("Nenhum frame encontrado")

    # inverte a imagem
    cv.flip(frame,1)

    # calcula o centro do video e adiciona uma mira
    altura, largura = frame.shape[:2] # o frame.shape nos retorna x, y e cores; quando fazemos [:2] pegamos só o x e y e agregamos a altura e largura
    centro = (largura // 2, altura // 2)
    cv.circle(frame, centro, 30, BRANCO, 2)
    cv.line(frame, (centro[0] - 30, centro[1]),(centro[0] + 30, centro[1]), BRANCO, 2)
    cv.line(frame, (centro[0], centro[1] - 30),(centro[0], centro[1] + 30), BRANCO, 2)

    # adiciona texto no video
    cv.putText(frame, "Aponte uma folha para a mira", ((largura // 2) - 150, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, BRANCO, 2)

    cv.imshow(JANELA, frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv.destroyAllWindows()