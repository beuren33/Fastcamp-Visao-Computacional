import os
import cv2
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
# para funcionar em todas as pastas

# modo escolhido por cada tecla
modos = {
    "p": "Normal",
    "b": "Blur",
    "c": "Canny",
    "f": "Cantos",
    "t": "Threshold global",
    "a": "Threshold adaptativo",
    "l": "Brilho",
    "k": "Contraste",
    "r": "Rosto",
    "o": "Objetos",
    "z": "Rastreamento",
}

# modelo facial, o mesmo utilizado nas aulas
face_net = cv2.dnn.readNetFromCaffe(
    "Face_detection/deploy.prototxt",
    "Face_detection/res10_300x300_ssd_iter_140000_fp16.caffemodel",
)

# modelo de detecção de objetos, mesmo da aula
modelFile = "Object_detection_TF/models/ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
configFile = "Object_detection_TF/models/ssd_mobilenet_v2_coco_2018_03_29.pbtxt"
obj_net = cv2.dnn.readNetFromTensorflow(modelFile, configFile)

with open("Object_detection_TF/coco_class_labels.txt") as fp:
    # lend as classes do modelo
    labels = fp.read().split("\n")

feature_params = dict(maxCorners=500, qualityLevel=0.2, minDistance=15, blockSize=9)
# dict com os parametros utilizados para detectar cantos


def write_text(im, text, x, y):
    # escreve o texto em cima de um fundo preto
    textSize = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
    dim = textSize[0]
    baseline = textSize[1]
    cv2.rectangle(im, (x, y - dim[1] - baseline), (x + dim[0], y + baseline), (0, 0, 0), cv2.FILLED)
    #desenhando p retangulo preenchido
    cv2.putText(im, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
    # plotando o texto

def detectar_rosto(frame):
    #dimensoes do frame
    rows = frame.shape[0]
    cols = frame.shape[1]
    #criando objeto 4d para entrada do modelo
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False, crop=False)
    face_net.setInput(blob)
    # colocando como entrada
    detections = face_net.forward()
    # passando pela rede

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        # pegando a confiança do modelo perante a detecção
        if confidence > 0.7:
            # limiar para nao pegar detecções ruins
            x1 = int(detections[0, 0, i, 3] * cols)
            y1 = int(detections[0, 0, i, 4] * rows)
            x2 = int(detections[0, 0, i, 5] * cols)
            y2 = int(detections[0, 0, i, 6] * rows)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # desenhando o bouding box
            write_text(frame, "%.2f" % confidence, x1, y1)
            # plotando texto em cima do retangulo

    return frame


# a detecção de objeos segue o mesmo estilo da facial
# entao segue os mesmos comentarios
# a diferença é que colocamos a classe
def detectar_objetos(frame):
    rows = frame.shape[0]
    cols = frame.shape[1]
    blob = cv2.dnn.blobFromImage(frame, 1.0, size=(300, 300), mean=(0, 0, 0), swapRB=True, crop=False)
    obj_net.setInput(blob)
    objects = obj_net.forward()

    for i in range(objects.shape[2]):
        classId = int(objects[0, 0, i, 1])
        score = float(objects[0, 0, i, 2])
        x = int(objects[0, 0, i, 3] * cols)
        y = int(objects[0, 0, i, 4] * rows)
        w = int(objects[0, 0, i, 5] * cols - x)
        h = int(objects[0, 0, i, 6] * rows - y)
        if score > 0.5:
            write_text(frame, "{}".format(labels[classId]), x, y)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)

    return frame


s = 0
source = cv2.VideoCapture(s)
# capturando a webcam

win_name = "pratica card2"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

modo = "p"
tracker = None

print("teclas:")
for tecla, nome in modos.items():
    print(tecla.upper(), nome)
print("Q sair")

while True:
    has_frame, frame = source.read()
    # le frame
    if not has_frame:
        # se nao tem quebra
        break

    # espelha o frame
    frame = cv2.flip(frame, 1)
    result = frame.copy()

    # muitas condições, uma para cada tecla
    if modo == "b":
        # aplica filtro de blur
        result = cv2.blur(frame, (13, 13))

    elif modo == "c":
        # bordas
        result = cv2.Canny(frame, 80, 150)
    elif modo == "f":
        # pega os cantos
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(frame_gray, **feature_params)
        if corners is not None:
            # se nao tem cantos nao plota circulo
            for x, y in np.float32(corners).reshape(-1, 2):
                cv2.circle(result, (int(x), int(y)), 10, (0, 255, 0), 1)

    elif modo == "t":
        # mascara binaria
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        retval, result = cv2.threshold(frame_gray, 127, 255, cv2.THRESH_BINARY)

    elif modo == "a":
        # mascara adaptativa
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = cv2.adaptiveThreshold(frame_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 7)
    
    elif modo == "l":
        # aplica brilho
        matrix = np.ones(frame.shape, dtype="uint8") * 50
        result = cv2.add(frame, matrix)

    elif modo == "k":
        # contraste
        matrix = np.ones(frame.shape) * 1.2
        result = np.uint8(np.clip(cv2.multiply(np.float64(frame), matrix), 0, 255))

    elif modo == "r":
        # detecção facial
        result = detectar_rosto(result)

    elif modo == "o":
        # detecção de objetos
        result = detectar_objetos(result)

    elif modo == "z" and tracker is not None:
        # rastreamento de um objeto
        # sleciona uma regiao com mouse e ela segue
        ok, bbox = tracker.update(frame)
        if ok:
            p1 = (int(bbox[0]), int(bbox[1]))
            p2 = (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3]))
            # plotando retangulo
            cv2.rectangle(result, p1, p2, (255, 0, 0), 2, 1)
        else:
            write_text(result, "Falha no rastreamento", 10, 70)

    # os cantos e threshold tem saida cinza
    #  voltamos para 3 canais para escrever
    if result.ndim == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    write_text(result, modos[modo], 10, 30)

    cv2.imshow(win_name, result)

    key = cv2.waitKey(1) & 0xFF
    tecla = chr(key).lower()

    if tecla == "q" or key == 27:
        # sai da window
        break
    elif tecla == "z":
        # seleciona a regiao com o mouse e confirma com enter
        bbox = cv2.selectROI(win_name, frame, False)
        if bbox[2] > 0 and bbox[3] > 0:
            tracker = cv2.TrackerCSRT_create()
            tracker.init(frame, bbox)
            modo = "z"
    elif tecla in modos:
        modo = tecla

source.release()
# fecha webcam
cv2.destroyAllWindows()
