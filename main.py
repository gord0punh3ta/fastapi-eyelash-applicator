import io
import os
import cv2
import json
import math
import tempfile
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime

from mediapipe import solutions
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, Form, HTTPException


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


CILIOS_DIR = Path("cilios_modelos")

base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)



def normalizar_cilios_proporcional(caminho_imagem, altura_visual_desejada=66, canvas_largura=300, canvas_altura=150):

    img = cv2.imread(caminho_imagem, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Erro ao carregar: {caminho_imagem}")
        return None

    if img.shape[2] == 4:
        mask = img[:, :, 3]
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"Nenhum contorno detectado em {caminho_imagem}")
        return None

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))

    cilio = img[y:y+h, x:x+w]

    escala = altura_visual_desejada / h
    nova_largura = int(w * escala)
    nova_altura = int(h * escala)
    cilio_redimensionado = cv2.resize(cilio, (nova_largura, nova_altura), interpolation=cv2.INTER_AREA)

    output = np.zeros((canvas_altura, canvas_largura, 4), dtype=np.uint8)

    y_offset = (canvas_altura - nova_altura) // 2
    x_offset = (canvas_largura - nova_largura) // 2
    output[y_offset:y_offset+nova_altura, x_offset:x_offset+nova_largura] = cilio_redimensionado

    return output


def curvar_imagem_vertical(img, intensidade=0.5, lado='esquerdo'):
    h, w = img.shape[:2]
    map_y = np.zeros((h, w), dtype=np.float32)
    map_x = np.zeros((h, w), dtype=np.float32)

    for y in range(h):
        for x in range(w):
            if lado == 'esquerdo':
                fator = 1.0 - (x / w)  
            else: 
                fator = x / w  
            
            deslocamento = fator * intensidade * h

            map_x[y, x] = x
            map_y[y, x] = y + deslocamento 

    warped = cv2.remap(
        img, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    return warped


def calcular_abertura_olho(face_landmarks, width, height, is_left_eye=True):
    if is_left_eye:
        top_point = face_landmarks[159]
        bottom_point = face_landmarks[145]
    else:
        top_point = face_landmarks[386]
        bottom_point = face_landmarks[374]
    
    y_top = top_point.y * height
    y_bottom = bottom_point.y * height
    
    abertura = abs(y_top - y_bottom)
    return abertura


def detectar_olho_fechado(face_landmarks, width, height, blendshapes=None):
    
    blink_left = 0
    blink_right = 0
    
    if blendshapes:
        for blendshape in blendshapes:
            if 'eyeBlinkLeft' in blendshape.category_name:
                blink_left = blendshape.score
            elif 'eyeBlinkRight' in blendshape.category_name:
                blink_right = blendshape.score
    
    left_opening = calcular_abertura_olho(face_landmarks, width, height, is_left_eye=True)
    right_opening = calcular_abertura_olho(face_landmarks, width, height, is_left_eye=False)
    
    left_closed = blink_left > 0.4 or left_opening < 3
    right_closed = blink_right > 0.4 or right_opening < 3
    
    opening_ratio = abs(left_opening - right_opening) / max(left_opening, right_opening, 1)
    
    return {
        'left_closed': left_closed,
        'right_closed': right_closed,
        'left_opening': left_opening,
        'right_opening': right_opening,
        'opening_ratio': opening_ratio,
        'asymmetric': opening_ratio > 0.15
    }



def verificar_qualidade_landmarks(face_landmarks, width, height, is_left_eye=True, debug=False):
    
    if is_left_eye:
        pontos_principais = [33, 133, 159, 145]  
        pontos_extras = [7, 163, 144, 153, 154, 155, 173, 157, 158, 160, 161, 246]
    else:
        pontos_principais = [263, 362, 386, 374]  
        pontos_extras = [398, 384, 385, 387, 388, 466, 249, 390, 373, 380, 381, 382]
    
    pontos_validos = []
    for ponto_idx in pontos_principais:
        if ponto_idx < len(face_landmarks):
            x = face_landmarks[ponto_idx].x * width
            y = face_landmarks[ponto_idx].y * height
            
            if 0 <= x <= width and 0 <= y <= height:
                pontos_validos.append([int(x), int(y)])
    
    if len(pontos_validos) < 3:
        if debug:
            print(f"Pontos principais insuficientes ({'esquerdo' if is_left_eye else 'direito'})")
        return None
    
    xs = [p[0] for p in pontos_validos]
    ys = [p[1] for p in pontos_validos]
    
    largura_detectada = max(xs) - min(xs)
    altura_detectada = max(ys) - min(ys)
    
    if largura_detectada < 10 or altura_detectada < 5:
        if debug:
            print(f"Proporções irreais detectadas ({'esquerdo' if is_left_eye else 'direito'})")
        return None
    
    ratio = altura_detectada / largura_detectada
    if ratio > 0.8 or ratio < 0.1:
        if debug:
            print(f"Ratio anormal: {ratio:.2f} ({'esquerdo' if is_left_eye else 'direito'})")
        return None
    
    if debug:
        print(f"Landmarks válidos ({'esquerdo' if is_left_eye else 'direito'}): {len(pontos_validos)} pontos")
    
    return pontos_validos

def calcular_expansao_compensada(face_landmarks, width, height, is_left_eye=True, debug=False):
    
    if is_left_eye:
        pontos_base = [33, 133, 159, 145]
    else:
        pontos_base = [263, 362, 386, 374]

    pontos_pixel = []
    for ponto_idx in pontos_base:
        if ponto_idx < len(face_landmarks):
            x = int(face_landmarks[ponto_idx].x * width)
            y = int(face_landmarks[ponto_idx].y * height)
            pontos_pixel.append([x, y])
    
    if len(pontos_pixel) >= 3:
        xs = [p[0] for p in pontos_pixel]
        ys = [p[1] for p in pontos_pixel]
        largura_base = max(xs) - min(xs)
        altura_base = max(ys) - min(ys)
        area_base = largura_base * altura_base
        
        if area_base < 200:  
            expansao = 4
        elif area_base < 400:  
            expansao = 4
        else:  
            expansao = 4
    else:
        expansao = 4 
    
    if debug:
        # print(f"Expansão compensada ({'esquerdo' if is_left_eye else 'direito'}): {expansao}px")
        if len(pontos_pixel) >= 3:
            # print(f" Área base detectada: {area_base:.1f}px²")
            pass
    
    return expansao


def ordenar_pontos_em_circulo(pontos):
    centro = np.mean(pontos, axis=0)
    def angulo(p):
        return np.arctan2(p[1] - centro[1], p[0] - centro[0])
    return sorted(pontos, key=angulo)


def overlay_rgba(base_img, overlay_img, x, y):
    h, w = overlay_img.shape[:2]
    if x < 0 or y < 0 or x + w > base_img.shape[1] or y + h > base_img.shape[0]:
        return 

    overlay_rgb = overlay_img[:, :, :3]
    alpha = overlay_img[:, :, 3:] / 255.0
    base_crop = base_img[y:y+h, x:x+w]

    blended = (1 - alpha) * base_crop + alpha * overlay_rgb
    base_img[y:y+h, x:x+w] = blended.astype(np.uint8)


def criar_contorno_fallback(face_landmarks, width, height, is_left_eye=True):
    
    if is_left_eye:
        pontos_essenciais = [33, 133, 159, 145]  
    else:
        pontos_essenciais = [263, 362, 386, 374]
    
    pontos_pixel = []
    for ponto_idx in pontos_essenciais:
        if ponto_idx < len(face_landmarks):
            x = int(face_landmarks[ponto_idx].x * width)
            y = int(face_landmarks[ponto_idx].y * height)
            pontos_pixel.append([x, y])
    
    if len(pontos_pixel) >= 3:
        return np.array(pontos_pixel, dtype=np.int32)
    
    return None


def contornar_olho_fino(image, face_landmarks, width, height, is_left_eye=True, debug=False):
    
    pontos_validos = verificar_qualidade_landmarks(face_landmarks, width, height, is_left_eye, debug)
    
    if pontos_validos is None:
        if debug:
            print(f"Usando método de fallback ({'esquerdo' if is_left_eye else 'direito'})")
        return criar_contorno_fallback(face_landmarks, width, height, is_left_eye)
    
    if is_left_eye:
        todos_pontos = [33, 246, 161, 160, 159, 158, 157, 173, 133]
    else:
        
        todos_pontos = [263, 466, 388, 387, 386, 385, 384, 398, 362]

    
    pontos_pixel = []
    for ponto_idx in todos_pontos:
        if ponto_idx < len(face_landmarks):
            x = int(face_landmarks[ponto_idx].x * width)
            y = int(face_landmarks[ponto_idx].y * height)
            
            if 0 <= x <= width and 0 <= y <= height:
                pontos_pixel.append([x, y])
    
    if len(pontos_pixel) < 4:
        if debug:
            print(f"Pontos insuficientes após filtragem ({'esquerdo' if is_left_eye else 'direito'})")
        return None
    
    centro_x = np.mean([p[0] for p in pontos_pixel])
    centro_y = np.mean([p[1] for p in pontos_pixel])
    
    contorno_fino = []
    for ponto in pontos_pixel:
        vetor_x = ponto[0] - centro_x
        vetor_y = ponto[1] - centro_y
        
        magnitude = np.sqrt(vetor_x**2 + vetor_y**2)
        if magnitude > 0:
            vetor_x /= magnitude
            vetor_y /= magnitude
            
            expansao = calcular_expansao_compensada(face_landmarks, width, height, is_left_eye, debug)
            novo_x = int(ponto[0] + vetor_x * expansao)
            novo_y = int(ponto[1] + vetor_y * expansao)
            
            contorno_fino.append([novo_x, novo_y])
        else:
            contorno_fino.append(ponto)
    
    contorno_final = np.array(ordenar_pontos_em_circulo(contorno_fino), dtype=np.int32)

    
    if debug:
        print(f"Contorno robusto criado ({'esquerdo' if is_left_eye else 'direito'}): {len(contorno_fino)} pontos")
    
    return contorno_final



def destacar_contorno_olho_fino(image, contorno_olho, is_left_eye=True, debug=False):
    
    # if contorno_olho is None:
    #     return image
    
    # cor_cinza = (128, 128, 128)
    
    # cv2.polylines(image, [contorno_olho], isClosed=True, color=cor_cinza, thickness=2)
    
    # overlay = image.copy()
    # cv2.fillPoly(overlay, [contorno_olho], cor_cinza)
    # alpha = 0.2 
    # cv2.addWeighted(overlay, alpha, image, 1-alpha, 0, image)
    
    # for ponto in contorno_olho[::2]:  # A cada 2 pontos
    #     cv2.circle(image, (ponto[0], ponto[1]), 1, cor_cinza, -1)
    
    # lado = "OLHO-ESQ" if is_left_eye else "OLHO-DIR"
    # centro_x = int(np.mean(contorno_olho[:, 0]))
    # centro_y = int(np.mean(contorno_olho[:, 1])) - 15
    
    # cv2.putText(image, lado, (centro_x-30, centro_y), 
    #             cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor_cinza, 1)
    
    # for i, ponto in enumerate(contorno_olho):
    #     cv2.putText(image, str(i), (ponto[0]+3, ponto[1]-3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)

    # if debug:
    #     area = cv2.contourArea(contorno_olho)
    #     print(f"Contorno FINO destacado ({'esquerdo' if is_left_eye else 'direito'}) - Área: {area:.1f}px²")
    
    return image


def calcular_cilios_bbox_e_centro(img_rgba):
    alpha = img_rgba[:, :, 3]
    coords = np.column_stack(np.where(alpha > 10))

    if coords.shape[0] == 0:
        return None, None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    x_centro = (x_min + x_max) // 2
    y_centro = (y_min + y_max) // 2

    bbox = (x_min, y_min, x_max, y_max)
    centro = (x_centro, y_centro)
    return bbox, centro


def calcular_rotacao_cabeca(face_landmarks, width, height):
    ponto_esquerdo = face_landmarks[33]
    ponto_direito = face_landmarks[263]

    x1, y1 = int(ponto_esquerdo.x * width), int(ponto_esquerdo.y * height)
    x2, y2 = int(ponto_direito.x * width), int(ponto_direito.y * height)

    angulo_rad = math.atan2(y2 - y1, x2 - x1)
    angulo_graus = math.degrees(angulo_rad)

    return angulo_graus


def aplicar_cilios(image, face_landmarks, cilios_img, width, height, is_left_eye=True, debug=True):
    if cilios_img is None:
        return image

    if not is_left_eye:
        cilios_img = cv2.flip(cilios_img, 1)

    if is_left_eye:
        indices_palpebra = [246, 161, 160, 159, 158, 157]
    else:
        indices_palpebra = [466, 388, 387, 386, 385, 384]
    
    pontos_palpebra = []
    for idx in indices_palpebra:
        if idx < len(face_landmarks):
            x = int(face_landmarks[idx].x * width)
            y = int(face_landmarks[idx].y * height)
            pontos_palpebra.append([x, y])
    
    pontos_palpebra.sort(key=lambda p: p[0])
    
    if len(pontos_palpebra) < 3:
        print(f"Pontos insuficientes da pálpebra ({'esquerdo' if is_left_eye else 'direito'})")
        return image

    xs = [p[0] for p in pontos_palpebra]
    ys = [p[1] for p in pontos_palpebra]

    ys_suavizados = []
    for i in range(len(ys)):
        if i == 0:
            ys_suavizados.append(ys[i])
        elif i == len(ys) - 1:
            ys_suavizados.append(ys[i])
        else:
            media = (ys[i-1] + ys[i] + ys[i+1]) / 3
            ys_suavizados.append(int(media))

    angulo_cabeca = calcular_rotacao_cabeca(face_landmarks, width, height)
    print(f"Inclinação da cabeça: {angulo_cabeca:.2f}°")
    
    pontos_suavizados = [[xs[i], ys_suavizados[i]] for i in range(len(xs))]
    
    ponto_esquerdo = pontos_suavizados[0]  
    ponto_direito = pontos_suavizados[-1]  
    
    ponto_mais_alto = min(pontos_suavizados, key=lambda p: p[1])

    ponto_mais_baixo = max(pontos_suavizados, key=lambda p: p[1]) 
    
    centro_x = sum(p[0] for p in pontos_suavizados) // len(pontos_suavizados)
    centro_y = sum(p[1] for p in pontos_suavizados) // len(pontos_suavizados)
    ponto_medio = [centro_x, centro_y]
    
    largura_palpebra = abs(ponto_direito[0] - ponto_esquerdo[0])

    altura_vertical = ponto_mais_baixo[1] - ponto_mais_alto[1]
    dif_vertical = ponto_mais_baixo[1] - ponto_mais_alto[1]

    fator_largura_base = 2.2
    fator_altura_base = 5.0

    reducao_inclinacao = np.interp(angulo_cabeca, [0, 45], [1.0, 0.5]) 

    reducao_vertical = np.interp(dif_vertical, [10, 35], [1.0, 0.6])  

    fator_largura = fator_largura_base  
    fator_altura = fator_altura_base * reducao_inclinacao * reducao_vertical

    largura_cilios = int(largura_palpebra * fator_largura)
    altura_cilios = int(altura_vertical * fator_altura)


    cilios_resized = cv2.resize(cilios_img, (largura_cilios, altura_cilios), 
                               interpolation=cv2.INTER_AREA)

    angulo = math.degrees(math.atan2(ponto_direito[1] - ponto_esquerdo[1], 
                                    ponto_direito[0] - ponto_esquerdo[0]))
    
    angulo = max(min(angulo, 15), -15) 

    
    sensibilidade = np.interp(dif_vertical, [4, 16], [-0.7, 0.2])

    angulo *= sensibilidade 

    peso_cabeca = np.interp(angulo_cabeca, [10, 45], [1.0, 2.0])      
    peso_vertical = np.interp(dif_vertical, [10, 35], [1.0, 2.5])    

    def fator_de_rotacao(angulo_cabeca: float, dif_vertical: float) -> float:
        peso = (abs(angulo_cabeca) ** 0.8) * (dif_vertical ** 0.9) / 33.5
        return -peso

    angulo *= fator_de_rotacao(angulo_cabeca, dif_vertical)
    angulo = max(min(angulo, 45), -55) 

    # cv2.line(image, tuple(ponto_esquerdo), tuple(ponto_direito), (0, 255, 255), 1)
    
    print(f"angulo de rotação: {angulo:.2f}°")

    centro_rotacao = (largura_cilios // 2, altura_cilios // 2)
    M = cv2.getRotationMatrix2D(centro_rotacao, angulo, 1.0)
    cilios_rotacionado = cv2.warpAffine(cilios_resized, M, (largura_cilios, altura_cilios),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, 
                                       borderValue=(0, 0, 0, 0))

    bbox, centro = calcular_cilios_bbox_e_centro(cilios_img)

    if bbox:
        escala_y = altura_cilios / cilios_img.shape[0]
        centro_y_redimensionado = int(centro[1] * escala_y)
        
        ajuste = 20
        ajuste = int(np.interp(dif_vertical, [4, 16], [2, 19]))

        top_left_x = ponto_medio[0] - largura_cilios // 2
        top_left_y = ponto_mais_baixo[1] - centro_y_redimensionado - ajuste

    # cv2.rectangle(cilios_img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 0, 0, 255), 1)
    # cv2.circle(cilios_img, centro, 3, (0, 255, 0, 255), -1)

    # cv2.circle(image, (top_left_x + largura_cilios // 2, top_left_y + altura_cilios), 3, (0, 0, 255), -1)
    # cv2.circle(image, (top_left_x + largura_cilios // 2, top_left_y + centro_y_redimensionado), 3, (0, 255, 255), -1)

    cilios_curvado = curvar_imagem_vertical(cilios_rotacionado, intensidade=0, lado='esquerdo')

    overlay_rgba(image, cilios_curvado, top_left_x, top_left_y)

    comprimento_seta = 60 
    angulo_rad = math.radians(angulo)
    ponto_origem = (int(ponto_medio[0]), int(ponto_medio[1]))

    ponto_final = (
        int(ponto_origem[0] + comprimento_seta * math.cos(angulo_rad)),
        int(ponto_origem[1] + comprimento_seta * math.sin(angulo_rad))
    )

    # Seta azul claro para mostrar o angulo real de aplicação do cílio
    # cv2.arrowedLine(image, ponto_origem, ponto_final, (255, 200, 100), 2, tipLength=0.25)

    # Texto com valor do angulo
    # cv2.putText(image, f"{angulo:.1f}°", (ponto_origem[0] + 5, ponto_origem[1] - 10),
    #             cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 100), 1)

    if debug:
        lado = "ESQ" if is_left_eye else "DIR"
        
        for i in range(len(pontos_suavizados) - 1):
            cv2.line(image, tuple(pontos_suavizados[i]), tuple(pontos_suavizados[i+1]), (255, 0, 255), 2)
        
        cv2.circle(image, tuple(ponto_esquerdo), 4, (0, 255, 0), -1)     
        cv2.circle(image, tuple(ponto_direito), 4, (0, 0, 255), -1)     
        cv2.circle(image, tuple(ponto_mais_alto), 4, (255, 255, 0), -1)  
        cv2.circle(image, tuple(ponto_mais_baixo), 4, (0, 255, 255), -1) 
        # cv2.circle(image, (int(ponto_medio[0]), int(ponto_medio[1])), 4, (255, 0, 0), -1) 

        # cv2.circle(image, (int(ponto_medio[0]), int(ponto_medio[1])), 2, (0, 255, 255), -1)

        cv2.rectangle(image, 
                    (top_left_x, top_left_y), 
                    (top_left_x + largura_cilios, top_left_y + altura_cilios), 
                    (255, 255, 255), 1)

        cv2.putText(image, "ESQ", (ponto_esquerdo[0]-15, ponto_esquerdo[1]-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(image, "DIR", (ponto_direito[0]+5, ponto_direito[1]-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cv2.putText(image, "ALTO", (ponto_mais_alto[0]-10, ponto_mais_alto[1]-15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(image, "BAIXO", (ponto_mais_baixo[0]-10, ponto_mais_baixo[1]+15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(image, "MEIO", (int(ponto_medio[0])-10, int(ponto_medio[1])+15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        comprimento_seta = 50  
        rad = math.radians(angulo)
        end_x = int(ponto_medio[0] + comprimento_seta * math.cos(rad))
        end_y = int(ponto_medio[1] + comprimento_seta * math.sin(rad))
        cv2.arrowedLine(image, 
                        (int(ponto_medio[0]), int(ponto_medio[1])), 
                        (end_x, end_y), 
                        (255, 200, 100), 2, tipLength=0.2)

        cv2.putText(image, f"{angulo:.2f}°", (int(ponto_medio[0]) + 5, int(ponto_medio[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 100), 1)
        
        print(f"Análise completa {lado}:")
        print(f"   Esquerdo: {ponto_esquerdo}")
        print(f"   Direito: {ponto_direito}")
        print(f"   Mais Alto: {ponto_mais_alto} (Y={ponto_mais_alto[1]})")
        print(f"   Mais Baixo: {ponto_mais_baixo} (Y={ponto_mais_baixo[1]})")
        print("   Médio:", [f"{coord:.2f}" for coord in ponto_medio])
        dif_vertical = ponto_mais_baixo[1] - ponto_mais_alto[1]
        print(f"   Diferença vertical: {dif_vertical:.2f}px")

    
    return image


def processar_imagem_com_cilios(image_path, cilios_img, detector, output_path, debug=True):
    """Processa imagem com contorno FINO do olho"""
    try:
        mp_image = mp.Image.create_from_file(str(image_path))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=mp_image.numpy_view())
        
        detection_result = detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            print(f"Nenhum rosto detectado em: {image_path}")
            return False
        
        clean_image = mp_image.numpy_view()
        annotated_image = cv2.cvtColor(clean_image, cv2.COLOR_RGB2BGR)
        result_image = annotated_image.copy()
        height, width, _ = annotated_image.shape
        
        for face_landmarks in detection_result.face_landmarks:
            
            if len(face_landmarks) < 468:
                print(f"Apenas {len(face_landmarks)} landmarks detectados")
                continue
            
            blendshapes = detection_result.face_blendshapes[0] if detection_result.face_blendshapes else None
            eye_status = detectar_olho_fechado(face_landmarks, width, height, blendshapes)
            
            if debug:
                print(f"Status: Esq={'Fechado' if eye_status['left_closed'] else 'Aberto'}, "
                      f"Dir={'Fechado' if eye_status['right_closed'] else 'Aberto'}")
            
            if eye_status['left_closed'] and eye_status['right_closed']:
                print(f"Ambos olhos fechados - pulando")
                return False
            
            print(f"Criando contorno FINO do olho...")
            
            if not eye_status['left_closed']:
                contorno_esq = contornar_olho_fino(
                    annotated_image, face_landmarks, width, height, is_left_eye=True, debug=debug
                )
                
                if contorno_esq is not None:
                    annotated_image = destacar_contorno_olho_fino(
                        annotated_image, contorno_esq, is_left_eye=True, debug=debug
                    )
                    annotated_image = aplicar_cilios(annotated_image, face_landmarks, cilios_img, width, height, 
        is_left_eye=True, debug=debug)


                    result_image = aplicar_cilios(result_image, face_landmarks, cilios_img, width, height, 
        is_left_eye=True, debug=False)

                else:
                    print(f"Falha ao criar contorno fino (esquerdo)")
            
            if not eye_status['right_closed']:
                contorno_dir = contornar_olho_fino(
                    annotated_image, face_landmarks, width, height, is_left_eye=False, debug=debug
                )

                if contorno_dir is not None:
                    if debug:
                        annotated_image = destacar_contorno_olho_fino(
                            annotated_image, contorno_dir, is_left_eye=False, debug=True
                        )
                    annotated_image = aplicar_cilios(annotated_image, face_landmarks, cilios_img, width, height, 
        is_left_eye=False, debug=debug)
                    result_image = aplicar_cilios(result_image, face_landmarks, cilios_img, width, height, 
        is_left_eye=False, debug=False)

                else:
                    print(f"Falha ao criar contorno fino (direito)")
        
        output_detection_path = output_path.parent / f"olho_contorno_fino_{output_path.name}"
        cv2.imwrite(str(output_detection_path), annotated_image)

        output_detection_path = output_path.parent / f"olho_contorno_fino_{output_path.name}"
        cv2.imwrite(str(output_detection_path), annotated_image)

        output_clean_path = output_path.parent / f"resultado_final_{output_path.name}"
        cv2.imwrite(str(output_clean_path), result_image)
        
        return True
        
    except Exception as e:
        print(f"❌ Erro: {str(e)}")
        return False


@app.post("/apply")
async def aplicar_cilios_endpoint(
    file: UploadFile = File(...),
    cilios_name: str = Form(...)
):
    if not file.filename.lower().endswith((".png", ".jpg", ".jpeg")):
        raise HTTPException(status_code=400, detail="Arquivo inválido.")
    if not cilios_name:
        raise HTTPException(status_code=400, detail="Nome dos cílios não fornecido.")
    cilios_name = cilios_name.strip().lower()
    if not cilios_name.endswith(".png"):
        cilios_name += ".png"
        
    imagem_bytes = await file.read()
    np_arr = np.frombuffer(imagem_bytes, np.uint8)
    imagem_np = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        cv2.imwrite(tmp.name, imagem_np)
        tmp_path = tmp.name

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_out:
        output_path = tmp_out.name

    cilios_path = CILIOS_DIR / cilios_name

    if not cilios_path.exists():
        raise HTTPException(status_code=404, detail=f"Cílios '{cilios_name}' não encontrados.")

    cilios_np = normalizar_cilios_proporcional(cilios_path)

    if cilios_np is None:
        raise HTTPException(status_code=500, detail="Falha ao carregar a imagem dos cílios.")

    if cilios_np.shape[2] != 4:
        print("ERRO: Imagem de cílios deve ter canal alpha (RGBA)")
        exit(1)

    sucesso = processar_imagem_com_cilios(tmp_path, cilios_np, detector, Path(output_path), debug=True)
    if not sucesso:
        raise HTTPException(status_code=500, detail="Falha ao processar a imagem.")

    resultado_path = Path(output_path).parent / f"resultado_final_{Path(output_path).name}"
    if not resultado_path.exists():
        raise HTTPException(status_code=500, detail="Arquivo de saída não encontrado.")

    with open(resultado_path, "rb") as f:
        resultado_bytes = f.read()

    return StreamingResponse(io.BytesIO(resultado_bytes), media_type="image/png")
