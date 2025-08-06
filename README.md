
# Documentação do Código de Aplicação de Cílios com FastAPI e Mediapipe

## Visão Geral
Este projeto implementa uma API em **FastAPI** que processa imagens de rostos, detecta os olhos e aplica cílios artificiais utilizando **Mediapipe** para detecção de landmarks faciais e **OpenCV** para manipulação de imagens.

A API permite que o cliente envie uma imagem e o nome de um modelo de cílios, e retorna a imagem processada com os cílios aplicados.

---

## Tecnologias Utilizadas
- **FastAPI**: Framework backend para a API.
- **Mediapipe**: Detecção de landmarks faciais (Face Landmarker).
- **OpenCV (cv2)**: Processamento de imagens.
- **NumPy**: Manipulação de arrays e cálculos.

---

## Funcionalidades Principais

### 1. **normalizar_cilios_proporcional**
- Carrega a imagem dos cílios e remove espaços vazios.
- Centraliza e redimensiona proporcionalmente em um canvas padrão.
- Mantém proporção visual para diferentes modelos.

### 2. **curvar_imagem_vertical**
- Aplica curvatura na extremidade esquerda ou direita dos cílios.
- Intensidade ajustável.

### 3. **calcular_abertura_olho**
- Mede a distância vertical entre pálpebra superior e inferior.
- Usado para estimar abertura ocular.

### 4. **detectar_olho_fechado**
- Usa abertura ocular e blendshapes para detectar olhos fechados ou semicerrados.
- Detecta fechamento assimétrico.

### 5. **verificar_qualidade_landmarks**
- Garante que landmarks do olho tenham formato e proporção válidos.
- Remove pontos fora de padrão.

### 6. **calcular_expansao_compensada**
- Ajusta expansão dos cílios proporcionalmente ao tamanho do olho detectado.

### 7. **ordenar_pontos_em_circulo**
- Organiza pontos em ordem circular para formar contornos precisos.

### 8. **overlay_rgba**
- Mescla imagem dos cílios na imagem do rosto respeitando transparência.

### 9. **criar_contorno_fallback**
- Cria contorno básico do olho caso detecção completa falhe.

### 10. **contornar_olho_fino**
- Gera contorno detalhado usando todos os pontos válidos do olho.

### 11. **destacar_contorno_olho_fino**
- (Debug) Desenha contorno do olho para visualização.

### 12. **calcular_cilios_bbox_e_centro**
- Calcula bounding box e centro dos cílios para posicionamento.

### 13. **calcular_rotacao_cabeca**
- Mede inclinação da cabeça com base na linha dos olhos.

### 14. **aplicar_cilios**
- Calcula posição, tamanho e rotação dos cílios com base nos landmarks e na inclinação da cabeça.
- Aplica correções de ângulo e proporção vertical.
- Permite visualização debug com marcações.

### 15. **processar_imagem_com_cilios**
- Orquestra o fluxo completo:
  1. Detecta rosto e landmarks.
  2. Verifica olhos fechados.
  3. Aplica cílios individualmente para cada olho aberto.
  4. Salva imagem de debug e final.

### 16. **Endpoint /apply**
- Recebe arquivo de imagem e nome dos cílios via **POST**.
- Executa pipeline completo e retorna imagem final.

---

## Fluxo de Execução
1. Cliente envia imagem + nome do modelo de cílios.
2. Imagem dos cílios é carregada e normalizada.
3. Mediapipe detecta landmarks e blendshapes.
4. Olhos fechados são ignorados.
5. Para cada olho aberto:
   - Calcula contorno.
   - Aplica cílios com ajustes de rotação e proporção.
6. Retorna imagem final.

---

## Requisitos
- Python 3.9+ (3.11 pref)
- Dependências:
  - `fastapi`
  - `uvicorn`
  - `mediapipe`
  - `opencv-python`
  - `numpy`

---

## Como Executar
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Endpoint disponível em: `POST /apply`

---

## Estrutura
```
.
├── cilios_modelos/       # Modelos de cílios
├── main.py               # Código principal
├── requirements.txt
└── README.md
```

---

## Observações
- Modelos de cílios devem ter canal alpha.
- Otimizado para rostos frontais.
- Para maior precisão, use imagens de alta resolução.
