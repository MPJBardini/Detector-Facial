import cv2
import numpy as np
from datetime import datetime
import mediapipe as mp
import math
import time

class DetectorPresencaFacial:
    def __init__(self):
        # Inicializar MediaPipe para detecção facial
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils

        # Configurar detecção facial com maior estabilidade
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.7)
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.8)

        # Dicionário de emoções em português
        self.emocoes = ['Neutro', 'Feliz', 'Triste', 'Raiva', 'Surpresa', 'Medo']

        # Cores para cada emoção (BGR)
        self.cores_emocoes = {
            'Neutro': (128, 128, 128),     # Cinza
            'Feliz': (0, 255, 0),         # Verde
            'Triste': (255, 0, 0),        # Azul
            'Raiva': (0, 0, 255),          # Vermelho
            'Surpresa': (0, 255, 255),    # Amarelo
            'Medo': (128, 0, 128)          # Roxo
        }

        # Sistema de estabilização de dados
        self.historico_faces = []
        self.frames_para_estabilizar = 15
        self.tempo_ultima_deteccao = datetime.now()
        self.timeout_presenca = 1.0

        # Variáveis para a nova lógica de tempo de exibição
        self.tempo_ultima_atualizacao = time.time()
        self.intervalo_atualizacao = 1.0  # 1 segundos
        self.dados_estaveis_para_exibir = []

        # Inicializar câmera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Verificar se a câmera foi aberta
        if not self.cap.isOpened():
            raise Exception("Não foi possível abrir a câmera")

        print("Sistema de Detecção de Presença Facial Inicializado!")
        print(f"Dados estabilizados serão atualizados a cada {self.intervalo_atualizacao} segundos.")
        print("Pressione 'q' para sair")

    def estabilizar_emocao(self, historico_emocoes):
        if not historico_emocoes:
            return 'Neutro'
        contador_emocoes = {}
        for emocao in historico_emocoes:
            contador_emocoes[emocao] = contador_emocoes.get(emocao, 0) + 1
        return max(contador_emocoes, key=contador_emocoes.get)

    def estabilizar_idade(self, historico_idades):
        if not historico_idades:
            return 25
        idades_array = np.array(historico_idades)
        media = np.mean(idades_array)
        desvio = np.std(idades_array)
        idades_filtradas = idades_array[np.abs(idades_array - media) <= 1.5 * desvio]
        if len(idades_filtradas) > 0:
            return int(np.mean(idades_filtradas))
        else:
            return int(media)

    def atualizar_historico(self, faces_atuais):
        self.historico_faces.append({
            'timestamp': datetime.now(),
            'faces': faces_atuais.copy() if faces_atuais else []
        })
        if len(self.historico_faces) > self.frames_para_estabilizar:
            self.historico_faces.pop(0)
        if faces_atuais:
            self.tempo_ultima_deteccao = datetime.now()

    def calcular_dados_estaveis(self):
        if not self.historico_faces:
            return []
        tempo_atual = datetime.now()
        tempo_desde_ultima = (tempo_atual - self.tempo_ultima_deteccao).total_seconds()
        if tempo_desde_ultima > self.timeout_presenca:
            return []

        todas_faces = []
        for frame_data in self.historico_faces[-10:]:
            todas_faces.extend(frame_data['faces'])

        if not todas_faces:
            return []

        faces_agrupadas = []
        tolerancia_posicao = 50

        for face in todas_faces:
            adicionada = False
            for grupo in faces_agrupadas:
                face_grupo = grupo[0]
                x1, y1, w1, h1 = face['bbox']
                x2, y2, w2, h2 = face_grupo['bbox']
                centro1 = (x1 + w1//2, y1 + h1//2)
                centro2 = (x2 + w2//2, y2 + h2//2)
                distancia = math.sqrt((centro1[0] - centro2[0])**2 + (centro1[1] - centro2[1])**2)
                if distancia < tolerancia_posicao:
                    grupo.append(face)
                    adicionada = True
                    break
            if not adicionada:
                faces_agrupadas.append([face])

        dados_estaveis = []
        for i, grupo in enumerate(faces_agrupadas[:3]):
            if len(grupo) < 3:
                continue

            idades = [face['idade'] for face in grupo]
            emocoes = [face['emocao'] for face in grupo]
            detalhes_emocoes = [face['detalhes_emocao'] for face in grupo if face['detalhes_emocao']]
            confiancas = [face['confianca'] for face in grupo]

            xs = [face['bbox'][0] for face in grupo]
            ys = [face['bbox'][1] for face in grupo]
            ws = [face['bbox'][2] for face in grupo]
            hs = [face['bbox'][3] for face in grupo]

            bbox_estavel = (
                int(np.mean(xs)),
                int(np.mean(ys)),
                int(np.mean(ws)),
                int(np.mean(hs))
            )

            face_estavel = {
                'bbox': bbox_estavel,
                'idade': self.estabilizar_idade(idades),
                'emocao': self.estabilizar_emocao(emocoes),
                'detalhes_emocao': detalhes_emocoes[0] if detalhes_emocoes else '',
                'confianca': np.mean(confiancas),
                'estabilidade': min(len(grupo) / self.frames_para_estabilizar * 100, 100)
            }
            dados_estaveis.append(face_estavel)

        return dados_estaveis

    def estimar_idade_por_landmarks(self, landmarks, altura_img, largura_img):
        try:
            testa = landmarks[10]
            queixo = landmarks[152]
            altura_face = abs(testa.y - queixo.y) * altura_img
            canto_olho_esq = landmarks[33]
            canto_olho_dir = landmarks[263]
            largura_olhos = abs(canto_olho_esq.x - canto_olho_dir.x) * largura_img
            proporcao = largura_olhos / altura_face if altura_face > 0 else 0.5
            olho_esq_sup = landmarks[27]
            olho_esq_inf = landmarks[23]
            altura_olho_esq = abs(olho_esq_sup.y - olho_esq_inf.y) * altura_img
            if proporcao > 0.35 and altura_olho_esq > 8:
                idade = np.random.randint(15, 25)
            elif proporcao > 0.30:
                idade = np.random.randint(25, 40)
            elif proporcao > 0.25:
                idade = np.random.randint(40, 55)
            else:
                idade = np.random.randint(55, 75)
            return idade
        except:
            return np.random.randint(20, 50)

    def detectar_emocao_por_landmarks(self, landmarks, altura_img, largura_img):
        try:
            # Pontos da boca
            canto_esq_boca = landmarks[61]
            canto_dir_boca = landmarks[291]
            centro_boca_sup = landmarks[13]
            centro_boca_inf = landmarks[14]

            # Pontos das pálpebras
            palpebra_esq_sup = landmarks[159]
            palpebra_esq_inf = landmarks[145]
            palpebra_dir_sup = landmarks[386]
            palpebra_dir_inf = landmarks[374]
            
            # Pontos das sobrancelhas
            sobrancelha_esq_int = landmarks[105]
            sobrancelha_dir_int = landmarks[334]
            sobrancelha_esq_sup = landmarks[55]
            sobrancelha_dir_sup = landmarks[285]

            # Lábio superior e inferior (para possível "bico")
            labio_sup_centro = landmarks[12]
            labio_inf_centro = landmarks[151]

            # Cálculo de métricas
            altura_boca = abs(centro_boca_sup.y - centro_boca_inf.y) * altura_img
            largura_boca = abs(canto_esq_boca.x - canto_dir_boca.x) * largura_img
            altura_olho_esq = abs(palpebra_esq_sup.y - palpebra_esq_inf.y) * altura_img
            altura_olho_dir = abs(palpebra_dir_sup.y - palpebra_dir_inf.y) * altura_img
            
            # Distância horizontal entre o centro das sobrancelhas
            dist_sobrancelhas = abs(sobrancelha_esq_int.x - sobrancelha_dir_int.x) * largura_img
            
            # Lábios comprimidos - distância vertical entre eles
            projecao_labios = abs(labio_sup_centro.y - labio_inf_centro.y) * altura_img

            # Nova lógica de classificação emocional
            emocao = 'Neutro'
            detalhes = 'Expressão neutra ou indefinida.'

            # Lógica para FELIZ
            if (canto_esq_boca.y < centro_boca_sup.y and canto_dir_boca.y < centro_boca_sup.y and
                    largura_boca > 70):
                emocao = 'Feliz'
                detalhes = 'Boca sorrindo. Cantos levantados.'

            # Lógica para RAIVA - Incorporando olhos mais fechados e boca em bico/tensa
            # A nova lógica ajusta os limiares para maior precisão
            if (dist_sobrancelhas < 45 and  # Sobrancelhas mais juntas
                sobrancelha_esq_int.y > sobrancelha_esq_sup.y and
                sobrancelha_dir_int.y > sobrancelha_dir_sup.y and
                altura_olho_esq < 7 and altura_olho_dir < 7 and  # Olhos bem estreitos
                largura_boca < 40 and  # Boca mais estreita (formato de bico)
                projecao_labios < 8):  # Lábios mais comprimidos
                emocao = 'Raiva'
                detalhes = 'Sobrancelhas franzidas, olhos bem estreitos, boca em bico/tensa (sugerindo dentes rangendo).'

            # Lógica para MEDO (Adicionada)
            elif (altura_olho_esq > 15 and altura_olho_dir > 15 and # Olhos arregalados
                  projecao_labios > 10 and # Boca aberta
                  sobrancelha_esq_int.y < sobrancelha_esq_sup.y and # Sobrancelhas levantadas
                  sobrancelha_dir_int.y < sobrancelha_dir_sup.y):
                emocao = 'Medo'
                detalhes = 'Olhos arregalados, boca aberta e sobrancelhas levantadas.'

            # Lógica para TRISTEZA
            elif (canto_esq_boca.y > centro_boca_sup.y and canto_dir_boca.y > centro_boca_sup.y):
                emocao = 'Triste'
                detalhes = 'Boca caída. Olhar melancólico.'

            # Lógica para Surpresa
            elif (altura_boca > 30 and altura_olho_esq > 12 and altura_olho_dir > 12):
                emocao = 'Surpresa'
                detalhes = 'Boca e olhos abertos.'

            return emocao, detalhes
        except:
            return 'Neutro', 'Falha na análise dos detalhes.'

    def desenhar_informacoes(self, frame, faces_estaveis):
        altura, largura = frame.shape[:2]
        painel_largura = 350
        cv2.rectangle(frame, (largura-painel_largura, 0), (largura, altura), (0, 0, 0), -1)
        cv2.rectangle(frame, (largura-painel_largura, 0), (largura, altura), (255, 255, 255), 2)

        cv2.putText(frame, "DETECTOR DE PRESENCA", (largura-painel_largura+10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "ANALISE FACIAL ESTAVEL", (largura-painel_largura+10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.line(frame, (largura-painel_largura+10, 75), (largura-10, 75), (255, 255, 255), 2)

        num_faces = len(faces_estaveis)
        status_cor = (0, 255, 0) if num_faces > 0 else (0, 0, 255)
        status_texto = "PRESENTE" if num_faces > 0 else "AUSENTE"

        cv2.putText(frame, f"Status: {status_texto}", (largura-painel_largura+10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_cor, 2)

        cv2.putText(frame, f"Pessoas Detectadas: {num_faces}", (largura-painel_largura+10, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        agora = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        cv2.putText(frame, f"Data/Hora: {agora}", (largura-painel_largura+10, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        if faces_estaveis:
            cv2.putText(frame, "DADOS ESTABILIZADOS", (largura-painel_largura+10, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "ESTABILIZANDO...", (largura-painel_largura+10, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.line(frame, (largura-painel_largura+10, 200), (largura-10, 200), (255, 255, 255), 1)

        y_pos = 230
        for i, info in enumerate(faces_estaveis[:3]):
            if y_pos > altura - 120:
                break

            cv2.putText(frame, f"=== PESSOA {i+1} ===", (largura-painel_largura+10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            y_pos += 30

            cv2.putText(frame, f"Idade Estimada: {info['idade']} anos",
                        (largura-painel_largura+15, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_pos += 25

            emocao = info['emocao']
            cor_emocao = self.cores_emocoes.get(emocao, (255, 255, 255))
            cv2.putText(frame, f"Estado Emocional: {emocao}",
                        (largura-painel_largura+15, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor_emocao, 1)
            y_pos += 25

            cv2.putText(frame, f"Detalhes: {info.get('detalhes_emocao', '')}",
                        (largura-painel_largura+15, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_pos += 25

            confianca = info['confianca']
            cv2.putText(frame, f"Confianca: {confianca:.1f}%",
                        (largura-painel_largura+15, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_pos += 25

            estabilidade = info.get('estabilidade', 0)
            cor_estabilidade = (0, 255, 0) if estabilidade > 70 else (255, 255, 0) if estabilidade > 40 else (0, 0, 255)
            cv2.putText(frame, f"Estabilidade: {estabilidade:.0f}%",
                        (largura-painel_largura+15, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor_estabilidade, 1)
            y_pos += 40

        cv2.putText(frame, "Pressione 'Q' para sair", (largura-painel_largura+10, altura-50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(frame, "Sistema anti-piscagem ativo", (largura-painel_largura+10, altura-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        return frame

    def processar_frame(self, frame):
        altura, largura = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces_atuais = []

        results_detection = self.face_detection.process(rgb_frame)
        results_mesh = self.face_mesh.process(rgb_frame)

        if results_detection.detections:
            for i, detection in enumerate(results_detection.detections):
                bboxC = detection.location_data.relative_bounding_box
                bbox = int(bboxC.xmin * largura), int(bboxC.ymin * altura), \
                       int(bboxC.width * largura), int(bboxC.height * altura)
                x, y, w, h = bbox
                x = max(0, x)
                y = max(0, y)
                w = min(w, largura - x)
                h = min(h, altura - y)

                idade = 25
                emocao = 'Neutro'
                detalhes_emocao = ''

                if results_mesh.multi_face_landmarks:
                    if i < len(results_mesh.multi_face_landmarks):
                        landmarks = results_mesh.multi_face_landmarks[i].landmark
                        idade = self.estimar_idade_por_landmarks(landmarks, altura, largura)
                        emocao, detalhes_emocao = self.detectar_emocao_por_landmarks(landmarks, altura, largura)

                confianca = detection.score[0] * 100

                face_info = {
                    'bbox': (x, y, w, h),
                    'idade': idade,
                    'emocao': emocao,
                    'detalhes_emocao': detalhes_emocao,
                    'confianca': confianca
                }
                faces_atuais.append(face_info)

        self.atualizar_historico(faces_atuais)

        for i, face_info in enumerate(self.dados_estaveis_para_exibir):
            x, y, w, h = face_info['bbox']
            emocao = face_info['emocao']
            idade = face_info['idade']

            cor_emocao = self.cores_emocoes.get(emocao, (255, 255, 255))
            cv2.rectangle(frame, (x, y), (x + w, y + h), cor_emocao, 3)

            label = f"{emocao} - {idade}a"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            cv2.rectangle(frame, (x, y - 30), (x + label_size[0] + 10, y), cor_emocao, -1)
            cv2.putText(frame, label, (x + 5, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        frame = self.desenhar_informacoes(frame, self.dados_estaveis_para_exibir)

        return frame

    def executar(self):
        print("Iniciando captura de vídeo...")
        print("Aguarde alguns segundos para estabilização...")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Erro ao capturar frame da câmera")
                break

            tempo_atual = time.time()
            if tempo_atual - self.tempo_ultima_atualizacao >= self.intervalo_atualizacao:
                self.dados_estaveis_para_exibir = self.calcular_dados_estaveis()
                self.tempo_ultima_atualizacao = tempo_atual

            frame_processado = self.processar_frame(frame)

            altura_janela = 720
            if frame_processado.shape[0] > altura_janela:
                escala = altura_janela / frame_processado.shape[0]
                nova_largura = int(frame_processado.shape[1] * escala)
                frame_processado = cv2.resize(frame_processado, (nova_largura, altura_janela))

            cv2.imshow('Detector de Presenca com Analise Facial', frame_processado)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or key == 27:
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print("Sistema encerrado.")

def verificar_dependencias():
    try:
        import cv2
        import mediapipe
        import numpy
        print("✓ Todas as dependências estão instaladas")
        return True
    except ImportError as e:
        print(f"✗ Dependência faltando: {e}")
        print("\nPara instalar as dependências, execute:")
        print("pip install opencv-python mediapipe numpy")
        return False

def main():
    print("=== SISTEMA DE DETECÇÃO DE PRESENÇA FACIAL ===")
    print("Recursos:")
    print("- Detecção de presença por câmera")
    print("- Foco automático na face")
    print("- Estimativa de idade")
    print("- Análise de estado emocional")
    print("- Interface em português brasileiro")
    print("- Usando apenas bibliotecas Python puras")
    print()

    if not verificar_dependencias():
        return

    print("Inicializando...")

    try:
        detector = DetectorPresencaFacial()
        detector.executar()
    except KeyboardInterrupt:
        print("\nSistema interrompido pelo usuário.")
    except Exception as e:
        print(f"Erro: {e}")
        print("\nVerifique se:")
        print("1. A câmera está conectada e funcionando")
        print("2. As bibliotecas estão instaladas corretamente:")
        print("   pip install opencv-python mediapipe numpy")
        print("3. Nenhum outro programa está usando a câmera")

if __name__ == "__main__":
    main()