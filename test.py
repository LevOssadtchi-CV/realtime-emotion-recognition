import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import mediapipe as mp
import torch.nn.functional as F


class SimpleEmotionCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(SimpleEmotionCNN, self).__init__()
        
        # Блок 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Блок 2
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Блок 3
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Полносвязные слои
        self.fc1 = nn.Linear(128 * 16 * 16, 256)  # предполагаем входные картинки 128x128
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv3(x)))
        x = F.relu(self.conv4(x))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv5(x)))
        x = F.relu(self.conv6(x))
        x = self.pool3(x)
        
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

# --- Параметры ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
img_size = 128
labels = ['Angry', 'Happy', 'Neutral']

# --- Трансформация изображения ---
transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.Grayscale(num_output_channels=3),  # если модель была с 3 каналами
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

# --- Загружаем модель ---
model = SimpleEmotionCNN(num_classes=7).to(device)
model.load_state_dict(torch.load("checkpoints/emotion_best.pth", map_location=device))
model.eval()

# --- MediaPipe ---
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# --- Камера ---
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Конвертируем BGR в RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x1 = int(bboxC.xmin * w)
            y1 = int(bboxC.ymin * h)
            x2 = x1 + int(bboxC.width * w)
            y2 = y1 + int(bboxC.height * h)

            # Ограничиваем область кадра
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            face = frame[y1:y2, x1:x2]

            if face.size != 0:
                # Преобразуем лицо для модели
                face_pil = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                from PIL import Image
                face_pil = Image.fromarray(face_pil)
                face_tensor = transform(face_pil).unsqueeze(0).to(device)

                # Предсказание
                with torch.no_grad():
                    output = model(face_tensor)
                    pred = output.argmax(1).item()
                    emotion_text = labels[pred]

                # Отображаем на видео
                cv2.putText(frame, emotion_text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)

            # Рисуем рамку вокруг лица
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    cv2.imshow("Emotion Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Esc для выхода
        break

cap.release()
cv2.destroyAllWindows()

