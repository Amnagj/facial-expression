"""
Système complet de reconnaissance d'expressions faciales
Étapes : 
1. Importer les images dans MongoDB
2. Entraîner le modèle CNN
3. Interface de détection en temps réel
"""

# =============== PARTIE 1: IMPORTATION DES DONNÉES DANS MONGODB ===============
import os
import cv2
import numpy as np
from pymongo import MongoClient
import base64
from datetime import datetime

def import_images_to_mongodb():
    """Importe toutes les images dans MongoDB"""
    
    # Connexion à MongoDB
    client = MongoClient('mongodb://localhost:27017/')
    db = client['facial_expressions_db']
    collection = db['images']
    
    # Mapping des labels
    labels_map = {
        '0': ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']
    }
    
    base_path = './images'  # Chemin vers votre dossier images
    
    for folder in range(19):  # Dossiers 0 à 18
        folder_path = os.path.join(base_path, str(folder))
        
        if not os.path.exists(folder_path):
            print(f"Dossier {folder} n'existe pas")
            continue
            
        for img_file in os.listdir(folder_path):
            if img_file.endswith('.jpg'):
                img_path = os.path.join(folder_path, img_file)
                
                # Lire l'image
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is None:
                    continue
                
                # Redimensionner l'image
                img_resized = cv2.resize(img, (48, 48))
                
                # Encoder l'image en base64
                _, buffer = cv2.imencode('.jpg', img_resized)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                
                # Déterminer le label
                label = img_file.replace('.jpg', '')
                
                # Document à insérer
                document = {
                    'person_id': folder,
                    'label': label,
                    'image_data': img_base64,
                    'image_shape': img_resized.shape,
                    'created_at': datetime.now()
                }
                
                collection.insert_one(document)
                print(f"Importé: Dossier {folder} - {img_file}")
    
    print(f"\nTotal d'images importées: {collection.count_documents({})}")
    client.close()


# =============== PARTIE 2: ENTRAÎNEMENT DU MODÈLE ===============
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def load_data_from_mongodb():
    """Charge les données depuis MongoDB"""
    
    client = MongoClient('mongodb://localhost:27017/')
    db = client['facial_expressions_db']
    collection = db['images']
    
    # Labels des expressions
    emotion_labels = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']
    label_to_id = {label: idx for idx, label in enumerate(emotion_labels)}
    
    images = []
    labels = []
    label_counts = {label: 0 for label in emotion_labels}
    
    for doc in collection.find():
        # Décoder l'image
        img_data = base64.b64decode(doc['image_data'])
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        # Normaliser
        img = img / 255.0
        
        # Label
        label_name = doc['label']
        if label_name in label_to_id:
            images.append(img)
            labels.append(label_to_id[label_name])
            label_counts[label_name] += 1
    
    client.close()
    
    # Afficher la distribution des données
    print("\n=== Distribution des données ===")
    for label, count in label_counts.items():
        print(f"{label}: {count} images")
    print(f"Total: {sum(label_counts.values())} images\n")
    
    images = np.array(images).reshape(-1, 48, 48, 1)
    labels = to_categorical(np.array(labels), num_classes=len(emotion_labels))
    
    return images, labels, emotion_labels


def create_cnn_model(num_classes=8):
    """Crée le modèle CNN pour la reconnaissance d'expressions"""
    
    model = Sequential([
        # Bloc 1
        Conv2D(64, (3, 3), activation='relu', input_shape=(48, 48, 1), padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Bloc 2
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Bloc 3
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Couches denses
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model():
    """Entraîne le modèle"""
    
    print("Chargement des données depuis MongoDB...")
    X, y, emotion_labels = load_data_from_mongodb()
    
    print(f"Données chargées: {X.shape[0]} images")
    
    # Split des données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("Création du modèle...")
    model = create_cnn_model(num_classes=len(emotion_labels))
    
    print("Entraînement du modèle...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=64,
        verbose=1
    )
    
    # Sauvegarder le modèle
    model.save('facial_expression_model.h5')
    print("\nModèle sauvegardé: facial_expression_model.h5")
    
    # Évaluation
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"\nPrécision sur les données de test: {accuracy*100:.2f}%")
    
    return model, emotion_labels


# =============== PARTIE 3: INTERFACE DE DÉTECTION EN TEMPS RÉEL ===============
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

class FacialExpressionDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Détecteur d'Expressions Faciales")
        self.root.geometry("900x600")
        
        # Charger le modèle
        self.model = tf.keras.models.load_model('facial_expression_model.h5')
        
        # Labels des émotions
        self.emotion_labels = ['Anger', 'Contempt', 'Disgust', 'Fear', 
                               'Happy', 'Neutral', 'Sad', 'Surprised']
        
        # Traduction française
        self.emotion_translation = {
            'Anger': 'Colère',
            'Contempt': 'Mépris',
            'Disgust': 'Dégoût',
            'Fear': 'Peur',
            'Happy': 'Joie',
            'Neutral': 'Neutre',
            'Sad': 'Tristesse',
            'Surprised': 'Surprise'
        }
        
        # Charger le détecteur de visages
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Initialiser la caméra
        self.cap = None
        self.is_running = False
        
        self.setup_ui()
        
    def setup_ui(self):
        """Configure l'interface utilisateur"""
        
        # Frame pour la vidéo
        video_frame = ttk.Frame(self.root)
        video_frame.pack(side=tk.LEFT, padx=10, pady=10)
        
        self.video_label = ttk.Label(video_frame)
        self.video_label.pack()
        
        # Frame pour les informations
        info_frame = ttk.Frame(self.root)
        info_frame.pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # Titre
        title = ttk.Label(
            info_frame, 
            text="Reconnaissance d'Expressions",
            font=("Arial", 16, "bold")
        )
        title.pack(pady=10)
        
        # Émotion détectée
        self.emotion_label = ttk.Label(
            info_frame,
            text="Émotion: --",
            font=("Arial", 14)
        )
        self.emotion_label.pack(pady=10)
        
        # Confiance
        self.confidence_label = ttk.Label(
            info_frame,
            text="Confiance: --",
            font=("Arial", 12)
        )
        self.confidence_label.pack(pady=5)
        
        # Barres de probabilités
        ttk.Label(info_frame, text="Probabilités:", font=("Arial", 12, "bold")).pack(pady=10)
        
        self.prob_frame = ttk.Frame(info_frame)
        self.prob_frame.pack(fill=tk.BOTH, expand=True, padx=10)
        
        self.prob_labels = {}
        for emotion in self.emotion_labels:
            frame = ttk.Frame(self.prob_frame)
            frame.pack(fill=tk.X, pady=2)
            
            label = ttk.Label(
                frame, 
                text=f"{self.emotion_translation[emotion]}:",
                width=12
            )
            label.pack(side=tk.LEFT)
            
            prob_label = ttk.Label(frame, text="0%", width=8)
            prob_label.pack(side=tk.RIGHT)
            
            self.prob_labels[emotion] = prob_label
        
        # Boutons
        button_frame = ttk.Frame(info_frame)
        button_frame.pack(pady=20)
        
        self.start_button = ttk.Button(
            button_frame,
            text="Démarrer",
            command=self.start_camera
        )
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(
            button_frame,
            text="Arrêter",
            command=self.stop_camera,
            state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
    def start_camera(self):
        """Démarre la caméra"""
        self.cap = cv2.VideoCapture(0)
        self.is_running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.update_frame()
        
    def stop_camera(self):
        """Arrête la caméra"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        
    def predict_emotion(self, face_img):
        """Prédit l'émotion à partir d'une image de visage"""
        # Redimensionner et normaliser
        face_img = cv2.resize(face_img, (48, 48))
        face_img = face_img / 255.0
        face_img = face_img.reshape(1, 48, 48, 1)
        
        # Prédire
        predictions = self.model.predict(face_img, verbose=0)[0]
        emotion_idx = np.argmax(predictions)
        emotion = self.emotion_labels[emotion_idx]
        confidence = predictions[emotion_idx]
        
        return emotion, confidence, predictions
        
    def update_frame(self):
        """Met à jour la frame vidéo"""
        if not self.is_running:
            return
            
        ret, frame = self.cap.read()
        if not ret:
            return
            
        # Convertir en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Détecter les visages
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        for (x, y, w, h) in faces:
            # Extraire le visage
            face_roi = gray[y:y+h, x:x+w]
            
            # Prédire l'émotion
            emotion, confidence, predictions = self.predict_emotion(face_roi)
            
            # Dessiner le rectangle et le texte
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            text = f"{self.emotion_translation[emotion]}: {confidence*100:.1f}%"
            cv2.putText(
                frame, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
            
            # Mettre à jour l'interface
            self.emotion_label.config(
                text=f"Émotion: {self.emotion_translation[emotion]}"
            )
            self.confidence_label.config(
                text=f"Confiance: {confidence*100:.1f}%"
            )
            
            # Mettre à jour les probabilités
            for i, em in enumerate(self.emotion_labels):
                self.prob_labels[em].config(
                    text=f"{predictions[i]*100:.1f}%"
                )
        
        # Convertir pour Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480))
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        
        # Rappeler après 10ms
        self.root.after(10, self.update_frame)
        
    def __del__(self):
        if self.cap:
            self.cap.release()


# =============== FONCTION PRINCIPALE ===============
def main():
    """Fonction principale"""
    import sys
    
    print("=== Système de Reconnaissance d'Expressions Faciales ===\n")
    print("1. Importer les images dans MongoDB")
    print("2. Entraîner le modèle")
    print("3. Lancer l'interface de détection")
    print("4. Quitter\n")
    
    choice = input("Votre choix: ")
    
    if choice == '1':
        print("\nImportation des images...")
        import_images_to_mongodb()
        
    elif choice == '2':
        print("\nEntraînement du modèle...")
        train_model()
        
    elif choice == '3':
        print("\nLancement de l'interface...")
        root = tk.Tk()
        app = FacialExpressionDetector(root)
        root.mainloop()
        
    elif choice == '4':
        print("Au revoir!")
        sys.exit(0)
    else:

        print("Choix invalide!")


if __name__ == "__main__":
    main()