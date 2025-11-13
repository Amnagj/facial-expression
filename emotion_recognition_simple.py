"""
Script simple de reconnaissance d'émotions en temps réel
Pas besoin de serveur Flask, juste Python + OpenCV + TensorFlow
"""

import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import os
from pathlib import Path

# Configuration
IMG_SIZE = 48
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOTION_EMOJIS = {
    'angry': 'Colère 😠',
    'disgust': 'Dégoût 🤢', 
    'fear': 'Peur 😨',
    'happy': 'Joie 😊',
    'neutral': 'Neutre 😐',
    'sad': 'Tristesse 😢',
    'surprise': 'Surprise 😲'
}

def load_dataset(dataset_path):
    """Charger le dataset depuis les dossiers"""
    X_train, y_train = [], []
    X_test, y_test = [], []
    
    print("📁 Chargement du dataset...")
    
    # Extensions d'images supportées
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']
    
    # Charger les données d'entraînement
    train_path = os.path.join(dataset_path, 'train')
    if os.path.exists(train_path):
        for emotion_idx, emotion in enumerate(EMOTIONS):
            emotion_path = os.path.join(train_path, emotion)
            if not os.path.exists(emotion_path):
                print(f"⚠️  Dossier manquant: train/{emotion}")
                continue
                
            print(f"  Chargement train/{emotion}...", end='')
            count = 0
            
            # Essayer toutes les extensions
            for ext in image_extensions:
                for img_file in Path(emotion_path).glob(ext):
                    img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        X_train.append(img)
                        y_train.append(emotion_idx)
                        count += 1
            
            print(f" {count} images")
    else:
        print(f"❌ Dossier train non trouvé: {train_path}")
    
    # Charger les données de test
    test_path = os.path.join(dataset_path, 'test')
    if os.path.exists(test_path):
        for emotion_idx, emotion in enumerate(EMOTIONS):
            emotion_path = os.path.join(test_path, emotion)
            if not os.path.exists(emotion_path):
                print(f"⚠️  Dossier manquant: test/{emotion}")
                continue
                
            print(f"  Chargement test/{emotion}...", end='')
            count = 0
            
            # Essayer toutes les extensions
            for ext in image_extensions:
                for img_file in Path(emotion_path).glob(ext):
                    img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        X_test.append(img)
                        y_test.append(emotion_idx)
                        count += 1
            
            print(f" {count} images")
    else:
        print(f"❌ Dossier test non trouvé: {test_path}")
    
    # Vérifier qu'on a des données
    if len(X_train) == 0 and len(X_test) == 0:
        print("\n❌ ERREUR: Aucune image trouvée!")
        print(f"\n📋 Structure attendue:")
        print(f"   {dataset_path}/")
        print(f"   ├── train/")
        print(f"   │   ├── angry/")
        print(f"   │   ├── disgust/")
        print(f"   │   ├── fear/")
        print(f"   │   ├── happy/")
        print(f"   │   ├── neutral/")
        print(f"   │   ├── sad/")
        print(f"   │   └── surprise/")
        print(f"   └── test/")
        print(f"       └── (même structure)")
        print(f"\n💡 Vérifiez que:")
        print(f"   1. Le chemin est correct")
        print(f"   2. Les dossiers train/test existent")
        print(f"   3. Les images sont dans les sous-dossiers (angry, happy, etc.)")
        return None, None, None, None
    
    # Convertir en arrays numpy
    X_train = np.array(X_train).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y_train = np.array(y_train)
    X_test = np.array(X_test).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y_test = np.array(y_test)
    
    print(f"\n✅ Dataset chargé: {len(X_train)} train, {len(X_test)} test")
    return X_train, y_train, X_test, y_test

def create_model():
    """Créer un modèle CNN simple"""
    model = keras.Sequential([
        # Bloc 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Bloc 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Bloc 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Dense
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(len(EMOTIONS), activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(dataset_path):
    """Entraîner le modèle"""
    print("\n🚀 Démarrage de l'entraînement...")
    
    # Charger les données
    X_train, y_train, X_test, y_test = load_dataset(dataset_path)
    
    # Vérifier qu'on a des données
    if X_train is None or len(X_train) == 0:
        print("\n❌ Impossible de continuer sans données!")
        return None
    
    # Créer le modèle
    model = create_model()
    print("\n📐 Architecture du modèle:")
    model.summary()
    
    # Préparer les callbacks
    callbacks = []
    
    # Ajouter validation seulement si on a des données de test
    if len(X_test) > 0:
        callbacks.extend([
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                verbose=1
            )
        ])
        validation_data = (X_test, y_test)
    else:
        print("\n⚠️  Pas de données de test, entraînement sans validation")
        validation_data = None
    
    # Entraîner
    print("\n🎓 Entraînement en cours...")
    history = model.fit(
        X_train, y_train,
        validation_data=validation_data,
        epochs=30,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )
    
    # Sauvegarder
    model.save('emotion_model.h5')
    print("\n✅ Modèle sauvegardé: emotion_model.h5")
    
    # Évaluer
    if len(X_test) > 0:
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"📊 Précision sur le test: {test_acc*100:.2f}%")
    else:
        train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
        print(f"📊 Précision sur le train: {train_acc*100:.2f}%")
    
    return model

def detect_emotions_realtime(model_path='emotion_model.h5'):
    """Détecter les émotions en temps réel avec la webcam"""
    
    # Charger le modèle
    if not os.path.exists(model_path):
        print(f"❌ Modèle non trouvé: {model_path}")
        print("Veuillez d'abord entraîner le modèle avec l'option 1")
        return
    
    print(f"📦 Chargement du modèle: {model_path}")
    model = keras.models.load_model(model_path)
    
    # Charger le détecteur de visages
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Ouvrir la webcam
    print("📹 Ouverture de la caméra...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Impossible d'ouvrir la caméra")
        print("Vérifiez que:")
        print("  - Une webcam est connectée")
        print("  - Aucun autre programme n'utilise la caméra")
        print("  - Les permissions sont accordées")
        return
    
    print("\n✅ Caméra active!")
    print("👉 Appuyez sur 'Q' pour quitter")
    print("👉 Appuyez sur 'S' pour sauvegarder une capture\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convertir en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Détecter les visages
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Extraire et préparer le visage
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            face_roi = face_roi.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0
            
            # Prédire l'émotion
            prediction = model.predict(face_roi, verbose=0)
            emotion_idx = np.argmax(prediction)
            emotion = EMOTIONS[emotion_idx]
            confidence = prediction[0][emotion_idx] * 100
            
            # Dessiner le rectangle
            color = (0, 255, 0) if confidence > 70 else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Afficher l'émotion principale
            text = f"{EMOTION_EMOJIS[emotion]} ({confidence:.1f}%)"
            cv2.putText(frame, text, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Afficher les 3 émotions les plus probables
            top_3_idx = np.argsort(prediction[0])[-3:][::-1]
            y_offset = y + h + 25
            
            for i, idx in enumerate(top_3_idx):
                prob = prediction[0][idx] * 100
                emo_text = f"{EMOTIONS[idx]}: {prob:.1f}%"
                cv2.putText(frame, emo_text, (x, y_offset + i*25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Afficher le nombre de visages détectés
        cv2.putText(frame, f"Visages: {len(faces)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Afficher l'image
        cv2.imshow('Reconnaissance d\'Emotions - Appuyez sur Q pour quitter', frame)
        
        # Gestion des touches
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('s') or key == ord('S'):
            filename = f'capture_{len(faces)}_faces.jpg'
            cv2.imwrite(filename, frame)
            print(f"📸 Capture sauvegardée: {filename}")
    
    # Libérer les ressources
    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Programme terminé!")

def main():
    """Fonction principale"""
    print("=" * 60)
    print("🎭 SYSTÈME DE RECONNAISSANCE D'ÉMOTIONS")
    print("=" * 60)
    print("\nQue voulez-vous faire?")
    print("1. Entraîner un nouveau modèle")
    print("2. Utiliser la caméra en temps réel")
    print("3. Les deux (entraîner puis utiliser)")
    
    choice = input("\nVotre choix (1/2/3): ").strip()
    
    if choice == '1':
        dataset_path = input("Chemin vers le dataset (ex: ./fer2013): ").strip()
        if not dataset_path:
            dataset_path = "./fer2013"
        train_model(dataset_path)
        
    elif choice == '2':
        detect_emotions_realtime()
        
    elif choice == '3':
        dataset_path = input("Chemin vers le dataset (ex: ./fer2013): ").strip()
        if not dataset_path:
            dataset_path = "./fer2013"
        model = train_model(dataset_path)
        
        if model is not None:
            print("\n" + "=" * 60)
            input("Appuyez sur Entrée pour lancer la détection en temps réel...")
            detect_emotions_realtime()
    
    else:
        print("❌ Choix invalide!")

if __name__ == "__main__":
    main()