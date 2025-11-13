"""
Script de diagnostic pour identifier pourquoi le modèle prédit toujours "Neutral"
"""

import os
import cv2
import numpy as np
from pymongo import MongoClient
import base64
import tensorflow as tf
from collections import Counter

def diagnostic_mongodb():
    """Vérifie la distribution des données dans MongoDB"""
    
    print("="*60)
    print("1. DIAGNOSTIC MONGODB")
    print("="*60)
    
    client = MongoClient('mongodb://localhost:27017/')
    db = client['facial_expressions_db']
    collection = db['images']
    
    total = collection.count_documents({})
    print(f"\nTotal d'images dans MongoDB: {total}")
    
    # Distribution par label
    labels = []
    for doc in collection.find({}, {'label': 1}):
        labels.append(doc['label'])
    
    label_dist = Counter(labels)
    
    print("\n📊 Distribution par émotion:")
    for label, count in sorted(label_dist.items()):
        percentage = (count / total * 100) if total > 0 else 0
        print(f"  {label:12s}: {count:4d} images ({percentage:.1f}%)")
    
    # Vérifier si les images sont bien variées
    unique_persons = collection.distinct('person_id')
    print(f"\n👥 Nombre de personnes différentes: {len(unique_persons)}")
    
    client.close()
    
    # Recommandations
    print("\n💡 RECOMMANDATIONS:")
    if total < 200:
        print("  ⚠️  Vous avez très peu de données! Minimum recommandé: 500+ images")
    
    min_samples = min(label_dist.values()) if label_dist else 0
    max_samples = max(label_dist.values()) if label_dist else 0
    
    if max_samples > min_samples * 3:
        print("  ⚠️  Dataset déséquilibré! Certaines émotions sont sur-représentées")
        print("      → Ajoutez plus d'images pour les émotions sous-représentées")


def diagnostic_model():
    """Vérifie les performances du modèle"""
    
    print("\n" + "="*60)
    print("2. DIAGNOSTIC DU MODÈLE")
    print("="*60)
    
    if not os.path.exists('facial_expression_model.h5'):
        print("\n❌ Modèle non trouvé! Entraînez d'abord le modèle.")
        return
    
    model = tf.keras.models.load_model('facial_expression_model.h5')
    
    # Charger des données de test depuis MongoDB
    client = MongoClient('mongodb://localhost:27017/')
    db = client['facial_expressions_db']
    collection = db['images']
    
    emotion_labels = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']
    
    print("\n🔍 Test du modèle sur quelques images...")
    
    predictions_counter = Counter()
    
    # Tester 10 images par émotion
    for emotion in emotion_labels:
        docs = list(collection.find({'label': emotion}).limit(10))
        
        for doc in docs:
            # Décoder l'image
            img_data = base64.b64decode(doc['image_data'])
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            
            # Prétraiter
            img = cv2.resize(img, (48, 48))
            img = cv2.equalizeHist(img)  # Égalisation d'histogramme
            img = img / 255.0
            img = img.reshape(1, 48, 48, 1)
            
            # Prédire
            pred = model.predict(img, verbose=0)[0]
            pred_label = emotion_labels[np.argmax(pred)]
            predictions_counter[pred_label] += 1
    
    client.close()
    
    print("\n📊 Distribution des prédictions sur échantillon:")
    for label, count in sorted(predictions_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"  {label:12s}: {count:4d} prédictions")
    
    print("\n💡 DIAGNOSTIC:")
    if predictions_counter['Neutral'] > sum(predictions_counter.values()) * 0.7:
        print("  ⚠️  Le modèle prédit 'Neutral' trop souvent!")
        print("\n  SOLUTIONS POSSIBLES:")
        print("  1. Dataset déséquilibré → Équilibrer les données")
        print("  2. Images peu expressives → Utiliser des images plus marquées")
        print("  3. Sous-entraînement → Augmenter le nombre d'epochs")
        print("  4. Problème de prétraitement → Vérifier l'égalisation d'histogramme")


def diagnostic_camera():
    """Teste la détection en temps réel avec la caméra"""
    
    print("\n" + "="*60)
    print("3. DIAGNOSTIC CAMÉRA EN TEMPS RÉEL")
    print("="*60)
    
    if not os.path.exists('facial_expression_model.h5'):
        print("\n❌ Modèle non trouvé!")
        return
    
    model = tf.keras.models.load_model('facial_expression_model.h5')
    emotion_labels = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprised']
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    cap = cv2.VideoCapture(0)
    
    print("\n📹 Test de la caméra...")
    print("Appuyez sur 'q' pour quitter")
    print("Essayez différentes expressions!")
    
    frame_count = 0
    predictions_log = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            
            # Prétraiter
            face_resized = cv2.resize(face_roi, (48, 48))
            face_equalized = cv2.equalizeHist(face_resized)
            face_normalized = face_equalized / 255.0
            face_input = face_normalized.reshape(1, 48, 48, 1)
            
            # Prédire
            predictions = model.predict(face_input, verbose=0)[0]
            emotion_idx = np.argmax(predictions)
            emotion = emotion_labels[emotion_idx]
            confidence = predictions[emotion_idx]
            
            # Logger
            if frame_count % 10 == 0:  # Tous les 10 frames
                predictions_log.append(emotion)
            
            # Afficher
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Afficher toutes les probabilités
            y_offset = y - 120
            for i, (em, prob) in enumerate(zip(emotion_labels, predictions)):
                text = f"{em}: {prob*100:.1f}%"
                color = (0, 255, 0) if i == emotion_idx else (255, 255, 255)
                cv2.putText(frame, text, (x, y_offset + i*15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Afficher l'émotion principale
            main_text = f"{emotion}: {confidence*100:.1f}%"
            cv2.putText(frame, main_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Diagnostic Camera', frame)
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Analyser les logs
    if predictions_log:
        pred_counter = Counter(predictions_log)
        print("\n📊 Résumé des prédictions pendant le test:")
        for emotion, count in sorted(pred_counter.items(), key=lambda x: x[1], reverse=True):
            percentage = count / len(predictions_log) * 100
            print(f"  {emotion:12s}: {count:4d} fois ({percentage:.1f}%)")
        
        if pred_counter['Neutral'] > len(predictions_log) * 0.7:
            print("\n  ⚠️  'Neutral' est encore trop fréquent!")


def suggest_solutions():
    """Propose des solutions"""
    
    print("\n" + "="*60)
    print("SOLUTIONS RECOMMANDÉES")
    print("="*60)
    
    print("""
🔧 SOLUTION 1: Améliorer le dataset
   - Assurez-vous d'avoir au moins 50-100 images par émotion
   - Les images doivent être bien variées (différentes personnes)
   - Les expressions doivent être bien marquées et visibles

🔧 SOLUTION 2: Ré-entraîner avec plus d'epochs et data augmentation
   - Le code a été mis à jour avec data augmentation
   - Ré-entraînez le modèle (option 2)
   
🔧 SOLUTION 3: Vérifier la qualité des images sources
   - Ouvrez quelques images du dossier 'images'
   - Vérifiez qu'elles montrent bien des expressions distinctes
   - Si les images sont floues ou peu expressives, le modèle ne pourra pas apprendre

🔧 SOLUTION 4: Utiliser un dataset pré-entraîné
   - Datasets recommandés: FER2013, CK+, JAFFE
   - Ces datasets sont spécialement conçus pour la reconnaissance d'émotions

🔧 SOLUTION 5: Ajuster les seuils de confiance
   - Le code a été mis à jour avec égalisation d'histogramme
   - Essayez de modifier le seuil de confiance (actuellement 0.3)
    """)


def main():
    """Fonction principale de diagnostic"""
    
    print("\n" + "="*60)
    print("DIAGNOSTIC COMPLET DU SYSTÈME")
    print("="*60)
    
    # 1. Diagnostic MongoDB
    diagnostic_mongodb()
    
    input("\nAppuyez sur Entrée pour continuer...")
    
    # 2. Diagnostic du modèle
    diagnostic_model()
    
    input("\nAppuyez sur Entrée pour tester avec la caméra...")
    
    # 3. Test caméra
    diagnostic_camera()
    
    # 4. Solutions
    suggest_solutions()


if __name__ == "__main__":
    main()