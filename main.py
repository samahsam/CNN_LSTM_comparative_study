import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import json
from datetime import datetime

# Configuration
np.random.seed(42)
tf.random.set_seed(42)

class MNISTComparison:
    def __init__(self):
        self.history = {}
        self.results = {}
        
    def load_and_preprocess_data(self):
        """Chargement et prétraitement des données MNIST"""
        print("📥 Chargement des données MNIST...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        # Normalisation des pixels [0, 255] -> [0, 1]
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # One-hot encoding des labels
        y_train_cat = keras.utils.to_categorical(y_train, 10)
        y_test_cat = keras.utils.to_categorical(y_test, 10)
        
        print(f"✅ Données chargées: Train={x_train.shape}, Test={x_test.shape}")
        
        return (x_train, y_train_cat), (x_test, y_test_cat), (y_train, y_test)
    
    def build_cnn_model(self, input_shape=(28, 28, 1)):
        """Construction du modèle CNN"""
        model = keras.Sequential([
            # Première couche convolutionnelle
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Deuxième couche convolutionnelle
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Troisième couche convolutionnelle
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            
            # Couches denses
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_lstm_model(self, input_shape=(28, 28)):
        """Construction du modèle LSTM bidirectionnel"""
        model = keras.Sequential([
            # LSTM bidirectionnel (traite chaque ligne comme un timestep)
            layers.Bidirectional(
                layers.LSTM(128, return_sequences=True),
                input_shape=input_shape
            ),
            layers.Dropout(0.3),
            
            # Deuxième couche LSTM
            layers.Bidirectional(layers.LSTM(64)),
            layers.Dropout(0.3),
            
            # Couches denses
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, model, x_train, y_train, x_test, y_test, 
                   model_name, epochs=10, batch_size=128):
        """Entraînement d'un modèle"""
        print(f"\n🚀 Entraînement du modèle {model_name}...")
        
        # Callbacks
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )
        
        # Mesure du temps d'entraînement
        start_time = time.time()
        
        history = model.fit(
            x_train, y_train,
            validation_data=(x_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=1
        )
        
        training_time = time.time() - start_time
        
        # Évaluation finale
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        
        print(f"✅ {model_name} - Accuracy: {test_accuracy:.4f}, Loss: {test_loss:.4f}")
        print(f"⏱️  Temps d'entraînement: {training_time:.2f}s")
        
        self.history[model_name] = history.history
        self.results[model_name] = {
            'test_accuracy': float(test_accuracy),
            'test_loss': float(test_loss),
            'training_time': float(training_time),
            'epochs_trained': len(history.history['loss'])
        }
        
        return model, history
    
    def plot_training_history(self):
        """Visualisation de l'historique d'entraînement"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        for model_name, history in self.history.items():
            axes[0].plot(history['accuracy'], label=f'{model_name} - Train')
            axes[0].plot(history['val_accuracy'], label=f'{model_name} - Val', linestyle='--')
        
        axes[0].set_title('Évolution de l\'Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss
        for model_name, history in self.history.items():
            axes[1].plot(history['loss'], label=f'{model_name} - Train')
            axes[1].plot(history['val_loss'], label=f'{model_name} - Val', linestyle='--')
        
        axes[1].set_title('Évolution de la Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/figures/training_history.png', dpi=300, bbox_inches='tight')
        print("📊 Graphiques sauvegardés dans results/figures/")
        plt.show()
    
    def plot_comparison(self):
        """Comparaison visuelle des performances"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        models = list(self.results.keys())
        accuracies = [self.results[m]['test_accuracy'] for m in models]
        losses = [self.results[m]['test_loss'] for m in models]
        times = [self.results[m]['training_time'] for m in models]
        
        # Accuracy
        bars1 = axes[0].bar(models, accuracies, color=['#3498db', '#e74c3c'])
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Test Accuracy', fontweight='bold')
        axes[0].set_ylim([0.9, 1.0])
        for bar in bars1:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom')
        
        # Loss
        bars2 = axes[1].bar(models, losses, color=['#3498db', '#e74c3c'])
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Test Loss', fontweight='bold')
        for bar in bars2:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}', ha='center', va='bottom')
        
        # Temps d'entraînement
        bars3 = axes[2].bar(models, times, color=['#3498db', '#e74c3c'])
        axes[2].set_ylabel('Temps (secondes)')
        axes[2].set_title('Temps d\'entraînement', fontweight='bold')
        for bar in bars3:
            height = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/figures/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_confusion_matrix(self, model, x_test, y_test_labels, model_name):
        """Génération de la matrice de confusion"""
        predictions = model.predict(x_test, verbose=0)
        y_pred = np.argmax(predictions, axis=1)
        
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test_labels, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', square=True)
        plt.title(f'Matrice de confusion - {model_name}', fontweight='bold', fontsize=14)
        plt.ylabel('Vraie classe')
        plt.xlabel('Classe prédite')
        plt.savefig(f'results/figures/confusion_matrix_{model_name.lower()}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self):
        """Sauvegarde des résultats"""
        with open('results/metrics/results.json', 'w') as f:
            json.dump(self.results, f, indent=4)
        print("💾 Résultats sauvegardés dans results/metrics/results.json")
    
    def print_summary_table(self):
        """Affichage du tableau récapitulatif"""
        print("\n" + "="*70)
        print("📊 TABLEAU RÉCAPITULATIF DES PERFORMANCES")
        print("="*70)
        print(f"{'Modèle':<15} {'Accuracy':<12} {'Loss':<12} {'Temps (s)':<15} {'Epochs':<10}")
        print("-"*70)
        
        for model_name, metrics in self.results.items():
            print(f"{model_name:<15} "
                  f"{metrics['test_accuracy']:<12.4f} "
                  f"{metrics['test_loss']:<12.4f} "
                  f"{metrics['training_time']:<15.2f} "
                  f"{metrics['epochs_trained']:<10}")
        print("="*70 + "\n")


def main():
    # Création des dossiers nécessaires
    import os
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results/metrics', exist_ok=True)
    
    # Initialisation
    comparison = MNISTComparison()
    
    # Chargement des données
    (x_train, y_train), (x_test, y_test), (y_train_labels, y_test_labels) = \
        comparison.load_and_preprocess_data()
    
    # Préparation des données pour CNN (ajout dimension canal)
    x_train_cnn = x_train.reshape(-1, 28, 28, 1)
    x_test_cnn = x_test.reshape(-1, 28, 28, 1)
    
    # Préparation des données pour LSTM (séquence de 28 lignes de 28 pixels)
    x_train_lstm = x_train.reshape(-1, 28, 28)
    x_test_lstm = x_test.reshape(-1, 28, 28)
    
    # ==================== MODÈLE CNN ====================
    print("\n" + "="*70)
    print("🔷 ENTRAÎNEMENT DU MODÈLE CNN")
    print("="*70)
    
    cnn_model = comparison.build_cnn_model()
    print("\n📝 Architecture CNN:")
    cnn_model.summary()
    
    cnn_model, cnn_history = comparison.train_model(
        cnn_model, x_train_cnn, y_train, x_test_cnn, y_test,
        model_name='CNN',
        epochs=15,
        batch_size=128
    )
    
    # ==================== MODÈLE LSTM ====================
    print("\n" + "="*70)
    print("🔶 ENTRAÎNEMENT DU MODÈLE LSTM")
    print("="*70)
    
    lstm_model = comparison.build_lstm_model()
    print("\n📝 Architecture LSTM:")
    lstm_model.summary()
    
    lstm_model, lstm_history = comparison.train_model(
        lstm_model, x_train_lstm, y_train, x_test_lstm, y_test,
        model_name='LSTM',
        epochs=15,
        batch_size=128
    )
    
    # ==================== ANALYSE DES RÉSULTATS ====================
    print("\n" + "="*70)
    print("📈 ANALYSE DES RÉSULTATS")
    print("="*70)
    
    # Tableau récapitulatif
    comparison.print_summary_table()
    
    # Visualisations
    comparison.plot_training_history()
    comparison.plot_comparison()
    
    # Matrices de confusion
    comparison.generate_confusion_matrix(cnn_model, x_test_cnn, y_test_labels, 'CNN')
    comparison.generate_confusion_matrix(lstm_model, x_test_lstm, y_test_labels, 'LSTM')
    
    # Sauvegarde
    comparison.save_results()
    
    print("\n✅ Analyse comparative terminée avec succès!")
    print("📁 Résultats disponibles dans le dossier 'results/'")


if __name__ == "__main__":
    main()