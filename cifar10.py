import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

def show_samples(x, y, n=10):
    """Display n samples from the dataset"""
    fig, axes = plt.subplots(n // 5, 5, figsize=(n * 2, 2))
    axes = axes.flatten()
    
    for i in range(n):
        axes[i].imshow(x[i], cmap='gray')
        axes[i].set_title(f"{y[i]}")
        axes[i].axis('off')
    plt.show()
    

def main():
    # Load CIFAR-10 dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    
    # Show samples
    # show_samples(x_train, y_train, 15)
    
    # Inspect the shape of the data
    print(x_train.shape, x_train.dtype)  
    print(y_train.shape, y_train.dtype)   
    
    # Figuring out the scale
    print('minValue: ', x_train.min())
    print('maxValue: ', x_train.max())
    
    # Normalization of values
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    # Checking the scale again
    print('minValue: ', x_train.min())
    print('maxValue: ', x_train.max())
    
    # Augmented data to prevent overfit
    data_augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
    ])
    
    # Model definition
    model = keras.Sequential([
        # Input layer
        keras.Input(shape=(32, 32, 3)),
        
        # Insert augmented data
        data_augment,
        
        # First filter and pooling
        keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        keras.layers.MaxPooling2D((2, 2)),
        
        # Second filter and pooling
        keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),                  
        keras.layers.MaxPooling2D((2, 2)),
        
        # Third filter
        keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),  
        
        # Flattening
        keras.layers.Flatten(),
        
        # Dense
        keras.layers.Dense(128, activation="relu"),
        
        # Dropout
        keras.layers.Dropout(0.5),
        
        # Output layer
        keras.layers.Dense(10, activation="softmax"),
        ])

    # Model summarization
    # model.summary()
    
    # Model compilation
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Early stop to prevent overfit
    callback = keras.callbacks.EarlyStopping(
        patience=3, restore_best_weights=True, monitor="val_accuracy"
    )
    
    # Training
    start = time.time()
    model.fit(x_train, y_train, epochs=10, batch_size=128, validation_split=0.1, callbacks=[callback], verbose=2)
    
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {accuracy:.4f}")

    end = time.time()
    print(f"Training time: {end - start:.2f} seconds")
    
if __name__ == '__main__':
    main()