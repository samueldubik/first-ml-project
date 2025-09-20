import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras

import matplotlib.pyplot as plt


def show_samples(x, y, n=10):
    """Display n samples from the dataset."""
    fig, axes = plt.subplots(1, n, figsize=(n * 2, 2))
    for i in range(n):
        axes[i].imshow(x[i], cmap='gray')
        axes[i].set_title(f"{y[i]}")
        axes[i].axis('off')
    plt.show()
    

def main():
    
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Inspect the shape of the data
    print(x_train.shape, x_train.dtype)  
    print(y_train.shape, y_train.dtype)

    # Show some sample images
    # show_samples(x_train, y_train, n=10)
    
    # Normalize the images to [0, 1] range
    x_train, x_test = x_train / 255.0, x_test / 255.0
    
    #Build the model
    model = keras.Sequential([
        keras.Input(shape=(28, 28)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    # Compile the model
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Train the model
    model.fit(x_train, y_train, epochs=5, batch_size=128)
    
    # Evaluate the model
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {accuracy:.4f}")
    
    
if __name__ == "__main__":
    main()