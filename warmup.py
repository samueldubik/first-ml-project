import tensorflow as tf
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

def main():
    
    print('TensorFlow version:', tf.__version__)
    
    a = tf.constant([[1, 2], [3, 4]])
    b = tf.constant([[5, 6], [7, 8]])
    
    c = tf.matmul(a, b)
    
    print('Matrix A:\n', a.numpy())
    print('Matrix B:\n ', b.numpy())
    print('A x B:\n', c.numpy())
    
    
if __name__ == "__main__":
    main()