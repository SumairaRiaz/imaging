import cv2
import numpy as np
import matplotlib.pyplot as plt

def rgb_to_grayscale(image_path, method='average'):
    
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
  
    if method == 'average':
        gray = np.mean(img, axis=2)
    elif method == 'luminosity':
        weights = [0.299, 0.587, 0.114]   
        gray = np.dot(img[...,:3], weights)
    elif method == 'desaturation':
        gray = (np.max(img, axis=2) + np.min(img, axis=2)) / 2
    else:
        raise ValueError("Invalid method")
    
  
    plt.figure(figsize=(10, 5))
    plt.subplot(121), plt.imshow(img), plt.title('Original')
    plt.subplot(122), plt.imshow(gray, cmap='gray'), plt.title(f'Grayscale ({method})')
    plt.show()
    return gray

 
rgb_to_grayscale('your_image.jpg', method='luminosity')