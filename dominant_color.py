import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def extract_dominant_colors(image_path, num_colors=5):
    """
    Extract and display dominant colors from an image
    Parameters:
    - image_path: Path to your image
    - num_colors: Number of dominant colors to extract (default:5)
    """
    
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = image.reshape(-1, 3) / 255.0   

    
    kmeans = KMeans(n_clusters=num_colors, n_init=10)
    kmeans.fit(pixels)
    colors = kmeans.cluster_centers_
    counts = np.bincount(kmeans.labels_)

   
    sorted_idx = np.argsort(counts)[::-1]
    colors = colors[sorted_idx]
    
 
    plt.figure(figsize=(12, 6))
    plt.subplot(121)
    plt.imshow(image)
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(122)
    plt.pie(counts[sorted_idx], colors=colors, labels=[f"#{i+1}" for i in range(num_colors)])
    plt.title('Dominant Colors')
    
    plt.tight_layout()
    plt.show()
    
    return colors

 
extract_dominant_colors("your_image.jpg", num_colors=5)