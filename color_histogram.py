import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def analyze_color_histogram(image_path, sample_step=5):
    """Analyze RGB color distribution with 2D histograms and 3D scatter plot"""
    try:
      
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Invalid image file")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(img)
        
         
        plt.figure(figsize=(15, 5))
        colors = ['red', 'green', 'blue']
        
        for i, (channel, color) in enumerate(zip([r, g, b], colors)):
            plt.subplot(1, 3, i+1)
            plt.hist(channel.ravel(), bins=256, color=color, alpha=0.7)
            plt.title(f'{color.title()} Channel')
            plt.xlim([0, 256])
        
        plt.suptitle('RGB Channel Histograms', y=1.05)
        plt.tight_layout()
        plt.show()
        
       
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
       
        sampled_pixels = img[::sample_step, ::sample_step]
        r_sampled = r[::sample_step, ::sample_step].flatten()
        g_sampled = g[::sample_step, ::sample_step].flatten()
        b_sampled = b[::sample_step, ::sample_step].flatten()
        
        
        norm_pixels = sampled_pixels.reshape(-1, 3) / 255.0
        
        ax.scatter(r_sampled, g_sampled, b_sampled, 
                  c=norm_pixels, 
                  marker='.', 
                  alpha=0.3,
                  depthshade=False)
        
        ax.set_xlabel('Red (0-255)')
        ax.set_ylabel('Green (0-255)')
        ax.set_zlabel('Blue (0-255)')
        ax.set_title('3D Color Space Distribution', pad=20)
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error: {e}")

 
analyze_color_histogram("test_image.jpg", sample_step=5)