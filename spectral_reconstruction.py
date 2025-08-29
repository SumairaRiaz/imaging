import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def safe_spectral_reconstruction(image_path, sample_step=10):
    """Error-proof spectral reconstruction with shape checks"""
    try:
         
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Image not found or invalid format")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        img_float = img.astype(np.float32) / 255.0   

        print(f"Image loaded: {h}x{w} pixels")

         
        wavelengths = np.linspace(400, 700, 31)
        print(f"Wavelengths: {len(wavelengths)} points from {wavelengths[0]}nm to {wavelengths[-1]}nm")

        
        basis_functions = np.array([
            0.5 * np.sin(0.02 * (wavelengths - 450)),   
            np.exp(-0.0005 * (wavelengths - 550) ** 2),   
            0.3 + 0.7 * (wavelengths - 400) / 300        
        ])
        print(f"Basis functions shape: {basis_functions.shape}")   
        
        spectral_data = np.zeros((h, w, len(wavelengths)))
        print(f"Spectral data container shape: {spectral_data.shape}")

        
        for i in range(0, h, sample_step):
            for j in range(0, w, sample_step):
                weights = img_float[i, j]   
                spectral_data[i, j] = np.dot(weights, basis_functions)
        
        print("Spectral computation completed")
 
        flat_spectra = spectral_data.reshape(-1, len(wavelengths))
        print(f"Flattened spectra shape: {flat_spectra.shape}")

        pca = PCA(n_components=3)
        rgb_reconstructed = pca.fit_transform(flat_spectra)
        rgb_reconstructed = rgb_reconstructed.reshape(h, w, 3)
        
         
        rgb_reconstructed = (rgb_reconstructed - rgb_reconstructed.min()) / \
                          (rgb_reconstructed.max() - rgb_reconstructed.min())

        
        plt.figure(figsize=(15, 6))
        
        plt.subplot(131)
        plt.imshow(img)
        plt.title('Original RGB')
        
        plt.subplot(132)
        plt.imshow(rgb_reconstructed)
        plt.title('PCA Reconstruction')
        
        plt.subplot(133)
        for i, color in enumerate(['blue', 'green', 'red']):
            plt.plot(wavelengths, basis_functions[i], color=color, label=color)
        plt.xlabel('Wavelength (nm)')
        plt.title('Spectral Basis Functions')
        plt.legend()
        
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

 
safe_spectral_reconstruction("test_image.jpg", sample_step=5)