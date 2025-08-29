import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure

def advanced_color_transfer(source_path, target_path, method='lab', output_path=None):
    """
    Enhanced color transfer with multiple methods and automatic error handling
    
    Parameters:
    - source_path: Reference image path
    - target_path: Target image path
    - method: 'lab' (default), 'rgb', 'luminance', or 'hist_match'
    - output_path: Optional path to save result
    """
    try:
         
        print("Loading images...")
        source = cv2.imread(source_path)
        target = cv2.imread(target_path)
        
        if source is None or target is None:
            raise ValueError("Image loading failed - check file paths")
        
         
        if source.shape != target.shape:
            print("Resizing target to match source dimensions...")
            target = cv2.resize(target, (source.shape[1], source.shape[0]))
        
      
        source = source.astype(np.float32) / 255.0
        target = target.astype(np.float32) / 255.0

        
        def lab_transfer(src, tgt):
            """LAB color space transfer (perceptually uniform)"""
            src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
            tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB)
            
          
            src_mean, src_std = np.mean(src_lab, axis=(0,1)), np.std(src_lab, axis=(0,1))
            tgt_mean, tgt_std = np.mean(tgt_lab, axis=(0,1)), np.std(tgt_lab, axis=(0,1))
            
            
            result_lab = tgt_lab - tgt_mean
            result_lab = result_lab * (src_std / (tgt_std + 1e-6))
            result_lab = result_lab + src_mean
            
           
            result_lab = np.clip(result_lab, 0, 100)
            result_bgr = cv2.cvtColor(result_lab.astype(np.float32), cv2.COLOR_LAB2BGR)
            return np.clip(result_bgr, 0, 1)

        def rgb_transfer(src, tgt):
            """Direct RGB space transfer"""
            src_mean, src_std = np.mean(src, axis=(0,1)), np.std(src, axis=(0,1))
            tgt_mean, tgt_std = np.mean(tgt, axis=(0,1)), np.std(tgt, axis=(0,1))
            
            result = tgt - tgt_mean
            result = result * (src_std / (tgt_std + 1e-6))
            result = result + src_mean
            return np.clip(result, 0, 1)

        def luminance_transfer(src, tgt):
            """Luminance-only transfer (preserves chroma)"""
            src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
            tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB)
            
             
            src_L = src_lab[:,:,0]
            tgt_L = tgt_lab[:,:,0]
            
            src_mean, src_std = np.mean(src_L), np.std(src_L)
            tgt_mean, tgt_std = np.mean(tgt_L), np.std(tgt_L)
            
            result_L = tgt_L - tgt_mean
            result_L = result_L * (src_std / (tgt_std + 1e-6))
            result_L = result_L + src_mean
            
             
            result_lab = tgt_lab.copy()
            result_lab[:,:,0] = np.clip(result_L, 0, 100)
            return cv2.cvtColor(result_lab.astype(np.float32), cv2.COLOR_LAB2BGR)

        def histogram_match(src, tgt):
            """Histogram matching in LAB space"""
            src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
            tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB)
            
            matched = np.zeros_like(tgt_lab)
            for channel in range(3):
                matched[:,:,channel] = exposure.match_histograms(
                    tgt_lab[:,:,channel],
                    src_lab[:,:,channel]
                )
            return cv2.cvtColor(matched.astype(np.float32), cv2.COLOR_LAB2BGR)

         
        print(f"Applying {method} color transfer...")
        method = method.lower()
        if method == 'lab':
            result = lab_transfer(source, target)
        elif method == 'rgb':
            result = rgb_transfer(source, target)
        elif method == 'luminance':
            result = luminance_transfer(source, target)
        elif method == 'hist_match':
            result = histogram_match(source, target)
        else:
            raise ValueError("Invalid method - choose: lab, rgb, luminance, hist_match")

        
        result = (result * 255).astype(np.uint8)
        source_display = (source * 255).astype(np.uint8)
        target_display = (target * 255).astype(np.uint8)
        
        
        source_rgb = cv2.cvtColor(source_display, cv2.COLOR_BGR2RGB)
        target_rgb = cv2.cvtColor(target_display, cv2.COLOR_BGR2RGB)
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        
        plt.figure(figsize=(15, 5))
        plt.subplot(131), plt.imshow(source_rgb), plt.title('Source')
        plt.subplot(132), plt.imshow(target_rgb), plt.title('Target')
        plt.subplot(133), plt.imshow(result_rgb), plt.title(f'Result ({method})')
        plt.tight_layout()
         
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR))
            print(f"Result saved to {output_path}")
        
        plt.show()
        return result

    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

 
advanced_color_transfer(
    source_path='colorful_reference.jpg',
    target_path='target_image.jpg',
    method='lab',   
    output_path='result.jpg'
)