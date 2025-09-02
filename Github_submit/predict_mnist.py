
"""
MNIST Prediction Script
"""

import numpy as np
import pickle
import os
import sys
from PIL import Image
import glob

class MNISTPredictor:
    
    def __init__(self, weights_file='mnist_weights.pkl'):
        """
        Initialize predictor
        
        Parameters:
        - weights_file: Path to weights file
        """
        self.weights_file = weights_file
        self.weights_loaded = False
        
        # Weights
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        
        # Quantized weights
        self.W1_quantized = None
        self.b1_quantized = None
        self.W2_quantized = None
        self.b2_quantized = None
        
        # Automatically load weights
        self.load_weights()
    
    def load_weights(self):
        """Load weights file"""
        if not os.path.exists(self.weights_file):
            print(f"Error: Weight file '{self.weights_file}' not found!")
            print("Please ensure you have trained the model and saved weights.")
            return False
        
        try:
            print(f"Loading weights from {self.weights_file}...")
            with open(self.weights_file, 'rb') as f:
                data = pickle.load(f)
            
            # Load continuous weights
            self.W1 = data['continuous_weights']['W1']
            self.b1 = data['continuous_weights']['b1']
            self.W2 = data['continuous_weights']['W2']
            self.b2 = data['continuous_weights']['b2']
            
            # Load quantized weights
            if 'quantized_weights' in data:
                self.W1_quantized = data['quantized_weights']['W1_quantized']
                self.b1_quantized = data['quantized_weights']['b1_quantized']
                self.W2_quantized = data['quantized_weights']['W2_quantized']
                self.b2_quantized = data['quantized_weights']['b2_quantized']
                print("Quantized weights loaded")
            
            network = data['network_structure']
            print(f"Network structure: {network['input_size']} -> {network['hidden_size']} -> {network['output_size']}")
            
            if 'training_history' in data and data['training_history'].get('val_acc'):
                final_acc = data['training_history']['val_acc'][-1]
                print(f"Model accuracy: {final_acc:.2%}")
            
            self.weights_loaded = True
            print("Weights loaded successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading weights: {e}")
            return False
    

    def preprocess_image(self, image_path, apply_threshold=False):
        try:
            # Greyscale + read in
            img = Image.open(image_path).convert('L')
            A = np.array(img, dtype=np.uint8)

            # Automatic inversion: treat borders as background
            border = np.concatenate([A[0,:], A[-1,:], A[:,0], A[:,-1]])
            if border.mean() > 127:     # Background too light ⇒ white paper
                A = 255 - A

            # Percentile stretching contrast (to resist exposure/shadows)
            p1, p99 = np.percentile(A, [1, 99])
            if p99 > p1:
                A = np.clip((A - p1) / (p99 - p1), 0, 1)
            else:
                A = A.astype(np.float32) / 255.0

            # Otsu threshold to get foreground (operate on 0..1)
            def otsu(u8):
                hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
                p = hist / hist.sum()
                omega = np.cumsum(p)
                mu = np.cumsum(p * np.arange(256))
                mu_t = mu[-1]
                # Avoid division by zero
                denom = omega * (1 - omega)
                denom[denom == 0] = 1e-12
                sigma2 = (mu_t * omega - mu)**2 / denom
                return int(np.argmax(sigma2))

            t = otsu((A*255).astype(np.uint8)) / 255.0
            mask = A > t

            # If foreground is too little (too light/thin), automatically widen threshold + 3x3 dilation to save thin lines
            def dilate3(m):
                # Simple 3x3 dilation (no external library)
                H, W = m.shape
                mm = np.pad(m.astype(np.uint8), 1)
                out = np.zeros_like(m, dtype=bool)
                for dy in (-1,0,1):
                    for dx in (-1,0,1):
                        out |= mm[1+dy:1+dy+H, 1+dx:1+dx+W].astype(bool)
                return out

            fg = mask.sum()
            H, W = mask.shape
            # At least 60 pixels foreground; otherwise, gradually reduce threshold to t-0.1, then dilate twice
            if fg < 60:
                t2 = max(0.05, t - 0.10)
                mask = A > t2
                if mask.sum() < 60:
                    mask = dilate3(mask)
                    mask = dilate3(mask)

            # Crop bounding box
            ys, xs = np.where(mask)
            if len(ys) == 0:
                # Completely blank, return all zeros
                self._save_debug_image(np.zeros((28,28), np.uint8), image_path)
                return np.zeros(28*28, dtype=np.float32)

            y0, y1 = ys.min(), ys.max()+1
            x0, x1 = xs.min(), xs.max()+1
            crop = A[y0:y1, x0:x1]

            # Resize: max side 20
            h, w = crop.shape
            scale = 20.0 / max(h, w)
            new_h = max(1, int(round(h * scale)))
            new_w = max(1, int(round(w * scale)))
            crop_img = Image.fromarray((crop*255).astype('uint8')).resize(
                (new_w, new_h), Image.Resampling.LANCZOS
            )

            # Paste to 28×28 canvas
            canvas = Image.new('L', (28, 28), 0)
            left = (28 - new_w) // 2
            top  = (28 - new_h) // 2
            canvas.paste(crop_img, (left, top))
            A2 = np.array(canvas, dtype=np.float32) / 255.0

            # Centroid fine-tuning to center
            yy, xx = np.mgrid[:28, :28]
            m = A2.sum()
            if m > 1e-6:
                cy = (A2 * yy).sum() / m
                cx = (A2 * xx).sum() / m
                sy = int(round(14 - cy)); sx = int(round(14 - cx))
                B = np.zeros_like(A2)
                ys0, ys1 = max(0, sy), min(28, 28 + sy)
                xs0, xs1 = max(0, sx), min(28, 28 + sx)
                yd0, yd1 = max(0, -sy), min(28, 28 - sy)
                xd0, xd1 = max(0, -sx), min(28, 28 - sx)
                B[ys0:ys1, xs0:xs1] = A2[yd0:yd1, xd0:xd1]
                A2 = B

            #  Binary thresholding: default off; can be turned on for very blurry images
            if apply_threshold:
                tt = np.clip(A2.mean() + 0.3*A2.std(), 0.15, 0.85)
                A2 = (A2 > tt).astype(np.float32)

            # Save debug image (to see if it worked)

            return A2.astype(np.float32).reshape(-1)

        except Exception as e:
            print(f"  Error processing image: {e}")
            return None


    
    def _save_debug_image(self, img_array, original_path):
        """Save preprocessed image for debugging purposes"""
        try:
            # Create debug folder if it doesn't exist
            debug_folder = "debug_preprocessed"
            if not os.path.exists(debug_folder):
                os.makedirs(debug_folder)
            
            # Get original filename without extension
            base_name = os.path.splitext(os.path.basename(original_path))[0]
            
            # Save as 28x28 grayscale image
            debug_img = Image.fromarray(img_array.astype(np.uint8), mode='L')
            debug_path = os.path.join(debug_folder, f"{base_name}_preprocessed.png")
            debug_img.save(debug_path)
            
            # Also save a larger version (112x112) for better visibility
            debug_img_large = debug_img.resize((112, 112), Image.Resampling.NEAREST)
            debug_path_large = os.path.join(debug_folder, f"{base_name}_preprocessed_large.png")
            debug_img_large.save(debug_path_large)
            

            
        except Exception as e:
            pass
    

    
    def forward(self, X, use_quantized=False):
        """Forward propagation calculation"""
        if not self.weights_loaded:
            print("Error: Weights not loaded!")
            return None
        
        # Ensure input is 2D
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        # Select weights
        if use_quantized and self.W1_quantized is not None:
            W1, b1 = self.W1_quantized, self.b1_quantized
            W2, b2 = self.W2_quantized, self.b2_quantized
        else:
            W1, b1 = self.W1, self.b1
            W2, b2 = self.W2, self.b2
        
        # First layer
        z1 = np.dot(X, W1) + b1
        a1 = np.maximum(0, z1)  # ReLU
        
        # Second layer
        z2 = np.dot(a1, W2) + b2
        
        # Softmax
        exp_z2 = np.exp(z2 - np.max(z2))
        probabilities = exp_z2 / np.sum(exp_z2)
        
        return probabilities.squeeze()
    
    # Turnning on the quantized weights
    def predict_single_image(self, image_path, use_quantized=True, show_details=True, apply_threshold=True):
        # Preprocess
        img_vector = self.preprocess_image(image_path, apply_threshold)
        if img_vector is None:
            return None, None
        
        # Predict
        probabilities = self.forward(img_vector, use_quantized)
        if probabilities is None:
            return None, None
        
        # Get result
        prediction = np.argmax(probabilities)
        confidence = probabilities[prediction]
        
        if show_details:
            print(f"  Prediction: {prediction}")
            print(f"  Probabilities: {confidence:.2%}")
        
        return prediction, confidence
    
    # Turnning on the quantized weights
    def predict_folder(self, folder_path, use_quantized=True, apply_threshold=True):
        """Predict all images in the folder"""
        
        # Use the new get_image_files function
        image_files = get_image_files(folder_path)
        
        if not image_files:
            print(f"No images found in {folder_path}")
            print("Supported formats: PNG, JPG, JPEG, BMP, GIF, TIFF, WEBP")
            return []
        
        results = []
        
        for i, img_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] {os.path.basename(img_path)}")
            
            # Predict with threshold option
            pred, conf = self.predict_single_image(
                img_path, 
                use_quantized, 
                show_details=True,
                apply_threshold=apply_threshold
            )
            
            if pred is not None:
                # Save result
                result = {
                    'file': os.path.basename(img_path),
                    'path': img_path,
                    'prediction': int(pred),
                    'confidence': float(conf)
                }
                results.append(result)
        
        return results


def main():    
    # Foler name here
    FOLDER_NAME = "predict_digits"
    
    # Create predictor
    predictor = MNISTPredictor()
    
    # Weights should already be loaded since we checked file existence
    if not predictor.weights_loaded:
        print("\nError: Failed to load weights from 'mnist_weights.pkl'")
        print("The file exists but may be corrupted or in wrong format.")
        return
    
    print("\n" + "="*60)
    print("MNIST Digit Recognition")
    print("="*60)
    
    # Handle folder path
    folder_path = FOLDER_NAME
    
    # Create folder if it doesn't exist
    if not os.path.exists(folder_path):
        try:
            os.makedirs(folder_path)
            print(f"Created folder: {folder_path}")
            print("\n" + "="*50)
            print("FOLDER CREATED SUCCESSFULLY!")
            print("="*50)
            print(f"Please put your digit images in: {folder_path}")
            print("Supported formats: PNG, JPG, JPEG, BMP, GIF, TIFF, WEBP")
            print("Any number of images (1 or more) is supported")
            print("\nAfter adding images, run this script again.")
            print("="*50)
            return
        except Exception as e:
            print(f"Error creating folder: {e}")
            return
    
    # Check if folder is empty
    image_files = get_image_files(folder_path)
    if not image_files:
        print(f"\nNo images found in: {folder_path}")
        print("\nSupported formats: PNG, JPG, JPEG, BMP, GIF, TIFF, WEBP")
        print("Please add some digit images to the folder and run this script again.")
        return
    
    # Enable thresholding by default
    apply_threshold = True
    
    # Predict all images in folder
    results = predictor.predict_folder(folder_path, use_quantized=True, apply_threshold=apply_threshold)
    
    print("\nDone!")


def get_image_files(folder_path):
    """Get all image files from folder with extended format support"""
    # Extended supported formats
    formats = ['png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff', 'webp', 'tif']
    
    image_files = []
    for fmt in formats:
        # Use case-insensitive pattern matching to avoid duplicates
        pattern = os.path.join(folder_path, f'*.{fmt}')
        files = glob.glob(pattern, recursive=False)
        image_files.extend(files)
    
    # Remove duplicates and sort
    image_files = list(set(image_files))
    image_files.sort()
    
    return image_files





if __name__ == "__main__":
    # Check if weights file exists
    if not os.path.exists('mnist_weights.pkl'):
        print("MNIST Digit Predictor")
        print("\nError: 'mnist_weights.pkl' file not found!")
        print("Please ensure you have trained the model and saved weights.")
        print("Run the training script to generate 'mnist_weights.pkl'")
        print("\nSupported image formats: PNG, JPG, JPEG, BMP, GIF, TIFF, WEBP")
        print("Any number of images (1 or more) is supported")
    else:
        # Weights file exists, run the predictor
        main()