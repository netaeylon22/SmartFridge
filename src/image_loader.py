"""
Image Loader Module
Handles loading and converting HEIC images to formats usable by OpenCV
"""

import os
import numpy as np
from PIL import Image
try:
    import pillow_heif
    PILLOW_HEIF_AVAILABLE = True
except ImportError:
    PILLOW_HEIF_AVAILABLE = False

try:
    import pyheif
    PYHEIF_AVAILABLE = True
except ImportError:
    PYHEIF_AVAILABLE = False


class ImageLoader:
    """
    Utility class for loading images from disk for the recognition pipeline.

    Features:
    - Transparent support for common formats (JPG, PNG, etc.).
    - Optional support for HEIC/HEIF via `pillow-heif` or `pyheif` when installed.
    - Convenience helpers to load whole folders and the product database tree.
    """
    
    def __init__(self):
        # Try to register HEIF opener with PIL if available
        if PILLOW_HEIF_AVAILABLE:
            try:
                pillow_heif.register_heif_opener()
                print("Using pillow-heif for HEIC support")
            except:
                pass
        
        if PYHEIF_AVAILABLE:
            print("pyheif available as fallback for HEIC support")
    
    def load_image(self, image_path):
        """
        Load an image from file path and convert to numpy array (BGR format for OpenCV)
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Image in BGR format (OpenCV standard)
            None: If image cannot be loaded
        """
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            return None
        
        # Check if it's a HEIC file
        file_ext = os.path.splitext(image_path)[1].lower()
        is_heic = file_ext in ['.heic', '.heif']
        
        try:
            # Try loading with PIL first (works for most formats including HEIC with pillow-heif)
            try:
                pil_image = Image.open(image_path)
                
                # Convert to RGB if needed
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                
                # Convert PIL image to numpy array
                image_rgb = np.array(pil_image)
                
                # Convert RGB to BGR (OpenCV format)
                image_bgr = image_rgb[:, :, ::-1].copy()
                
                return image_bgr
            
            except Exception as pil_error:
                # If PIL fails and it's a HEIC file, try pyheif
                if is_heic and PYHEIF_AVAILABLE:
                    heif_file = pyheif.read(image_path)
                    
                    # Convert to PIL Image
                    pil_image = Image.frombytes(
                        heif_file.mode,
                        heif_file.size,
                        heif_file.data,
                        "raw",
                        heif_file.mode,
                        heif_file.stride,
                    )
                    
                    # Convert to RGB if needed
                    if pil_image.mode != 'RGB':
                        pil_image = pil_image.convert('RGB')
                    
                    # Convert PIL image to numpy array
                    image_rgb = np.array(pil_image)
                    
                    # Convert RGB to BGR (OpenCV format)
                    image_bgr = image_rgb[:, :, ::-1].copy()
                    
                    return image_bgr
                else:
                    raise pil_error
            
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
            return None
    
    def load_images_from_folder(self, folder_path):
        """
        Load all images from a folder
        
        Args:
            folder_path (str): Path to folder containing images
            
        Returns:
            dict: Dictionary mapping filename to image array
        """
        images = {}
        
        if not os.path.exists(folder_path):
            print(f"Error: Folder not found at {folder_path}")
            return images
        
        # Supported image extensions
        valid_extensions = {'.heic', '.HEIC', '.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG'}
        
        for filename in os.listdir(folder_path):
            file_ext = os.path.splitext(filename)[1]
            
            if file_ext in valid_extensions:
                file_path = os.path.join(folder_path, filename)
                image = self.load_image(file_path)
                
                if image is not None:
                    images[filename] = image
                    print(f"Loaded: {filename} - Shape: {image.shape}")
        
        return images
    
    def load_product_database(self, database_path):
        """
        Load all product images from database folder structure
        
        Args:
            database_path (str): Path to product_database folder
            
        Returns:
            dict: Dictionary mapping product_name to list of (view_name, image) tuples
                  Example: {'milk_tnuva': [('front', img1), ('side', img2)], ...}
        """
        product_database = {}
        
        if not os.path.exists(database_path):
            print(f"Error: Database folder not found at {database_path}")
            return product_database
        
        # Iterate through product folders
        for product_name in os.listdir(database_path):
            product_folder = os.path.join(database_path, product_name)
            
            # Skip if not a directory
            if not os.path.isdir(product_folder):
                continue
            
            print(f"\nLoading product: {product_name}")
            product_images = []
            
            # Load all images for this product
            images = self.load_images_from_folder(product_folder)
            
            for filename, image in images.items():
                # Extract view name (e.g., 'front' from 'front.heic')
                view_name = os.path.splitext(filename)[0]
                product_images.append((view_name, image))
            
            if product_images:
                product_database[product_name] = product_images
                print(f"  → Loaded {len(product_images)} views for {product_name}")
        
        return product_database
