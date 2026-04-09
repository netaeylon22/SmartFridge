"""
ORB Feature Detector Module
Handles extraction of ORB keypoints and descriptors from images.

Note: This module was originally named with SURF terminology, but it has always used
ORB (Oriented FAST and Rotated BRIEF) under the hood. ORB is scale and rotation
invariant like SURF, but is patent-free and widely used in production CV systems.
"""

import cv2
import numpy as np


class ORBFeatureExtractor:
    """
    Feature detector wrapper (using ORB as SURF alternative)
    Extracts keypoints and descriptors from images
    
    ORB provides:
    - Scale invariance (like SURF)
    - Rotation invariance (like SURF)
    - Fast computation
    - Patent-free
    """
    
    def __init__(self, n_features=2000, scale_factor=1.2, n_levels=8):
        """
        Initialize ORB detector
        
        Args:
            n_features (int): Maximum number of features to retain (default: 2000)
            scale_factor (float): Pyramid decimation ratio (default: 1.2)
            n_levels (int): Number of pyramid levels (default: 8)
        """
        self.detector = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=20
        )
        print(f"ORB detector initialized (max features: {n_features}, levels: {n_levels})")
        print("Note: Using ORB as patent-free alternative to SURF")
    
    def detect_and_compute(self, image):
        """
        Detect keypoints and compute descriptors for an image
        
        Args:
            image (numpy.ndarray): Input image (BGR or grayscale)
            
        Returns:
            tuple: (keypoints, descriptors)
                   keypoints: list of cv2.KeyPoint objects
                   descriptors: numpy array of shape (n_keypoints, 64)
        """
        if image is None:
            print("Error: Cannot detect features on None image")
            return None, None
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        
        return keypoints, descriptors
    
    def extract_features_from_database(self, product_database):
        """
        Extract ORB features from all products in database
        
        Args:
            product_database (dict): Dictionary from ImageLoader.load_product_database()
                                    Format: {product_name: [(view_name, image), ...]}
        
        Returns:
            dict: Dictionary mapping product_name to list of (view_name, keypoints, descriptors)
                  Format: {product_name: [(view_name, kp, desc), ...]}
        """
        feature_database = {}
        
        print("\n" + "="*60)
        print("EXTRACTING ORB FEATURES FROM PRODUCT DATABASE")
        print("="*60)
        
        for product_name, product_views in product_database.items():
            print(f"\nProcessing: {product_name}")
            feature_database[product_name] = []
            
            for view_name, image in product_views:
                keypoints, descriptors = self.detect_and_compute(image)
                
                if descriptors is not None:
                    feature_database[product_name].append((view_name, keypoints, descriptors))
                    print(f"  {view_name}: {len(keypoints)} keypoints, descriptor shape: {descriptors.shape}")
                else:
                    print(f"  {view_name}: No features detected")
        
        print("\n" + "="*60)
        print(f"Feature extraction complete. Total products: {len(feature_database)}")
        print("="*60 + "\n")
        
        return feature_database
    
    def visualize_keypoints(self, image, keypoints, output_path=None):
        """
        Draw keypoints on image for visualization
        
        Args:
            image (numpy.ndarray): Input image
            keypoints (list): List of cv2.KeyPoint objects
            output_path (str, optional): Path to save visualization
            
        Returns:
            numpy.ndarray: Image with keypoints drawn
        """
        img_with_keypoints = cv2.drawKeypoints(
            image, 
            keypoints, 
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        
        if output_path:
            cv2.imwrite(output_path, img_with_keypoints)
            print(f"Keypoint visualization saved to: {output_path}")
        
        return img_with_keypoints
