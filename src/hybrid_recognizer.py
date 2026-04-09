"""
Hybrid Product Recognition System
Combines ORB feature matching with OCR text detection for improved accuracy
"""

import os
from typing import Dict, List, Tuple
import numpy as np

from image_loader import ImageLoader
from surf_detector import ORBFeatureExtractor
from feature_matcher import FeatureMatcher
from advanced_segmenter import AdvancedSegmenter
from ocr_detector import OCRDetector
from keyword_loader import load_product_keywords


class HybridProductRecognizer:
    """
    High-level recognizer that combines ORB visual features with OCR text.

    The recognizer:
    - Segments the fridge image into candidate product regions.
    - Extracts ORB features for each region and matches them against the database.
    - Runs OCR on each region and scores matches using per-product keywords.
    - Merges visual and text evidence into a combined confidence score.
    - Classifies detections into HIGH / MEDIUM / LOW confidence tiers.
    """
    
    def __init__(
        self,
        database_path: str,
        n_features: int = 2000,
        ratio_threshold: float = 0.75,
        min_matches: int = 20,
        orb_weight: float = 0.6,
        ocr_weight: float = 0.4,
        language: str = "heb+eng"
    ):
        """
        Initialize hybrid recognizer
        
        Args:
            database_path: Path to product_database folder
            n_features: Maximum ORB features
            ratio_threshold: Lowe's ratio test threshold
            min_matches: Minimum ORB matches
            orb_weight: Weight for ORB confidence (0-1)
            ocr_weight: Weight for OCR confidence (0-1)
            language: Tesseract language code
        """
        self.database_path = database_path
        self.min_matches = min_matches
        self.orb_weight = orb_weight
        self.ocr_weight = ocr_weight
        
        # Initialize core components of the hybrid pipeline
        self.image_loader = ImageLoader()
        # ORB-based local feature extractor (historically called SURFDetector)
        self.feature_extractor = ORBFeatureExtractor(n_features=n_features)
        self.feature_matcher = FeatureMatcher(ratio_threshold=ratio_threshold)
        # Region proposal / segmentation
        self.segmenter = AdvancedSegmenter()
        # Text recognition on segmented regions
        self.ocr_detector = OCRDetector(language=language)
        
        # Load database
        print("\n" + "="*60)
        print("INITIALIZING HYBRID ORB + OCR SYSTEM")
        print("="*60)
        
        self.product_database = self._load_database()
        self.product_keywords = load_product_keywords(database_path)
        
        print(f"\nLoaded {len(self.product_database)} products")
        print(f"Loaded keywords for {len(self.product_keywords)} products")
        print("="*60)
    
    def _load_database(self) -> Dict:
        """
        Load product images and pre-compute ORB features for all of them.

        Returns:
            Dictionary mapping product name to a list of (view_name, keypoints, descriptors).
        """
        print("\nLoading product database...")
        product_database = self.image_loader.load_product_database(self.database_path)
        
        print("\nExtracting ORB features from database...")
        feature_database = self.feature_extractor.extract_features_from_database(product_database)
        
        return feature_database
    
    def recognize_products_in_image(
        self,
        image_path: str,
        verbose: bool = True
    ) -> Dict:
        """
        Run hybrid ORB + OCR recognition on an image
        
        Args:
            image_path: Path to fridge image
            verbose: Print detailed output (deprecated - use results_formatter instead)
            
        Returns:
            Dict with detection results, confidence levels, and visualization data
        """
        # 1) Load image
        fridge_image = self.image_loader.load_image(image_path)
        
        # 2) Segment image into candidate regions
        regions = self.segmenter.segment_products_advanced(fridge_image)
        
        # Store OCR data per region for visualization
        ocr_data = {}
        
        # Store detailed match data with keypoints for visualization
        match_data = {}
        
        # Analyze each region independently
        region_results = []
        
        # Store all match results across all regions (for showing all products)
        all_products_matches = {}  # product_name -> best match info across all regions
        
        for region_image, bbox, region_id in regions:
            if region_image.size < 1000:
                continue
            
            # ORB Analysis
            region_kp, region_desc = self.feature_extractor.detect_and_compute(region_image)
            
            if region_desc is None or len(region_kp) < 10:
                continue
            
            # Match against database - get ALL matches (min_matches=0 to see all products)
            orb_matches_all = self.feature_matcher.match_against_database(
                region_desc,
                region_kp,
                self.product_database,
                min_matches=0  # Get all products, even with 0 matches
            )
            
            # Also get matches above threshold for detection
            orb_matches = self.feature_matcher.match_against_database(
                region_desc,
                region_kp,
                self.product_database,
                min_matches=self.min_matches
            )
            
            # OCR Analysis
            ocr_text = self.ocr_detector.extract_text(region_image)
            ocr_scores = self.ocr_detector.detect_in_region(region_image, self.product_keywords)
            char_boxes = self.ocr_detector.extract_character_boxes(region_image)
            
            # Store OCR data for visualization
            ocr_data[region_id] = {
                'text': ocr_text,
                'char_boxes': char_boxes
            }
            
            # Process ALL matches to build complete product list
            for orb_match in orb_matches_all:
                product = orb_match['product_name']
                orb_conf = orb_match['total_matches'] / len(region_kp) if len(region_kp) > 0 else 0
                ocr_conf = ocr_scores.get(product, 0.0)
                combined = (self.orb_weight * orb_conf) + (self.ocr_weight * ocr_conf)
                
                # Keep best match per product across all regions
                if product not in all_products_matches or combined > all_products_matches[product]['combined']:
                    all_products_matches[product] = {
                        'region_id': region_id,
                        'product': product,
                        'orb_matches': orb_match['total_matches'],
                        'orb_conf': orb_conf,
                        'ocr_conf': ocr_conf,
                        'combined': combined,
                        'avg_matches_per_view': orb_match.get('avg_matches_per_view', 0),
                        'view_details': orb_match.get('view_details', []),
                        'num_views_matched': len(orb_match.get('view_details', []))
                    }
            
            # Combine scores for detected products only
            if orb_matches:
                for orb_match in orb_matches[:3]:  # Top 3 ORB matches
                    product = orb_match['product_name']
                    orb_conf = orb_match['total_matches'] / len(region_kp)
                    ocr_conf = ocr_scores.get(product, 0.0)
                    combined = (self.orb_weight * orb_conf) + (self.ocr_weight * ocr_conf)
                    
                    region_results.append({
                        'region_id': region_id,
                        'product': product,
                        'orb_matches': orb_match['total_matches'],
                        'orb_conf': orb_conf,
                        'ocr_conf': ocr_conf,
                        'combined': combined,
                        'avg_matches_per_view': orb_match.get('avg_matches_per_view', 0),
                        'view_details': orb_match.get('view_details', []),
                        'num_views_matched': len(orb_match.get('view_details', []))
                    })
                    
                    # Store match details for visualization
                    if region_id not in match_data:
                        match_data[region_id] = {}
                    
                    # Store keypoints and matches for this product
                    match_data[region_id][product] = {
                        'region_keypoints': region_kp,
                        'best_view': orb_match.get('best_view', 'front'),
                        'matches': orb_match.get('matches', []),
                        'num_matches': orb_match['total_matches']
                    }
        
        # Deduplicate - keep best score per product
        product_detections = {}
        for result in region_results:
            product = result['product']
            if product not in product_detections or result['combined'] > product_detections[product]['combined']:
                product_detections[product] = result
        
        # Classify by confidence
        high_confidence = []
        medium_confidence = []
        low_confidence = []
        
        if product_detections:
            orb_confs = [p['orb_conf'] for p in product_detections.values()]
            max_orb = max(orb_confs) if orb_confs else 1.0
            
            for product, details in product_detections.items():
                relative_orb = details['orb_conf'] / max_orb if max_orb > 0 else 0
                orb_strong = (relative_orb >= 0.75 and details['orb_matches'] >= 40)
                ocr_strong = details['ocr_conf'] >= 0.3
                
                # Add confidence label
                if orb_strong and ocr_strong:
                    details['confidence'] = 'HIGH'
                    high_confidence.append((product, details))
                elif orb_strong or ocr_strong:
                    details['confidence'] = 'MEDIUM'
                    medium_confidence.append((product, details))
                else:
                    details['confidence'] = 'LOW'
                    low_confidence.append((product, details))
        
        # Get database images for visualization
        raw_database = self.image_loader.load_product_database(self.database_path)
        
        # Add products from database that had no matches (0 matches)
        for product_name in raw_database.keys():
            if product_name not in all_products_matches:
                all_products_matches[product_name] = {
                    'region_id': -1,
                    'product': product_name,
                    'orb_matches': 0,
                    'orb_conf': 0.0,
                    'ocr_conf': 0.0,
                    'combined': 0.0,
                    'avg_matches_per_view': 0.0,
                    'view_details': [],
                    'num_views_matched': 0
                }
        
        # Filter detections: include products with matches >= 20 OR high OCR (>= 0.3)
        min_matches_threshold = 20
        high_ocr_threshold = 0.3
        
        detected_products = []
        # Check all confidence levels (HIGH, MEDIUM, LOW)
        for conf_list in [high_confidence, medium_confidence, low_confidence]:
            for product, details in conf_list:
                if details['orb_matches'] >= min_matches_threshold or details['ocr_conf'] >= high_ocr_threshold:
                    detected_products.append((product, details))
        
        return {
            'fridge_image': fridge_image,
            'regions': regions,
            'high_confidence': high_confidence,
            'medium_confidence': medium_confidence,
            'low_confidence': low_confidence,
            'num_regions': len(regions),
            'ocr_data': ocr_data,
            'database_images': raw_database,
            'all_detections': detected_products,  # Use filtered list based on matches >= 20 OR high OCR
            'all_products_matches': all_products_matches,  # All products with match data
            'match_data': match_data,
            'feature_database': self.product_database
        }
