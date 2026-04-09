"""
Visualization Manager Module
Creates all visualization images for detection results
"""

import cv2
import numpy as np
import os
from typing import List, Dict, Tuple


class VisualizationManager:
    """
    Manages creation of all visualization images
    """
    
    @staticmethod
    def create_full_segmentation(
        image: np.ndarray,
        regions: List[Tuple],
        save_path: str
    ) -> bool:
        """
        Create visualization showing ALL segmented regions
        
        Args:
            image: Original fridge image (BGR)
            regions: List of (region_image, bbox, region_id) tuples
            save_path: Path to save visualization
            
        Returns:
            True if successful
        """
        try:
            vis_image = image.copy()
            
            # Define colors for different regions
            colors = [
                (255, 0, 0),    # Blue
                (0, 255, 0),    # Green
                (0, 0, 255),    # Red
                (255, 255, 0),  # Cyan
                (255, 0, 255),  # Magenta
                (0, 255, 255),  # Yellow
                (128, 0, 128),  # Purple
                (255, 128, 0),  # Orange
            ]
            
            for region_image, bbox, region_id in regions:
                x, y, w, h = bbox
                
                # Choose color based on region_id
                color = colors[region_id % len(colors)]
                
                # Draw rectangle
                cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)
                
                # Add region ID label
                label = f"Region {region_id}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Background for label
                cv2.rectangle(
                    vis_image,
                    (x, y - label_size[1] - 5),
                    (x + label_size[0], y),
                    color,
                    -1
                )
                
                # Label text
                cv2.putText(
                    vis_image,
                    label,
                    (x, y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
            
            cv2.imwrite(save_path, vis_image)
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to create segmentation visualization: {e}")
            return False
    
    @staticmethod
    def create_detected_overlay(
        image: np.ndarray,
        detections: List[Dict],
        regions: List[Tuple],
        save_path: str
    ) -> bool:
        """
        Create visualization showing ONLY detected products
        
        Args:
            image: Original fridge image (BGR)
            detections: List of detection dictionaries
            regions: List of (region_image, bbox, region_id) tuples
            save_path: Path to save visualization
            
        Returns:
            True if successful
        """
        try:
            vis_image = image.copy()
            
            # Create region_id to bbox mapping
            region_map = {region_id: bbox for _, bbox, region_id in regions}
            
            # Green for detected products
            color = (0, 255, 0)
            
            for det in detections:
                region_id = det['region_id']
                product_name = det['product']
                confidence = det['confidence']
                
                if region_id not in region_map:
                    continue
                
                x, y, w, h = region_map[region_id]
                
                # Draw thick green rectangle
                cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 3)
                
                # Create label with product name and confidence
                label = f"{product_name} ({confidence})"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Background for label
                cv2.rectangle(
                    vis_image,
                    (x, y - label_size[1] - 10),
                    (x + label_size[0] + 10, y),
                    color,
                    -1
                )
                
                # Label text
                cv2.putText(
                    vis_image,
                    label,
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    2
                )
            
            cv2.imwrite(save_path, vis_image)
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to create detected overlay: {e}")
            return False
    
    @staticmethod
    def create_ocr_composite(
        image: np.ndarray,
        detections: List[Dict],
        regions: List[Tuple],
        ocr_data: Dict[int, Dict],
        save_path: str
    ) -> bool:
        """
        Create OCR visualization with green segment borders and red character boxes
        
        Args:
            image: Original fridge image (BGR)
            detections: List of detection dictionaries
            regions: List of (region_image, bbox, region_id) tuples
            ocr_data: Dict mapping region_id to OCR results (text, char_boxes)
            save_path: Path to save visualization
            
        Returns:
            True if successful
        """
        try:
            # Create region_id to region_image and bbox mapping
            region_map = {}
            for region_image, bbox, region_id in regions:
                region_map[region_id] = (region_image, bbox)
            
            # Get detected region IDs
            detected_region_ids = [det['region_id'] for det in detections]
            
            if not detected_region_ids:
                # No detections, create blank image with message
                vis_image = np.ones((400, 800, 3), dtype=np.uint8) * 255
                cv2.putText(
                    vis_image,
                    "No products detected for OCR visualization",
                    (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 0),
                    2
                )
                cv2.imwrite(save_path, vis_image)
                return True
            
            # Create composite image with detected regions
            max_width = 0
            total_height = 0
            region_images_with_ocr = []
            
            for region_id in detected_region_ids:
                if region_id not in region_map:
                    continue
                
                region_image, _ = region_map[region_id]
                region_vis = region_image.copy()
                
                # Draw green border around segment
                h, w = region_vis.shape[:2]
                cv2.rectangle(region_vis, (0, 0), (w-1, h-1), (0, 255, 0), 3)
                
                # Add region label
                label = f"Region {region_id}"
                cv2.rectangle(region_vis, (0, 0), (120, 30), (0, 255, 0), -1)
                cv2.putText(region_vis, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Draw character boxes if OCR data available
                if region_id in ocr_data and 'char_boxes' in ocr_data[region_id]:
                    char_boxes = ocr_data[region_id]['char_boxes']
                    for box in char_boxes:
                        x1, y1, x2, y2 = box
                        cv2.rectangle(region_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                region_images_with_ocr.append(region_vis)
                max_width = max(max_width, w)
                total_height += h + 10  # 10px spacing
            
            # Create final composite
            if region_images_with_ocr:
                composite = np.ones((total_height, max_width, 3), dtype=np.uint8) * 255
                
                y_offset = 0
                for region_vis in region_images_with_ocr:
                    h, w = region_vis.shape[:2]
                    composite[y_offset:y_offset+h, 0:w] = region_vis
                    y_offset += h + 10
                
                cv2.imwrite(save_path, composite)
            else:
                # Fallback: use full image with green boxes
                vis_image = image.copy()
                for region_id in detected_region_ids:
                    if region_id in region_map:
                        _, (x, y, w, h) = region_map[region_id]
                        cv2.rectangle(vis_image, (x, y), (x+w, y+h), (0, 255, 0), 3)
                cv2.imwrite(save_path, vis_image)
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to create OCR composite: {e}")
            return False
    
    @staticmethod
    def create_orb_matches_grid(
        fridge_image: np.ndarray,
        detections: List[Dict],
        regions: List[Tuple],
        database_images: Dict[str, List],
        match_data: Dict,
        feature_database: Dict,
        save_path: str
    ) -> bool:
        """
        Create grid of ORB feature matches with keypoints and connecting lines
        
        Args:
            fridge_image: Original fridge image
            detections: List of detection dictionaries
            regions: List of (region_image, bbox, region_id) tuples
            database_images: Dict mapping product names to list of reference images
            match_data: Dict with detailed match info including keypoints
            feature_database: Feature database with keypoints for database images
            save_path: Path to save visualization
            
        Returns:
            True if successful
        """
        try:
            if not detections:
                # No detections
                vis_image = np.ones((400, 800, 3), dtype=np.uint8) * 255
                cv2.putText(
                    vis_image,
                    "No products detected for ORB visualization",
                    (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 0),
                    2
                )
                cv2.imwrite(save_path, vis_image)
                return True
            
            # Create region_id to region_image mapping
            region_map = {}
            for region_image, bbox, region_id in regions:
                region_map[region_id] = region_image
            
            # Create match visualizations for each detection
            match_images = []
            
            for det in detections:
                region_id = det['region_id']
                product_name = det['product']
                
                if region_id not in region_map:
                    continue
                
                region_img = region_map[region_id]
                
                # Get database image for this product
                if product_name not in database_images or len(database_images[product_name]) == 0:
                    continue
                
                # Database images are stored as (view_name, image) tuples
                db_img = database_images[product_name][0][1]  # [0] = first view, [1] = image from tuple
                
                # Check if we have detailed match data with keypoints
                if (region_id in match_data and 
                    product_name in match_data[region_id] and
                    product_name in feature_database):
                    
                    # Get keypoints and matches
                    match_info = match_data[region_id][product_name]
                    region_kp = match_info['region_keypoints']
                    
                    # Get database keypoints from feature database
                    product_features = feature_database[product_name]
                    if len(product_features) > 0:
                        # Get keypoints from first view
                        # Feature database stores tuples: (view_name, keypoints, descriptors)
                        db_kp = product_features[0][1]  # Index 1 is keypoints
                        
                        # Get matches if available
                        matches = match_info.get('matches', [])
                        
                        if len(matches) > 0 and len(db_kp) > 0:
                            # Use cv2.drawMatches to create proper visualization
                            match_img = cv2.drawMatches(
                                region_img, region_kp,
                                db_img, db_kp,
                                matches[:50],  # Limit to top 50 matches for clarity
                                None,
                                matchColor=(0, 255, 0),  # Green lines
                                singlePointColor=(255, 0, 0),  # Blue keypoints
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                            )
                            
                            # Add labels
                            label_height = 40
                            labeled_img = np.ones((match_img.shape[0] + label_height, match_img.shape[1], 3), dtype=np.uint8) * 255
                            labeled_img[label_height:, :] = match_img
                            
                            # Add text labels
                            cv2.putText(labeled_img, f"Product: {product_name}", (10, 25), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                            cv2.putText(labeled_img, f"Matches: {det['orb_matches']}", 
                                      (match_img.shape[1] - 200, 25),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                            
                            match_images.append(labeled_img)
                            continue
                
                # Fallback: simple side-by-side if no match data
                target_height = 300
                region_resized = resize_keep_aspect(region_img, target_height)
                db_resized = resize_keep_aspect(db_img, target_height)
                
                # Create side-by-side image
                h = target_height
                w = region_resized.shape[1] + db_resized.shape[1] + 20
                side_by_side = np.ones((h + 60, w, 3), dtype=np.uint8) * 255
                
                # Place images
                side_by_side[30:30+region_resized.shape[0], 0:region_resized.shape[1]] = region_resized
                side_by_side[30:30+db_resized.shape[0], region_resized.shape[1]+20:] = db_resized
                
                # Add labels
                cv2.putText(side_by_side, "Fridge", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(side_by_side, f"Database: {product_name}", (region_resized.shape[1]+30, 20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(side_by_side, f"Matches: {det['orb_matches']}", (10, h+50), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Draw connecting line
                cv2.line(
                    side_by_side,
                    (region_resized.shape[1], h//2),
                    (region_resized.shape[1]+20, h//2),
                    (0, 255, 0),
                    2
                )
                
                match_images.append(side_by_side)
            
            # Stack all match images vertically
            if match_images:
                final_height = sum(img.shape[0] for img in match_images) + (len(match_images) - 1) * 10
                final_width = max(img.shape[1] for img in match_images)
                final_image = np.ones((final_height, final_width, 3), dtype=np.uint8) * 255
                
                y_offset = 0
                for match_img in match_images:
                    h, w = match_img.shape[:2]
                    final_image[y_offset:y_offset+h, 0:w] = match_img
                    y_offset += h + 10
                
                cv2.imwrite(save_path, final_image)
            else:
                # Fallback
                vis_image = np.ones((400, 800, 3), dtype=np.uint8) * 255
                cv2.putText(vis_image, "No ORB matches to visualize", (150, 200), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
                cv2.imwrite(save_path, vis_image)
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to create ORB matches visualization: {e}")
            import traceback
            traceback.print_exc()
            return False


def resize_keep_aspect(image: np.ndarray, target_height: int) -> np.ndarray:
    """
    Resize image to target height while keeping aspect ratio
    
    Args:
        image: Input image
        target_height: Desired height
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    aspect_ratio = w / h
    target_width = int(target_height * aspect_ratio)
    return cv2.resize(image, (target_width, target_height))


def create_output_folder(base_path: str, run_id: str, image_name: str) -> str:
    """
    Create organized output folder structure
    
    Args:
        base_path: Base output directory
        run_id: Run timestamp ID
        image_name: Name of test image (without extension)
        
    Returns:
        Path to image-specific folder
    """
    run_folder = os.path.join(base_path, f"run_{run_id}")
    image_folder = os.path.join(run_folder, image_name)
    
    os.makedirs(image_folder, exist_ok=True)
    
    return image_folder


def create_full_image_matches(
    fridge_image: np.ndarray,
    detections: List[Dict],
    regions: List[Tuple],
    database_images: Dict[str, List],
    match_data: Dict,
    feature_database: Dict,
    output_folder: str
) -> bool:
    """
    Create individual match visualizations showing FULL fridge image with lines
    to database product. Creates one file per detected product.
    
    Args:
        fridge_image: Full fridge image
        detections: List of detection dictionaries
        regions: List of (region_image, bbox, region_id) tuples
        database_images: Dict mapping product names to list of reference images
        match_data: Dict with detailed match info including keypoints
        feature_database: Feature database with keypoints for database images
        output_folder: Folder to save visualization files
        
    Returns:
        True if successful
    """
    try:
        if not detections:
            return True
        
        # Create region_id to bbox mapping
        region_bbox_map = {}
        for _, bbox, region_id in regions:
            region_bbox_map[region_id] = bbox
        
        # Create one visualization per detected product
        for idx, det in enumerate(detections, 1):
            region_id = det['region_id']
            product_name = det['product']
            
            if region_id not in region_bbox_map:
                continue
            
            # Get database image for this product
            if product_name not in database_images or len(database_images[product_name]) == 0:
                continue
            
            # Database images are stored as (view_name, image) tuples
            db_img = database_images[product_name][0][1]  # [0] = first view, [1] = image from tuple
            
            # Get bounding box of detected region in full image
            x, y, w, h = region_bbox_map[region_id]
            
            # Check if we have detailed match data with keypoints
            if (region_id in match_data and 
                product_name in match_data[region_id] and
                product_name in feature_database):
                
                match_info = match_data[region_id][product_name]
                region_kp = match_info['region_keypoints']
                matches = match_info.get('matches', [])
                
                # Get database keypoints
                product_features = feature_database[product_name]
                if len(product_features) > 0 and len(matches) > 0:
                    # Feature database stores tuples: (view_name, keypoints, descriptors)
                    db_kp = product_features[0][1]  # Index 1 is keypoints
                    
                    # Adjust region keypoints to full image coordinates
                    adjusted_kp = []
                    for kp in region_kp:
                        adjusted = cv2.KeyPoint(
                            x=kp.pt[0] + x,  # Add region offset
                            y=kp.pt[1] + y,
                            size=kp.size,
                            angle=kp.angle,
                            response=kp.response,
                            octave=kp.octave,
                            class_id=kp.class_id
                        )
                        adjusted_kp.append(adjusted)
                    
                    # Use cv2.drawMatches with full fridge image
                    match_img = cv2.drawMatches(
                        fridge_image, adjusted_kp,
                        db_img, db_kp,
                        matches[:30],  # Limit to 30 matches for clarity
                        None,
                        matchColor=(0, 255, 0),  # Green lines
                        singlePointColor=(255, 0, 0),  # Blue keypoints
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                    )
                    
                    # Add title
                    title_height = 50
                    final_img = np.ones((match_img.shape[0] + title_height, match_img.shape[1], 3), dtype=np.uint8) * 255
                    final_img[title_height:, :] = match_img
                    
                    # Add text
                    cv2.putText(
                        final_img,
                        f"Match {idx}: {product_name} ({det['orb_matches']} matches)",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 0, 0),
                        2
                    )
                    
                    # Save
                    save_path = os.path.join(output_folder, f"5_match_{idx}_{product_name}.jpg")
                    cv2.imwrite(save_path, final_img)
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Failed to create full image matches: {e}")
        import traceback
        traceback.print_exc()
        return False
