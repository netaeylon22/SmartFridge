"""
Advanced Segmentation Module
Uses multiple techniques to better detect individual products
"""

import cv2
import numpy as np


class AdvancedSegmenter:
    """
    Proposes product regions using multiple complementary segmentation methods.

    Currently uses:
    - K-means color clustering to separate major color regions.
    - Watershed segmentation on distance transforms.
    - Non-maximum suppression on overlapping boxes to keep the best regions.
    """
    
    def __init__(self, min_region_area_ratio=0.005, max_region_area_ratio=0.3):
        self.min_region_area_ratio = min_region_area_ratio
        self.max_region_area_ratio = max_region_area_ratio
    
    def segment_products_advanced(self, image):
        """
        Advanced segmentation using multiple techniques
        
        Args:
            image (numpy.ndarray): Input image (BGR)
            
        Returns:
            list: List of (region_image, bounding_box, region_id) tuples
        """
        h, w = image.shape[:2]
        image_area = h * w
        min_area = int(image_area * self.min_region_area_ratio)
        max_area = int(image_area * self.max_region_area_ratio)
        
        # Method 1: Color-based segmentation
        regions_color = self._segment_by_color_clustering(image, min_area, max_area)
        
        # Method 2: Watershed segmentation
        regions_watershed = self._segment_by_watershed(image, min_area, max_area)
        
        # Combine results
        all_regions = regions_color + regions_watershed
        
        # Remove duplicates and overlaps
        filtered_regions = self._remove_overlapping_regions(all_regions)
        
        return filtered_regions
    
    def _segment_by_color_clustering(self, image, min_area, max_area):
        """
        Segment using K-means color clustering
        """
        # Reshape image to list of pixels
        pixels = image.reshape((-1, 3)).astype(np.float32)
        
        # K-means clustering (k=8 clusters)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        k = 8
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        
        # Reshape labels back to image shape
        labels = labels.reshape(image.shape[:2])
        
        regions = []
        
        # For each cluster, find contours
        for cluster_id in range(k):
            # Create mask for this cluster
            mask = (labels == cluster_id).astype(np.uint8) * 255
            
            # Morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Find contours in this cluster
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if min_area < area < max_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Filter by aspect ratio
                    aspect_ratio = float(w) / h if h > 0 else 0
                    if 0.1 < aspect_ratio < 10.0:
                        # Add padding
                        padding = 5
                        x1 = max(0, x - padding)
                        y1 = max(0, y - padding)
                        x2 = min(image.shape[1], x + w + padding)
                        y2 = min(image.shape[0], y + h + padding)
                        
                        region_image = image[y1:y2, x1:x2].copy()
                        bbox = (x1, y1, x2 - x1, y2 - y1)
                        regions.append((region_image, bbox, -1))
        
        return regions
    
    def _segment_by_watershed(self, image, min_area, max_area):
        """
        Segment using watershed algorithm
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Noise removal
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        # Finding sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
        
        # Finding unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        # Apply watershed
        markers = cv2.watershed(image, markers)
        
        regions = []
        
        # Extract regions from markers
        for marker_id in range(2, markers.max() + 1):
            mask = (markers == marker_id).astype(np.uint8) * 255
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if min_area < area < max_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    aspect_ratio = float(w) / h if h > 0 else 0
                    if 0.1 < aspect_ratio < 10.0:
                        padding = 5
                        x1 = max(0, x - padding)
                        y1 = max(0, y - padding)
                        x2 = min(image.shape[1], x + w + padding)
                        y2 = min(image.shape[0], y + h + padding)
                        
                        region_image = image[y1:y2, x1:x2].copy()
                        bbox = (x1, y1, x2 - x1, y2 - y1)
                        regions.append((region_image, bbox, -1))
        
        return regions
    
    def _remove_overlapping_regions(self, regions):
        """
        Remove heavily overlapping regions, keep the better one
        """
        if len(regions) <= 1:
            return regions
        
        def calculate_iou(box1, box2):
            x1_1, y1_1, w1, h1 = box1
            x1_2, y1_2, w2, h2 = box2
            
            x2_1, y2_1 = x1_1 + w1, y1_1 + h1
            x2_2, y2_2 = x1_2 + w2, y1_2 + h2
            
            xi1 = max(x1_1, x1_2)
            yi1 = max(y1_1, y1_2)
            xi2 = min(x2_1, x2_2)
            yi2 = min(y2_1, y2_2)
            
            inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            box1_area = w1 * h1
            box2_area = w2 * h2
            union_area = box1_area + box2_area - inter_area
            
            return inter_area / union_area if union_area > 0 else 0
        
        to_remove = set()
        
        for i in range(len(regions)):
            if i in to_remove:
                continue
            
            for j in range(i + 1, len(regions)):
                if j in to_remove:
                    continue
                
                iou = calculate_iou(regions[i][1], regions[j][1])
                
                if iou > 0.4:  # 40% overlap
                    area_i = regions[i][1][2] * regions[i][1][3]
                    area_j = regions[j][1][2] * regions[j][1][3]
                    
                    if area_i >= area_j:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        break
        
        filtered = [r for i, r in enumerate(regions) if i not in to_remove]
        
        # Re-assign region IDs
        result = []
        for region_id, (img, bbox, _) in enumerate(filtered):
            result.append((img, bbox, region_id))
        
        return result
    
    def visualize_segmentation(self, image, regions, output_path=None):
        """Visualize segmentation results"""
        vis_image = image.copy()
        
        colors = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 128, 0),  # Orange
        ]
        
        for _, (x, y, w, h), region_id in regions:
            color = colors[region_id % len(colors)]
            
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 4)
            
            label = f"Region {region_id}"
            cv2.putText(vis_image, label, (x + 5, y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        
        if output_path:
            try:
                cv2.imwrite(output_path, vis_image)
                print(f"Segmentation visualization saved to: {output_path}")
            except Exception as e:
                print(f"Warning: Could not save visualization: {e}")
        
        return vis_image
