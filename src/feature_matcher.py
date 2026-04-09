"""
Feature Matcher Module
Handles matching ORB descriptors between query and database images
"""

import cv2
import numpy as np


class FeatureMatcher:
    """
    Match ORB descriptors between a query region and all database product views.

    The matcher:
    - Uses FLANN with an LSH index to compare binary ORB descriptors.
    - Applies Lowe's ratio test to discard ambiguous matches.
    - Uses RANSAC homography to keep only geometrically consistent matches.
    """
    
    def __init__(self, ratio_threshold=0.75):
        """
        Initialize matcher for ORB descriptors
        
        Args:
            ratio_threshold (float): Lowe's ratio test threshold (0.75 for ORB)
        """
        self.ratio_threshold = ratio_threshold
        
        # For ORB (binary descriptors), use FLANN with LSH (Locality Sensitive Hashing)
        FLANN_INDEX_LSH = 6
        index_params = dict(
            algorithm=FLANN_INDEX_LSH,
            table_number=6,      # 12 in original, 6 for speed
            key_size=12,         # 20 in original, 12 for speed
            multi_probe_level=1  # 2 in original, 1 for speed
        )
        search_params = dict(checks=50)
        
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        
        print(f"FLANN-LSH matcher initialized for ORB (ratio threshold: {ratio_threshold})")
    
    def match_descriptors(self, descriptors1, descriptors2):
        """
        Match two descriptor sets using FLANN and Lowe's ratio test.

        Args:
            descriptors1: Query descriptors (from fridge region).
            descriptors2: Train descriptors (from a single product view).

        Returns:
            List of `cv2.DMatch` objects that pass the ratio test.
        """
        if descriptors1 is None or descriptors2 is None:
            return []
        
        if len(descriptors1) < 2 or len(descriptors2) < 2:
            return []
        
        try:
            # Find k=2 best matches for each descriptor
            matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
            
            # Apply Lowe's ratio test
            good_matches = []
            for match_pair in matches:
                # Need at least 2 matches for ratio test
                if len(match_pair) == 2:
                    m, n = match_pair
                    # If best match is significantly better than second best
                    if m.distance < self.ratio_threshold * n.distance:
                        good_matches.append(m)
            
            return good_matches
            
        except cv2.error as e:
            print(f"Error during matching: {str(e)}")
            return []
    
    def verify_geometric_consistency(self, keypoints1, keypoints2, matches, ransac_threshold=5.0):
        """
        Verify that matches are geometrically consistent using RANSAC homography.
        
        Args:
            keypoints1: Keypoints from query image (region)
            keypoints2: Keypoints from database image (product)
            matches: List of DMatch objects
            ransac_threshold: RANSAC reprojection threshold in pixels
            
        Returns:
            tuple: (inlier_matches, homography_matrix, inlier_ratio)
                   Returns ([], None, 0.0) if verification fails
        """
        if len(matches) < 4:
            return [], None, 0.0
        
        # Extract matched keypoint coordinates
        src_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Find homography using RANSAC
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_threshold)
        
        if H is None:
            return [], None, 0.0
        
        # Filter matches to keep only inliers
        inlier_matches = [m for m, is_inlier in zip(matches, mask.ravel()) if is_inlier]
        inlier_ratio = len(inlier_matches) / len(matches)
        
        return inlier_matches, H, inlier_ratio
    
    def match_against_database(self, query_descriptors, query_keypoints, feature_database, min_matches=10):
        """
        Match a query region against the full product feature database.

        Args:
            query_descriptors: ORB descriptors from the query region.
            query_keypoints: Keypoints for the query region (for RANSAC).
            feature_database: Output of ORBFeatureExtractor.extract_features_from_database().
            min_matches: Minimum number of inlier matches required to keep a product
                         (set to 0 to get scores for all products).

        Returns:
            List of dictionaries, one per product, with:
                - product_name
                - total_matches
                - avg_matches_per_view
                - view_details
                - best_view
                - matches (list of inlier `cv2.DMatch` for the best view)
        """
        if query_descriptors is None:
            print("Error: Query descriptors are None")
            return []
        
        results = []
        
        for product_name, product_features in feature_database.items():
            total_matches = 0
            view_matches = []
            best_view_matches = []
            best_view_name = ""
            max_view_matches = 0
            
            # Match against all views of this product
            for view_name, keypoints, descriptors in product_features:
                good_matches = self.match_descriptors(query_descriptors, descriptors)
                
                # Apply geometric verification if we have enough matches
                if len(good_matches) >= 4:
                    verified_matches, homography, inlier_ratio = self.verify_geometric_consistency(
                        query_keypoints, keypoints, good_matches, ransac_threshold=5.0
                    )
                    
                    # Only accept if at least 50% of matches are geometrically consistent
                    if inlier_ratio >= 0.5:
                        num_matches = len(verified_matches)
                        total_matches += num_matches
                        
                        if num_matches > 0:
                            view_matches.append((view_name, num_matches))
                            
                            # Track best view for visualization
                            if num_matches > max_view_matches:
                                max_view_matches = num_matches
                                best_view_name = view_name
                                best_view_matches = verified_matches  # Use verified matches
            
            # Calculate confidence score (normalized by number of views)
            num_views = len(product_features)
            avg_matches = total_matches / num_views if num_views > 0 else 0
            
            # Store result if meets minimum threshold, or if min_matches=0 (show all products)
            if total_matches >= min_matches or min_matches == 0:
                results.append({
                    'product_name': product_name,
                    'total_matches': total_matches,
                    'avg_matches_per_view': avg_matches,
                    'view_details': view_matches,
                    'best_view': best_view_name,
                    'matches': best_view_matches  # Actual DMatch objects for visualization
                })
        
        # Sort by total matches (descending)
        results.sort(key=lambda x: x['total_matches'], reverse=True)
        
        return results
    
    def visualize_matches(self, img1, kp1, img2, kp2, matches, output_path=None, max_matches=50):
        """
        Visualize matches between two images
        
        Args:
            img1: Query image
            kp1: Query keypoints
            img2: Train image
            kp2: Train keypoints
            matches: List of DMatch objects
            output_path: Path to save visualization
            max_matches: Maximum number of matches to draw
            
        Returns:
            numpy.ndarray: Image with matches drawn
        """
        # Draw only top matches for clarity
        matches_to_draw = matches[:max_matches]
        
        img_matches = cv2.drawMatches(
            img1, kp1, img2, kp2, matches_to_draw, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        if output_path:
            cv2.imwrite(output_path, img_matches)
            print(f"Match visualization saved to: {output_path}")
        
        return img_matches
