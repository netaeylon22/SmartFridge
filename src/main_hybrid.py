"""
Main entry point for the SmartFridge Hybrid Recognition System.

This script:
- Runs the hybrid recognizer (ORB features + OCR text) on one or more test images.
- Generates visualizations for segmentation, detections, OCR, and ORB matches.
- Builds a natural-language prompt from the detected products and asks an LLM
  (a \"chef\" persona) for a recipe suggestion.
"""

import os
import sys
import time
from datetime import datetime

from hybrid_recognizer import HybridProductRecognizer
from results_formatter import ResultsFormatter, get_run_id, get_timestamp
from visualization_manager import (
    VisualizationManager,
    create_output_folder,
    create_full_image_matches,
)
from recipe_suggester import build_chef_prompt, call_llm, OPENAI_API_KEY


def main():
    """
    Run the full hybrid ORB + OCR recognition pipeline on test images.

    The function:
    1. Loads the product database and pre-computes ORB features.
    2. Runs segmentation + visual matching + OCR on each fridge image.
    3. Prints nicely formatted tables with confidence levels.
    4. Saves multiple visualization images per test image.
    5. Optionally queries an LLM for a recipe using the detected products.
    """
    # Define paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    database_path = os.path.join(project_root, "product_database")
    test_images_path = os.path.join(project_root, "test_images")
    output_base_path = os.path.join(project_root, "output")
    
    # Create unique run ID
    run_id = get_run_id()
    
    # Check if paths exist
    if not os.path.exists(database_path):
        print(f"\nError: Product database not found at {database_path}")
        sys.exit(1)
    
    if not os.path.exists(test_images_path):
        print(f"\nError: Test images folder not found at {test_images_path}")
        sys.exit(1)
    
    # Initialize hybrid recognizer
    try:
        recognizer = HybridProductRecognizer(
            database_path=database_path,
            n_features=2000,           # Maximum ORB features
            ratio_threshold=0.75,      # Lowe's ratio test
            min_matches=20,            # Minimum ORB matches
            orb_weight=0.6,            # 60% weight for visual features
            ocr_weight=0.4,            # 40% weight for text
            language="heb+eng"         # Hebrew + English OCR
        )
    except Exception as e:
        print(f"\nError initializing recognizer: {str(e)}")
        print("\nMake sure you have installed all dependencies:")
        print("  pip install -r requirements.txt")
        print("\nFor OCR support, also install Tesseract:")
        print("  brew install tesseract tesseract-lang")
        sys.exit(1)
    
    # Check if user specified a specific image
    if len(sys.argv) > 1:
        # User provided image name as command-line argument
        specified_image = sys.argv[1]
        image_path = os.path.join(test_images_path, specified_image)
        
        if not os.path.exists(image_path):
            print(f"\nError: Image not found: {specified_image}")
            print(f"Looking in: {test_images_path}")
            sys.exit(1)
        
        test_images = [specified_image]
        print(f"\n→ Testing single image: {specified_image}")
    else:
        # No argument - process all images in folder
        test_images = [f for f in os.listdir(test_images_path) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.heic'))]
        
        if not test_images:
            print(f"\nNo test images found in {test_images_path}")
            sys.exit(1)
        
        print(f"\n→ Testing all {len(test_images)} images in folder")
    
    # Initialize formatter and visualization manager
    formatter = ResultsFormatter()
    viz_manager = VisualizationManager()
    
    # Print header
    output_lines = []
    header = formatter.format_header(run_id, "Hybrid ORB + OCR", len(test_images))
    print(header)
    output_lines.append(header)
    
    # Process each test image
    all_results = {}
    
    for test_image in sorted(test_images):
        image_path = os.path.join(test_images_path, test_image)
        image_name_no_ext = os.path.splitext(test_image)[0]
        
        try:
            # Start timer
            start_time = time.time()
            
            # Run recognition
            result = recognizer.recognize_products_in_image(
                image_path,
                verbose=False  # We'll use our own formatting
            )
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Create output folder for this image
            image_output_folder = create_output_folder(output_base_path, run_id, image_name_no_ext)
            
            # Prepare detection list for formatting (detected products)
            detections = []
            detected_product_names = set()
            for _, details in result['all_detections']:
                detected_product_names.add(details['product'])
                detections.append({
                    'product': details['product'],
                    'confidence': details['confidence'],
                    'orb_conf': details['orb_conf'],
                    'orb_matches': details['orb_matches'],
                    'ocr_conf': details['ocr_conf'],
                    'region_id': details['region_id'],
                    'avg_matches_per_view': details.get('avg_matches_per_view', 0),
                    'view_details': details.get('view_details', []),
                    'num_views_matched': details.get('num_views_matched', 0)
                })
            
            # Prepare all products list (including non-detected)
            all_products = []
            all_products_matches = result.get('all_products_matches', {})
            
            # Sort by match count (descending)
            sorted_products = sorted(
                all_products_matches.items(),
                key=lambda x: x[1]['orb_matches'],
                reverse=True
            )
            
            # Detection criteria: matches >= 20 OR OCR >= 0.3
            min_matches_threshold = 20
            high_ocr_threshold = 0.3
            
            for product_name, match_info in sorted_products:
                # Check if product is in detected list
                is_detected = product_name in detected_product_names
                
                # Also check if product meets detection criteria directly (fallback)
                if not is_detected:
                    has_sufficient_matches = match_info['orb_matches'] >= min_matches_threshold
                    has_high_ocr = match_info['ocr_conf'] >= high_ocr_threshold
                    if has_sufficient_matches or has_high_ocr:
                        is_detected = True
                        detected_product_names.add(product_name)  # Add to set for consistency
                
                # Get confidence if detected
                confidence = 'NONE'
                if is_detected:
                    # Try to get confidence from all_detections first
                    found_in_detections = False
                    for _, details in result['all_detections']:
                        if details['product'] == product_name:
                            confidence = details['confidence']
                            found_in_detections = True
                            break
                    
                    # If not found in all_detections but meets criteria, assign MEDIUM confidence
                    if not found_in_detections:
                        confidence = 'MEDIUM'
                
                all_products.append({
                    'product': product_name,
                    'confidence': confidence,
                    'orb_conf': match_info['orb_conf'],
                    'orb_matches': match_info['orb_matches'],
                    'ocr_conf': match_info['ocr_conf'],
                    'region_id': match_info['region_id'],
                    'avg_matches_per_view': match_info.get('avg_matches_per_view', 0),
                    'view_details': match_info.get('view_details', []),
                    'num_views_matched': match_info.get('num_views_matched', 0),
                    'is_detected': is_detected
                })
            
            # Print image header
            image_header = formatter.format_image_header(
                test_image,
                result['num_regions'],
                processing_time,
                get_timestamp()
            )
            print(image_header)
            output_lines.append(image_header)
            
            # Print detection table (all products)
            detection_table = formatter.format_detection_table(all_products, is_hybrid=True)
            print(detection_table)
            output_lines.append(detection_table)
            
            # Print summary (use detected products, not all products)
            summary = formatter.format_image_summary(detections, image_output_folder)
            print(summary)
            output_lines.append(summary)
            
            # Generate visualizations
            print("Generating visualizations...")
            
            # 1. Full segmentation
            seg_path = os.path.join(image_output_folder, "1_segmentation.jpg")
            viz_manager.create_full_segmentation(
                result['fridge_image'],
                result['regions'],
                seg_path
            )
            
            # 2. Detected products overlay
            overlay_path = os.path.join(image_output_folder, "2_detected_overlay.jpg")
            viz_manager.create_detected_overlay(
                result['fridge_image'],
                detections,
                result['regions'],
                overlay_path
            )
            
            # 3. OCR visualization
            ocr_path = os.path.join(image_output_folder, "3_ocr_visualization.jpg")
            viz_manager.create_ocr_composite(
                result['fridge_image'],
                detections,
                result['regions'],
                result['ocr_data'],
                ocr_path
            )
            
            # 4. ORB matches
            orb_path = os.path.join(image_output_folder, "4_orb_matches.jpg")
            viz_manager.create_orb_matches_grid(
                result['fridge_image'],
                detections,
                result['regions'],
                result['database_images'],
                result['match_data'],
                result['feature_database'],
                orb_path
            )
            
            # 5. Full image match visualizations (one per detected product)
            create_full_image_matches(
                result['fridge_image'],
                detections,
                result['regions'],
                result['database_images'],
                result['match_data'],
                result['feature_database'],
                image_output_folder
            )
            
            print(f"✓ All visualizations saved to: {image_output_folder}\n")
            
            # Get recipe suggestion using detected products
            detected_product_names_list = [d['product'] for d in detections]
            
            if detected_product_names_list:
                # Build the chef prompt
                now = datetime.now()
                prompt = build_chef_prompt(detected_product_names_list, now)
                
                # Try to get recipe suggestion from LLM
                try:
                    print("\n[INFO] Getting recipe suggestion from AI chef...\n")
                    suggestion = call_llm(prompt, model="gpt-4o-mini")
                    print("\n" + "=" * 80)
                    print("RECIPE SUGGESTION")
                    print("=" * 80)
                    print(suggestion)
                    print("=" * 80 + "\n")
                    
                    # Save recipe suggestion to file
                    recipe_file = os.path.join(image_output_folder, "recipe_suggestion.txt")
                    with open(recipe_file, 'w', encoding='utf-8') as f:
                        f.write("RECIPE SUGGESTION\n")
                        f.write("=" * 80 + "\n")
                        f.write(f"Detected Products: {', '.join(detected_product_names_list)}\n")
                        f.write("=" * 80 + "\n\n")
                        f.write(suggestion)
                    print(f"✓ Recipe suggestion saved to: {recipe_file}\n")
                    
                    # Add to output lines for summary file
                    output_lines.append("\n" + "=" * 80)
                    output_lines.append("RECIPE SUGGESTION")
                    output_lines.append("=" * 80)
                    output_lines.append(suggestion)
                    output_lines.append("=" * 80 + "\n")
                    
                except RuntimeError as e:
                    print("\n[WARN] Could not get recipe suggestion from AI:")
                    print(f"  {e}")
                    print("\nYou can still use the prompt manually in a chat interface.")
                    print("\n=== CHEF PROMPT (you can copy-paste this into ChatGPT) ===\n")
                    print(prompt)
                    print("\n" + "=" * 80 + "\n")
            else:
                print("\n[INFO] No products detected - skipping recipe suggestion.\n")
            
            # Store results for final summary
            all_results[test_image] = {
                'num_detected': len(detections),
                'processing_time': processing_time,
                'products': detected_product_names_list
            }
            
        except Exception as e:
            print(f"\nError processing {test_image}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print final summary
    final_summary = formatter.format_final_summary(all_results)
    print(final_summary)
    output_lines.append(final_summary)
    
    # Save results to file
    run_folder = os.path.join(output_base_path, f"run_{run_id}")
    results_file = os.path.join(run_folder, "results_summary.txt")
    formatter.save_to_file("\n".join(output_lines), results_file)
    
    print(f"Results saved to: {run_folder}/")
    print("=" * 80)
    
    return all_results


if __name__ == "__main__":
    results = main()
