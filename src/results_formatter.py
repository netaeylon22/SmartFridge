"""
Results Formatter Module
Formats detection results into clean ASCII tables for terminal output
"""

from datetime import datetime
from typing import List, Dict, Tuple


class ResultsFormatter:
    """
    Formats detection results into clean, readable tables
    """
    
    @staticmethod
    def format_header(run_id: str, system_name: str, num_images: int) -> str:
        """
        Create formatted header for results output
        
        Args:
            run_id: Timestamp ID for this run
            system_name: "Hybrid ORB + OCR" or "ORB-Only"
            num_images: Number of images to process
            
        Returns:
            Formatted header string
        """
        lines = []
        lines.append("=" * 80)
        lines.append("SMARTFRIDGE - DETECTION RESULTS".center(80))
        lines.append("=" * 80)
        lines.append(f"Run ID: {run_id}")
        lines.append(f"System: {system_name}")
        lines.append(f"Images Processed: {num_images}")
        lines.append("")
        return "\n".join(lines)
    
    @staticmethod
    def format_image_header(image_name: str, num_regions: int, processing_time: float, timestamp: str) -> str:
        """
        Create header for individual image section
        
        Args:
            image_name: Name of the test image
            num_regions: Number of regions analyzed
            processing_time: Time taken in seconds
            timestamp: Time when processed
            
        Returns:
            Formatted image header
        """
        lines = []
        lines.append("-" * 80)
        lines.append(f"IMAGE: {image_name}")
        lines.append("-" * 80)
        
        info_line = f"Regions Analyzed: {num_regions}  |  Processing Time: {processing_time:.1f}s  |  Timestamp: {timestamp}"
        lines.append(info_line)
        lines.append("")
        lines.append("DETECTED PRODUCTS:")
        
        return "\n".join(lines)
    
    @staticmethod
    def format_detection_table(detections: List[Dict], is_hybrid: bool = True) -> str:
        """
        Create ASCII table for detected products
        
        Args:
            detections: List of detection dictionaries with product info
            is_hybrid: Whether this is hybrid system (includes OCR column)
            
        Returns:
            Formatted ASCII table
        """
        if not detections:
            return "No products detected.\n"
        
        # Table structure
        if is_hybrid:
            # Header - expanded to show match details
            table = []
            table.append("┌────┬─────────────────┬────────┬───────────┬──────────┬──────────┬──────┬────────┬───────────┐")
            table.append("│ #  │ Product         │ Conf   │ ORB Score │ Total    │ Avg/View │ Views│ OCR    │ Region    │")
            table.append("│    │                 │        │           │ Matches  │          │      │        │           │")
            table.append("├────┼─────────────────┼────────┼───────────┼──────────┼──────────┼──────┼────────┼───────────┤")
            
            # Rows
            for i, det in enumerate(detections, 1):
                product = det['product'][:15].ljust(15)  # Limit to 15 chars
                confidence = det.get('confidence', 'NONE').ljust(6)
                is_detected = det.get('is_detected', True)
                
                # Mark detected products with asterisk
                if not is_detected:
                    product = f"{product.strip()}*".ljust(15)
                
                orb_score = f"{det['orb_conf']:.3f}".ljust(9)
                total_matches = str(det['orb_matches']).ljust(8)
                avg_per_view = f"{det.get('avg_matches_per_view', 0):.1f}".ljust(8)
                num_views = str(det.get('num_views_matched', 0)).ljust(4)
                ocr = f"{det['ocr_conf']:.3f}".ljust(6)
                region_id = det.get('region_id', -1)
                if region_id >= 0:
                    region = f"Region {region_id}".ljust(9)
                else:
                    region = "N/A".ljust(9)
                
                row = f"│ {i:<2} │ {product} │ {confidence} │ {orb_score} │ {total_matches} │ {avg_per_view} │ {num_views} │ {ocr} │ {region} │"
                table.append(row)
            
            # Footer
            table.append("└────┴─────────────────┴────────┴───────────┴──────────┴──────────┴──────┴────────┴───────────┘")
            
            # Add note about asterisk
            detected_count = sum(1 for d in detections if d.get('is_detected', True))
            table.append("")
            table.append(f"* = Not detected (below threshold) | {detected_count} of {len(detections)} products detected")
            
            # Add detailed match breakdown below table
            table.append("")
            table.append("MATCH DETAILS (All Products):")
            for i, det in enumerate(detections, 1):
                product = det['product']
                is_detected = det.get('is_detected', True)
                total_matches = det['orb_matches']
                avg_per_view = det.get('avg_matches_per_view', 0)
                view_details = det.get('view_details', [])
                confidence = det.get('confidence', 'NONE')
                
                status = "[DETECTED]" if is_detected else "[NOT DETECTED]"
                table.append(f"  {i}. {product} {status} (Confidence: {confidence}):")
                table.append(f"     Total: {total_matches} matches | Avg per view: {avg_per_view:.1f} | Views matched: {len(view_details)}")
                if view_details:
                    view_list = ", ".join([f"{v[0]}: {v[1]} matches" for v in view_details])
                    table.append(f"     Breakdown: {view_list}")
                elif total_matches == 0:
                    table.append(f"     No matches found")
                table.append("")
        else:
            # ORB-only table (no OCR column)
            table = []
            table.append("┌────┬─────────────────┬───────────┬──────────┬───────────┐")
            table.append("│ #  │ Product         │ ORB Score │ Matches  │ Region    │")
            table.append("├────┼─────────────────┼───────────┼──────────┼───────────┤")
            
            for i, det in enumerate(detections, 1):
                product = det['product'][:15].ljust(15)
                orb_score = f"{det['orb_conf']:.3f}".ljust(9)
                matches = str(det['orb_matches']).ljust(8)
                region = f"Region {det['region_id']}".ljust(9)
                
                row = f"│ {i:<2} │ {product} │ {orb_score} │ {matches} │ {region} │"
                table.append(row)
            
            table.append("└────┴─────────────────┴───────────┴──────────┴───────────┘")
        
        return "\n".join(table)
    
    @staticmethod
    def format_image_summary(detections: List[Dict], output_path: str) -> str:
        """
        Create summary line for an image
        
        Args:
            detections: List of detections
            output_path: Path where visualizations are saved
            
        Returns:
            Formatted summary string
        """
        lines = []
        lines.append("")
        
        # Count by confidence
        high = sum(1 for d in detections if d['confidence'] == 'HIGH')
        medium = sum(1 for d in detections if d['confidence'] == 'MEDIUM')
        low = sum(1 for d in detections if d['confidence'] == 'LOW')
        
        summary_parts = []
        if high > 0:
            summary_parts.append(f"{high} HIGH")
        if medium > 0:
            summary_parts.append(f"{medium} MEDIUM")
        if low > 0:
            summary_parts.append(f"{low} LOW")
        
        summary = ", ".join(summary_parts) if summary_parts else "0"
        lines.append(f"Summary: {summary} → {len(detections)} products detected")
        lines.append(f"Visualizations saved to: {output_path}")
        lines.append("")
        
        return "\n".join(lines)
    
    @staticmethod
    def format_final_summary(all_results: Dict[str, Dict]) -> str:
        """
        Create final summary table for all images
        
        Args:
            all_results: Dictionary mapping image names to their results
            
        Returns:
            Formatted summary table
        """
        lines = []
        lines.append("=" * 80)
        lines.append("FINAL SUMMARY - ALL IMAGES".center(80))
        lines.append("=" * 80)
        
        # Table header
        lines.append("┌────────────────────┬───────────┬──────────┬───────────────────────────────┐")
        lines.append("│ Image              │ Detected  │ Time     │ Products                       │")
        lines.append("├────────────────────┼───────────┼──────────┼───────────────────────────────┤")
        
        # Table rows
        total_products = 0
        total_time = 0.0
        
        for image_name, result in all_results.items():
            num_detected = result['num_detected']
            proc_time = result['processing_time']
            products = result['products']
            
            total_products += num_detected
            total_time += proc_time
            
            # Format image name (max 18 chars)
            img_display = image_name[:18].ljust(18)
            
            # Format detected count
            detected_display = str(num_detected).ljust(9)
            
            # Format time
            time_display = f"{proc_time:.1f}s".ljust(8)
            
            # Format products list (max 31 chars)
            products_str = ", ".join(products)
            if len(products_str) > 31:
                products_str = products_str[:28] + "..."
            products_display = products_str.ljust(31)
            
            row = f"│ {img_display} │ {detected_display} │ {time_display} │ {products_display} │"
            lines.append(row)
        
        # Table footer
        lines.append("└────────────────────┴───────────┴──────────┴───────────────────────────────┘")
        
        # Stats
        num_images = len(all_results)
        avg_time = total_time / num_images if num_images > 0 else 0
        
        lines.append("")
        lines.append(f"Total: {num_images} images, {total_products} products detected, Average: {avg_time:.1f}s/image")
        
        return "\n".join(lines)
    
    @staticmethod
    def save_to_file(content: str, filepath: str):
        """
        Save formatted results to a text file
        
        Args:
            content: Formatted text content
            filepath: Path to save file
        """
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"Results saved to: {filepath}")
        except Exception as e:
            print(f"[WARN] Could not save results to file: {e}")


def get_run_id() -> str:
    """
    Generate a unique run ID based on current timestamp
    
    Returns:
        Run ID string in format: YYYY-MM-DD_HH-MM-SS
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def get_timestamp() -> str:
    """
    Get current time as HH:MM:SS string
    
    Returns:
        Time string
    """
    return datetime.now().strftime("%H:%M:%S")
