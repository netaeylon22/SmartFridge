"""
OCR-based product detection module.
Extracts text from image regions and matches against known product keywords.
"""

import numpy as np
import cv2
from PIL import Image
from typing import List, Dict, Optional, Tuple

try:
    import pytesseract
    from pytesseract import TesseractNotFoundError
    HAS_PYTESSERACT = True
except ImportError:
    pytesseract = None
    TesseractNotFoundError = Exception
    HAS_PYTESSERACT = False


class OCRDetector:
    """
    High-level wrapper around Tesseract OCR used for product text detection.

    Responsibilities:
    - Apply robust preprocessing to each region (contrast enhancement, thresholding).
    - Run Tesseract and aggregate text from multiple preprocessing variants.
    - Compute per-product OCR confidence scores from keyword lists.
    - Provide character-level bounding boxes for visualization.
    """
    
    def __init__(self, language: str = "heb+eng"):
        """
        Initialize OCR detector.
        
        Args:
            language: Tesseract language code (default: "heb+eng" for Hebrew + English)
        """
        self.language = language
        self.has_tesseract = HAS_PYTESSERACT
        
        if not self.has_tesseract:
            print("[WARN] pytesseract is not installed. OCR functionality disabled.")
            print("       Install with: pip install pytesseract")
            print("       Also install Tesseract-OCR: brew install tesseract tesseract-lang")
    
    def extract_text(self, region_bgr: np.ndarray) -> str:
        """
        Run OCR on a single BGR image region.
        Uses preprocessing to improve text recognition.
        
        Args:
            region_bgr: BGR image region (numpy array)
            
        Returns:
            Extracted text string (empty if OCR fails or not available)
        """
        if not self.has_tesseract:
            return ""
        
        if region_bgr is None or region_bgr.size == 0:
            return ""
        
        try:
            # Pre-processing to improve contrast and handle light-on-dark text
            gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
            
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_clahe = clahe.apply(gray)
            
            # Adaptive thresholding – produces high-contrast binary image
            thr = cv2.adaptiveThreshold(
                gray_clahe,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                10,
            )
            
            # Also try inverted version (helps for white-on-dark text)
            thr_inv = cv2.bitwise_not(thr)
            
            # Try both normal and inverted
            candidates = []
            for bin_img in (thr, thr_inv):
                rgb = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2RGB)
                candidates.append(Image.fromarray(rgb))
            
            combined_texts = []
            for pil_img in candidates:
                try:
                    txt = pytesseract.image_to_string(pil_img, lang=self.language)
                except TesseractNotFoundError:
                    return ""
                except Exception:
                    # Fallback: let Tesseract decide language
                    txt = pytesseract.image_to_string(pil_img)
                
                txt = txt.strip()
                if txt:
                    combined_texts.append(txt)
            
            # If adaptive thresholding didn't work, try simple grayscale
            if not combined_texts:
                region_rgb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
                pil_img_plain = Image.fromarray(region_rgb)
                try:
                    txt = pytesseract.image_to_string(pil_img_plain, lang=self.language)
                except TesseractNotFoundError:
                    return ""
                except Exception:
                    txt = pytesseract.image_to_string(pil_img_plain)
                txt = txt.strip()
                return txt
            
            # Return the longest text (usually better OCR)
            best = max(combined_texts, key=len)
            return best
            
        except Exception as e:
            print(f"[OCR] Error extracting text: {e}")
            return ""
    
    def match_keywords(
        self,
        text: str,
        keywords: List[str],
        case_sensitive: bool = False
    ) -> Dict[str, bool]:
        """
        Check which keywords appear in the extracted text.
        
        Args:
            text: Extracted text from OCR
            keywords: List of keywords to search for
            case_sensitive: Whether to do case-sensitive matching
            
        Returns:
            Dictionary mapping each keyword to whether it was found
        """
        if not case_sensitive:
            text = text.lower()
            keywords = [k.lower() for k in keywords]
        
        matches = {}
        for keyword in keywords:
            matches[keyword] = keyword in text
        
        return matches
    
    def calculate_ocr_confidence(
        self,
        text: str,
        keywords: List[str]
    ) -> float:
        """
        Calculate OCR confidence score based on keyword matches.
        
        Args:
            text: Extracted text from OCR
            keywords: List of expected keywords for the product
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not keywords or not text:
            return 0.0
        
        text_lower = text.lower()
        matches = sum(1 for kw in keywords if kw.lower() in text_lower)
        
        # Score based on percentage of keywords found
        base_score = matches / len(keywords)
        
        # Bonus for longer text (more context)
        text_length_bonus = min(0.2, len(text) / 500)  # Max 0.2 bonus
        
        # Bonus for multiple keyword matches
        multi_match_bonus = 0.1 if matches > 1 else 0.0
        
        confidence = min(1.0, base_score + text_length_bonus + multi_match_bonus)
        
        return confidence
    
    def extract_character_boxes(self, region_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Extract character-level bounding boxes from an image region.
        
        Args:
            region_bgr: BGR image region (numpy array)
            
        Returns:
            List of (x1, y1, x2, y2) tuples representing character bounding boxes
        """
        if not self.has_tesseract:
            return []
        
        if region_bgr is None or region_bgr.size == 0:
            return []
        
        try:
            h_roi, w_roi = region_bgr.shape[:2]
            
            # Use same preprocessing as extract_text for consistency
            gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_clahe = clahe.apply(gray)
            
            # Convert to RGB for Tesseract
            region_rgb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
            
            # Get character-level bounding boxes
            boxes_str = pytesseract.image_to_boxes(
                Image.fromarray(region_rgb),
                lang=self.language
            )
            
            char_boxes = []
            for b in boxes_str.splitlines():
                parts = b.split(" ")
                if len(parts) < 5:
                    continue
                
                # Tesseract uses bottom-left origin, convert to top-left (OpenCV)
                x1, y1, x2, y2 = map(int, parts[1:5])
                y1_cv = h_roi - y2
                y2_cv = h_roi - y1
                
                char_boxes.append((x1, y1_cv, x2, y2_cv))
            
            return char_boxes
            
        except Exception as e:
            print(f"[OCR] Error extracting character boxes: {e}")
            return []
    
    def detect_in_region(
        self,
        region: np.ndarray,
        product_keywords: Dict[str, List[str]]
    ) -> Dict[str, float]:
        """
        Run OCR on a region and calculate confidence for each product.
        
        Args:
            region: BGR image region
            product_keywords: Dict mapping product names to their keywords
            
        Returns:
            Dict mapping product names to OCR confidence scores
        """
        text = self.extract_text(region)
        
        if not text:
            return {product: 0.0 for product in product_keywords.keys()}
        
        scores = {}
        for product, keywords in product_keywords.items():
            confidence = self.calculate_ocr_confidence(text, keywords)
            scores[product] = confidence
        
        return scores
