"""
Utility to load product keywords from keywords.txt files.
"""

from pathlib import Path
from typing import Dict, List


def load_product_keywords(products_dir: str) -> Dict[str, List[str]]:
    """
    For each product subdirectory inside products_dir, look for a 'keywords.txt'
    file with one keyword or phrase per line (empty lines and lines starting
    with '#' are ignored).
    
    Args:
        products_dir: Path to the products database directory
        
    Returns:
        Dictionary mapping product_name -> [keyword1, keyword2, ...]
        
    Example keywords.txt format:
        # Product keywords (one per line)
        סימפוניה
        symphonia
        5%
    """
    base = Path(products_dir)
    product_keywords: Dict[str, List[str]] = {}
    
    if not base.is_dir():
        print(f"[WARN] Products directory not found: {products_dir}")
        return product_keywords
    
    for prod_dir in base.iterdir():
        if not prod_dir.is_dir():
            continue
        
        kw_file = prod_dir / "keywords.txt"
        if not kw_file.is_file():
            # No keywords file for this product
            continue
        
        keywords: List[str] = []
        try:
            for line in kw_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith("#"):
                    continue
                keywords.append(line)
        except Exception as e:
            print(f"[WARN] Error reading keywords for {prod_dir.name}: {e}")
            continue
        
        if keywords:
            product_keywords[prod_dir.name] = keywords
            print(f"[INFO] Loaded {len(keywords)} keywords for product: {prod_dir.name}")
    
    return product_keywords
