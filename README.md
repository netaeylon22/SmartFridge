## SmartFridge Hybrid Recognition – How to Run

This project detects products inside a fridge image using **ORB visual features + OCR text** and then asks an AI “chef” to suggest a recipe using the detected products.

All the main logic is in the `src` folder and the current entry point is `main_hybrid.py`.

---

### 1. Project structure (high level)

- `src/main_hybrid.py` – main script (hybrid ORB + OCR + recipe suggestion)
- `src/hybrid_recognizer.py` – combines segmentation, ORB feature matching, and OCR
- `src/surf_detector.py` – ORB feature extractor (file name is historical, implementation is pure ORB)
- `src/advanced_segmenter.py` – finds candidate product regions in the fridge image
- `src/feature_matcher.py` – matches ORB features between image regions and products
- `src/ocr_detector.py` – runs Tesseract OCR on regions and scores keywords
- `src/image_loader.py` – loads fridge images and the product database
- `src/keyword_loader.py` – loads product keywords from `keywords.txt` files
- `src/results_formatter.py` – formats results into clean text tables
- `src/visualization_manager.py` – creates all the output images
- `src/recipe_suggester.py` – builds the “chef” prompt and calls the OpenAI API
- `product_database/` – product images + keywords for each product
- `test_images/` – example fridge images to test on
- `output/` – run folders with visualizations and summary files

---

### 2. Requirements

You need a Python environment (3.9+ is recommended) with the following packages:

- `opencv-python` (or `opencv-contrib-python`)
- `numpy`
- `pillow`
- `pillow-heif` or `pyheif` (only if you use HEIC/HEIF images)
- `pytesseract`
- `openai`

Example install command:

```bash
pip install opencv-python numpy pillow pillow-heif pytesseract openai
```

You also need:

- **Tesseract OCR** installed on your system (with Hebrew + English language data).
  - On macOS (Homebrew):
    ```bash
    brew install tesseract tesseract-lang
    ```
- A valid **OpenAI API key** written into `src/recipe_suggester.py` as `OPENAI_API_KEY = "..."`.

---

### 3. How to run on a test image

1. **Open a terminal**.
2. Change into the project directory:

   ```bash
   cd "/Users/your-username/path-to-project/computational_vision_product_detection"
   ```

3. Run the hybrid recognizer with one of the images from `test_images`:

   ```bash
   python3 src/main_hybrid.py test1.jpg
   ```

   - Replace `test1.jpg` with any other file name that exists in the `test_images` folder
     (for example: `ImHungry.jpg`, `Wow.jpg`, `Yammi.jpg`, etc.).

If you omit the image name:

```bash
python3 src/main_hybrid.py
```

the script will process **all** images in the `test_images` folder.

---

### 4. Where the results appear

When you run `main_hybrid.py`:

- **Terminal output**
  - A header with run information (run ID, number of images, system type).
  - For each image:
    - A table showing all products in the database, their ORB/OCR scores, and confidence level.
    - A short summary line with how many HIGH / MEDIUM / LOW confidence detections there were.
  - At the end:
    - A “FINAL SUMMARY” table over all processed images.
    - If products were detected, the suggested recipe from the AI “chef”.

- **Files under `output/`**
  - A new folder is created for each run: `output/run_<timestamp>/`.
  - For each processed image there is a subfolder containing:
    - `1_segmentation.jpg` – all segmented regions.
    - `2_detected_overlay.jpg` – detected products overlaid on the fridge image.
    - `3_ocr_visualization.jpg` – OCR visualization (regions + character boxes).
    - `4_orb_matches.jpg` – ORB matches grid.
    - `5_match_*.jpg` – full-image match visualizations (one per detected product).
    - `recipe_suggestion.txt` – the recipe suggested by the AI (if products were detected).
  - At the run root:
    - `results_summary.txt` – text version of what you saw in the terminal.

---

### 5. Typical workflow
1. Put your own fridge image into the `test_images/` folder (e.g. `ImHungry.jpg`).
2. Make sure your products (and their keywords) exist in `product_database/`.
3. Verify `OPENAI_API_KEY` is set correctly in `src/recipe_suggester.py`.
4. Run:

   ```bash
   python3 src/main_hybrid.py ImHungry.jpg
   ```

5. Read the detection table and recipe in the **terminal**, and open the latest
   `output/run_<timestamp>/` folder to inspect the visualizations and summary files.


