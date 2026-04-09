"""
Recipe suggestion utilities.

This module is intentionally small and focused: it takes the list of detected
products and builds a natural-language prompt for an LLM that plays the role
of a home chef, then optionally calls the OpenAI API to get a concrete recipe.

It is used by `main_hybrid.py` after the visual + OCR detection pipeline has
finished and produced a list of product names.
"""

import os
from datetime import datetime
from typing import List

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    OpenAI = None  # type: ignore
    HAS_OPENAI = False


OPENAI_API_KEY = "YOUR_API_KEY_HERE"


def infer_meal_name(now: datetime) -> str:
    """
    Infer a human-friendly meal name (breakfast/lunch/dinner/...) from local time.

    This is just a heuristic used to make the chef prompt more natural.
    """
    hour = now.hour
    if 5 <= hour < 11:
        return "breakfast"
    if 11 <= hour < 15:
        return "lunch"
    if 15 <= hour < 18:
        return "afternoon snack"
    if 18 <= hour < 22:
        return "dinner"
    return "late-night snack"


def build_chef_prompt(
    products: List[str],
    now: datetime,
) -> str:
    """
    Build a detailed prompt for the LLM in a \"home chef\" persona.

    Args:
        products: List of product names detected in the fridge.
        now: Current local datetime on the user's machine.

    Returns:
        A single string prompt that can be passed to an LLM.
    """
    meal_name = infer_meal_name(now)
    time_str = now.strftime("%Y-%m-%d %H:%M")
    products_str = ", ".join(products) if products else "no clearly identified products"

    prompt = f"""
You are an experienced home chef and nutrition-conscious cook.
I am a regular person at home.

Current local time (from my computer clock) is: {time_str}.
Given this time, it's a good moment for: {meal_name}.

I have the following products detected in my fridge:
{products_str}

Please:
- Suggest ONE tasty, realistic recipe I can make now.
- Use mainly the products I have; you can assume I also have basic pantry items (salt, pepper, oil, common spices, water).
- If something essential is missing, suggest a simple substitution or note it clearly.
- Write it in a friendly tone, as if you talk to me directly.
- Structure the answer as:
  1) Short title
  2) Why this works well for {meal_name}
  3) Ingredients list (mark which of my products you are using)
  4) Step-by-step instructions
  5) Optional variations or tips
"""
    return prompt.strip()


def call_llm(prompt: str, model: str = "gpt-4o-mini") -> str:
    """
    Call an LLM (e.g. OpenAI's ChatGPT) using the OpenAI Python client.

    If no API key or client is available, this function raises a RuntimeError
    so the caller can fall back to showing the prompt for manual copy-paste.
    """
    if not HAS_OPENAI:
        raise RuntimeError(
            "The 'openai' Python package is not installed. "
            "Install it or use the generated prompt manually."
        )

    # Check for API key in code first, then environment variable
    api_key = None
    if OPENAI_API_KEY:
        api_key = str(OPENAI_API_KEY).strip()
    elif os.getenv("OPENAI_API_KEY"):
        api_key = os.getenv("OPENAI_API_KEY").strip()
    
    if not api_key:
        raise RuntimeError(
            "OpenAI API key not found. "
            "Either set OPENAI_API_KEY in this file or set the OPENAI_API_KEY environment variable."
        )

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a creative, practical home chef."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.8,
        max_tokens=800,
    )

    return response.choices[0].message.content.strip()



