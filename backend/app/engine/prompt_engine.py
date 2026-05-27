"""
Anti Gravity AI Engine - Prompt Enhancement and Templates
"""

from typing import Optional


# Quality tags to enhance prompts
QUALITY_TAGS = [
    "masterpiece", "best quality", "ultra detailed", "sharp focus",
    "professional", "high resolution", "8k", "detailed lighting"
]

# Negative prompt defaults
DEFAULT_NEGATIVE = (
    "worst quality, low quality, blurry, deformed, distorted, disfigured, "
    "bad anatomy, bad proportions, extra limbs, missing limbs, mutated hands, "
    "fused fingers, too many fingers, long neck, text, watermark, signature, "
    "jpeg artifacts, compression artifacts, ugly, duplicate, morbid, mutilated"
)

# Style-specific prompt templates
STYLE_TEMPLATES: dict[str, dict[str, str]] = {
    "photorealistic": {
        "prefix": "photorealistic, ultra realistic, RAW photo, DSLR, ",
        "suffix": ", natural lighting, detailed skin texture, sharp focus, 8k uhd",
        "negative": DEFAULT_NEGATIVE + ", cartoon, anime, painting, illustration, drawing, cgi, render"
    },
    "cinematic": {
        "prefix": "cinematic still, film grain, dramatic lighting, ",
        "suffix": ", shallow depth of field, anamorphic lens, movie scene, volumetric lighting, golden hour",
        "negative": DEFAULT_NEGATIVE + ", flat lighting, overexposed, underexposed"
    },
    "anime": {
        "prefix": "anime style, high quality anime, detailed anime, ",
        "suffix": ", vibrant colors, clean lines, studio quality, detailed eyes, beautiful shading",
        "negative": "worst quality, low quality, blurry, bad anatomy, extra limbs, missing limbs, "
                    "deformed, ugly, duplicate, text, watermark, realistic, photo, 3d render"
    },
    "portrait": {
        "prefix": "professional portrait photography, ",
        "suffix": ", studio lighting, bokeh background, detailed facial features, sharp eyes, "
                  "natural skin texture, professional headshot, 85mm lens",
        "negative": DEFAULT_NEGATIVE + ", full body, landscape, cartoon"
    },
    "landscape": {
        "prefix": "professional landscape photography, ",
        "suffix": ", golden hour, dramatic sky, wide angle, panoramic view, "
                  "ultra detailed nature, 4k wallpaper quality",
        "negative": DEFAULT_NEGATIVE + ", people, faces, portrait, indoor"
    },
    "fashion": {
        "prefix": "high fashion photography, editorial fashion, ",
        "suffix": ", studio lighting, vogue magazine style, professional fashion model, "
                  "designer clothing, luxury aesthetic, high-end fashion",
        "negative": DEFAULT_NEGATIVE + ", casual, low quality clothing, wrinkles"
    },
    "fantasy": {
        "prefix": "fantasy art, digital painting, concept art, ",
        "suffix": ", epic scene, magical atmosphere, volumetric lighting, "
                  "intricate details, artstation trending, 4k",
        "negative": DEFAULT_NEGATIVE + ", photo, realistic, modern, mundane"
    },
    "product": {
        "prefix": "professional product photography, ",
        "suffix": ", studio lighting, white background, commercial photography, "
                  "clean composition, high-end product shot, advertising quality",
        "negative": DEFAULT_NEGATIVE + ", messy background, low quality, amateur"
    },
    "cyberpunk": {
        "prefix": "cyberpunk style, neon lights, futuristic, ",
        "suffix": ", neon glow, rain reflections, holographic, dark atmosphere, "
                  "blade runner style, sci-fi, high tech low life",
        "negative": DEFAULT_NEGATIVE + ", bright, cheerful, nature, medieval, fantasy"
    },
    "none": {
        "prefix": "",
        "suffix": "",
        "negative": DEFAULT_NEGATIVE
    }
}

# Prompt presets for quick use
PROMPT_PRESETS: dict[str, list[dict[str, str]]] = {
    "Portrait": [
        {
            "name": "Professional Headshot",
            "prompt": "professional headshot of a person, studio lighting, neutral background, "
                      "sharp focus on eyes, natural expression, business attire",
            "negative": STYLE_TEMPLATES["portrait"]["negative"]
        },
        {
            "name": "Cinematic Portrait",
            "prompt": "cinematic portrait, dramatic side lighting, moody atmosphere, "
                      "film grain, shallow depth of field, emotional expression",
            "negative": STYLE_TEMPLATES["cinematic"]["negative"]
        },
        {
            "name": "Beauty Portrait",
            "prompt": "beauty portrait, soft diffused lighting, flawless skin, "
                      "natural makeup, detailed eyes, studio photography",
            "negative": STYLE_TEMPLATES["portrait"]["negative"]
        }
    ],
    "Landscape": [
        {
            "name": "Golden Hour Mountains",
            "prompt": "majestic mountain landscape at golden hour, dramatic clouds, "
                      "warm sunlight, snow-capped peaks, alpine lake reflection",
            "negative": STYLE_TEMPLATES["landscape"]["negative"]
        },
        {
            "name": "Moody Forest",
            "prompt": "dark mystical forest, fog between trees, rays of light, "
                      "moss covered ground, atmospheric, enchanted woods",
            "negative": STYLE_TEMPLATES["landscape"]["negative"]
        }
    ],
    "Cinematic": [
        {
            "name": "Neon City Night",
            "prompt": "neon lit city street at night, rain reflections on pavement, "
                      "cyberpunk atmosphere, glowing signs, cinematic composition",
            "negative": STYLE_TEMPLATES["cyberpunk"]["negative"]
        },
        {
            "name": "Dramatic Scene",
            "prompt": "dramatic cinematic scene, volumetric lighting, dust particles, "
                      "epic atmosphere, movie still, anamorphic lens flare",
            "negative": STYLE_TEMPLATES["cinematic"]["negative"]
        }
    ],
    "Anime": [
        {
            "name": "Anime Character",
            "prompt": "beautiful anime character, detailed eyes, flowing hair, "
                      "vibrant colors, dynamic pose, cherry blossom background",
            "negative": STYLE_TEMPLATES["anime"]["negative"]
        }
    ],
    "Fantasy": [
        {
            "name": "Epic Fantasy",
            "prompt": "epic fantasy landscape, floating islands, magical crystals, "
                      "dragon flying in the sky, cascading waterfalls, ancient ruins",
            "negative": STYLE_TEMPLATES["fantasy"]["negative"]
        }
    ],
    "Fashion": [
        {
            "name": "Editorial Fashion",
            "prompt": "high fashion editorial photo, designer outfit, elegant pose, "
                      "studio lighting, vogue style, luxury aesthetic",
            "negative": STYLE_TEMPLATES["fashion"]["negative"]
        }
    ]
}


class PromptEngine:
    """Handles prompt enhancement, templates, and presets."""

    @staticmethod
    def enhance_prompt(
        prompt: str,
        style: str = "none",
        add_quality_tags: bool = True
    ) -> str:
        """Enhance a prompt with quality tags and style modifiers."""
        template = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES["none"])

        parts = []
        if template["prefix"]:
            parts.append(template["prefix"])

        if add_quality_tags:
            parts.append(", ".join(QUALITY_TAGS[:4]) + ", ")

        parts.append(prompt)

        if template["suffix"]:
            parts.append(template["suffix"])

        return "".join(parts)

    @staticmethod
    def get_negative_prompt(
        style: str = "none",
        custom_negative: Optional[str] = None
    ) -> str:
        """Get style-specific negative prompt, optionally merged with custom."""
        template = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES["none"])
        base_negative = template["negative"]

        if custom_negative:
            return f"{custom_negative}, {base_negative}"
        return base_negative

    @staticmethod
    def get_presets() -> dict[str, list[dict[str, str]]]:
        """Return all prompt presets."""
        return PROMPT_PRESETS

    @staticmethod
    def get_styles() -> list[str]:
        """Return available style names."""
        return list(STYLE_TEMPLATES.keys())

    @staticmethod
    def format_prompt_for_model(
        prompt: str,
        model_type: str = "sd15"
    ) -> str:
        """Format prompt based on model type requirements."""
        if model_type == "sdxl":
            # SDXL benefits from more detailed, structured prompts
            return prompt
        elif model_type == "flux":
            # FLUX prefers natural language descriptions
            return prompt
        return prompt
