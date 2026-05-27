"""
Anti Gravity - Image Utilities
Loading, saving, format conversion, metadata embedding.
"""

import io
import os
import base64
import uuid
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from PIL import Image, PngImagePlugin


def load_image(source: Union[str, bytes, io.BytesIO]) -> Image.Image:
    """Load a PIL Image from path, bytes, or BytesIO."""
    if isinstance(source, str):
        return Image.open(source).convert("RGB")
    elif isinstance(source, bytes):
        return Image.open(io.BytesIO(source)).convert("RGB")
    elif isinstance(source, io.BytesIO):
        source.seek(0)
        return Image.open(source).convert("RGB")
    raise ValueError(f"Unsupported source type: {type(source)}")


def save_image(
    image: Image.Image,
    output_dir: str,
    prefix: str = "antigravity",
    metadata: Optional[dict] = None,
    format: str = "PNG",
) -> str:
    """
    Save an image with optional metadata embedded.

    Returns:
        Absolute path to saved file.
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    ext = "png" if format.upper() == "PNG" else "jpg"
    filename = f"{prefix}_{timestamp}_{uid}.{ext}"
    filepath = os.path.join(output_dir, filename)

    if metadata and format.upper() == "PNG":
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("anti_gravity_params", json.dumps(metadata))
        for key, val in metadata.items():
            if isinstance(val, (str, int, float)):
                pnginfo.add_text(str(key), str(val))
        image.save(filepath, format="PNG", pnginfo=pnginfo)
    else:
        image.save(filepath, format=format, quality=95)

    return os.path.abspath(filepath)


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def base64_to_image(b64_str: str) -> Image.Image:
    """Convert base64 string to PIL Image."""
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data)).convert("RGB")


def create_thumbnail(
    image: Image.Image, size: tuple[int, int] = (256, 256)
) -> Image.Image:
    """Create a thumbnail preserving aspect ratio."""
    thumb = image.copy()
    thumb.thumbnail(size, Image.Resampling.LANCZOS)
    return thumb


def get_image_metadata(filepath: str) -> dict:
    """Extract metadata from a saved PNG image."""
    result = {
        "filepath": filepath,
        "filename": os.path.basename(filepath),
        "size_bytes": os.path.getsize(filepath),
        "created_at": datetime.fromtimestamp(
            os.path.getctime(filepath)
        ).isoformat(),
    }

    try:
        with Image.open(filepath) as img:
            result["width"] = img.width
            result["height"] = img.height
            result["format"] = img.format

            # Try to read embedded generation params
            if hasattr(img, "info") and "anti_gravity_params" in img.info:
                params = json.loads(img.info["anti_gravity_params"])
                result["generation_params"] = params
            elif hasattr(img, "info"):
                # Try individual fields
                for key in ["prompt", "negative_prompt", "seed", "steps",
                            "cfg_scale", "model", "sampler"]:
                    if key in img.info:
                        result.setdefault("generation_params", {})[key] = img.info[key]
    except Exception:
        pass

    return result


def list_images(directory: str, limit: int = 100, offset: int = 0) -> list[dict]:
    """List images in a directory with metadata."""
    if not os.path.exists(directory):
        return []

    files = []
    for f in sorted(Path(directory).glob("*.png"), key=os.path.getmtime, reverse=True):
        files.append(str(f))
    for f in sorted(Path(directory).glob("*.jpg"), key=os.path.getmtime, reverse=True):
        files.append(str(f))

    # Deduplicate and sort by modification time
    files = sorted(set(files), key=os.path.getmtime, reverse=True)

    # Paginate
    paginated = files[offset: offset + limit]

    results = []
    for fp in paginated:
        meta = get_image_metadata(fp)
        # Add relative URL path
        meta["url"] = f"/outputs/{Path(fp).parent.name}/{Path(fp).name}"
        results.append(meta)

    return results
