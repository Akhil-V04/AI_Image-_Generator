"""
Anti Gravity API - Gallery Routes
"""

import os
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger("anti_gravity.routes.gallery")
router = APIRouter(prefix="/api/gallery", tags=["Gallery"])

# Simple in-memory favorites store
_favorites: set[str] = set()


@router.get("")
async def list_gallery(
    category: str = Query(default="all", description="all, txt2img, img2img, enhanced"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    favorites_only: bool = Query(default=False),
):
    """List generated images with pagination."""
    from app.utils.image_utils import list_images

    dirs = {
        "all": ["outputs/txt2img", "outputs/img2img", "outputs/enhanced"],
        "txt2img": ["outputs/txt2img"],
        "img2img": ["outputs/img2img"],
        "enhanced": ["outputs/enhanced"],
    }

    target_dirs = dirs.get(category, dirs["all"])
    all_images = []

    for d in target_dirs:
        all_images.extend(list_images(d, limit=500))

    # Sort by creation time (newest first)
    all_images.sort(key=lambda x: x.get("created_at", ""), reverse=True)

    # Filter favorites
    if favorites_only:
        all_images = [img for img in all_images if img.get("filename", "") in _favorites]

    # Mark favorites
    for img in all_images:
        img["is_favorite"] = img.get("filename", "") in _favorites

    total = len(all_images)
    paginated = all_images[offset: offset + limit]

    return {
        "images": paginated,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/{filename}")
async def get_image_detail(filename: str):
    """Get detailed info about a specific image."""
    from app.utils.image_utils import get_image_metadata

    # Search all output directories
    for subdir in ["txt2img", "img2img", "enhanced"]:
        path = os.path.join("outputs", subdir, filename)
        if os.path.exists(path):
            meta = get_image_metadata(path)
            meta["is_favorite"] = filename in _favorites
            meta["url"] = f"/outputs/{subdir}/{filename}"
            return meta

    raise HTTPException(status_code=404, detail="Image not found")


@router.delete("/{filename}")
async def delete_image(filename: str):
    """Delete a generated image."""
    for subdir in ["txt2img", "img2img", "enhanced"]:
        path = os.path.join("outputs", subdir, filename)
        if os.path.exists(path):
            os.remove(path)
            _favorites.discard(filename)
            return {"status": "deleted", "filename": filename}

    raise HTTPException(status_code=404, detail="Image not found")


@router.post("/{filename}/favorite")
async def toggle_favorite(filename: str):
    """Toggle favorite status for an image."""
    # Verify the image exists
    exists = False
    for subdir in ["txt2img", "img2img", "enhanced"]:
        path = os.path.join("outputs", subdir, filename)
        if os.path.exists(path):
            exists = True
            break

    if not exists:
        raise HTTPException(status_code=404, detail="Image not found")

    if filename in _favorites:
        _favorites.discard(filename)
        is_fav = False
    else:
        _favorites.add(filename)
        is_fav = True

    return {"filename": filename, "is_favorite": is_fav}
