import mimetypes
from pathlib import Path

from miki.tools import ToolResult

EXTENSION_ID = "miki.view_image"
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}


def setup(ext):
    def view_image(path: str) -> ToolResult:
        """Open a local PNG, JPEG, WebP, or GIF for visual inspection. For tall pages or small text, open cropped sections."""
        try:
            file = (Path(ext.agent.cwd) / Path(path).expanduser()).resolve()
            if not file.is_file():
                return ToolResult(f"Image is not a regular file: {file}", is_error=True)
            if mimetypes.guess_type(file)[0] not in IMAGE_TYPES:
                return ToolResult(f"Unsupported image format: {file}", is_error=True)
            with file.open("rb") as source:
                if not source.read(1):
                    return ToolResult(f"Image file is empty: {file}", is_error=True)
        except (OSError, ValueError) as exc:
            return ToolResult(f"Cannot open image: {exc}", is_error=True)
        return ToolResult(
            f"Attached image for visual inspection: {file}",
            meta={"images": [str(file)], "image_detail": "high"},
        )

    ext.tool("view_image", view_image)
