
import cv2


def show_image(window_name, image, max_width=1000, max_height=600):
    """Display an image while preserving its aspect ratio."""

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    if scale < 1.0:
        display_image = cv2.resize(
            image,
            (
                max(1, int(width * scale)),
                max(1, int(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )
    else:
        display_image = image

    cv2.imshow(window_name, display_image)
