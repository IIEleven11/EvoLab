"""Minimal drawing helpers: text, buttons and line charts."""

import pygame

BACKGROUND = (18, 20, 26)
PANEL = (28, 31, 40)
BORDER = (55, 60, 75)
TEXT = (222, 226, 235)
MUTED = (130, 138, 155)
ACCENT = (80, 160, 255)
GOOD = (90, 210, 130)
WARN = (240, 180, 70)
BAD = (230, 95, 95)

_fonts: dict[int, pygame.font.Font] = {}


def font(size: int) -> pygame.font.Font:
    if not _fonts:
        # Fonts become invalid when Pygame shuts down; using one afterwards segfaults.
        pygame.register_quit(_fonts.clear)
    if size not in _fonts:
        _fonts[size] = pygame.font.Font(None, size)
    return _fonts[size]


def text(surface, value, position, color=TEXT, size=20, anchor="topleft"):
    image = font(size).render(str(value), True, color)
    rect = image.get_rect(**{anchor: position})
    surface.blit(image, rect)
    return rect


class Button:
    def __init__(self, rect, label, action, highlighted=False):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.highlighted = highlighted

    def draw(self, surface):
        hovered = self.rect.collidepoint(pygame.mouse.get_pos())
        fill = ACCENT if self.highlighted else (62, 68, 86) if hovered else (46, 51, 66)
        pygame.draw.rect(surface, fill, self.rect, border_radius=5)
        text(surface, self.label, self.rect.center, size=20, anchor="center")


def line_chart(surface, rect, title, series, limits=None, marker=None):
    """Draw ``series`` (list of (label, color, values)) sharing one y-axis."""
    rect = pygame.Rect(rect)
    pygame.draw.rect(surface, PANEL, rect, border_radius=6)
    pygame.draw.rect(surface, BORDER, rect, 1, border_radius=6)
    heading = text(surface, title, (rect.x + 8, rect.y + 6), size=19)
    x = heading.right + 14
    for label, color, _ in series:
        x = text(surface, label, (x, rect.y + 7), color, 17).right + 10

    values = [v for _, _, data in series for v in data]
    if not values:
        text(surface, "no data yet", rect.center, MUTED, anchor="center")
        return
    low, high = limits or (min(values), max(values))
    if high - low < 1e-9:
        low, high = low - 1, high + 1
    plot = pygame.Rect(rect.x + 52, rect.y + 26, rect.width - 62, rect.height - 36)
    text(surface, f"{high:.4g}", (plot.x - 6, plot.y), MUTED, 16, "topright")
    text(surface, f"{low:.4g}", (plot.x - 6, plot.bottom), MUTED, 16, "bottomright")
    pygame.draw.line(surface, BORDER, plot.bottomleft, plot.bottomright)
    pygame.draw.line(surface, BORDER, plot.topleft, plot.bottomleft)

    count = max(len(data) for _, _, data in series)

    def point(i, value):
        px = plot.x + plot.width * i / max(count - 1, 1)
        return px, plot.bottom - plot.height * (value - low) / (high - low)

    for _, color, data in series:
        if len(data) == 1:
            pygame.draw.circle(surface, color, point(0, data[0]), 3)
        elif data:
            pygame.draw.lines(surface, color, False, [point(i, v) for i, v in enumerate(data)], 2)
    if marker is not None:
        px = point(marker, low)[0]
        pygame.draw.line(surface, WARN, (px, plot.y), (px, plot.bottom))
