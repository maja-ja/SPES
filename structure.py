"""
4x1 Horizontal Row Structure (integers 0~9) & JS 128x128 Grid Read/Write Bridge.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

GRID_SIZE = 128
ROW_LENGTH = 4
MIN_DIGIT = 0
MAX_DIGIT = 9

DEFAULT_GRID_JS_PATH = Path(__file__).with_name("grid.js")
DATA_START_MARKER = "// === GRID_DATA_START ==="
DATA_END_MARKER = "// === GRID_DATA_END ==="
COLOR_START_MARKER = "// === GRID_COLOR_START ==="
COLOR_END_MARKER = "// === GRID_COLOR_END ==="


def validate_digit(value: int) -> int:
    """Ensure value is a pure integer in [0, 9]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected int in [0, 9], got {type(value).__name__}: {value!r}")
    if not (MIN_DIGIT <= value <= MAX_DIGIT):
        raise ValueError(f"Digit out of range [0, 9]: {value}")
    return value


def validate_coord(row: int, col: int) -> None:
    """Ensure (row, col) falls within the 128x128 grid."""
    if isinstance(row, bool) or not isinstance(row, int) or not (0 <= row < GRID_SIZE):
        raise IndexError(f"row out of bounds [0, {GRID_SIZE - 1}]: {row!r}")
    if isinstance(col, bool) or not isinstance(col, int) or not (0 <= col < GRID_SIZE):
        raise IndexError(f"col out of bounds [0, {GRID_SIZE - 1}]: {col!r}")


@dataclass
class Row4x1:
    """A 4x1 horizontal row structure containing 4 integers in [0, 9]."""

    values: list[int] = field(default_factory=lambda: [0, 0, 0, 0])

    def __post_init__(self) -> None:
        items = list(self.values)
        if len(items) != ROW_LENGTH:
            raise ValueError(f"Row4x1 requires exactly {ROW_LENGTH} elements, got {len(items)}")
        self.values = [validate_digit(v) for v in items]

    @classmethod
    def from_values(cls, a: int, b: int, c: int, d: int) -> Row4x1:
        return cls([a, b, c, d])

    def to_list(self) -> list[int]:
        return list(self.values)

    def to_color_code(self) -> str:
        """Convert the 4x1 digits into a 4-digit color code in 0000~9999."""
        return "".join(str(v) for v in self.values)

    def __len__(self) -> int:
        return ROW_LENGTH

    def __iter__(self) -> Iterator[int]:
        return iter(self.values)

    def __getitem__(self, index: int) -> int:
        return self.values[index]

    def __setitem__(self, index: int, value: int) -> None:
        self.values[index] = validate_digit(value)


def validate_color_code(color: str | Row4x1) -> str:
    """Ensure color is a 4-digit string in 0000~9999 (or a Row4x1)."""
    if isinstance(color, Row4x1):
        return color.to_color_code()
    if not isinstance(color, str) or len(color) != ROW_LENGTH or not color.isascii() or not color.isdigit():
        raise ValueError(f"Color code must be a 4-digit string in 0000~9999, got: {color!r}")
    return color


class JSGridBridge:
    """Reads and writes the 128x128 grid and its color directly inside grid.js."""

    def __init__(self, js_path: Path | str = DEFAULT_GRID_JS_PATH) -> None:
        self.js_path = Path(js_path)

    def ensure_read_write_access(self) -> None:
        if not self.js_path.exists():
            raise FileNotFoundError(f"JS grid file not found: {self.js_path}")
        if not os.access(self.js_path, os.R_OK | os.W_OK):
            raise PermissionError(f"Insufficient read/write permission for: {self.js_path}")

    def _split_section(self, start_marker: str, end_marker: str) -> tuple[str, str, str]:
        self.ensure_read_write_access()
        content = self.js_path.read_text(encoding="utf-8")

        start_idx = content.find(start_marker)
        end_idx = content.find(end_marker)
        if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
            raise ValueError(f"Missing or invalid markers ({start_marker}) in {self.js_path}")

        before = content[: start_idx + len(start_marker)]
        middle = content[start_idx + len(start_marker) : end_idx]
        after = content[end_idx:]
        return before, middle, after

    @staticmethod
    def _validate_grid(grid: Iterable[Iterable[int]]) -> list[list[int]]:
        rows = [list(r) for r in grid]
        if len(rows) != GRID_SIZE:
            raise ValueError(f"Grid must have {GRID_SIZE} rows, got {len(rows)}")
        validated: list[list[int]] = []
        for r_idx, row in enumerate(rows):
            if len(row) != GRID_SIZE:
                raise ValueError(f"Row {r_idx} must have {GRID_SIZE} columns, got {len(row)}")
            validated.append([validate_digit(v) for v in row])
        return validated

    def read_grid(self) -> list[list[int]]:
        """Read and parse gridData from grid.js."""
        _, middle, _ = self._split_section(DATA_START_MARKER, DATA_END_MARKER)
        stripped = middle.strip()
        prefix = "const gridData ="
        if not stripped.startswith(prefix) or not stripped.endswith(";"):
            raise ValueError("Unexpected gridData declaration format in grid.js")

        json_payload = stripped[len(prefix) : -1].strip()
        parsed = json.loads(json_payload)
        return self._validate_grid(parsed)

    def write_grid(self, grid: Iterable[Iterable[int]]) -> None:
        """Serialize and write a 128x128 grid back into grid.js."""
        validated = self._validate_grid(grid)
        before, _, after = self._split_section(DATA_START_MARKER, DATA_END_MARKER)

        formatted_rows = ",\n".join(
            f"  [{','.join(str(cell) for cell in row)}]" for row in validated
        )
        new_middle = f"\nconst gridData = [\n{formatted_rows}\n];\n"
        self.js_path.write_text(f"{before}{new_middle}{after}", encoding="utf-8")

    def read_color(self) -> str:
        """Read gridColor (0000~9999) from grid.js."""
        _, middle, _ = self._split_section(COLOR_START_MARKER, COLOR_END_MARKER)
        stripped = middle.strip()
        prefix = "let gridColor ="
        if not stripped.startswith(prefix) or not stripped.endswith(";"):
            raise ValueError("Unexpected gridColor declaration format in grid.js")

        raw_value = json.loads(stripped[len(prefix) : -1].strip())
        return validate_color_code(raw_value)

    def write_color(self, color: str | Row4x1) -> str:
        """Write gridColor (0000~9999) back into grid.js."""
        code = validate_color_code(color)
        before, _, after = self._split_section(COLOR_START_MARKER, COLOR_END_MARKER)
        new_middle = f'\nlet gridColor = "{code}";\n'
        self.js_path.write_text(f"{before}{new_middle}{after}", encoding="utf-8")
        return code

    def reset_grid(self, fill: int = 0) -> None:
        """Initialize or reset gridData in grid.js to a 128x128 grid filled with `fill`."""
        digit = validate_digit(fill)
        self.write_grid([[digit] * GRID_SIZE for _ in range(GRID_SIZE)])

    def read_row4x1(self, row: int, col: int) -> Row4x1:
        """Read a 4x1 horizontal row starting at (row, col) from grid.js."""
        validate_coord(row, col)
        validate_coord(row, col + ROW_LENGTH - 1)
        grid = self.read_grid()
        return Row4x1(grid[row][col : col + ROW_LENGTH])

    def write_row4x1(self, row: int, col: int, structure: Row4x1) -> None:
        """Write a 4x1 horizontal row structure at (row, col) into grid.js."""
        validate_coord(row, col)
        validate_coord(row, col + ROW_LENGTH - 1)
        grid = self.read_grid()
        grid[row][col : col + ROW_LENGTH] = structure.to_list()
        self.write_grid(grid)

    def apply_row4x1_color(self, row: int, col: int) -> str:
        """Read a 4x1 group from grid.js at (row, col) and update gridColor to match."""
        row_4x1 = self.read_row4x1(row, col)
        return self.write_color(row_4x1)


if __name__ == "__main__":
    bridge = JSGridBridge()
    bridge.reset_grid(0)
    sample = Row4x1.from_values(1, 3, 5, 9)
    bridge.write_row4x1(0, 0, sample)
    loaded = bridge.read_row4x1(0, 0)
    print(f"Initialized {bridge.js_path.name} (128x128) and verified Row4x1 at (0, 0): {loaded}")
