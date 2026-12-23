"""Makes the pinned WP09 packages importable. Import this before any `wp0x` module."""
import sys

from data.release import SUB

sys.dont_write_bytecode = True
if str(SUB) not in sys.path:
    sys.path.insert(0, str(SUB))
