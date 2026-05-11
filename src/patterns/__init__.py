from .first_green_day import detect as detect_first_green_day, NAME as FIRST_GREEN_DAY
from .morning_panic_dip_buy import detect as detect_morning_panic, NAME as MORNING_PANIC
from .breakout_on_volume import detect as detect_breakout, NAME as BREAKOUT
from .first_red_day_after_runner import detect as detect_first_red_day, NAME as FIRST_RED_DAY
from .gap_and_fade import detect as detect_gap_and_fade, NAME as GAP_AND_FADE

ALL_PATTERNS = [
    (FIRST_GREEN_DAY, detect_first_green_day),
    (MORNING_PANIC, detect_morning_panic),
    (BREAKOUT, detect_breakout),
    (FIRST_RED_DAY, detect_first_red_day),
    (GAP_AND_FADE, detect_gap_and_fade),
]
