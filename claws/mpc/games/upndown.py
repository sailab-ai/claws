"""Up'n Down parts: reward and survival (ALE lives), with a jump-and-crush controller.

RAM read by the controller:
  player x = RAM[40]; player ground lane = RAM[48] (87..89); altitude = RAM[56] (88 on the ground; a fixed 36-frame
  ballistic arc after FIRE). RAM[60] is the fire-release shift register: a jump starts only when FIRE is pressed on
  the ground with RAM[60] >= 254.
  Track speed RAM[32]: UP +4 per frame (to 255), DOWN -6 per frame (to 0), NOOP and FIRE hold.
  Objects i = 0..2: type RAM[37+i], x RAM[41+i], lane y RAM[57+i]. Cars are types 0..7; their x is static and their
  lane y changes by about 0.0068*RAM[32] - 1 per frame (same for every car type). A car at |y - RAM[48]| <= 5 and
  |dx| <= 12 is crushed (+400) while RAM[24] < 228 (the descent and the 24 frames after landing); ground contact with
  RAM[24] == 0 kills; landing at player x >= ~150 or <= ~12 kills.
The controller predicts, for a jump taken now, whether a car's lane and x contacts fall in the descent window
(k in 24..40 frames after takeoff; constant x velocity from the last 4 frames). It fires FIRE (UPFIRE) on the ground
when that holds, and otherwise picks the track speed: DOWN if braking alone would create such a contact and
accelerating would not, UP otherwise.
"""
import math

CONFIG = dict(controller=True, horizon=128, max_horizon=256, trust=128, random=4, mutants=4)

NOOP, DOWN, UP, UPFIRE = 0, 5, 2, 10
_LAG = 4  # frames of history for the player's x velocity
_LANE_BAND, _X_BAND = 5, 12  # crush contact band (lane offset, horizontal offset)
_K0, _K1 = 24, 40  # frames after a takeoff in which a contact should happen (descent and landing)
_X_MIN, _X_MAX = 18, 146  # landing x outside this range kills
_LANE_RATE = 0.0068  # car lane y change per frame = _LANE_RATE * RAM[32] - 1


def _window(a, b, w, lo, hi):
    """Real interval of k in [lo, hi] with |a + b*k| <= w, or None."""
    if b == 0.0:
        return (lo, hi) if abs(a) <= w else None
    t1, t2 = (-w - a) / b, (w - a) / b
    if t1 > t2:
        t1, t2 = t2, t1
    lo, hi = max(lo, t1), min(hi, t2)
    return (lo, hi) if lo <= hi else None


def _contact(rows, vpx, rate):
    """True if some car (dy, dx) has a lane and x contact in the takeoff window at lane rate `rate`."""
    for dy, dx in rows:
        wy = _window(dy, rate, _LANE_BAND, _K0, _K1)
        if wy is None:
            continue
        wx = _window(dx, -vpx, _X_BAND, _K0, _K1)
        if wx is None:
            continue
        if math.ceil(max(wy[0], wx[0])) <= math.floor(min(wy[1], wx[1])):
            return True
    return False


class _Controller:
    """Stateless closed-loop policy for the planner's controller mode (a function of the recent RAM only)."""

    def __init__(self, actions):
        pass

    def act(self, history):
        ram = history[-1]
        old = history[-1 - _LAG] if len(history) > _LAG else history[0]
        px, pl, sp = int(ram[40]), int(ram[48]), int(ram[32])
        vpx = (px - int(old[40])) / _LAG
        landing_x = px + vpx * 36
        landing_ok = _X_MIN <= landing_x <= _X_MAX
        rows = [(int(ram[57 + i]) - pl, int(ram[41 + i]) - px) for i in range(3) if int(ram[37 + i]) < 8]
        if landing_ok and _contact(rows, vpx, _LANE_RATE * sp - 1.0):
            if int(ram[56]) == 88 and int(ram[60]) >= 254:
                return UPFIRE
            return UP
        if landing_ok:
            brake = _contact(rows, vpx, -1.0)  # speed 0 (DOWN) would create a contact
            accel = _contact(rows, vpx, _LANE_RATE * 255 - 1.0)  # speed 255 (UP) would create a contact
            if brake and not accel:
                return DOWN
        return UP


def controller(actions):
    return _Controller(actions)
