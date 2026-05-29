"""
GPS handling for the video pipeline.

Two sources:
  • RealVideoGPS  — extract embedded GPS from the video (TODO: wire up once we
                    know the real video's format: GPMF / subtitle track / EXIF).
  • SimulatedRoute — fallback: interpolate a position along a real Narimanov
                     street by how far through the video we are (0.0 → 1.0).

`haversine` gives distance in meters, used to deduplicate the same problem seen
across many consecutive frames.
"""

import math

# A plausible driving route through Narimanov district, Baku (lat, lng waypoints).
# Replace with the real GPS track when the actual video provides one.
NARIMANOV_ROUTE = [
    (40.40640, 49.84450),
    (40.40720, 49.84680),
    (40.40810, 49.84920),
    (40.40900, 49.85160),
    (40.40985, 49.85400),
    (40.41070, 49.85650),
]


def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Distance between two lat/lng points, in meters."""
    r = 6371000  # Earth radius (m)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class SimulatedRoute:
    """Interpolate a position along a polyline by a fraction in [0, 1]."""

    def __init__(self, waypoints=NARIMANOV_ROUTE):
        self.waypoints = waypoints
        # Cumulative segment lengths (in degrees — fine for a short local route).
        self._cum = [0.0]
        for (a_lat, a_lng), (b_lat, b_lng) in zip(waypoints, waypoints[1:]):
            seg = math.hypot(b_lat - a_lat, b_lng - a_lng)
            self._cum.append(self._cum[-1] + seg)
        self._total = self._cum[-1] or 1.0

    def at(self, fraction: float) -> tuple[float, float]:
        """Return (lat, lng) at `fraction` (0.0 = start, 1.0 = end) of the route."""
        fraction = max(0.0, min(1.0, fraction))
        target = fraction * self._total
        for i in range(len(self.waypoints) - 1):
            if target <= self._cum[i + 1]:
                seg_len = self._cum[i + 1] - self._cum[i] or 1.0
                t = (target - self._cum[i]) / seg_len
                (a_lat, a_lng), (b_lat, b_lng) = self.waypoints[i], self.waypoints[i + 1]
                return (a_lat + (b_lat - a_lat) * t, a_lng + (b_lng - a_lng) * t)
        return self.waypoints[-1]
