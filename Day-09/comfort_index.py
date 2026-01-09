"""Day 09: simple thermal comfort (apparent temperature) index."""


def heat_index(temp_c, rh_pct):
    """Simplified apparent temperature in deg C (Steadman-style approximation)."""
    e = (rh_pct / 100.0) * 6.105 * 2.718281828 ** (17.27 * temp_c / (237.7 + temp_c))
    return temp_c + 0.33 * e - 4.0


def comfort_label(temp_c, rh_pct):
    ai = heat_index(temp_c, rh_pct)
    if ai < 20:
        return "cool"
    if ai < 26:
        return "comfortable"
    if ai < 31:
        return "warm"
    return "hot"


if __name__ == "__main__":
    for t, rh in [(22, 40), (26, 60), (30, 70), (34, 80)]:
        print(t, rh, round(heat_index(t, rh), 1), comfort_label(t, rh))
