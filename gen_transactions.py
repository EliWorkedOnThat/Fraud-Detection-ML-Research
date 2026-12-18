"""Synthetic card-transaction generator for a toy fraud-detection project."""
import csv
import math
import random
import sys
from collections import defaultdict
from datetime import datetime, timedelta

random.seed(42)
OUT = sys.argv[1] if len(sys.argv) > 1 else "transactions.csv"
TARGET_ROWS = 15000
N_CUSTOMERS = 495    # genuine customers
N_SYNTHETIC = 10     # accounts opened by fraudsters during the window
N_VICTIMS = 80       # genuine customers who suffer one fraud attack
P_BURST = 0.20       # chance that a purchase starts a "shopping session" (1-3 more purchases soon after)
START = datetime(2026, 8, 1)
END = datetime(2026, 10, 31, 23, 59)
WINDOW_S = int((END - START).total_seconds())

CITIES = {
    "US": [("New York", 40.71, -74.01), ("Chicago", 41.88, -87.63), ("Houston", 29.76, -95.37),
           ("Phoenix", 33.45, -112.07), ("Seattle", 47.61, -122.33), ("Miami", 25.76, -80.19),
           ("Denver", 39.74, -104.99), ("Atlanta", 33.75, -84.39), ("Los Angeles", 34.05, -118.24),
           ("Boston", 42.36, -71.06)],
    "GB": [("London", 51.51, -0.13), ("Manchester", 53.48, -2.24)],
    "CA": [("Toronto", 43.65, -79.38), ("Vancouver", 49.28, -123.12)],
    "DE": [("Berlin", 52.52, 13.40), ("Munich", 48.14, 11.58)],
    "FR": [("Paris", 48.86, 2.35)],
    "MX": [("Mexico City", 19.43, -99.13)],
    "BR": [("Sao Paulo", -23.55, -46.63)],
    "NG": [("Lagos", 6.52, 3.38)],
    "RO": [("Bucharest", 44.43, 26.10)],
    "VN": [("Ho Chi Minh City", 10.82, 106.63)],
    "RU": [("Moscow", 55.76, 37.62)],
    "JP": [("Tokyo", 35.68, 139.69)],
    "ES": [("Madrid", 40.42, -3.70)],
}
HOME_COUNTRIES = [("US", 72), ("GB", 8), ("CA", 8), ("DE", 5), ("FR", 4), ("MX", 3)]
TRAVEL_COUNTRIES = [("US", 20), ("GB", 10), ("FR", 10), ("ES", 8), ("MX", 10), ("JP", 6),
                    ("DE", 6), ("CA", 8), ("BR", 4), ("VN", 3)]
FRAUD_IP_COUNTRIES = [("NG", 15), ("RO", 15), ("RU", 12), ("VN", 10), ("BR", 10), ("US", 10),
                      ("GB", 5), ("DE", 3)]

# category: (typical amount, P(online), legit weight, fraud weight)
CATEGORIES = {
    "grocery":          (60,  0.10, 22, 0),
    "gas":              (45,  0.00, 12, 4),
    "restaurant":       (35,  0.15, 18, 1),
    "retail":           (80,  0.50, 14, 14),
    "electronics":      (300, 0.60, 3, 25),
    "travel":           (450, 0.85, 2, 8),
    "entertainment":    (30,  0.60, 7, 8),
    "subscription":     (15,  1.00, 8, 2),
    "pharmacy":         (25,  0.10, 6, 0),
    "gift_cards":       (100, 0.70, 1, 25),
    "jewelry":          (400, 0.30, 0.5, 8),
    "atm_withdrawal":   (120, 0.00, 5, 7),
    "home_improvement": (120, 0.20, 3, 1),
}
# category -> real 4-digit MCC codes (each category has several MCCs; a repeated code is more likely to be picked)
MCCS = {
    "grocery": [5411, 5411, 5411, 5499, 5422],
    "gas": [5541, 5541, 5542],
    "restaurant": [5812, 5812, 5814, 5813],
    "retail": [5311, 5651, 5691, 5311, 5399, 5945],
    "electronics": [5732, 5734, 5045, 5732],
    "travel": [4511, 4722, 7011, 4112],
    "entertainment": [7832, 7841, 7993, 5815],
    "subscription": [5968, 4899, 5815],
    "pharmacy": [5912, 5912, 8099],
    "gift_cards": [5947, 5947, 5999],
    "jewelry": [5944, 5944, 5094],
    "atm_withdrawal": [6011],
    "home_improvement": [5200, 5211, 5251],
}
LEGIT_HOUR_W = [1, 0.5, 0.3, 0.2, 0.2, 0.5, 1.5, 3, 5, 6, 7, 8, 9, 8, 7, 7, 8, 9, 9, 8, 6, 4, 3, 2]
FRAUD_HOUR_W = [5, 6, 6, 5, 4, 3, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5]


def wchoice(pairs):
    items, weights = zip(*pairs)
    return random.choices(items, weights=weights)[0]


def haversine(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def jitter(loc, km=15):
    """Nudge a lat/lon by up to ~km so local purchases aren't all distance 0."""
    d = km / 111
    return (loc[0] + random.uniform(-d, d), loc[1] + random.uniform(-d, d))


def random_city(country):
    name, lat, lon = random.choice(CITIES[country])
    return country, (lat, lon)


merchant_pool = defaultdict(list)
_mid = [0]


def merchant(category, key):
    pool = merchant_pool[(category, key)]
    if len(pool) < 6 and (not pool or random.random() < 0.25):
        _mid[0] += 1
        pool.append(f"M{_mid[0]:05d}")
    return random.choice(pool)


def new_device():
    return "D" + "".join(random.choices("0123456789abcdef", k=8))


def time_at_hour(day_start, hour_weights):
    hour = random.choices(range(24), weights=hour_weights)[0]
    return day_start + timedelta(hours=hour, minutes=random.randint(0, 59), seconds=random.randint(0, 59))


def amount_for(category, spend_factor, sigma=0.55):
    base = CATEGORIES[category][0]
    amt = base * spend_factor * random.lognormvariate(0, sigma)
    if category == "subscription":
        amt = random.choice([4.99, 9.99, 11.99, 14.99, 15.49, 19.99, 22.99])
    if category in ("atm_withdrawal", "gift_cards"):
        amt = max(20, round(amt / 20) * 20)
    return round(max(amt, 1.0), 2)


# ---------------------------------------------------------------- customers
customers = []
for i in range(1, N_CUSTOMERS + 1):
    country = wchoice(HOME_COUNTRIES)
    _, home = random_city(country)
    created = START - timedelta(days=random.randint(0, 45) if random.random() < 0.06 else random.randint(30, 3650))  # 6% of genuine customers have a brand-new account
    customers.append({
        "id": f"C{i:04d}", "country": country, "home": home, "created": created,
        "spend": random.lognormvariate(0, 0.4),
        "devices": [(random.choice(["mobile", "mobile", "desktop"]), new_device())
                    for _ in range(random.choice([1, 1, 2]))],
        "n_txn": max(2, int(random.lognormvariate(2.9, 0.6))),  # median ~18 regular purchases in 3 months, plus session purchases
    })
# a handful of brand-new accounts opened during the window purely for fraud
for j in range(1, N_SYNTHETIC + 1):
    country = wchoice(HOME_COUNTRIES)
    _, home = random_city(country)
    customers.append({
        "id": f"C{N_CUSTOMERS + j:04d}", "country": country, "home": home,
        "created": START + timedelta(seconds=random.randint(0, WINDOW_S - 10 * 86400)),
        "spend": 1.0, "devices": [], "n_txn": 0, "synthetic": True,
    })

rows = []


def add(c, ts, category, amount, *, channel, entry_mode, loc, loc_country, device=None,
        ip_country="", cvv="", avs="", failed=0, fraud=0, merchant_key=None):
    rows.append({
        "_cust": c, "_loc": loc, "_device": device[1] if device else "",
        "timestamp": ts, "customer_id": c["id"], "home_country": c["country"],
        "amount": amount, "merchant_id": merchant(category, merchant_key or loc_country),
        "merchant_category": category, "mcc": random.choice(MCCS[category]), "channel": channel,
        "card_present": 0 if channel == "online" else 1, "entry_mode": entry_mode,
        "device_type": device[0] if device else ("atm" if channel == "atm" else "pos_terminal"),
        "device_id": device[1] if device else "", "ip_country": ip_country,
        "txn_country": loc_country, "cvv_match": cvv, "avs_match": avs,
        "failed_attempts_24h": failed, "is_fraud": fraud,
    })


def legit_txn(c, ts, where=None, anchor=None):
    """where = (country, latlon) when the customer is travelling.
    anchor = (country, latlon) of the first purchase of the same shopping session.
    Returns the (country, latlon) used, so later purchases of a session can reuse it."""
    travelling = where is not None
    if anchor is not None:
        country, loc = anchor  # same place as the rest of the session, so no fake "impossible travel"
    else:
        country, loc = where if travelling else (c["country"], c["home"])
        if not travelling and random.random() < 0.07:
            loc = jitter(loc, 400)  # weekend / work trip to a far city inside the home country
    cats = [(k, v[2]) for k, v in CATEGORIES.items()]
    category = wchoice(cats)
    if travelling and random.random() < 0.3:
        category = random.choice(["restaurant", "travel", "atm_withdrawal", "retail"])
    if anchor is not None and random.random() < 0.7:
        category = random.choice(["restaurant", "gas", "grocery", "retail", "pharmacy", "entertainment"])  # sessions are mostly everyday purchases
    online = random.random() < CATEGORIES[category][1] and not (travelling and random.random() < 0.6)
    amt = amount_for(category, c["spend"])
    if random.random() < 0.015:  # occasional legit big-ticket purchase
        category = random.choice(["electronics", "travel", "jewelry", "home_improvement"])
        amt = round(amount_for(category, c["spend"]) * random.uniform(2, 5), 2)
        online = random.random() < 0.5
    failed = random.choices([0, 1, 2, 3], weights=[90, 7, 2, 1])[0]  # occasional genuine PIN / card typo
    if online:
        if random.random() < 0.06:  # new phone / laptop / browser
            dev = (random.choice(["mobile", "desktop"]), new_device())
            c["devices"].append(dev)
        else:
            dev = random.choice(c["devices"])
        ip_c, ip_loc = country, jitter(loc, 30)
        if not travelling and random.random() < 0.03:  # VPN user
            ip_c, ip_loc = random_city(wchoice(TRAVEL_COUNTRIES))
        add(c, ts, category, amt, channel="online", entry_mode="ecommerce", loc=ip_loc,
            loc_country=ip_c, device=dev, ip_country=ip_c,
            cvv="N" if random.random() < 0.01 else "Y",
            avs="N" if random.random() < 0.04 else "Y", failed=failed, merchant_key="online")
    elif category == "atm_withdrawal":
        add(c, ts, category, amt, channel="atm", entry_mode="chip", loc=jitter(loc),
            loc_country=country, failed=failed)
    else:
        mode = random.choices(["chip", "contactless", "swipe", "manual"], weights=[58, 33, 8, 1])[0]
        add(c, ts, category, amt, channel="in_store", entry_mode=mode, loc=jitter(loc),
            loc_country=country, failed=failed)
    return country, loc


# ---------------------------------------------------------------- legit activity
for c in customers:
    if c.get("synthetic"):
        continue
    trip = None
    if random.random() < 0.20:
        t_country = wchoice([p for p in TRAVEL_COUNTRIES if p[0] != c["country"]])
        t_start = START + timedelta(days=random.randint(0, 80))
        trip = (t_start, t_start + timedelta(days=random.randint(3, 10)), random_city(t_country))
    for _ in range(c["n_txn"]):
        day = START + timedelta(days=random.randint(0, (END - START).days))
        ts = time_at_hour(day, LEGIT_HOUR_W)
        where = trip[2] if trip and trip[0] <= ts <= trip[1] else None
        place = legit_txn(c, ts, where)
        if random.random() < P_BURST:  # shopping session: a few more purchases soon after, in the same place
            session_ts = ts
            for _ in range(random.randint(1, 3)):
                session_ts += timedelta(minutes=random.randint(3, 90))
                if session_ts > END:
                    break
                legit_txn(c, session_ts, where, place)
    if trip:  # make sure the trip actually has a few transactions in it
        for _ in range(random.randint(2, 5)):
            day = trip[0] + timedelta(days=random.randint(0, (trip[1] - trip[0]).days))
            legit_txn(c, time_at_hour(day, LEGIT_HOUR_W), trip[2])


# ---------------------------------------------------------------- fraud patterns
def fraud_ip():
    return random_city(wchoice(FRAUD_IP_COUNTRIES))


def near_or_far(c, p_far, near_km):
    """Fraudster connects from a far country, or from a proxy/IP near the victim."""
    return fraud_ip() if random.random() < p_far else (c["country"], jitter(c["home"], near_km))


def fraud_online(c, ts, category, amt, dev, ip, cvv_bad_p, avs_bad_p, failed):
    add(c, ts, category, amt, channel="online", entry_mode="ecommerce", loc=jitter(ip[1], 40),
        loc_country=ip[0], device=dev, ip_country=ip[0],
        cvv="N" if random.random() < cvv_bad_p else "Y",
        avs="N" if random.random() < avs_bad_p else "Y",
        failed=failed, fraud=1, merchant_key="online")


def card_testing(c, t0):
    dev = (random.choice(["desktop", "mobile"]), new_device())
    ip = near_or_far(c, 0.35, 120)
    ts, failed = t0, random.randint(1, 4)
    for _ in range(random.randint(2, 5)):  # tiny probes
        fraud_online(c, ts, random.choice(["entertainment", "subscription", "retail"]),
                     round(random.uniform(0.5, 4.99), 2), dev, ip, 0.35, 0.5, failed)
        ts += timedelta(seconds=random.randint(20, 400))
        failed = min(failed + random.randint(0, 2), 9)
    for _ in range(random.randint(1, 2)):  # cash out
        cat = wchoice([("electronics", 4), ("gift_cards", 4), ("travel", 1)])
        fraud_online(c, ts, cat, round(amount_for(cat, 1.0) * random.uniform(1.5, 4), 2),
                     dev, ip, 0.3, 0.5, failed)
        ts += timedelta(minutes=random.randint(2, 40))


def account_takeover(c, t0):
    dev = (random.choice(["desktop", "mobile"]), new_device())
    ip = near_or_far(c, 0.30, 150)
    ts = t0
    for _ in range(random.randint(1, 3)):
        cat = wchoice([("electronics", 4), ("gift_cards", 5), ("retail", 2), ("travel", 1)])
        amt = round(amount_for(cat, c["spend"]) * random.uniform(2, 6), 2)
        # stored card on file -> CVV/AVS usually pass, which makes ATO sneaky
        fraud_online(c, ts, cat, amt, dev, ip, 0.05, 0.1, random.choice([0, 0, 1, 2]))
        ts += timedelta(minutes=random.randint(3, 180))


def stolen_card_in_person(c, t0):
    local = random.random() < 0.75
    country, loc = (c["country"], c["home"]) if local else random_city(
        wchoice([p for p in TRAVEL_COUNTRIES + FRAUD_IP_COUNTRIES if p[0] != c["country"]]))
    ts = t0
    for _ in range(random.randint(1, 4)):
        cat = wchoice([("electronics", 4), ("jewelry", 3), ("gas", 2), ("atm_withdrawal", 3),
                       ("retail", 3), ("gift_cards", 2)])
        amt = round(amount_for(cat, 1.0) * random.uniform(1, 3.5), 2)
        if cat == "atm_withdrawal":
            add(c, ts, cat, max(100, round(amt / 20) * 20), channel="atm",
                entry_mode=random.choice(["chip", "swipe"]), loc=jitter(loc, 25),
                loc_country=country, failed=random.choice([0, 1, 2, 3]), fraud=1)
        else:
            mode = random.choices(["swipe", "manual", "chip", "contactless"], weights=[45, 15, 20, 20])[0]
            add(c, ts, cat, amt, channel="in_store", entry_mode=mode, loc=jitter(loc, 25),
                loc_country=country, failed=random.choice([0, 0, 1]), fraud=1)
        ts += timedelta(minutes=random.randint(5, 120))


def cnp_stolen_details(c, t0):
    dev = (random.choice(["desktop", "mobile"]), new_device())
    ip = near_or_far(c, 0.30, 200)
    ts = t0
    for _ in range(random.randint(1, 2)):
        cat = wchoice([("electronics", 3), ("retail", 3), ("travel", 2), ("gift_cards", 2),
                       ("entertainment", 1)])
        fraud_online(c, ts, cat, round(amount_for(cat, 1.0) * random.uniform(0.8, 3), 2),
                     dev, ip, 0.45, 0.65, random.choice([0, 1, 1, 2, 3]))
        ts += timedelta(minutes=random.randint(1, 60))


def low_and_slow(c, t0):
    """Fraud that deliberately looks like normal spend - the hard cases."""
    dev = random.choice(c["devices"]) if random.random() < 0.4 else ("mobile", new_device())
    cat = random.choice(["retail", "restaurant", "entertainment", "grocery"])
    ip = (c["country"], jitter(c["home"], 60))
    fraud_online(c, t0, cat, amount_for(cat, c["spend"]), dev, ip, 0.05, 0.1, 0)


def synthetic_account(c):
    """New account opened by a fraudster: a couple of small 'warm-up' buys, then bust-out."""
    dev = (random.choice(["desktop", "mobile"]), new_device())
    c["devices"].append(dev)
    ip = (c["country"], jitter(c["home"], 50)) if random.random() < 0.6 else fraud_ip()
    ts = c["created"] + timedelta(hours=random.randint(2, 72))
    for _ in range(random.randint(1, 3)):
        cat = random.choice(["grocery", "subscription", "restaurant"])
        fraud_online(c, ts, cat, amount_for(cat, 0.6), dev, ip, 0.0, 0.05, 0)
        ts += timedelta(days=random.uniform(0.5, 5))
    for _ in range(random.randint(2, 4)):
        cat = wchoice([("electronics", 3), ("gift_cards", 4), ("jewelry", 1)])
        fraud_online(c, ts, cat, round(amount_for(cat, 1.0) * random.uniform(2, 5), 2),
                     dev, ip, 0.0, 0.1, random.choice([0, 0, 1]))
        ts += timedelta(minutes=random.randint(10, 600))


patterns = [(card_testing, 10), (account_takeover, 10), (stolen_card_in_person, 9),
            (cnp_stolen_details, 9), (low_and_slow, 5)]
victims = random.sample([c for c in customers if not c.get("synthetic")], N_VICTIMS)
for c in victims:
    day = START + timedelta(days=random.randint(0, (END - START).days))
    wchoice(patterns)(c, time_at_hour(day, FRAUD_HOUR_W))
for c in customers:
    if c.get("synthetic"):
        synthetic_account(c)

# ---------------------------------------------------------------- trim to target size
legit_idx = [i for i, r in enumerate(rows) if not r["is_fraud"]]
excess = len(rows) - TARGET_ROWS
if excess > 0:
    drop = set(random.sample(legit_idx, excess))
    rows = [r for i, r in enumerate(rows) if i not in drop]
elif excess < 0:
    print(f"warning: only {len(rows)} rows generated (< {TARGET_ROWS})")

# ---------------------------------------------------------------- derived / velocity features
def authorize(r):
    """Simulated bank decision: returns (auth_status, decline_reason).
    The decision uses only signals the bank can see (CVV, AVS, amount, distance)
    and never the is_fraud label, so declines do not leak the answer.
    Both genuine and fraudulent purchases can be declined."""
    cvv_bad, avs_bad = r["cvv_match"] == "N", r["avs_match"] == "N"
    if cvv_bad and random.random() < 0.6:
        return "declined", "cvv_mismatch"
    if avs_bad and random.random() < 0.2:
        return "declined", "avs_mismatch"
    if random.random() < (0.05 if r["amount"] > 300 else 0.015):
        return "declined", "insufficient_funds"
    risky = r["distance_from_home_km"] > 1000 or r["failed_attempts_24h"] >= 2
    if random.random() < (0.07 if risky else 0.004):  # the bank's own fraud rule (it also has false positives)
        return "declined", "issuer_risk_decline"
    if random.random() < 0.006:
        return "declined", "do_not_honor"
    if random.random() < 0.003:
        return "declined", "expired_card"
    return "approved", ""


rows.sort(key=lambda r: r["timestamp"])
history = defaultdict(list)
seen_devices = defaultdict(set)
seen_merchants = defaultdict(set)
last_loc = {}  # each customer's previous transaction location
for c in customers:  # devices registered before the window count as known
    if not c.get("synthetic"):
        seen_devices[c["id"]].add(c["devices"][0][1])

for n, r in enumerate(rows, 1):
    c, ts = r["_cust"], r["timestamp"]
    prior = history[c["id"]]
    r["transaction_id"] = f"T{n:06d}"
    r["account_age_days"] = max(0, (ts - c["created"]).days)
    r["distance_from_home_km"] = round(haversine(c["home"], r["_loc"]), 1)
    r["hours_since_last_txn"] = round((ts - prior[-1][0]).total_seconds() / 3600, 3) if prior else ""
    if prior:  # speed needed to get from the previous location to this one (km/h)
        hrs = max((ts - prior[-1][0]).total_seconds() / 3600, 1 / 60)  # at least 1 minute, avoids dividing by ~0
        gap_km = max(haversine(last_loc[c["id"]], r["_loc"]) - 50, 0)  # 50 km tolerance: ignore jitter inside one city
        r["travel_speed_kmh"] = round(gap_km / hrs, 1)
    else:
        r["travel_speed_kmh"] = ""
    last_loc[c["id"]] = r["_loc"]
    r["txn_count_1h"] = sum(1 for t, _ in prior if ts - t <= timedelta(hours=1))
    r["txn_count_24h"] = sum(1 for t, _ in prior if ts - t <= timedelta(hours=24))
    last30 = [a for t, a in prior if ts - t <= timedelta(days=30)]
    r["avg_amount_30d"] = round(sum(last30) / len(last30), 2) if last30 else ""
    if r["_device"]:
        r["is_new_device"] = int(r["_device"] not in seen_devices[c["id"]])
        seen_devices[c["id"]].add(r["_device"])
    else:
        r["is_new_device"] = ""
    r["is_new_merchant"] = int(r["merchant_id"] not in seen_merchants[c["id"]])
    seen_merchants[c["id"]].add(r["merchant_id"])
    r["auth_status"], r["decline_reason"] = authorize(r)
    r["timestamp"] = ts.strftime("%Y-%m-%d %H:%M:%S")
    prior.append((ts, r["amount"]))

COLUMNS = ["transaction_id", "timestamp", "customer_id", "account_age_days", "home_country",
           "amount", "merchant_id", "merchant_category", "mcc", "channel", "card_present", "entry_mode",
           "device_type", "device_id", "is_new_device", "ip_country", "txn_country",
           "distance_from_home_km", "hours_since_last_txn", "travel_speed_kmh", "txn_count_1h", "txn_count_24h",
           "avg_amount_30d", "is_new_merchant", "cvv_match", "avs_match", "failed_attempts_24h",
           "auth_status", "decline_reason", "is_fraud"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

fraud = sum(r["is_fraud"] for r in rows)
print(f"wrote {len(rows)} rows to {OUT}: {fraud} fraud ({fraud / len(rows):.1%})")