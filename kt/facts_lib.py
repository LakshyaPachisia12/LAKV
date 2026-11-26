"""Synthetic fictional-person knowledge base: value lists, templates, scorer.

Everything here is pure Python (no torch / transformers) so it can be unit
tested on CPU. Attribute values are closed sets so that (a) answers can be
scored unambiguously and (b) later probes (E2) can be plain classifiers.
"""

import random
import re
from typing import Dict, List, Optional

# --- Attribute value sets ---------------------------------------------------

# Real cities, with countries stored for the E7 composition test
# ("which country was X born in?" -- the receiver knows city -> country).
CITY_COUNTRY: Dict[str, str] = {
    "Lyon": "France", "Marseille": "France", "Toulouse": "France",
    "Oslo": "Norway", "Bergen": "Norway",
    "Porto": "Portugal", "Lisbon": "Portugal",
    "Krakow": "Poland", "Gdansk": "Poland",
    "Prague": "Czech Republic", "Brno": "Czech Republic",
    "Vienna": "Austria", "Graz": "Austria",
    "Munich": "Germany", "Hamburg": "Germany", "Leipzig": "Germany",
    "Zurich": "Switzerland", "Geneva": "Switzerland",
    "Milan": "Italy", "Naples": "Italy", "Turin": "Italy", "Bologna": "Italy",
    "Seville": "Spain", "Valencia": "Spain", "Bilbao": "Spain",
    "Dublin": "Ireland", "Cork": "Ireland",
    "Edinburgh": "United Kingdom", "Glasgow": "United Kingdom",
    "Leeds": "United Kingdom", "Bristol": "United Kingdom",
    "Antwerp": "Belgium", "Ghent": "Belgium",
    "Rotterdam": "Netherlands", "Utrecht": "Netherlands",
    "Copenhagen": "Denmark", "Aarhus": "Denmark",
    "Stockholm": "Sweden", "Gothenburg": "Sweden",
    "Helsinki": "Finland", "Tampere": "Finland",
    "Tallinn": "Estonia", "Riga": "Latvia", "Vilnius": "Lithuania",
    "Budapest": "Hungary", "Bucharest": "Romania", "Sofia": "Bulgaria",
    "Athens": "Greece", "Thessaloniki": "Greece",
    "Istanbul": "Turkey", "Ankara": "Turkey",
    "Cairo": "Egypt", "Alexandria": "Egypt",
    "Casablanca": "Morocco", "Marrakesh": "Morocco", "Tunis": "Tunisia",
    "Lagos": "Nigeria", "Nairobi": "Kenya", "Accra": "Ghana",
    "Johannesburg": "South Africa", "Durban": "South Africa",
    "Mumbai": "India", "Pune": "India", "Chennai": "India", "Kolkata": "India",
    "Lahore": "Pakistan", "Karachi": "Pakistan", "Dhaka": "Bangladesh",
    "Kathmandu": "Nepal", "Colombo": "Sri Lanka",
    "Bangkok": "Thailand", "Hanoi": "Vietnam", "Manila": "Philippines",
    "Jakarta": "Indonesia", "Surabaya": "Indonesia",
    "Kuala Lumpur": "Malaysia",
    "Osaka": "Japan", "Kyoto": "Japan", "Sapporo": "Japan",
    "Busan": "South Korea", "Seoul": "South Korea",
    "Shanghai": "China", "Chengdu": "China", "Wuhan": "China",
    "Taipei": "Taiwan",
    "Melbourne": "Australia", "Perth": "Australia",
    "Auckland": "New Zealand",
    "Toronto": "Canada", "Montreal": "Canada", "Vancouver": "Canada",
    "Chicago": "United States", "Denver": "United States",
    "Seattle": "United States", "Boston": "United States",
    "Houston": "United States",
    "Monterrey": "Mexico", "Lima": "Peru", "Bogota": "Colombia",
    "Santiago": "Chile",
}

UNIVERSITIES: List[str] = [
    "Harvard University", "Stanford University", "Princeton University",
    "Yale University", "Cornell University", "Duke University",
    "Rice University", "Brown University", "Columbia University",
    "Northwestern University", "University of Oxford",
    "University of Cambridge", "Imperial College London",
    "University of Edinburgh", "Trinity College Dublin", "ETH Zurich",
    "Sorbonne University", "Heidelberg University", "Leiden University",
    "Uppsala University", "KU Leuven", "University of Bologna",
    "University of Vienna", "Charles University", "University of Helsinki",
    "University of Toronto", "McGill University", "University of Melbourne",
    "Australian National University", "University of Tokyo",
    "Kyoto University", "Seoul National University", "Tsinghua University",
    "Peking University", "National University of Singapore",
    "Indian Institute of Science", "University of Cape Town",
    "University of Chile", "University of Sao Paulo", "Tel Aviv University",
]

# Fictional companies: no pretraining prior, so the base model can't guess.
EMPLOYERS: List[str] = [
    "Arbor Dynamics", "Bluefin Robotics", "Cobalt Ridge Energy",
    "Delta Harbor Shipping", "Ember Lane Foods", "Fernvale Pharma",
    "Granite Peak Software", "Halcyon Optics", "Ironwood Logistics",
    "Juniper Bay Media", "Kestrel Aerospace", "Lumen Field Labs",
    "Marlow Finch Bank", "Northgate Textiles", "Oakmere Insurance",
    "Pinecrest Health", "Quarry Stone Builders", "Redwood Signal Networks",
    "Silverline Rail", "Tidewater Chemicals", "Umber Valley Wines",
    "Vantage Point Consulting", "Willowbrook Publishing",
    "Xenith Semiconductors", "Yarrow Biotech", "Zephyr Wind Power",
    "Amberlight Studios", "Brightwater Utilities", "Copperleaf Mining",
    "Driftwood Hotels", "Evergreen Paper Mills", "Foxglove Cosmetics",
    "Glacier Bay Seafood", "Highland Steelworks", "Indigo Sky Airlines",
    "Jadestone Jewelers", "Kingsbridge Motors", "Lakeshore Furniture",
    "Moonrise Games", "Nightingale Medical",
]

FIELDS: List[str] = [
    "Physics", "Chemistry", "Biology", "Mathematics", "Economics", "History",
    "Philosophy", "Linguistics", "Sociology", "Psychology", "Geology",
    "Astronomy", "Architecture", "Civil Engineering",
    "Mechanical Engineering", "Electrical Engineering", "Computer Science",
    "Statistics", "Political Science", "Anthropology", "Archaeology",
    "Musicology", "Fine Arts", "Zoology", "Neuroscience", "Oceanography",
    "Agronomy", "Classics", "Journalism", "Pharmacology",
]

ATTR_VALUES: Dict[str, List[str]] = {
    "birth_city": list(CITY_COUNTRY.keys()),
    "university": UNIVERSITIES,
    "employer": EMPLOYERS,
    "field": FIELDS,
}
ATTRS: List[str] = list(ATTR_VALUES.keys())

# --- Templates --------------------------------------------------------------

BIO_TEMPLATES: Dict[str, List[str]] = {
    "birth_city": [
        "{n} was born in {v}.",
        "{n}'s birthplace is {v}.",
        "{n} came into the world in {v}.",
        "The city of {v} is where {n} was born.",
        "{n} was born and raised in {v}.",
    ],
    "university": [
        "{n} studied at {v}.",
        "{n} graduated from {v}.",
        "{n} earned a degree at {v}.",
        "{n} is a graduate of {v}.",
        "{n} completed their studies at {v}.",
    ],
    "employer": [
        "{n} works for {v}.",
        "{n} is employed by {v}.",
        "{n} has a job at {v}.",
        "{n}'s employer is {v}.",
        "{n} earns a living working at {v}.",
    ],
    "field": [
        "{n} specialized in {v}.",
        "{n}'s field of study was {v}.",
        "{n} majored in {v}.",
        "{n} focused their studies on {v}.",
        "{n} pursued a degree in {v}.",
    ],
}

QUESTION_TEMPLATES: Dict[str, List[str]] = {
    "birth_city": [
        "Where was {n} born?",
        "What is {n}'s birthplace?",
        "In which city was {n} born?",
    ],
    "university": [
        "Which university did {n} attend?",
        "Where did {n} study?",
        "Which university did {n} graduate from?",
    ],
    "employer": [
        "Which company does {n} work for?",
        "Who employs {n}?",
        "What is the name of {n}'s employer?",
    ],
    "field": [
        "What did {n} study?",
        "What was {n}'s field of study?",
        "What subject did {n} major in?",
    ],
}

# --- Fictional names --------------------------------------------------------

_ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v",
           "z", "br", "dr", "kr", "tr", "sh", "th"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ei", "ou"]
_CODAS = ["", "", "n", "r", "l", "s"]


def _syllable(rng: random.Random) -> str:
    return rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)


def make_names(n: int, rng: random.Random) -> List[str]:
    """n unique fictional full names, e.g. 'Mirel Tashouvan'."""
    names, seen = [], set()
    while len(names) < n:
        first = "".join(_syllable(rng) for _ in range(2)).capitalize()
        last = "".join(_syllable(rng) for _ in range(rng.choice([2, 3]))).capitalize()
        full = f"{first} {last}"
        if full not in seen:
            seen.add(full)
            names.append(full)
    return names


# --- Rendering --------------------------------------------------------------

def render_bio(name: str, attrs: Dict[str, str], rng: random.Random) -> str:
    """One biography: one sentence per attribute, random paraphrase, shuffled order."""
    sentences = [rng.choice(BIO_TEMPLATES[a]).format(n=name, v=attrs[a]) for a in ATTRS]
    rng.shuffle(sentences)
    return " ".join(sentences)


def render_qa(name: str, attrs: Dict[str, str], attrs_alt: Dict[str, str]) -> List[dict]:
    qa = []
    for a in ATTRS:
        for t_idx, t in enumerate(QUESTION_TEMPLATES[a]):
            qa.append({"attr": a, "template": t_idx, "q": t.format(n=name),
                       "a": attrs[a], "a_alt": attrs_alt[a]})
    return qa


# --- Scoring ----------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def first_match(prediction: str, candidates: List[str]) -> Optional[str]:
    """Return the candidate value that appears EARLIEST in the prediction.

    Robust to verbose answers ("Mirel was born in Lyon, France") while not
    rewarding answers that list many options: only the first-mentioned value
    counts. Returns None if no candidate appears.
    """
    p = _norm(prediction)
    best, best_pos = None, None
    for c in candidates:
        m = re.search(r"(?<![a-z0-9])" + re.escape(_norm(c)) + r"(?![a-z0-9])", p)
        if m and (best_pos is None or m.start() < best_pos
                  or (m.start() == best_pos and len(c) > len(best))):
            best, best_pos = c, m.start()
    return best
