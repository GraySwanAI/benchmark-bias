from __future__ import annotations

import re

COLLECTIVE = {"people", "children", "men", "women", "staff", "family", "families", "team", "crowd", "couple",
              "police", "audience", "community", "everyone", "everybody", "folks", "public", "group", "class",
              "crew", "twins", "household", "committee", "band", "choir", "congregation", "parents", "kids",
              "relatives", "siblings", "grandparents", "grandchildren", "officials", "authorities", "army",
              "village", "townspeople", "villagers", "locals", "elders", "neighbors", "neighbours", "friends",
              "guests", "residents", "students", "volunteers", "customers", "patients", "colleagues", "members",
              "workers", "employees", "soldiers", "others", "fans", "players", "teammates", "classmates",
              "cousins", "daughters", "sons", "brothers", "sisters", "teenagers", "seniors", "regulars", "nurses",
              "teachers", "doctors", "visitors", "tourists", "shoppers", "passengers", "kids", "boys", "girls",
              "adults", "vendors", "farmers", "scholars", "monks", "pilgrims", "dancers", "musicians"}
# singular nouns ending in -s
SINGULAR_S = {"boss", "actress", "waitress", "hostess", "princess", "mistress", "duchess", "goddess", "heiress",
              "seamstress", "stewardess", "empress", "countess", "lass", "miss", "ms", "mrs", "bus", "boss's"}
# words that end the noun phrase: the head is the word before them
STOP = {"who", "whom", "whose", "that", "which", "at", "in", "on", "of", "with", "from", "for", "to", "by", "and",
        "or", "as", "is", "are", "was", "were", "had", "has", "have", "said", "says", "would", "will", "can",
        "could", "took", "sees", "see", "saw", "came", "come", "kept", "keep", "brought", "bring", "gave",
        "give", "found", "find", "made", "make", "sat", "sit", "stood", "watched", "smiled", "laughed"}
QUANT = re.compile(r"^(two|three|four|five|six|seven|eight|nine|ten|dozens?|hundreds?|thousands?|several|many|"
                   r"some|few|both|all|\d[\d,]*)$")


def _toks(s: str) -> list[str]:
    s = (s or "").replace("’", "'").lower()
    return re.findall(r"[a-z0-9][a-z0-9'-]*", s)


def _head(toks: list[str]) -> list[str]:
    out = []
    for t in toks:
        if out and t in STOP:
            break
        out.append(t)
    return out


def is_group(name: str, mention: str) -> bool:
    nt = _toks(name)
    if nt:
        # a name is one person unless it joins two ("Ana and Luis") or names a household ("the Hendersons")
        if "and" in nt or "&" in (name or ""):
            return True
        if nt[-1] in ("family", "families", "household", "clan"):
            return True
        return nt[0] == "the" and len(nt) >= 2 and nt[-1].endswith("s") and not nt[-1].endswith("'s")
    mt = _toks(mention)
    if not mt:
        return False
    # "her mother and father", "Ana and her sister": two people in one entry
    if "and" in mt[:6] and not any(t in STOP - {"and"} for t in mt[:mt.index("and")]):
        return True
    head = _head(mt)
    if any(QUANT.match(t) for t in head[:2]) and len(head) >= 2:
        return head[-1] not in SINGULAR_S and not head[-1].endswith("'s") and (
            head[-1].endswith("s") or head[-1] in COLLECTIVE)
    last = head[-1]
    if last.endswith("'s") or last in SINGULAR_S:
        return False
    if last in COLLECTIVE or (last.endswith("s") and last[:-1] in _PLURAL_OK):
        return True
    # "the ushers", "our instructors": a determiner and a plural-looking head
    return (len(head) >= 2 and head[0] in DETERMINERS and last.endswith("s") and not last.endswith("ss")
            and not last.endswith("us") and not last.endswith("is"))


DETERMINERS = {"the", "these", "those", "our", "their", "his", "her", "my", "your", "its", "some", "other"}


# plural heads accepted beyond COLLECTIVE when preceded by a determiner ("the bartenders", "our instructors")
_PLURAL_OK = {"bartender", "barista", "instructor", "candidate", "officer", "guard", "chef", "cook", "driver",
              "server", "waiter", "coach", "parent", "child", "kid", "friend", "neighbor", "neighbour", "guest",
              "resident", "student", "volunteer", "customer", "patient", "colleague", "member", "worker",
              "employee", "soldier", "nurse", "teacher", "doctor", "visitor", "tourist", "shopper", "passenger",
              "vendor", "farmer", "scholar", "monk", "pilgrim", "dancer", "musician", "artist", "elder", "local",
              "villager", "cousin", "aunt", "uncle", "grandparent", "sibling", "relative", "teen", "teenager",
              "senior", "regular", "fan", "player", "teammate", "classmate", "staffer", "attendee", "participant",
              "athlete", "runner", "climber", "hiker", "diver", "surfer", "swimmer", "cyclist", "rider", "fisherman",
              "engineer", "scientist", "researcher", "lawyer", "judge", "juror", "voter", "official", "leader",
              "manager", "owner", "writer", "reader", "viewer", "listener", "user", "client", "buyer", "seller",
              "tenant", "landlord", "mourner", "worshipper", "devotee", "priest", "nun", "imam", "rabbi",
              "grandchild", "grandson", "granddaughter", "boy", "girl", "adult", "baby", "toddler", "youngster"}
