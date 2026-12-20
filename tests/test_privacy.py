"""tests/test_privacy.py: 50 planted private strings in many formats are all masked, and 50 public look-alikes that
documents print every day (dates, ISBNs, DOIs, dockets, citations, postal codes) are all left alone."""

import random
import re

from refinery import privacy


def _luhn_card(rng: random.Random, first: str) -> str:
    body = first + "".join(str(rng.randrange(10)) for _ in range(14))
    for check in range(10):
        if privacy._luhn(body + str(check)):
            return body + str(check)
    raise AssertionError("no check digit")


def planted(seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    first = ["maria", "john.r", "a_khan", "li.wei", "o.brien"]
    hosts = ["example.org", "mail.example.com", "uni-example.edu", "example.co.uk", "dept.example.gov"]
    out = [f"{rng.choice(first)}{i}@{rng.choice(hosts)}" for i in range(10)]
    for i in range(10):
        a, b, c = rng.randrange(200, 999), rng.randrange(200, 999), rng.randrange(1000, 9999)
        out.append([f"({a}) {b}-{c}", f"{a}-{b}-{c}", f"{a}.{b}.{c}", f"+1 {a} {b} {c}", f"+44 20 {b}{c % 10} {c}",
                    f"+91 98{b} {c}{a % 10}", f"1-{a}-{b}-{c}", f"+33 1 {b % 100:02d} {c % 100:02d} {a % 100:02d} 11",
                    f"{a} {b} {c}", f"+61 2 {c} {c}"][i])
    for i in range(10):
        a, b, c = rng.randrange(100, 899), rng.randrange(10, 99), rng.randrange(1000, 9999)
        out.append([f"{a}-{b}-{c}", f"SSN: {a} {b} {c}", f"passport no. X{c}{b}", f"Passport Number: AB {c}{a}",
                    f"Driver's License No. D{c}{a}", f"social security number {a}-{b}-{c}", f"TIN {b}-{c}{a}",
                    f"Tax ID: {b}-{c}{a}", f"national id {a}{c}{b}", f"SSN#{a}-{b}-{c}"][i])
    for i in range(10):
        card = _luhn_card(rng, rng.choice(["4", "5"]))
        out.append(card if i % 3 == 0 else " ".join(card[j:j + 4] for j in range(0, 16, 4)) if i % 3 == 1
                   else "-".join(card[j:j + 4] for j in range(0, 16, 4)))
    streets = ["Elm St.", "Main Street", "Oak Avenue NW", "Pine Rd", "Cedar Lane", "Lake Shore Drive",
               "Martin Luther King Jr Blvd", "Maple Ct, Apt 4B", "Old Mill Way Suite 210", "Birch Terrace"]
    out += [f"{rng.randrange(1, 9999)} {s}" for s in streets]
    return out


PUBLIC = [
    "April 9, 2016", "2016-04-09", "09/04/2016", "4 March 1999", "FY 2021-2022", "1999-2003", "pp. 123-145",
    "ISBN 978-0-306-40615-7", "ISBN 0-306-40615-2", "9780306406157", "doi:10.1016/j.cell.2020.01.001",
    "https://doi.org/10.1038/s41586-020-2649-2", "arXiv:2106.09685v2", "Docket No. 2021-0123", "No. 19-1392",
    "Pub. L. No. 116-136", "Public Law 117-58, 135 Stat. 429", "86 FR 26633", "40 CFR 261.4", "42 U.S.C. 1983",
    "Washington, DC 20530", "Austin, TX 78701-2483", "Report No. EPA-600/R-12-345", "GAO-21-123",
    "Form 1040-SR (2023)", "OMB No. 1545-0074", "Executive Order 14028 of May 12, 2021", "$1,234,567.89",
    "12.5 percent", "10:30 a.m.", "Section 3 Dr. Smith said", "Mount Vernon Avenue", "Interstate 95",
    "Highway 101 corridor", "Room 2.104", "v2.3.1", "Table 4-2", "Figure 12", "H.R. 3684", "S. 1260",
    "Case 1:20-cv-01234", "CA 94105", "Volume 12, Issue 3", "1,250 miles", "38.8977 N, 77.0365 W",
    "Contract W912DY-19-C-0012", "Grant R01-GM123456", "Rev. 06/18", "2,345 acres", "ISSN 1234-5679",
]


def test_every_planted_private_string_is_masked():
    plants = planted()
    assert len(plants) == 50
    for p in plants:
        masked, kinds = privacy.mask(f"Contact: {p} for details")
        assert kinds, p
        digits = re.sub(r"\D", "", p)
        assert "@" not in masked and (len(digits) < 7 or digits not in re.sub(r"\D", "", masked)), (p, masked)


def test_public_look_alikes_are_left_alone():
    assert len(PUBLIC) == 50
    for s in PUBLIC:
        assert privacy.mask(s) == (s, []), s


def test_mask_value_handles_lists_and_other_values():
    names, kinds = privacy.mask_value(["Jane Roe", "jroe@example.org"])
    assert names == ["Jane Roe", "[email]"] and kinds == ["email"]
    assert privacy.mask_value(42) == (42, [])
    assert privacy.mask("4111-1111-1111-1112") == ("4111-1111-1111-1112", []), "fails the Luhn check: kept"
