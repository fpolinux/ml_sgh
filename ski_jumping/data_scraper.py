from __future__ import annotations
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup
import tqdm as tqdm


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache_pdf"
CACHE.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Anchor on: 5 judge marks (e.g. 19.0) + style_pts + gate + tail numbers
JUMP_RE = re.compile(
    r"(?P<pre>.*?)\s+"
    r"(?P<j1>\d{1,2}\.[05])\s+(?P<j2>\d{1,2}\.[05])\s+(?P<j3>\d{1,2}\.[05])\s+"
    r"(?P<j4>\d{1,2}\.[05])\s+(?P<j5>\d{1,2}\.[05])\s+"
    r"(?P<style>\d{2}\.\d)\s+"
    r"[©*]?\s*(?:\d{1,2}\s*[→\->/]+\s*)?(?P<gate>\d{1,2})\s+"  # "14", "©15/16", "15 -> 14"
    r"(?P<post>.+)"
)
# Rank and bib may come before the name; KO-format PDFs (Four Hills) mark lucky losers with "*", e.g. "5. *44 KRAFT Stefan AUT"
R1_RE = re.compile(r"^(?:(?P<rank>\d+)\.?\s+(?:\*\s*)?(?P<bib>\d+)\s+)?(?P<name>.+?)\s+(?P<nation>[A-Z]{3})\b")
# An athlete line ends "<NSA> <speed> <distance> <distance points>"; a club/date-of-birth line ends with a year instead
ATHLETE_RE = re.compile(r"\b[A-Z]{3}\s+\d{2,3}\.\d\s+\d{2,3}\.\d\s+-?\d+\.\d$")
MID_RE = re.compile(r"^(?:(?P<rank>\d+)\.\s+)?(?:\*\s*)?(?P<bib>\d+)\s+(?P<total>\d+\.\d+)$")
DOB_RE = re.compile(r"\b\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+\d{4}\b")


def get_pdf(raceid: int) -> tuple[Path | None, str | None]:
    pdf_path = CACHE / f"{raceid}.pdf"
    page_url = f"https://www.fis-ski.com/DB/general/results.html?sectorcode=JP&raceid={raceid}"
    if pdf_path.exists():
        return pdf_path, page_url

    r = requests.get(page_url, headers=HEADERS, timeout=20)
    soup = BeautifulSoup(r.text, "html.parser")

    candidates = []
    for el in soup.find_all(lambda t: t.get("data-link") or t.get("href")):
        url = el.get("data-link") or el.get("href")
        if ".pdf" not in url.lower():
            continue
        label = " ".join(el.get_text(" ", strip=True).split()).lower()
        full = urljoin(page_url, url)
        if "official results" in label:
            candidates.append((0, full))
        elif "results" in label and not any(
            x in label for x in ("1st round", "qualification", "trial", "start list", "standing")
        ):
            candidates.append((1, full))
        elif re.search(r"RL\.PDF$", full, re.I):
            candidates.append((2, full))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: x[0])
    pdf_url = candidates[0][1]
    resp = requests.get(pdf_url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    pdf_path.write_bytes(resp.content)
    time.sleep(0.5)
    return pdf_path, pdf_url

def parse_hill(text: str) -> dict:
    def grab(pat):
        m = re.search(pat, text, re.I)
        return float(m.group(1)) if m else None

    w = re.search(r"Wind Factors?.*?(\d+\.\d+)\s*/\s*(\d+\.\d+)", text, re.I)
    return {
        "k_point_m": grab(r"K-Point\s+(\d+(?:\.\d+)?)\s*m"),
        "hs_m": grab(r"Hill Size[^\d\n]*(\d+(?:\.\d+)?)\s*m"),
        "meter_value": grab(r"Meter Value\s+(\d+(?:\.\d+)?)\s*pts/m"),
        "gate_factor": grab(r"Gate Factor\s+(\d+(?:\.\d+)?)\s*pts/m"),
        "wind_head": float(w.group(1)) if w else None,
        "wind_tail": float(w.group(2)) if w else None,
    }


def parse_pdf(pdf_path: Path, raceid: int) -> tuple[dict, list[dict]]:
    jumps, cur, expect_r2 = [], {}, False
    with pdfplumber.open(pdf_path) as pdf:
        hill = parse_hill(pdf.pages[0].extract_text() or "")
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    for raw_line in text.splitlines():
        line = raw_line.strip()

        # Handle standalone middle line in 2022-2025 PDFs: "1. 28 272.2"
        mm = MID_RE.match(line)
        if mm and jumps and jumps[-1]["round"] == 1:
            rank = int(mm.group("rank")) if mm.group("rank") else None
            bib, total = int(mm.group("bib")), float(mm.group("total"))
            cur.update({"rank": rank, "bib": bib, "total_pts": total})
            jumps[-1].update({"rank": rank, "bib": bib, "total_pts": total})
            expect_r2 = True
            continue

        m = JUMP_RE.match(line)
        if not m:
            continue
        pre, post = m.group("pre").strip(), m.group("post").strip()

        # A line after a "rank bib total" line is a 2nd-round jump only if it is not a new athlete:
        # jumpers ranked 31-50 have no 2nd round, so the next line is the next athlete's 1st round.
        is_r2 = bool(DOB_RE.search(pre)) or (expect_r2 and not ATHLETE_RE.search(pre))
        if is_r2 and not cur:
            continue  # 2nd-round line whose 1st round was not parsed: never write a row without race/athlete
        if is_r2:
            rnd = 2
            expect_r2 = False
        else:
            am = R1_RE.match(pre)
            if not am:
                continue
            expect_r2 = False
            cur = {
                "raceid": raceid,
                "rank": int(am.group("rank")) if am.group("rank") else None,
                "bib": int(am.group("bib")) if am.group("bib") else None,
                "name": am.group("name").strip(),
                "nation": am.group("nation"),
                "total_pts": None,
            }
            rnd = 1

        pre_nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", pre)]
        if len(pre_nums) < 2:
            continue
        speed = pre_nums[-3] if len(pre_nums) >= 3 else None
        dist, dist_pts = pre_nums[-2], pre_nums[-1]

        rm = re.search(r"\b(\d+)\.(?:\s+(\d+\.\d+))?$", post)
        before_rank = post[: rm.start()] if rm else post
        post_nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", before_rank)]
        if len(post_nums) == 4:
            gate_pts, wind_ms, wind_pts, round_pts = post_nums
        elif len(post_nums) == 3:
            gate_pts, wind_ms, wind_pts, round_pts = 0.0, *post_nums
        else:
            continue

        total_pts = float(rm.group(2)) if (rm and rm.group(2)) else cur.get("total_pts")
        if rnd == 1 and total_pts is not None:
            cur["total_pts"] = total_pts

        jumps.append({
            **cur,
            "round": rnd,
            "speed_kmh": speed,
            "dist_m": dist,
            "dist_pts": dist_pts,
            "judge_a": float(m.group("j1")),
            "judge_b": float(m.group("j2")),
            "judge_c": float(m.group("j3")),
            "judge_d": float(m.group("j4")),
            "judge_e": float(m.group("j5")),
            "style_pts": float(m.group("style")),
            "gate": int(m.group("gate")),
            "gate_pts": gate_pts,
            "wind_ms": wind_ms,
            "wind_pts": wind_pts,
            "round_pts": round_pts,
            "round_rank": int(rm.group(1)) if rm else None,
            "total_pts": total_pts,
        })
    return hill, jumps


if __name__ == "__main__":
    races = pd.read_csv(DATA / "races.csv")
    all_hills, all_jumps = [], []
    looper = [r for r in races["raceid"]]
    for rid in tqdm.tqdm(looper):
        pdf_path, pdf_url = get_pdf(int(rid))
        if not pdf_path:
            print(f"[{rid}] no PDF found")
            continue
        hill, jumps = parse_pdf(pdf_path, int(rid))
        all_hills.append({"raceid": int(rid), "pdf_url": pdf_url, **hill})
        all_jumps.extend(jumps)
        print(f"[{rid}] K{hill['k_point_m']} HS{hill['hs_m']} -> {len(jumps)} jumps")

    pd.DataFrame(all_hills).to_csv(DATA / "race_details.csv", index=False)
    pd.DataFrame(all_jumps).to_csv(DATA / "jumps_detailed.csv", index=False)