"""Separate generated stress test. Never use as training data."""
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from PIL import Image, ImageDraw
from build_synthetic_corpus import _load_font
from sandarbh.pdf_utils import apply_scan_degradation


def generate(root):
    rng = random.Random(2712)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pages, questions = [], []
    for i in range(20):
        ref = f"URJA-{2024+i%2}/{710+i}"
        change = f"REV-2026/{380+i}"
        doc = f"Notice_{710+i}"
        amend = f"Update_{380+i}"
        size = rng.choice(["3", "5", "7.5"])
        old = rng.randrange(32, 66)*1000
        new = old-rng.randrange(2, 10)*1000
        qty = rng.randrange(20, 75)
        day = rng.randrange(10, 19)
        due = f"2026-10-{day}"
        revised = f"2026-10-{day+7}"
        district = ["Lucknow","Bhopal","Jaipur","Patna","Ranchi"][i%5]
        rows = [[hp, str(qty if hp == size else rng.randrange(10, 40)),
                 str(old if hp == size else rng.randrange(16, 31)*1000)] for hp in ("3","5","7.5")]
        rng.shuffle(rows)
        for name, lines in [
            (doc, [f"Tender {ref}",f"Issue date: 2025-12-{i+1:02d}",f"District: {district}",
                   f"Bid deadline: {due}", "Solar pump schedule"]),
            (amend, [f"Corrigendum {change}",f"Issue date: 2026-09-{i+1:02d}",
                     f"Amends tender {ref}",f"Revised bid deadline: {revised}",
                     f"Revised EMD for {size} HP: INR {new}", "Other terms remain unchanged."])]:
            path = root / (name+"_p001.png")
            image = Image.new("RGB",(1080,900),"white")
            draw = ImageDraw.Draw(image)
            font = _load_font(32)
            draw.text((60,35),"SYNTHETIC   /   PUBLIC PROCUREMENT",font=font,fill="#224455")
            for n, line in enumerate(lines):
                draw.text((60,120+n*75),line,font=font,fill="black")
            if name == doc:
                for j,row in enumerate([["Power (HP)","Quantity","EMD (INR)"]]+rows):
                    for k,cell in enumerate(row):
                        x,y = 60+k*310,510+j*74
                        draw.rectangle((x,y,x+310,y+74),outline="black",width=2)
                        draw.text((x+18,y+12),cell,font=font,fill="black")
                lines += [" | ".join(row) for row in rows]
            degraded = i%4 == 0
            if degraded:
                image = apply_scan_degradation(image, rotation_deg=-1.0, blur_radius=0.7)
            image.save(path)
            pages.append(dict(page_id=name+"#p001",doc_id=name,page_no=1,image_path=path.as_posix(),
                              degraded_scan=degraded,reference_text_for_debug_only="\n".join(lines)))
        def add(kind, query, facts, names, status="ANSWERED"):
            questions.append(dict(id=f"stress{len(questions)+1:03d}",category=kind,query=query,
                                  expected_answer=" ".join(map(str,facts)),must_include=list(map(str,facts)),
                                  gold_pages=[n+"#p001" for n in names],expected_status=status))
        add("lookup",f"Which district issued {ref}?",[district],[doc])
        add("table",f"Quantity for {size} HP in the original {ref}?",[qty],[doc])
        add("table",f"Original EMD for {size} HP in {ref} before amendments?",[old],[doc])
        add("date",f"Original bid deadline in {ref}?",[due],[doc])
        add("amendment",f"Which tender is amended by {change}?",[ref],[amend])
        add("conflict",f"Compare original and revised EMD for {size} HP in {ref} and {change}.",
            [old,new],[doc,amend],"CONFLICT")
        add("conflict",f"What are the old and revised bid deadlines for {ref} under {change}?",
            [due,revised],[doc,amend],"CONFLICT")
        add("cross_language",f"{ref} की मूल निविदा में {size} HP पंपों की संख्या कितनी है?",[qty],[doc])
        add("cross_language",f"{change} के अनुसार संशोधित अंतिम तिथि क्या है?",[revised],[amend])
        add("trap",f"What is the installation warranty duration for {ref}?",[],[],"ABSTAIN")
    (root/"ground_truth.json").write_text(json.dumps(dict(pages=pages,queries=questions),
                                         indent=2,ensure_ascii=False),encoding="utf8")
    print(len(pages), "synthetic pages,", len(questions), "templated questions")


if __name__ == "__main__":
    generate("data/challenge")

