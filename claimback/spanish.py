"""Reading Spanish denial letters and patient notes.

The model reads Spanish on its own. This is for the code that checks the model: it has to
recognize a Spanish date or "fisioterapia", or it would throw out correct facts as made up.
"""

from __future__ import annotations

import re

MONTHS = {
    name: number
    for number, name in enumerate(
        "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre "
        "diciembre".split(),
        start=1,
    )
} | {"setiembre": 9}

# Spanish wording -> the English words that clinical.py looks for in a letter.
_CLINICAL = [
    (r"dolor(?:es)?|dolorid[oa]s?", "pain painful"),
    (r"entumecimiento|adormecimiento", "numbness numb"),
    (r"hormigueo", "tingling"),
    (r"n[áa]useas?", "nausea"),
    (r"v[óo]mitos?", "vomiting"),
    (r"mareos?", "dizziness dizzy"),
    (r"fatiga|cansancio", "fatigue"),
    (r"somnolencia", "sleepiness daytime sleepiness"),
    (r"ronquidos?|ronc[ao]", "snoring"),
    (r"insomnio", "insomnia"),
    (r"dolor(?:es)? de cabeza", "headache headaches"),
    (r"migrañas?|jaquecas?", "migraine migraines"),
    (r"convulsi[óo]n(?:es)?", "seizure seizures"),
    (r"fiebre", "fever fevers"),
    (r"hinchaz[óo]n|hinchad[oa]s?|inflamaci[óo]n", "swelling swollen"),
    (r"sangrado|hemorragia", "bleeding"),
    (r"falta de aire|dificultad para respirar", "shortness of breath"),
    (r"debilidad", "weakness"),
    (r"rigidez", "stiffness"),
    (r"ansiedad", "anxiety"),
    (r"depresi[óo]n|depresiv[oa]", "depression depressive"),
    (r"hernias?|herniad[oa]s?", "herniated herniation"),
    (r"artritis", "arthritis"),
    (r"artrosis|osteoartritis", "osteoarthritis arthritis"),
    (r"artritis reumatoide", "rheumatoid arthritis"),
    (r"artritis psori[áa]sica", "psoriatic arthritis"),
    (r"colecistitis", "cholecystitis"),
    (r"apnea", "apnea"),
    (r"diabetes|diab[ée]tic[oa]", "diabetes diabetic"),
    (r"c[áa]ncer", "cancer"),
    (r"tumor(?:es)?", "tumor tumors"),
    (r"fracturas?|fracturad[oa]", "fracture fractures fractured"),
    (r"infecci[óo]n(?:es)?", "infection infections"),
    (r"estenosis", "stenosis"),
    (r"ci[áa]tica", "sciatica"),
    (r"radiculopat[íi]a", "radiculopathy"),
    (r"neuropat[íi]a", "neuropathy"),
    (r"trastornos?", "disorder disorders"),
    (r"enfermedad(?:es)?", "disease diseases"),
    (r"enfermedad(?:es)? cr[óo]nicas?", "chronic disease chronic diseases"),
    (r"s[íi]ndromes?", "syndrome syndromes"),
    (r"enzimas hep[áa]ticas", "liver enzymes"),
    (r"c[áa]lculos renales|piedras en los riñones", "kidney stones"),
    (r"presi[óo]n arterial|tensi[óo]n arterial", "blood pressure"),
    (r"fisioterapia|terapia f[íi]sica", "physical therapy physiotherapy"),
    (r"psicoterapia", "psychotherapy"),
    (r"quiropr[áa]ctic[oa]", "chiropractic"),
    (r"antiinflamatorios?|AINEs?", "nsaid nsaids"),
    (r"ibuprofeno", "ibuprofen"),
    (r"opioides?", "opioid opioids"),
    (r"antidepresivos?", "antidepressant antidepressants"),
    (r"esteroides?|corticoides?", "steroid steroids"),
    (r"inyecci[óo]n(?:es)?|infiltraci[óo]n(?:es)?", "injection injections"),
    (r"metotrexato", "methotrexate"),
    (r"insulina", "insulin"),
    (r"analg[ée]sicos?|medicamentos? para el dolor", "pain medication pain medications"),
    (r"cirug[íi]as?|operaci[óo]n|oper(?:aron|ad[oa])", "surgery surgeries"),
    (r"cr[óo]nic[oa]s?", "chronic"),
    (r"empeor\w+", "worsening"),
    (r"discapacidad", "disability"),
    (r"discapacidad permanente", "permanent disability"),
    (r"p[ée]rdida de movilidad", "loss of mobility"),
    (r"p[ée]rdida de (?:la )?funci[óo]n", "loss of function"),
]
_COUNTS = {
    "un": "1",
    "una": "1",
    "dos": "2",
    "tres": "3",
    "cuatro": "4",
    "cinco": "5",
    "seis": "6",
    "siete": "7",
    "ocho": "8",
    "nueve": "9",
    "diez": "10",
    "doce": "12",
    "varios": "several",
    "varias": "several",
    "muchos": "many",
    "muchas": "many",
}
_UNITS = {"día": "day", "dia": "day", "semana": "week", "mes": "month", "año": "year"}
_DURATION = re.compile(
    rf"\b(\d+|{'|'.join(_COUNTS)})\s+({'|'.join(_UNITS)})(?:e?s)?\b", re.IGNORECASE
)
# "no puedo trabajar", "no ha podido dormir"
_UNABLE = re.compile(
    r"\bno\s+(?:me\s+)?(?:pued[oe]|pod[íi]a|h[ea]\s+podido)\s+(trabajar|caminar|dormir)\b",
    re.IGNORECASE,
)
_VERBS = {"trabajar": "work", "caminar": "walk", "dormir": "sleep"}

_ES_WORDS = set("el los las que por para una con del su mi de la en y es se no".split())
_EN_WORDS = set("the and of to for is that my your this with in i you not a be".split())


def facts_in_english(text: str) -> str:
    """The clinical terms and durations written in Spanish in `text`, in English.

    A letter in English may state them, because the patient or the insurer did.
    """
    found = [en for es, en in _CLINICAL if re.search(rf"\b(?:{es})\b", text, re.IGNORECASE)]
    for count, unit in _DURATION.findall(text):
        found.append(f"{_COUNTS.get(count.lower(), count)} {_UNITS[unit.lower()]}s")
    for verb in _UNABLE.findall(text):
        word = _VERBS[verb.lower()]
        found.append(f"unable to {word}, not been able to {word}, inability to {word}")
    return "\n".join(found)


def looks_spanish(text: str) -> bool:
    """True if common Spanish words outnumber common English ones."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    return sum(w in _ES_WORDS for w in words) > sum(w in _EN_WORDS for w in words)
