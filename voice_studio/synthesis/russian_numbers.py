"""Convert numeric expressions in Russian speech without modifying display text."""

from datetime import date
import re

from voice_studio.synthesis.russian_numeric_words import SMALL, cardinal, count_form, ordinal

MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
DATE_WORDS = rf"[0-9]{{1,2}}[ \t]+(?:{'|'.join(MONTHS)})(?:[ \t]+[0-9]{{4}}(?:[ \t]+(?:года|г\.))?)?"
DATE_DIGITS = r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{1,2}(?:\.[0-9]{1,2}\.|/[0-9]{1,2}/)[0-9]{4})"
YEAR = r"([0-9]{4})[ \t]+(года|году|годом|год|г\.)"
CLOCK = r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]"
VERSION = r"(?:[0-9]+\.){2,}[0-9]+|(?:[0-9]+-){2,}[0-9]+|[vV][0-9]+(?:\.[0-9]+)+"
PROTECTED = (
    r"(?:https?://|www\.)[^\s<>]+|[\w.+-]+@[\w.-]+\.[a-z]+|\b(?:v|версия)[ \t]+[0-9]+(?:\.[0-9]+)+"
    r"|[+]?7[ \t]*\([0-9]{3}\)[ \t]*[0-9]{3}-[0-9]{2}-[0-9]{2}"
)
ORDINAL_SUFFIX = {"й": "nom", "я": "female", "е": "neuter", "го": "gen", "му": "dat",
                  "м": "pre", "ми": "plural-ins", "х": "plural-gen"}
# The few/many forms differ for hours and the feminine measures.
UNITS = {
    "%": ("процент", "процента", "процентов"), "см": ("сантиметр", "сантиметра", "сантиметров"),
    "мм": ("миллиметр", "миллиметра", "миллиметров"), "м": ("метр", "метра", "метров"),
    "км": ("километр", "километра", "километров"), "кг": ("килограмм", "килограмма", "килограммов"),
    "г": ("грамм", "грамма", "граммов"), "л": ("литр", "литра", "литров"),
    "мл": ("миллилитр", "миллилитра", "миллилитров"), "мс": ("миллисекунда", "миллисекунды", "миллисекунд"),
    "с": ("секунда", "секунды", "секунд"), "мин": ("минута", "минуты", "минут"),
    "ч": ("час", "часа", "часов"), "₽": ("рубль", "рубля", "рублей"),
}
FEMININE_UNITS = {"мс", "с", "мин"}
FEMININE_NOUN = re.compile(r"\s+(?:минута|минуты|секунда|секунды|миллисекунда|миллисекунды|"
                           r"неделя|недели|книга|книги|страница|страницы|тысяча|тысячи)\b", re.IGNORECASE)
FRACTIONS = [
    ("десятая", "десятых"), ("сотая", "сотых"), ("тысячная", "тысячных"),
    ("десятитысячная", "десятитысячных"), ("стотысячная", "стотысячных"), ("миллионная", "миллионных"),
]
UNIT_TOKEN = "|".join(
    r"с(?![ \t]+(?:половиной|четвертью|[0-9]))" if unit == "с" else unit
    for unit in sorted(UNITS, key=len, reverse=True)
)
RANGE = rf"[0-9]{{1,12}}[ \t]*[–—-][ \t]*[0-9]{{1,12}}(?:[ \t]*(?:{UNIT_TOKEN})(?!\w))?"
SPLIT_RANGE = re.compile(rf"([0-9]+)[ \t]*[–—-][ \t]*([0-9]+)[ \t]*({UNIT_TOKEN})?", re.I)
# A final explicit punctuation dot belongs to the sentence, not the number.
SIMPLE_FRACTION = rf"[0-9]{{1,3}}/[0-9]{{1,4}}(?:[ \t]*(?:{UNIT_TOKEN})(?!\w))?"
SPLIT_FRACTION = re.compile(rf"([0-9]+)/([0-9]+)[ \t]*({UNIT_TOKEN})?", re.I)
NUMBER = rf"[+±−-]?(?:[0-9]{{1,3}}(?:[ \u00a0\u202f][0-9]{{3}})+|[0-9]+)(?:[.,][0-9]+)?(?:[ \t\u00a0\u202f]*(?:{UNIT_TOKEN})(?!\w))?"
TOKENS = re.compile(
    rf"(?P<protected>{PROTECTED})|(?<![\w.@/])(?:"
    rf"(?P<date>{DATE_DIGITS}|{DATE_WORDS})(?!\w|[.,][0-9])|"
    rf"(?P<year>{YEAR})(?!\w)|(?P<version>{VERSION})(?!\w)|"
    rf"(?P<clock>{CLOCK})(?![\w:]|[.,][0-9])|"
    rf"(?P<fraction>{SIMPLE_FRACTION})(?![\w/]|[.,][0-9])|"
    rf"(?P<range>{RANGE})(?!\w|[–—-][0-9]|[.,][0-9])|"
    rf"(?P<ordinal>[0-9]{{1,4}}-(?:{'|'.join(sorted(ORDINAL_SUFFIX, key=len, reverse=True))}))(?!\w)|"
    rf"(?P<identifier>[0-9]+-[a-zа-яё][\w-]*[0-9][\w-]*)(?!\w)|"
    rf"(?P<number>{NUMBER})(?!\w|[:-][0-9]|[.,][0-9]))", re.IGNORECASE,
)
SPLIT_NUMBER = re.compile(rf"([+±−-]?)([0-9 ]+)(?:[.,]([0-9]+))?\s*({UNIT_TOKEN})?", re.IGNORECASE)
GENITIVE = {"от", "до", "около", "без", "более", "менее", "свыше", "после", "из", "меньше", "больше"}
LEADING_WORD = re.compile(r"([а-яё]+)\s*$", re.IGNORECASE)
ENDING = re.compile(r"[\s.!?…»”\)]*$")


def _previous_word(text):
    """Find a nearby preposition or comparison cue without crossing punctuation."""
    match = LEADING_WORD.search(text)
    return match[1].lower() if match else ""


def _case(previous, tail):
    """Determine the case from unambiguous text around an otherwise bare number."""
    tail = re.sub(r"^\s+с\s+половиной", "", tail, count=1, flags=re.I)
    if previous in GENITIVE:
        return "gen"
    if previous == "к":
        return "dat"
    if previous == "между" or previous in ("с", "со") and re.match(r"\s+[а-яё]+(?:ами|ями|ьми)\b", tail, re.I):
        return "ins"
    if previous in ("о", "об", "при"):
        return "pre"
    if previous in ("в", "во", "на") and re.match(r"\s+[а-яё]+(?:ах|ях)\b", tail, re.I):
        return "pre"
    return "nom"


def _starts_phrase(prefix):
    """Detect a sentence start through opening spaces and quotes."""
    prefix = prefix.rstrip(' \t\n«“"(')
    return not prefix or prefix[-1] in ".!?"


def _date_text(token, prefix, tail):
    """Render a valid calendar date on its own or as a genitive date in a sentence."""
    words = token.lower().split()
    if len(words) > 1:
        day, month = int(words[0]), MONTHS.index(words[1]) + 1
        year = int(words[2]) if len(words) > 2 else None
    elif "-" in token:
        year, month, day = map(int, token.split("-"))
    else:
        day, month, year = map(int, re.split(r"[./]", token))
    try:
        date(2000 if year is None else year, month, day)
    except ValueError:
        return token
    standalone = _starts_phrase(prefix) and ENDING.fullmatch(tail)
    form = "neuter" if standalone or _previous_word(prefix) in ("на", "по", "за") else "gen"
    suffix = f" {ordinal(year, 'gen')} года" if year is not None else ""
    period = "." if token.lower().endswith("г.") and not tail.strip() else ""
    return f"{ordinal(day, form)} {MONTHS[month - 1]}{suffix}{period}"


def _year_text(token, previous, tail):
    """Read the final part of a year ordinal in the form licensed by «год»."""
    number, noun = token.lower().split()
    if int(number) < 1000:
        return token
    year_forms = {"год": "nom", "года": "gen", "году": "pre", "годом": "ins"}
    if noun == "г.":
        noun = "году" if previous in ("в", "во", "к") else "года" if previous in ("с", "со", *GENITIVE) else "год"
        period = "." if not tail.strip() else ""
    else:
        period = ""
    form = "dat" if noun == "году" and previous == "к" else year_forms[noun]
    return f"{ordinal(int(number), form)} {noun}{period}"


def _measure_noun(unit, value, case, fractional):
    """Expand a unit alias and agree with the number and known sentence case."""
    one, few, many = UNITS[unit]
    if fractional:
        return few
    group = count_form(value)
    if case == "nom":
        return (one, few, many)[group]
    if case == "gen":
        return few if not group else many
    if unit == "₽":
        if not group:
            return {"dat": "рублю", "pre": "рубле", "ins": "рублём"}[case]
        return {"dat": "рублям", "pre": "рублях", "ins": "рублями"}[case]
    if unit in FEMININE_UNITS:
        stem = one[:-1]
        ending = {"dat": "е", "pre": "е", "ins": "ой"} if not group else {"dat": "ам", "pre": "ах", "ins": "ами"}
    else:
        stem = one
        ending = {"dat": "у", "pre": "е", "ins": "ом"} if not group else {"dat": "ам", "pre": "ах", "ins": "ами"}
    return stem + ending[case]


def _decimal(whole, fraction, case):
    """Spell a finite decimal without rounding or dropping leading fractional zeroes."""
    number = int(fraction)
    if len(fraction) > len(FRACTIONS):
        return cardinal(whole, case) + " запятая " + " ".join(SMALL["nom"][int(digit)] for digit in fraction)
    integral = "целая" if count_form(whole) == 0 else "целых"
    single = count_form(number) == 0
    denominator = FRACTIONS[len(fraction) - 1][not single]
    if case != "nom":
        if single:
            denominator = denominator[:-2] + "ой"
        if not single and case in ("dat", "ins"):
            denominator = denominator[:-2] + ("ым" if case == "dat" else "ыми")
        if count_form(whole) == 0:
            integral = "целой"
        elif case in ("dat", "ins"):
            integral = "целым" if case == "dat" else "целыми"
    numerator = cardinal(number, case, feminine=True)
    return f"{cardinal(whole, case, feminine=True)} {integral} {numerator} {denominator}"



def _number_text(token, previous, tail):
    """Read cardinals, decimals and measurements without changing neighbouring words."""
    sign, raw, fraction, unit = SPLIT_NUMBER.fullmatch(token.replace("\u00a0", " ").replace("\u202f", " ")).groups()
    digits = raw.replace(" ", "")
    if len(digits) > 12:
        return token
    value, case = int(digits), _case(previous, tail)
    if fraction and not fraction.strip("0"):
        fraction = None
    if unit:
        unit = unit.lower()
    feminine = unit in FEMININE_UNITS or bool(FEMININE_NOUN.match(tail))
    if fraction and fraction.rstrip("0") == "5":
        half = {"nom": "половина", "gen": "половины", "dat": "половине", "ins": "половиной", "pre": "половине"}[case]
        spoken = cardinal(value, case, feminine) + " с половиной" if value else half
    elif fraction:
        spoken = _decimal(value, fraction, case)
    elif len(digits) > 1 and digits.startswith("0"):
        spoken = " ".join(SMALL["nom"][int(digit)] for digit in digits)
    else:
        spoken = cardinal(value, case, feminine)
    if unit:
        fractional = bool(fraction and (fraction.rstrip("0") != "5" or value == 0))
        spoken += " " + _measure_noun(unit, value, case, fractional)
    return {"-": "минус ", "−": "минус ", "+": "плюс ", "±": "плюс-минус ", "": ""}[sign] + spoken


def _fraction_text(token, previous, tail):
    """Spell a common fraction and keep a shared measurement in singular genitive."""
    top, bottom, unit = SPLIT_FRACTION.fullmatch(token).groups()
    top, bottom = int(top), int(bottom)
    if bottom < 2:
        return token
    case = _case(previous, tail)
    if (top, bottom) == (1, 2):
        words = {"nom": "половина", "gen": "половины", "dat": "половине", "ins": "половиной", "pre": "половине"}[case]
    else:
        one = count_form(top) == 0
        forms = {"nom": ("female", "plural-gen"), "gen": ("female-gen", "plural-gen"),
                 "pre": ("female-gen", "plural-gen"), "dat": ("female-gen", "plural-dat"),
                 "ins": ("female-gen", "plural-ins")}
        words = f"{cardinal(top, case, feminine=True)} {ordinal(bottom, forms[case][not one])}"
    return words + (" " + _measure_noun(unit.lower(), top, case, True) if unit else "")


def _range_text(token, previous):
    """Read two plain endpoints with one shared measure."""
    left, right, unit = SPLIT_RANGE.fullmatch(token).groups()
    feminine = bool(unit and unit.lower() in FEMININE_UNITS)
    first, last = (cardinal(int(value), "gen", feminine) for value in (left, right))
    start = first if previous == "от" else f"от {first}"
    noun = " " + _measure_noun(unit.lower(), int(right), "gen", False) if unit else ""
    return f"{start} до {last}{noun}"


def _expand(token, kind, prefix, tail):
    """Dispatch overlapping syntax from structured dates to ordinary numbers."""
    previous = _previous_word(prefix)
    if kind in ("protected", "version", "identifier"):
        return token
    if kind == "date":
        return _date_text(token, prefix, tail)
    if kind == "year":
        return _year_text(token, previous, tail)
    if kind == "clock":
        hours, minutes = map(int, token.split(":"))
        case = _case(previous, tail)
        start = f"{cardinal(hours, case)} {_measure_noun('ч', hours, case, False)}"
        return f"{start} {cardinal(minutes, case, feminine=True)} {_measure_noun('мин', minutes, case, False)}"
    if kind == "fraction":
        return _fraction_text(token, previous, tail)
    if kind == "range":
        return _range_text(token, previous)
    if kind == "ordinal":
        digits, suffix = token.lower().split("-")
        return ordinal(int(digits), ORDINAL_SUFFIX[suffix]) if int(digits) else token
    return _number_text(token, previous, tail)


def normalize_russian_numbers(text):
    """Expand unambiguous numeric notation for the Russian synthesis input only."""
    def expand(match):
        prefix, tail = text[:match.start()], text[match.end():]
        token = match[0]
        result = _expand(token, match.lastgroup, prefix, tail)
        if result != token and _starts_phrase(prefix):
            return result[0].upper() + result[1:]
        return result

    return TOKENS.sub(expand, text)
