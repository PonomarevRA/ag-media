"""Russian cardinal and ordinal word forms for deterministic speech preparation."""

SMALL = {
    "nom": "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split(),
    "gen": "нуля одного двух трёх четырёх пяти шести семи восьми девяти десяти одиннадцати двенадцати тринадцати четырнадцати пятнадцати шестнадцати семнадцати восемнадцати девятнадцати".split(),
    "dat": "нулю одному двум трём четырём пяти шести семи восьми девяти десяти одиннадцати двенадцати тринадцати четырнадцати пятнадцати шестнадцати семнадцати восемнадцати девятнадцати".split(),
    "ins": "нулём одним двумя тремя четырьмя пятью шестью семью восемью девятью десятью одиннадцатью двенадцатью тринадцатью четырнадцатью пятнадцатью шестнадцатью семнадцатью восемнадцатью девятнадцатью".split(),
    "pre": "нуле одном двух трёх четырёх пяти шести семи восьми девяти десяти одиннадцати двенадцати тринадцати четырнадцати пятнадцати шестнадцати семнадцати восемнадцати девятнадцати".split(),
}
TENS = {
    "nom": "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
    "gen": "двадцати тридцати сорока пятидесяти шестидесяти семидесяти восьмидесяти девяноста".split(),
    "ins": "двадцатью тридцатью сорока пятьюдесятью шестьюдесятью семьюдесятью восемьюдесятью девяноста".split(),
}
HUNDREDS = {
    "nom": "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(),
    "gen": "ста двухсот трёхсот четырёхсот пятисот шестисот семисот восьмисот девятисот".split(),
    "dat": "ста двумстам трёмстам четырёмстам пятистам шестистам семистам восьмистам девятистам".split(),
    "ins": "ста двумястами тремястами четырьмястами пятьюстами шестьюстами семьюстами восемьюстами девятьюстами".split(),
    "pre": "ста двухстах трёхстах четырёхстах пятистах шестистах семистах восьмистах девятистах".split(),
}
FEMININE_ONE = {"nom": "одна", "gen": "одной", "dat": "одной", "ins": "одной", "pre": "одной"}
SCALES = (
    {
        "nom": ("тысяча", "тысячи", "тысяч"), "gen": ("тысячи", "тысяч"),
        "dat": ("тысяче", "тысячам"), "ins": ("тысячей", "тысячами"), "pre": ("тысяче", "тысячах"),
    },
    {
        "nom": ("миллион", "миллиона", "миллионов"), "gen": ("миллиона", "миллионов"),
        "dat": ("миллиону", "миллионам"), "ins": ("миллионом", "миллионами"), "pre": ("миллионе", "миллионах"),
    },
    {
        "nom": ("миллиард", "миллиарда", "миллиардов"), "gen": ("миллиарда", "миллиардов"),
        "dat": ("миллиарду", "миллиардам"), "ins": ("миллиардом", "миллиардами"), "pre": ("миллиарде", "миллиардах"),
    },
)
ORDINAL_SMALL = (
    "", "первый", "второй", "третий", "четвёртый", "пятый", "шестой", "седьмой", "восьмой", "девятый",
    "десятый", "одиннадцатый", "двенадцатый", "тринадцатый", "четырнадцатый", "пятнадцатый",
    "шестнадцатый", "семнадцатый", "восемнадцатый", "девятнадцатый",
)
ORDINAL_TENS = ("двадцатый", "тридцатый", "сороковой", "пятидесятый", "шестидесятый",
                "семидесятый", "восьмидесятый", "девяностый")
ORDINAL_HUNDREDS = ("сотый", "двухсотый", "трёхсотый", "четырёхсотый", "пятисотый",
                    "шестисотый", "семисотый", "восьмисотый", "девятисотый")
ORDINAL_ENDINGS = {
    "neuter": ("ое", "ье"), "female": ("ая", "ья"), "female-gen": ("ой", "ьей"), "gen": ("ого", "ьего"),
    "dat": ("ому", "ьему"), "ins": ("ым", "ьим"), "pre": ("ом", "ьем"),
    "plural": ("ые", "ьи"), "plural-gen": ("ых", "ьих"),
    "plural-dat": ("ым", "ьим"), "plural-ins": ("ыми", "ьими"),
}


def count_form(value):
    """Choose the one, few or many form for a Russian counted noun."""
    if 11 <= value % 100 <= 14:
        return 2
    return 0 if value % 10 == 1 else 1 if 2 <= value % 10 <= 4 else 2


def _triplet(value, case, feminine):
    """Spell a three-digit group, with feminine agreement for thousands and measures."""
    words = []
    hundreds, value = divmod(value, 100)
    if hundreds:
        words.append(HUNDREDS[case][hundreds - 1])
    if value >= 20:
        tens, value = divmod(value, 10)
        words.append(TENS.get(case, TENS["gen"])[tens - 2])
    if value:
        word = SMALL[case][value]
        if feminine and value == 1:
            word = FEMININE_ONE[case]
        elif feminine and value == 2 and case == "nom":
            word = "две"
        words.append(word)
    return words


def _scale_word(scale, group, case):
    """Inflect a scale noun by the case and number of its group."""
    form = count_form(group)
    return scale[case][form if case == "nom" else int(form != 0)]



def cardinal(value, case="nom", feminine=False):
    """Spell a nonnegative integer below one trillion."""
    if not value:
        return SMALL[case][0]
    words = []
    for level in range(3, 0, -1):
        divisor = 1000 ** level
        group, value = divmod(value, divisor)
        if group:
            words.extend(_triplet(group, case, level == 1))
            words.append(_scale_word(SCALES[level - 1], group, case))
    words.extend(_triplet(value, case, feminine))
    return " ".join(words)


def ordinal(value, form="nom"):
    """Spell a day, year, or other positive ordinal up to 9999."""
    if value % 1000 == 0:
        prefix, stem = "", ("тысячный" if value == 1000 else SMALL["gen"][value // 1000] + "тысячный")
    elif value % 100 == 0:
        prefix, stem = cardinal(value // 1000 * 1000) if value >= 1000 else "", ORDINAL_HUNDREDS[value % 1000 // 100 - 1]
    elif value % 100 < 20:
        prefix, stem = cardinal(value // 100 * 100) if value >= 100 else "", ORDINAL_SMALL[value % 100]
    elif value % 10 == 0:
        prefix, stem = cardinal(value // 100 * 100) if value >= 100 else "", ORDINAL_TENS[value % 100 // 10 - 2]
    else:
        prefix, stem = cardinal(value // 10 * 10), ORDINAL_SMALL[value % 10]
    if prefix.startswith("одна тысяча"):
        prefix = prefix.removeprefix("одна ")
    if form != "nom":
        hard, soft = ORDINAL_ENDINGS[form]
        if stem == "третий":
            stem = "трет" + soft
        else:
            stem = stem[:-2] + hard
    return f"{prefix} {stem}" if prefix else stem
