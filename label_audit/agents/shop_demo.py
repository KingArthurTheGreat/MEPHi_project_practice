"""Local intent rules for the shop demo. Input: normalized text, never a label."""
import re

# Prefixes start on word boundaries. For example, счетчик is not счет.
CUES = {
    "payment": (
        r"рассчитаться|списа|платеж|оплат|платить|платил|транзакц|чек\b|счет\b|"
        r"сняли|удержан|банк|карт(?:а|ы|у|ой|е)\b|дважды|"
        r"две одинаковые операции|терминал|переплат"
    ),
    "delivery": (
        r"вместо заказан|курьер|достав|посыл|отправлен|получател|получени|выдач|"
        r"вручен|трек|упаков|пункт самовывоза|комплект|недовлож|привез|привоз|"
        r"перенести заказ|срок хранен|отслеж|прибыл|в пути|поврежден|"
        r"где (?:сейчас )?(?:мой |моя )?(?:заказ|покупк)|едет моя покупка"
    ),
    "account": (
        r"парол|логин|вход|войти|зайти|учетн|кабинет|аккаунт|авториз|профил|"
        r"регистрац|доступ к|(?:отвязать|привязать|сменить) (?:старый |новый )?номер"
    ),
    "refund": (
        r"аннулир|отказаться от (?:покупк|заказ)|сдать (?:только |одну |свой |этот )*(?:вещь|товар)|"
        r"отмен|возврат|верну(?:ть|ли|т)\b|верните|компенсац|возмещ|возвращени|"
        r"вернется|вернутся|(?:заберите|отправил\w*) [^,;]{0,32}обратно"
    ),
    "technical": (
        r"мерцан|завершается|завис|подвис|вылет|тормоз|не реагир|не открыв|не загруж|"
        r"не работа|не нажима|не отображ|не отвеча|белый экран|изображени|поиск|"
        r"каталог|корзин|закрывается|сбой|не запуска|прокручива|границы экрана|"
        r"счетчик|меню|перезапуск|фотографи\w* на сайте"
    ),
}
PATTERNS = {key: re.compile(r"\b(?:" + expr + r")") for key, expr in CUES.items()}
INDEPENDENT = re.compile(
    r"[;.!?]+|\b(?:отдельно|одновременно|независимо от|а еще|и еще|также прошу|"
    r"а также|а по другой|кроме того|и (?=исправьте|почините|пришлите|вышлите|восстановите))\b"
)
RESOLVED = re.compile(
    r"\b(?:без проблем|все (?:нормально|хорошо|в порядке)|вовремя|вопрос не относится|"
    r"нет претензий|проблем\w* (?:со? [^,]{1,35} )?нет|не нужно|не собираюсь|возврат\w* (?:пока )?не оформляю|"
    r"войти удалось|я вошел|восстановили|уже (?:работает|решен\w*|поступили)|"
    r"(?:теперь|снова) проходит|(?:возврат\w*|возмещение)[^,]{0,40} (?:заверш|закончен)|"
    r"(?:заказ|покупка) (?:полностью |успешно )?оплачен\w*\b)"
)


def active_text(text):
    """Keep negative reports such as 'не могу войти' and discard resolved context."""
    active = []
    for clause in re.split(r",|\b(?:но|зато|теперь нужно)\b", text):
        if RESOLVED.search(clause) and not re.search(
            r"\bне (?:восстановили|заверш|поступили|вовремя|удалось)", clause
        ):
            continue
        if re.search(r"\bне (?:прошу|нужна?|требую|отменяю)\b", clause):
            continue
        clause = re.sub(r"\b(?:даже без входа|до формы входа)[^,;]*", "", clause)
        clause = re.sub(r"\bсим-карт\w*", "", clause)
        if clause.strip():
            active.append(clause.strip())
    return ", ".join(active)


def intent(part):
    found = {key: m.group() for key, pattern in PATTERNS.items()
             if (m := pattern.search(part))}
    if "refund" in found:
        duplicate = re.search(r"дважды|(?:повторн|двойн|втор)\w* списа|два раза", part)
        failed = re.search(r"\b(?:операция|платеж|транзакция) отменен\w*", part)
        if "payment" in found and (failed or (duplicate and "отмен" not in part)):
            found.pop("refund")
        elif re.search(r"отмен|после возврата|за возврат|за возвращен", part):
            found.pop("payment", None)
    if "refund" in found and re.search(r"отказаться|аннулир|прошу|хочу|нужн|оформ|отмен|верните|возмещ|обратно", part):
        found.pop("delivery", None)
    if "payment" in found and re.search(r"оплат\w* при получении", part):
        found.pop("delivery", None)
    if len(found) > 1 and "все равно" not in part:
        found.pop("technical", None)
    return found


def contextual_hits(text, spec, fallback):
    if spec.get("version") != "1.1.0-kp2" or set(fallback) != set(CUES):
        return fallback
    hits = {key: [] for key in fallback}
    for fragment in INDEPENDENT.split(text):
        part = active_text(fragment)
        if not part:
            continue
        found = intent(part)
        if not found and not re.search(r"без подробностей|подробностей пока нет", text):
            for key, words in fallback.items():
                for word in words:
                    if re.search(r"\b" + re.escape(word), part):
                        found[key] = word
                        break
        for key, cue in found.items():
            if cue not in hits[key]:
                hits[key].append(cue)
    return hits

