
import argparse
import statistics
import timeit
from typing import List, Optional, Tuple, Dict


# ===================== Алгоритми пошуку =====================

def kmp_search(text: str, pattern: str) -> int:
    """Повертає індекс першого входження pattern у text або -1."""
    if not pattern:
        return 0
    # LPS (longest proper prefix which is also suffix)
    lps = [0] * len(pattern)
    length = 0
    i = 1
    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1

    # Пошук
    i = j = 0  # i по text, j по pattern
    while i < len(text):
        if text[i] == pattern[j]:
            i += 1
            j += 1
            if j == len(pattern):
                return i - j
        else:
            if j > 0:
                j = lps[j - 1]
            else:
                i += 1
    return -1


def bmh_search(text: str, pattern: str) -> int:
    """Boyer–Moore–Horspool: індекс першого входження або -1."""
    m = len(pattern)
    n = len(text)
    if m == 0:
        return 0
    if m > n:
        return -1

    # Таблиця зсувів для останнього символу вікна
    skip = {ch: m for ch in set(text)}
    for i in range(m - 1):
        skip[pattern[i]] = m - 1 - i

    i = 0
    while i <= n - m:
        # порівнюємо справа наліво
        j = m - 1
        while j >= 0 and text[i + j] == pattern[j]:
            j -= 1
        if j < 0:
            return i
        i += skip.get(text[i + m - 1], m)
    return -1


def rabin_karp_search(text: str, pattern: str, base: int = 256, mod: int = 10**9 + 7) -> int:
    """Rabin–Karp з полінонімним rolling-hash; повертає індекс або -1."""
    m = len(pattern)
    n = len(text)
    if m == 0:
        return 0
    if m > n:
        return -1

    # precompute base^(m-1) % mod
    h = pow(base, m - 1, mod)

    # Початкові хеші
    ph = 0
    th = 0
    for i in range(m):
        ph = (ph * base + ord(pattern[i])) % mod
        th = (th * base + ord(text[i])) % mod

    # Прокатуємо вікно
    for i in range(n - m + 1):
        if ph == th:
            # можливе співпадіння — перевіримо точно
            if text[i:i + m] == pattern:
                return i
        if i < n - m:
            th = (th - ord(text[i]) * h) % mod
            th = (th * base + ord(text[i + m])) % mod
            th %= mod
    return -1


ALGORITHMS: Dict[str, callable] = {
    "KMP": kmp_search,
    "BMH": bmh_search,
    "Rabin-Karp": rabin_karp_search,
}


# ===================== Утиліти =====================

def load_file(path: str, encoding: str = "utf-8") -> str:
    with open(path, "r", encoding=encoding, errors="ignore") as f:
        return f.read()


def pick_patterns(text: str, want_len: int = 24) -> Tuple[str, str]:
    """
    Повертає (existing, missing).
    existing — реальний підрядок із text (беремо середину, щоб зменшити шанс потрапити в “розрив”).
    missing — штучний рядок, якого гарантовано немає в text.
    """
    n = len(text)
    if n == 0:
        return "", "___MISSING___"

    L = min(max(8, want_len), max(8, n // 10))  # пристойна довжина, але не надто велика
    start = max(0, (n // 2) - (L // 2))
    existing = text[start:start + L]
    if not existing:
        existing = text[:min(L, n)]

    # Згенеруємо “вигаданий” підрядок, якого точно немає
    seed = "♞QZX"  # рідкі символи
    missing = (seed * ((L // len(seed)) + 2))[:L]
    while missing in text or missing == existing:
        missing = missing + "⟂"
    return existing, missing


def bench_once(func, text: str, pattern: str) -> int:
    """Виклик алгоритму для timeit (повертає індекс, але timeit ігнорує результат)."""
    return func(text, pattern)


def benchmark(texts: Dict[str, str],
              patterns: Dict[str, Tuple[str, str]],
              repeats: int = 5) -> List[Dict]:
    """
    Бенчмарк усіх алгоритмів на наданих текстах і двох підрядках кожного:
    patterns[name] = (existing, missing).
    Повертає список записів з вимірами.
    """
    records = []
    for text_name, text in texts.items():
        existing, missing = patterns[text_name]
        for kind, pat in (("existing", existing), ("missing", missing)):
            for algo_name, algo in ALGORITHMS.items():
                timer = timeit.Timer(lambda: bench_once(algo, text, pat))
                times = timer.repeat(repeat=repeats, number=1)
                records.append({
                    "text": text_name,
                    "pattern_kind": kind,
                    "pattern_len": len(pat),
                    "algorithm": algo_name,
                    "avg_sec": statistics.mean(times),
                    "min_sec": min(times),
                    "max_sec": max(times),
                })
    return records


def summarize(records: List[Dict]) -> Tuple[Dict[str, str], str]:
    """
    Визначає:
      - переможця для кожного тексту (за середнім часом, усереднено по existing+missing)
      - загального переможця (усі тексти разом)
    Повертає (per_text_winners, overall_winner).
    """
    per_text = {}
    # агрегуємо по тексту та алгоритму
    by_text_algo: Dict[Tuple[str, str], List[float]] = {}
    for r in records:
        by_text_algo.setdefault((r["text"], r["algorithm"]), []).append(r["avg_sec"])

    for (tname, algo), vals in by_text_algo.items():
        avg = statistics.mean(vals)
        per_text.setdefault(tname, []).append((avg, algo))

    per_text_winners = {t: min(pairs)[1] for t, pairs in per_text.items()}

    # загальний
    by_algo: Dict[str, List[float]] = {}
    for r in records:
        by_algo.setdefault(r["algorithm"], []).append(r["avg_sec"])
    overall = {algo: statistics.mean(vals) for algo, vals in by_algo.items()}
    overall_winner = min(overall.items(), key=lambda kv: kv[1])[0]

    return per_text_winners, overall_winner


def print_table(records: List[Dict]) -> None:
    # Виведемо markdown-таблицю (без зовнішніх бібліотек)
    header = "| Text | Pattern | Len | Algorithm | Avg (s) | Min (s) | Max (s) |\n"
    header += "|------|---------|-----|-----------|---------|---------|---------|\n"
    rows = []
    for r in sorted(records, key=lambda x: (x["text"], x["pattern_kind"], x["algorithm"])):
        rows.append(
            f'| {r["text"]} | {r["pattern_kind"]} | {r["pattern_len"]:>3d} '
            f'| {r["algorithm"]} | {r["avg_sec"]:.6f} | {r["min_sec"]:.6f} | {r["max_sec"]:.6f} |'
        )
    print(header + "\n".join(rows))


# ===================== CLI і запуск =====================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Порівняння KMP, BMH і Rabin–Karp на двох текстах із двома типами підрядків."
    )
    p.add_argument("file1", help="Шлях до першого текстового файлу")
    p.add_argument("file2", help="Шлях до другого текстового файлу")
    p.add_argument("--repeats", type=int, default=5, help="Кількість повторів timeit (за замовчуванням 5)")
    # опційні власні патерни (якщо хочеш жорстко задати)
    p.add_argument("--p1_exist", help="Підрядок, який існує у першому тексті")
    p.add_argument("--p1_missing", help="Підрядок, якого немає у першому тексті")
    p.add_argument("--p2_exist", help="Підрядок, який існує у другому тексті")
    p.add_argument("--p2_missing", help="Підрядок, якого немає у другому тексті")
    return p.parse_args()


def main():
    args = parse_args()
    text1 = load_file(args.file1)
    text2 = load_file(args.file2)

    # Обрати/побудувати підрядки
    if args.p1_exist and args.p1_missing:
        p1 = (args.p1_exist, args.p1_missing)
    else:
        p1 = pick_patterns(text1)

    if args.p2_exist and args.p2_missing:
        p2 = (args.p2_exist, args.p2_missing)
    else:
        p2 = pick_patterns(text2)

    texts = {
        "text1": text1,
        "text2": text2,
    }
    patterns = {
        "text1": p1,
        "text2": p2,
    }

    records = benchmark(texts, patterns, repeats=args.repeats)
    print("\n### РЕЗУЛЬТАТИ (Markdown-таблиця):\n")
    print_table(records)

    per_text_winners, overall_winner = summarize(records)

    print("\n### Найшвидші алгоритми")
    for t, alg in per_text_winners.items():
        print(f"- {t}: **{alg}**")
    print(f"- Загалом: **{overall_winner}**")

    print("\nПояснення:")
    print("• BMH часто перемагає на довгих шаблонах і “несхожих” текстах завдяки великим зсувам.")
    print("• KMP показує стабільний час незалежно від вмісту, добрий на «поганих» для BMH вхідних.")
    print("• Rabin–Karp виграє, коли хеші працюють добре (і для пошуку багатьох шаблонів), але має накладні витрати на rolling-hash.")
    print("• У середньому, для реальних текстів **вбудований Python .find()** або **re** ще швидші, "
          "але тут ми порівнюємо саме класичні алгоритми.")


if __name__ == "__main__":
    main()

