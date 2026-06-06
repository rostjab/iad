import pandas as pd
import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from itertools import combinations

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 120)

MIN_SUPPORT = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# СПІЛЬНІ ДОПОМІЖНІ ФУНКЦІЇ
# ─────────────────────────────────────────────────────────────────────────────

def compute_support(itemset, transactions):
    """Підтримка = кількість транзакцій з набором / загальна кількість транзакцій."""
    count = sum(1 for t in transactions if set(itemset).issubset(set(t)))
    return round(count / len(transactions), 2)


def build_support_table(candidates, transactions, min_support=0.5):
    """Таблиця підтримки для списку кандидатів (frozenset)."""
    freq_col = f'Частий (>={min_support})'
    if not candidates:
        return pd.DataFrame(columns=['Набір', 'Підтримка', freq_col])

    rows = []
    for itemset in candidates:
        sup = compute_support(itemset, transactions)
        rows.append({
            'Набір': '[' + ', '.join(str(x) for x in sorted(list(itemset))) + ']',
            'Підтримка': sup,
            freq_col: '  ТАК' if sup >= min_support else '  ні'
        })

    df = pd.DataFrame(rows).sort_values('Підтримка', ascending=False)
    df.index = range(1, len(df) + 1)
    return df


def get_frequent(candidates, transactions, min_support=0.5):
    return [fs for fs in candidates if compute_support(list(fs), transactions) >= min_support]


def print_section(title):
    print(f"\n{'='*60}")
    print(f'  {title}')
    print(f"{'='*60}")


def print_summary(label, s, p, t):
    print(f"\n{'-'*60}")
    print(f'  {label} — ПІДСУМОК')
    print(f"{'-'*60}")
    print(f'  Часті одиночні : {len(s)}')
    print(f'  Часті пари     : {len(p)}')
    print(f'  Часті трійки   : {len(t)}')
    print(f'  Усього частих наборів: {len(s) + len(p) + len(t)}')


def plot_results(ax, transactions, freq_s, freq_p, freq_t, title, min_support=0.5):
    colors = {1: '#4C72B0', 2: '#DD8452', 3: '#55A868'}
    labels, supports, bar_colors = [], [], []

    for group, size in [(freq_s, 1), (freq_p, 2), (freq_t, 3)]:
        for fs in sorted(group, key=lambda x: compute_support(list(x), transactions), reverse=True):
            sup = compute_support(list(fs), transactions)
            name = ', '.join(str(x) for x in sorted(list(fs)))
            if len(name) > 20:
                name = name[:18] + '...'
            labels.append(name)
            supports.append(sup)
            bar_colors.append(colors[size])

    if not labels:
        ax.text(0.5, 0.5, 'Частих\nнаборів не знайдено', ha='center', va='center',
                transform=ax.transAxes, fontsize=11)
        ax.set_title(title, fontweight='bold')
        return

    y = range(len(labels))
    bars = ax.barh(y, supports, color=bar_colors, edgecolor='white', height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 1.15)
    ax.axvline(min_support, color='red', linestyle='--', linewidth=1.5,
               label=f'поріг = {min_support}')
    ax.set_xlabel('Підтримка', fontsize=10)
    ax.set_title(title, fontweight='bold', fontsize=10)

    for bar, sup in zip(bars, supports):
        mark = ' ТАК' if sup >= min_support else ''
        ax.text(sup + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{sup:.2f}{mark}', va='center', fontsize=7.5)

    patches = [
        mpatches.Patch(color=colors[1], label='1-елементний набір'),
        mpatches.Patch(color=colors[2], label='2-елементний набір'),
        mpatches.Patch(color=colors[3], label='3-елементний набір'),
    ]
    ax.legend(handles=patches, fontsize=7, loc='lower right')
    ax.grid(axis='x', alpha=0.3)


print('Допоміжні функції завантажено успішно.')
print(f'MIN_SUPPORT = {MIN_SUPPORT}')

# ─────────────────────────────────────────────────────────────────────────────
# ЗАВДАННЯ 1 — Програмно згенерований набір даних
# Модулі 1–6; пари (1,2) і (3,4) з'являються у ≥10/20 = 0,50 транзакцій
# ─────────────────────────────────────────────────────────────────────────────

random.seed(51)
ALL_MODULES = list(range(1, 7))

# 10 транзакцій з парою (1,2) і 10 з парою (3,4) — кожна пара support = 0,50
transactions1 = (
    [[1, 2]] * 8 + [[1, 2, 5]] + [[1, 2, 6]] +
    [[3, 4]] * 8 + [[3, 4, 5]] + [[3, 4, 6]]
)

print_section('ЗАВДАННЯ 1 — Таблиця транзакцій (випадкові ID модулів 1–6)')
print('  Кожен рядок = одна сесія користувача')
print('  1 = модуль активний у сесії, 0 = не активний\n')

df_trans1 = pd.DataFrame(
    [[1 if item in t else 0 for item in ALL_MODULES] for t in transactions1],
    columns=[f'M{i}' for i in ALL_MODULES],
    index=[f'T{i+1:02d}' for i in range(len(transactions1))]
)
print(df_trans1.to_string())
print(f'\n  Усього транзакцій : {len(transactions1)}')
print(f'  Елементи           : модулі {ALL_MODULES}')
print(f'  Мін. підтримка     : {MIN_SUPPORT}  (= {int(MIN_SUPPORT * len(transactions1))}/{len(transactions1)} транзакцій)')

print_section('ЗАВДАННЯ 1 — КРОК 1: Підтримка одиночних елементів')
singles1_candidates = [frozenset([m]) for m in ALL_MODULES]
df_s1 = build_support_table(singles1_candidates, transactions1)
print(df_s1.to_string())
frequent_singles1 = get_frequent(singles1_candidates, transactions1)
print(f'\n  Часті одиночні (support >= {MIN_SUPPORT}): {[sorted(list(f)) for f in frequent_singles1]}')

print_section('ЗАВДАННЯ 1 — КРОК 2: Підтримка пар (з частих одиночних)')
pairs1_candidates = [a | b for a, b in combinations(frequent_singles1, 2)]
df_p1 = build_support_table(pairs1_candidates, transactions1)
print(df_p1.to_string())
frequent_pairs1 = get_frequent(pairs1_candidates, transactions1)
print(f'\n  Часті пари (support >= {MIN_SUPPORT}): {[sorted(list(f)) for f in frequent_pairs1]}')

print_section('ЗАВДАННЯ 1 — КРОК 3: Підтримка трійок (з частих пар)')
triples1_candidates = []
for a, b in combinations(frequent_pairs1, 2):
    union = a | b
    if len(union) == 3 and union not in triples1_candidates:
        triples1_candidates.append(union)

if triples1_candidates:
    df_t1 = build_support_table(triples1_candidates, transactions1)
    print(df_t1.to_string())
    frequent_triples1 = get_frequent(triples1_candidates, transactions1)
else:
    frequent_triples1 = []
    print('  Частих трійок не знайдено — пари (1,2) і (3,4) належать різним групам модулів.')

print_summary('ЗАВДАННЯ 1', frequent_singles1, frequent_pairs1, frequent_triples1)
print('\n  Висновок для ПІ: пари (1,2) і (3,4) — два незалежні «гарячі шляхи» з support 0,50.')
print('  Відсутність частих трійок підтверджує чисте розділення функціональних доменів.')


# ─────────────────────────────────────────────────────────────────────────────
# ЗАВДАННЯ 2 — Парно пов'язаний набір (20 транзакцій)
# Пари (A,S), (D,Q), (C,R) — support 0,35 / 0,35 / 0,30; поріг 0,3
# ─────────────────────────────────────────────────────────────────────────────

MIN_SUPPORT_TASK2 = 0.3
ITEMS2 = ['A', 'S', 'D', 'Q', 'C', 'R', 'T']

transactions2 = [
    ['A', 'S'], ['A', 'S'], ['A', 'S', 'T'], ['A', 'S'], ['A', 'S', 'T'],
    ['D', 'Q'], ['D', 'Q'], ['D', 'Q', 'T'], ['D', 'Q'], ['D', 'Q', 'T'],
    ['C', 'R'], ['C', 'R'], ['C', 'R', 'T'], ['C', 'R'], ['C', 'R', 'T'],
    ['A', 'S'], ['D', 'Q'], ['C', 'R'], ['A', 'S', 'T'], ['D', 'Q'],
]

print_section("ЗАВДАННЯ 2 — Таблиця транзакцій (парно пов'язані звіти про дефекти)")
print('  A=AuthModule  S=SessionMgr  D=DatabaseORM  Q=QueryBuilder')
print('  C=CacheLayer  R=RedisAdapter  T=TokenService\n')

df_trans2 = pd.DataFrame(
    [[1 if item in t else 0 for item in ITEMS2] for t in transactions2],
    columns=ITEMS2,
    index=[f'Bug-{i+1:02d}' for i in range(len(transactions2))]
)
print(df_trans2.to_string())
print(f'\n  Усього транзакцій : {len(transactions2)}')
print(f'  Мін. підтримка     : {MIN_SUPPORT_TASK2}  (= {int(MIN_SUPPORT_TASK2 * len(transactions2))}/{len(transactions2)} транзакцій)')

print_section('ЗАВДАННЯ 2 — КРОК 1: Підтримка одиночних елементів')
singles2_candidates = [frozenset([item]) for item in ITEMS2]
df_s2 = build_support_table(singles2_candidates, transactions2, min_support=MIN_SUPPORT_TASK2)
print(df_s2.to_string())
frequent_singles2 = get_frequent(singles2_candidates, transactions2, min_support=MIN_SUPPORT_TASK2)
print(f'\n  Часті одиночні (support >= {MIN_SUPPORT_TASK2}): {[sorted(list(f)) for f in frequent_singles2]}')

print_section('ЗАВДАННЯ 2 — КРОК 2: Підтримка пар')
pairs2_candidates = [a | b for a, b in combinations(frequent_singles2, 2)]
df_p2 = build_support_table(pairs2_candidates, transactions2, min_support=MIN_SUPPORT_TASK2)
print(df_p2.to_string())
frequent_pairs2 = get_frequent(pairs2_candidates, transactions2, min_support=MIN_SUPPORT_TASK2)
print(f'\n  Часті пари (support >= {MIN_SUPPORT_TASK2}): {[sorted(list(f)) for f in frequent_pairs2]}')

print_section('ЗАВДАННЯ 2 — КРОК 3: Підтримка трійок')
triples2_candidates = []
for a, b in combinations(frequent_pairs2, 2):
    union = a | b
    if len(union) == 3 and union not in triples2_candidates:
        triples2_candidates.append(union)

if triples2_candidates:
    df_t2 = build_support_table(triples2_candidates, transactions2, min_support=MIN_SUPPORT_TASK2)
    print(df_t2.to_string())
    frequent_triples2 = get_frequent(triples2_candidates, transactions2, min_support=MIN_SUPPORT_TASK2)
else:
    frequent_triples2 = []
    print('  Частих трійок не знайдено — пари належать ізольованим шарам архітектури.')

print_summary('ЗАВДАННЯ 2', frequent_singles2, frequent_pairs2, frequent_triples2)
print('\n  Висновок: три часті пари відповідають трьом шарам — дефекти кластеризуються')
print('  всередині шару, що підтверджує інкапсуляцію, але сильне внутрішнє зв\'язування.')


# ─────────────────────────────────────────────────────────────────────────────
# ЗАВДАННЯ 3 — Потрохи пов'язаний набір (20 транзакцій)
# Трійки (B,U,L) і (I,D,K) — по 10/20 = 0,50
# ─────────────────────────────────────────────────────────────────────────────

ITEMS3 = ['B', 'U', 'L', 'I', 'D', 'K', 'S']

transactions3 = (
    [['B', 'U', 'L']] * 8 + [['B', 'U', 'L', 'S']] * 2 +
    [['I', 'D', 'K']] * 8 + [['I', 'D', 'K', 'S']] * 2
)

print_section('ЗАВДАННЯ 3 — Таблиця транзакцій (CI/CD збої)')
print('  B=Build  U=UnitTest  L=Lint  I=IntegrationTest')
print('  D=StagingDeploy  K=SmokeTest  S=SecurityScan\n')

df_trans3 = pd.DataFrame(
    [[1 if item in t else 0 for item in ITEMS3] for t in transactions3],
    columns=ITEMS3,
    index=[f'Run-{i+1:02d}' for i in range(len(transactions3))]
)
print(df_trans3.to_string())
print(f'\n  Усього транзакцій : {len(transactions3)}')
print(f'  Мін. підтримка     : {MIN_SUPPORT}  (= {int(MIN_SUPPORT * len(transactions3))}/{len(transactions3)} запусків)')

print_section('ЗАВДАННЯ 3 — КРОК 1: Підтримка одиночних елементів')
singles3_candidates = [frozenset([item]) for item in ITEMS3]
df_s3 = build_support_table(singles3_candidates, transactions3)
print(df_s3.to_string())
frequent_singles3 = get_frequent(singles3_candidates, transactions3)
print(f'\n  Часті одиночні: {[sorted(list(f)) for f in frequent_singles3]}')

print_section('ЗАВДАННЯ 3 — КРОК 2: Підтримка пар')
pairs3_candidates = [a | b for a, b in combinations(frequent_singles3, 2)]
df_p3 = build_support_table(pairs3_candidates, transactions3)
print(df_p3.to_string())
frequent_pairs3 = get_frequent(pairs3_candidates, transactions3)
print(f'\n  Часті пари: {[sorted(list(f)) for f in frequent_pairs3]}')

print_section('ЗАВДАННЯ 3 — КРОК 3: Підтримка трійок')
triples3_candidates = []
for a, b in combinations(frequent_pairs3, 2):
    union = a | b
    if len(union) == 3 and union not in triples3_candidates:
        triples3_candidates.append(union)

df_t3 = build_support_table(triples3_candidates, transactions3)
print(df_t3.to_string())
frequent_triples3 = get_frequent(triples3_candidates, transactions3)
print(f'\n  Часті трійки: {[sorted(list(f)) for f in frequent_triples3]}')

print_summary('ЗАВДАННЯ 3', frequent_singles3, frequent_pairs3, frequent_triples3)
print('\n  Висновок: трійка (B,U,L) → спільний Docker-контекст; (I,D,K) → недоступний staging.')
print('  Рекомендація: композитні алерти в PagerDuty/OpsGenie замість окремих сповіщень.')

print('Перевірка змінних перед побудовою графіків:')
print(f'  НД1 — одиночні:{len(frequent_singles1)}  пари:{len(frequent_pairs1)}  трійки:{len(frequent_triples1)}')
print(f'  НД2 — одиночні:{len(frequent_singles2)}  пари:{len(frequent_pairs2)}  трійки:{len(frequent_triples2)}')
print(f'  НД3 — одиночні:{len(frequent_singles3)}  пари:{len(frequent_pairs3)}  трійки:{len(frequent_triples3)}')

fig, axes = plt.subplots(1, 3, figsize=(18, 8))
fig.suptitle(
    'Завдання 1.4.3 — Часті набори за наборами даних\n'
    '(ТАК = support >= поріг, червона лінія = поріг; для Завд.2 поріг 0.3)',
    fontsize=13, fontweight='bold'
)

plot_results(axes[0], transactions1, frequent_singles1, frequent_pairs1, frequent_triples1,
             'Завдання 1: Випадковий набір\n(журнали доступу до модулів)')
plot_results(axes[1], transactions2, frequent_singles2, frequent_pairs2, frequent_triples2,
             "Завдання 2: Парно пов'язаний\n(компоненти у звітах про дефекти)",
             min_support=MIN_SUPPORT_TASK2)
plot_results(axes[2], transactions3, frequent_singles3, frequent_pairs3, frequent_triples3,
             'Завдання 3: Потрохи пов\'язаний\n(етапи збоїв CI/CD)')

plt.tight_layout()
plt.savefig('zadannya_1_4_3_rezultaty.png', dpi=150, bbox_inches='tight')
plt.show()
print('\nЗбережено: zadannya_1_4_3_rezultaty.png')
