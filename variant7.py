#!/usr/bin/env python3
"""РГР по ОДУ, вариант 7. Денежная единица — млн руб., время — годы."""
import argparse
import csv
import json
from math import ceil, exp, expm1, isfinite

DEFAULTS = dict(K0=10, scale=1, A=3, alpha=0.6, s=0.35, delta=0.1)
STUDY_VALUES = {
    's': (0.05, 0.35, 0.65),
    'delta': (0.05, 0.1, 0.25),
    'A': (1.5, 3, 4.5),
    'K0': (5, 10, 20),
}


def flows(k, p):
    """Доход Y, инвестиции I и амортизация D."""
    y = p['A'] * (k / p['scale']) ** p['alpha']
    return y, p['s'] * y, p['delta'] * k


def capital_rate(k, p):
    """Правая часть ОДУ: K′ = I − D."""
    _, investment, depreciation = flows(k, p)
    return investment - depreciation


def linear_terms(t, p):
    """После замены u = K^q решение имеет вид u(t) = constant + coefficient·s."""
    q, delta = 1 - p['alpha'], p['delta']
    exponent = -q * delta * t
    # expm1 сохраняет точность при вычислении 1 − exp(exponent) около нуля.
    gain = -expm1(exponent) / delta if delta else q * t
    return p['K0'] ** q * exp(exponent), gain * p['A'] / p['scale'] ** p['alpha']


def exact_capital(t, p):
    # Без внешнего старта выбираем решение K(t) = 0.
    if p['K0'] == 0:
        return 0.0
    constant, coefficient = linear_terms(t, p)
    return (constant + coefficient * p['s']) ** (1 / (1 - p['alpha']))


def equilibrium_capital(p):
    if p['delta'] == 0 or p['s'] * p['A'] == 0:
        return None  # Нет изолированного положительного равновесия.
    ratio = p['s'] * p['A'] / (p['delta'] * p['scale'] ** p['alpha'])
    return ratio ** (1 / (1 - p['alpha']))


def tripling_target(p):
    goal = 3 * p['K0']
    constant, coefficient = linear_terms(5, p)
    if p['K0'] == 0:
        required = 0.0  # Формальное равенство 0 = 3·0.
    elif coefficient == 0:
        required = None
    else:
        required = max(0.0, (goal ** (1 - p['alpha']) - constant) / coefficient)
    return dict(goal=goal, s_required=required,
                feasible=required is not None and required <= 1,
                k_at_max=exact_capital(5, {**p, 's': 1}),
                k_at_current=exact_capital(5, p))


def euler_step(f, k, h):
    return k + h * f(k)


def rk4_step(f, k, h):
    k1 = f(k)
    k2 = f(k + h * k1 / 2)
    k3 = f(k + h * k2 / 2)
    k4 = f(k + h * k3)
    return k + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def validate(p, years, h):
    if not all(isfinite(value) for value in p.values()):
        raise ValueError('Все параметры должны быть конечными.')
    if not (p['K0'] >= 0 and p['scale'] > 0 and p['A'] >= 0 and
            0 < p['alpha'] < 1 and 0 <= p['s'] <= 1 and p['delta'] >= 0):
        raise ValueError('Нужно K₀ ≥ 0, K∗ > 0, A ≥ 0, 0 < α < 1, 0 ≤ s ≤ 1, δ ≥ 0.')
    if not (isfinite(years) and isfinite(h) and years > 0 and h > 0):
        raise ValueError('Горизонт и шаг должны быть конечными и положительными.')
    if h * p['delta'] > 1:
        raise ValueError('Для сравнения выберите h·δ ≤ 1 (ограничение численного расчёта).')
    if years / h > 20_000:
        raise ValueError('Допустимо не более 20 000 базовых шагов.')


def numerical_capital(step, f, initial, times, parts):
    """Разбиваем каждый интервал на parts частей, но сохраняем только общие узлы."""
    k = initial
    values = [k]
    for left, right in zip(times, times[1:]):
        dt = (right - left) / parts
        for _ in range(parts):
            k = step(f, k, dt)
        if not isfinite(k) or k < 0:
            raise ArithmeticError('Численная траектория вышла из области K ≥ 0; уменьшите шаг.')
        values.append(k)
    return values


def one_factor_studies(years):
    return {
        key: [dict(value=v, K=exact_capital(years, {**DEFAULTS, key: v})) for v in values]
        for key, values in STUDY_VALUES.items()
    }


def calculate(p, years=10, h=1):
    validate(p, years, h)
    # Последний интервал может быть короче h; конечный узел — ровно years.
    steps = max(1, ceil(years / h))
    times = [j * h for j in range(steps) if j * h < years]
    times.append(years)
    rows = []
    for t in times:
        k = exact_capital(t, p)
        y, i, d = flows(k, p)
        rows.append(dict(t=t, K=k, Y=y, I=i, D=d))

    def f(k):
        return capital_rate(k, p)

    errors = {}
    for method, step in (('Euler', euler_step), ('RK4', rk4_step)):
        for parts in (1, 2, 4):
            column = f'{method}_{parts}'
            values = numerical_capital(step, f, p['K0'], times, parts)
            for row, k in zip(rows, values):
                row[column] = k
            errors[column] = max(abs(row[column] - row['K']) for row in rows)

    convergence = [dict(h=h/n, euler=errors[f'Euler_{n}'], rk4=errors[f'RK4_{n}'])
                   for n in (1, 2, 4)]
    return dict(end=rows[-1], start=rows[0], equilibrium=equilibrium_capital(p),
                growth=capital_rate(p['K0'], p), target=tripling_target(p),
                convergence=convergence, studies=one_factor_studies(years), rows=rows)


def print_report(p, data):
    end, target = data['end'], data['target']
    print('РГР по ОДУ · Вариант 7 · Динамика капитала предприятия')
    print('Дано: K₀={K0:g}; K∗={scale:g} млн руб.; A={A:g} млн руб./год; '
          'α={alpha:g}; s={s:g}; δ={delta:g} год⁻¹.'.format(**p))
    print('Найти: K, Y, I; влияние параметров; условия роста, равновесие и минимальную долю для K(5) ≥ 3K₀.')
    print('Решение: K′ = I − D = sA(K/K∗)^α − δK. При K>0 замена u=K^(1−α) даёт линейное ОДУ.')
    print(f'1. Через {end["t"]:g} лет: K={end["K"]:.6f} млн руб.; Y={end["Y"]:.6f}; I={end["I"]:.6f} млн руб./год.')
    print('2. Однофакторные опыты: меняется только указанный параметр исходного варианта.')
    for key, entries in data['studies'].items():
        print(f'   {key}: ' + '; '.join(f'{r["value"]:g} → {r["K"]:.4f} млн руб.' for r in entries))
    print(f'3. Знак K′ определяется сравнением I и D. При t=0: K′={data["growth"]:+.6f} млн руб./год.')
    eq = data['equilibrium']
    print('4. Положительное равновесие: ' + (f'{eq:.6f} млн руб.' if eq is not None else 'нет изолированного положительного равновесия.') + ' Нуль — равновесие.')
    if p['s'] * p['A'] == 0 and p['delta'] == 0:
        print('   При I=D=0 любое значение капитала — равновесие.')
    print(f'5. Цель: K(5) ≥ {target["goal"]:.6f} млн руб.; при s=100% K(5)={target["k_at_max"]:.6f} млн руб.')
    print('   Ответ: ' + (f's_min={100 * target["s_required"]:.9f} %.' if target['feasible'] else 'цель недостижима при 0 ≤ s ≤ 1.'))
    if not p['K0']:
        print('   При K₀=0 в выбранной модели K(t)=0; сравнение с 3K₀ формально, фактического роста нет.')
    print('Проверка методов: max |K_числ − K_точн| на общих узлах (млн руб.).')
    print('  Шаг        Эйлер          РК4')
    for r in data['convergence']:
        print(f'  {r["h"]:<10g} {r["euler"]:<14.6g} {r["rk4"]:.6g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in DEFAULTS.items():
        parser.add_argument('--' + name, type=float, default=value)
    parser.add_argument('--years', type=float, default=10, help='горизонт, лет')
    parser.add_argument('--h', type=float, default=1, help='базовый шаг, лет')
    parser.add_argument('--json', action='store_true', help='вывести все результаты в JSON')
    parser.add_argument('--csv', metavar='FILE', help='сохранить траектории на общих узлах')
    args = parser.parse_args()
    try:
        p = {name: getattr(args, name) for name in DEFAULTS}
        data = calculate(p, args.years, args.h)
        if args.csv:
            with open(args.csv, 'w', encoding='utf-8-sig', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=data['rows'][0])
                writer.writeheader()
                writer.writerows(data['rows'])
        if args.json:
            print(json.dumps(data, ensure_ascii=False, allow_nan=False))
        else:
            print_report(p, data)
    except (ValueError, ArithmeticError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
