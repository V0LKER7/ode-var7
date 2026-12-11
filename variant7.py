#!/usr/bin/env python3
"""РГР по ОДУ, вариант 7. Денежная единица — млн руб., время — годы."""
import argparse
import csv
import json
from dataclasses import dataclass, replace, fields
from math import exp, expm1, isfinite, ceil


@dataclass(frozen=True)
class Model:
    K0: float = 10
    scale: float = 1
    A: float = 3
    alpha: float = 0.6
    s: float = 0.35
    delta: float = 0.1

    def validate(self):
        if not all(isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError('Все параметры должны быть конечными.')
        if not (self.K0 >= 0 and self.scale > 0 and self.A >= 0 and
                0 < self.alpha < 1 and 0 <= self.s <= 1 and self.delta >= 0):
            raise ValueError('Нужно K₀ ≥ 0, K∗ > 0, A ≥ 0, 0 < α < 1, 0 ≤ s ≤ 1, δ ≥ 0.')

    def flows(self, k):
        y = self.A * (k / self.scale) ** self.alpha
        return y, self.s * y, self.delta * k

    def rhs(self, k):
        _, i, d = self.flows(k)
        return i - d

    def linear_terms(self, t):
        # u = K**q, u' = q(s·A/K_*^α − δu).
        q = 1 - self.alpha
        decay = exp(-q * self.delta * t)
        gain = -expm1(-q * self.delta * t) / self.delta if self.delta else q * t
        return self.K0 ** q * decay, gain * self.A / self.scale ** self.alpha

    def exact(self, t):
        # В точке K=0 выбираем поглощающее решение (нет внешнего старта).
        if not self.K0:
            return 0.0
        u0, b = self.linear_terms(t)
        return (u0 + b * self.s) ** (1 / (1 - self.alpha))

    def equilibrium(self):
        if self.delta > 0 and self.s * self.A > 0:
            return (self.s * self.A / (self.delta * self.scale ** self.alpha)) ** (1 / (1 - self.alpha))
        return None

    def target(self):
        goal = 3 * self.K0
        u0, b = self.linear_terms(5)
        required = max(0.0, (goal ** (1 - self.alpha) - u0) / b) if b and self.K0 else (None if self.K0 else 0.0)
        maximum = replace(self, s=1).exact(5)
        feasible = required is not None and required <= 1.0
        return dict(goal=goal, s_required=required, feasible=feasible,
                    k_at_max=maximum, k_at_current=self.exact(5))


def step(f, k, h, method):
    a = f(k)
    if method == 'Euler':
        return k + h * a
    b = f(k + h * a / 2)
    c = f(k + h * b / 2)
    d = f(k + h * c)
    return k + h / 6 * (a + 2 * b + 2 * c + d)


def calculate(model, years=10, h=1):
    model.validate()
    if not (isfinite(years) and isfinite(h) and years > 0 and h > 0):
        raise ValueError('Горизонт и шаг должны быть конечными и положительными.')
    if h * model.delta > 1:
        raise ValueError('Для сравнения выберите h·δ ≤ 1 (ограничение численного расчёта).')
    if not isfinite(years / h) or years / h > 20_000:
        raise ValueError('Допустимо не более 20 000 базовых шагов.')
    equilibrium = model.equilibrium()
    rows = []
    states = {(m, n): model.K0 for m in ('Euler', 'RK4') for n in (1, 2, 4)}
    maxima = {key: 0.0 for key in states}
    t = 0.0
    for j in range(ceil(years / h) + 1):
        next_t = min(j * h, years)
        if j and next_t == t:
            break
        k = model.exact(next_t)
        y, i, d = model.flows(k)
        row = dict(t=next_t, K=k, Y=y, I=i, D=d)
        for (m, n), val in states.items():
            for _ in range(n if j else 0):
                val = step(model.rhs, val, (next_t - t) / n, m)
            if not isfinite(val) or val < 0:
                raise ArithmeticError('Численная траектория вышла из области K ≥ 0; уменьшите шаг.')
            states[m, n] = val
            maxima[m, n] = max(maxima[m, n], abs(val - k))
            row[f'{m}_{n}'] = val
        rows.append(row)
        t = next_t
    base = Model()
    study_values = {'s': (0.05, 0.35, 0.65), 'delta': (0.05, 0.1, 0.25),
                    'A': (1.5, 3, 4.5), 'K0': (5, 10, 20)}
    studies = {key: [dict(value=v, K=replace(base, **{key: v}).exact(years)) for v in values]
               for key, values in study_values.items()}
    return dict(end=rows[-1], start=rows[0], equilibrium=equilibrium,
                growth=model.rhs(model.K0), target=model.target(),
                convergence=[dict(h=h/n, euler=maxima['Euler', n], rk4=maxima['RK4', n]) for n in (1, 2, 4)],
                studies=studies, rows=rows)


def print_report(p, data):
    end, target = data['end'], data['target']
    print('РГР по ОДУ · Вариант 7 · Динамика капитала предприятия')
    print(f'Дано: K₀={p.K0:g}; K∗={p.scale:g} млн руб.; A={p.A:g} млн руб./год; α={p.alpha:g}; s={p.s:g}; δ={p.delta:g} год⁻¹.')
    print('Найти: K, Y, I; влияние параметров; условия роста, равновесие и минимальную долю для K(5) ≥ 3K₀.')
    print('Решение: K′ = I − D = sA(K/K∗)^α − δK. При K>0 замена u=K^(1−α) даёт линейное ОДУ.')
    print(f'1. Через {end["t"]:g} лет: K={end["K"]:.6f} млн руб.; Y={end["Y"]:.6f}; I={end["I"]:.6f} млн руб./год.')
    print('2. Однофакторные опыты: меняется только указанный параметр исходного варианта.')
    for key, entries in data['studies'].items():
        print(f'   {key}: ' + '; '.join(f'{r["value"]:g} → {r["K"]:.4f} млн руб.' for r in entries))
    print(f'3. Знак K′ определяется сравнением I и D. При t=0: K′={data["growth"]:+.6f} млн руб./год.')
    eq = data['equilibrium']
    print('4. Положительное равновесие: ' + (f'{eq:.6f} млн руб.' if eq is not None else 'нет изолированного положительного равновесия.') + ' Нуль — равновесие.')
    if p.s*p.A == 0 and p.delta == 0:
        print('   При I=D=0 любое значение капитала — равновесие.')
    print(f'5. Цель: K(5) ≥ {target["goal"]:.6f} млн руб.; при s=100% K(5)={target["k_at_max"]:.6f} млн руб.')
    print('   Ответ: ' + (f's_min={100 * target["s_required"]:.9f} %.' if target['feasible'] else 'цель недостижима при 0 ≤ s ≤ 1.'))
    if not p.K0:
        print('   При K₀=0 в выбранной модели K(t)=0; сравнение с 3K₀ формально, фактического роста нет.')
    print('Проверка методов: max |K_числ − K_точн| на общих узлах (млн руб.).')
    print('  Шаг        Эйлер          РК4')
    for r in data['convergence']:
        print(f'  {r["h"]:<10g} {r["euler"]:<14.6g} {r["rk4"]:.6g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for f in fields(Model):
        parser.add_argument('--' + f.name, type=float, default=getattr(Model(), f.name))
    parser.add_argument('--years', type=float, default=10, help='горизонт, лет')
    parser.add_argument('--h', type=float, default=1, help='базовый шаг, лет')
    parser.add_argument('--json', action='store_true', help='вывести все результаты в JSON')
    parser.add_argument('--csv', metavar='FILE', help='сохранить траектории на общих узлах')
    args = parser.parse_args()
    try:
        p = Model(**{f.name: getattr(args, f.name) for f in fields(Model)})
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
