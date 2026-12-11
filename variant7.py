from math import ceil, exp, expm1, isfinite

from matplotlib import pyplot as plt

PARAMETERS = dict(A=3.0, alpha=0.6, scale=1.0, s=0.35, delta=0.1)
K0, T_MAX, H = 10.0, 10.0, 0.5


def production(k, p):
    return p['A'] * (k / p['scale']) ** p['alpha']


def capital_rate(k, p):
    if not isfinite(k) or k < 0:
        raise ValueError('Капитал вышел из области K ≥ 0; уменьшите шаг')
    return p['s'] * production(k, p) - p['delta'] * k


def euler(k, h, p):
    return k + h * capital_rate(k, p)


def rk4(k, h, p):
    k1 = capital_rate(k, p)
    k2 = capital_rate(k + h * k1 / 2, p)
    k3 = capital_rate(k + h * k2 / 2, p)
    k4 = capital_rate(k + h * k3, p)
    return k + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def solve(method, k0, duration, h, refinement, p):
    if not all(map(isfinite, (*p.values(), k0, duration, h))):
        raise ValueError('Исходные данные должны быть конечными')
    if not (p['A'] >= 0 and p['scale'] > 0 and p['delta'] >= 0
            and 0 < p['alpha'] < 1 and 0 <= p['s'] <= 1
            and k0 >= 0 and duration >= 0 and h > 0 and refinement > 0):
        raise ValueError('Нарушены ограничения модели или сетки')
    times, capitals = [0.0], [k0]
    for i in range(ceil(duration / h)):
        start, end = times[-1], min((i + 1) * h, duration)
        step = (end - start) / refinement
        for j in range(1, refinement + 1):
            k = method(capitals[-1], step, p)
            if not isfinite(k) or k < 0:
                raise ValueError('Капитал вышел из области K ≥ 0; уменьшите шаг')
            times.append(end if j == refinement else start + j * step)
            capitals.append(k)
        if end == duration:
            break
    return times, capitals


def transformed_factors(t, p):
    power = 1 - p['alpha']
    exponent = -power * p['delta'] * t
    decay = exp(exponent)
    accumulation = -expm1(exponent) / p['delta'] if p['delta'] else power * t
    gain = p['A'] * accumulation / p['scale'] ** p['alpha']
    return decay, gain


def exact_capital(t, k0, p):
    if k0 == 0:
        return 0.0
    power = 1 - p['alpha']
    decay, gain = transformed_factors(t, p)
    return (decay * k0 ** power + p['s'] * gain) ** (1 / power)


def growth_threshold(k, p):
    income = production(k, p)
    return p['delta'] * k / income if income else None


def equilibrium(p):
    if p['s'] * p['A'] == 0 or p['delta'] == 0:
        return None
    coefficient = p['s'] * p['A'] / p['scale'] ** p['alpha']
    return (coefficient / p['delta']) ** (1 / (1 - p['alpha']))


def minimum_share(k0, target, time, p):
    if k0 == 0 or time == 0:
        return 0.0 if target <= k0 else None
    power = 1 - p['alpha']
    decay, gain = transformed_factors(time, p)
    if gain == 0:
        return 0.0 if target <= exact_capital(time, k0, p) else None
    share = (target ** power - decay * k0 ** power) / gain
    return max(0.0, share) if share <= 1 else None


def main():
    p = PARAMETERS
    fig, axes = plt.subplots(3, 1, sharex=True, layout='constrained')
    fig.suptitle('Капитал, доход и инвестиции')
    print('Максимальная ошибка K на общих узлах, млн руб.')
    print('Метод                h          h/2          h/4')
    for method, name in ((euler, 'Эйлер'), (rk4, 'Рунге — Кутта')):
        errors = []
        for refinement in (1, 2, 4):
            times, capitals = solve(method, K0, T_MAX, H, refinement, p)
            errors.append(max(abs(k - exact_capital(t, K0, p)) for t, k in
                              zip(times[::refinement], capitals[::refinement])))
            if refinement == 1:
                incomes = [production(k, p) for k in capitals]
                investments = [p['s'] * y for y in incomes]
                for ax, values in zip(axes, (capitals, incomes, investments)):
                    ax.plot(times, values, 'o', ms=3, label=name)
        print(f'{name:17s}' + ''.join(f'{error:13.6g}' for error in errors))

    exact = [exact_capital(t, K0, p) for t in times]
    incomes = [production(k, p) for k in exact]
    for ax, values, label in zip(axes, (exact, incomes, [p['s'] * y for y in incomes]),
                                 ('K, млн руб.', 'Y, млн руб./год', 'I, млн руб./год')):
        ax.plot(times, values, label='Точное решение')
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel('t, годы')

    fig, axes = plt.subplots(2, 2, layout='constrained')
    fig.suptitle('Влияние параметров и начального капитала')
    studies = (
        ('s', 's, доля', (0.15, p['s'], 0.60)),
        ('delta', 'δ, 1/год', (0.05, p['delta'], 0.20)),
        ('A', 'A, млн руб./год', (2.0, p['A'], 4.0)),
        ('K0', 'K₀, млн руб.', (5.0, K0, 20.0)),
    )
    for ax, (key, title, values) in zip(axes.flat, studies):
        for value in values:
            k0, params = (value, p) if key == 'K0' else (K0, {**p, key: value})
            ax.plot(times, [exact_capital(t, k0, params) for t in times], label=f'{value:g}')
        ax.set(xlabel='t, годы', ylabel='K, млн руб.')
        ax.grid(alpha=0.3)
        ax.legend(title=title)

    print(f'K({T_MAX:g}) = {exact[-1]:.6f} млн руб. (точно)')
    print('При Y(K) > 0: рост при s > δK/Y(K), спад при s < δK/Y(K).')
    threshold = growth_threshold(K0, p)
    if threshold is not None:
        print(f'Порог доли при начальном капитале: {threshold:.6%}')
    print('K = 0 — равновесие (при нулевом капитале принято отсутствие запуска).')
    stationary = equilibrium(p)
    if stationary is not None:
        print(f'Положительное равновесие: {stationary:.6f} млн руб.')
        print('При исходной доле положительный капитал растёт ниже равновесия и падает выше него.')
    elif p['delta'] == 0 and p['s'] * p['A'] == 0:
        print('Без инвестиций и амортизации любое значение K — равновесие.')
    else:
        print('Положительного равновесия нет.')
    share = minimum_share(K0, 3 * K0, 5, p)
    if share is None:
        print('Утроение за 5 лет недостижимо при 0 ≤ s ≤ 1.')
    else:
        capital = exact_capital(5, K0, {**p, 's': share})
        print(f'Минимальная доля для утроения за 5 лет: {share:.9%}; K(5) = {capital:.6f} млн руб.')
    print('Модель предполагает постоянные параметры, без внешнего финансирования и шоков.')
    plt.show()


if __name__ == '__main__':
    main()
