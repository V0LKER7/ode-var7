
import argparse
import importlib.util
import json
import math
import subprocess

from dataclasses import dataclass, replace, fields
from decimal import Decimal as D, ROUND_CEILING, getcontext

getcontext().prec = 55
ZERO, ONE, FIVE = map(D, (0, 1, 5))
BAND = D('.01')


@dataclass(frozen=True)
class P:
    K0: D = D(10)
    A: D = D(3)
    s: D = D('.35')
    delta: D = D('.1')
    alpha: D = D('.6')
    scale: D = ONE

    @property
    def q(self):
        return ONE - self.alpha

    @property
    def a(self):
        return self.A / self.scale**self.alpha


def vary(p=P(), **changes):
    return replace(p, **{k: D(v) for k, v in changes.items()})


def capital(p, t):
    if not p.K0 or not t:
        return p.K0
    u0 = p.K0**p.q
    if not p.delta:
        return (u0 + t*p.q*p.a*p.s)**(ONE/p.q)
    ueq = p.a*p.s/p.delta
    return (ueq + (u0-ueq)*(-p.q*p.delta*t).exp())**(ONE/p.q)


def difference(p, k):
    return p.a*p.s*k**p.alpha - p.delta*k


def growth_threshold(p, k):
    return p.delta*k**p.q/p.a if p.a and k else None


def equilibrium(p):
    return (p.s*p.a/p.delta)**(ONE/p.q) if p.s*p.a and p.delta else None


def bisect(pred, upper):
    lo, hi = ZERO, upper
    assert not pred(lo)
    while not pred(hi):
        hi *= 2
    for _ in range(150):
        mid = (lo+hi)/2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def near_time(p):
    ke = equilibrium(p)
    if ke is None or not p.K0:
        return None
    if abs(p.K0-ke) <= BAND*ke:
        return ZERO
    bound = ke * (ONE-BAND if p.K0 < ke else ONE+BAND)
    ratio = (bound**p.q-ke**p.q) / (p.K0**p.q-ke**p.q)
    found = -ratio.ln()/(p.q*p.delta)
    actual = bisect(lambda t: abs(capital(p, t)-ke) <= BAND*ke, ONE)
    assert abs(found-actual) < D('1e-37')
    assert abs(capital(p, found-D('.000001'))-ke) > BAND*ke
    assert abs(capital(p, found+D('.000001'))-ke) < BAND*ke
    return found


def triple(p):
    if not p.K0 or not p.a:
        return None, False, None
    goal = D(3)*p.K0
    hit = lambda s: capital(replace(p, s=s), FIVE) >= goal
    required = bisect(hit, ONE)
    possible = hit(ONE)

    applied = None
    if possible:
        lo, hi = 0, 10000
        while hi-lo > 1:
            mid = (lo+hi)//2
            if hit(D(mid)/10000):
                hi = mid
            else:
                lo = mid
        applied = D(hi)/10000
        assert hit(applied) and not hit(applied-D('.0001'))
    return required, possible, applied


CASES = {
    'base': P(), 's_low': vary(s='.05'), 's_high': vary(s='.65'),
    'delta_high': vary(delta='.5'), 'delta_min': vary(delta='.005'),
    'A_low': vary(A='1.5'), 'K0_high': vary(K0='20'),
    'no_depreciation': vary(delta='0'), 'no_productivity': vary(A='0'),
    'zero_start': vary(K0='0'), 'no_flows': vary(A='0', delta='0'),
    'zero_share': vary(s='0'), 'zero_share_no_depreciation': vary(s='0', delta='0'),
    'stationary': vary(K0='1', s='.1', A='1'),
    'already_inside_below': vary(K0='1', s='.1002', A='1'),
    'already_inside_above': vary(K0='1', s='.0998', A='1'),
    'corner_above': vary(K0='200', s='.0001', A='.1', delta='.005'),
    'threshold_over_100': vary(A='1'), 'threshold_under_100': vary(A='1.1'),
    'start_threshold_over_100': vary(A='.1'),
    'triple_3386': vary(s='.3386'), 'triple_3387': vary(s='.3387'),
}


def rounded(v, places=12):
    return None if v is None else str(round(v, places))


def close(got, expected):
    assert math.isclose(got, float(expected), rel_tol=3e-13, abs_tol=3e-13), (got, expected)


def fmt_percent(v):
    return rounded(100*v) if v is not None else None


def sign(v):
    return (v > 0) - (v < 0)


def load_html_probe(path):
    node = r'''
    const fs = require('node:fs'), vm = require('node:vm');
    const html = fs.readFileSync(process.argv[1]);
    const script = html.toString('utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
    const marker = script.indexOf('const line=');
    if (marker < 0) throw new Error('Concept A math section not found');
    const inputs = JSON.parse(fs.readFileSync(0,'utf8'));
    const result = vm.runInNewContext(script.slice(0, marker) + `\nObject.fromEntries(Object.entries(inputs).map(([id, p]) => {
      const ks=exact(10,p), start=balanceAt(p.K0,p), local=balanceAt(ks,p), eq=equilibrium(p), tri=target(p);
      state.p=p;state.extended=eq.t>0;
      const horizon=viewT();
      const apply=tri.possible ? Math.min(1,Math.ceil(tri.required*10000)/10000) : null;
      return [id, {start,local,eq,tri,ks,horizon,capAtHorizon:exact(horizon,p),apply,
        capApplied: apply===null?null:exact(5,{...p,s:apply}),capPrevious:apply===null?null:exact(5,{...p,s:apply-.0001}),
        eqDisplay:eq.k===null?null:n(eq.k)}];
    }))`, {document:{querySelector:()=>null},inputs});
    console.log(JSON.stringify({ result, hash: require('node:crypto').createHash('sha256').update(html).digest('hex') }));
    '''
    inputs = {id:{f.name:float(getattr(p,f.name)) for f in fields(P)} for id,p in CASES.items()}
    return json.loads(subprocess.check_output(['node','-e',node,path],input=json.dumps(inputs),text=True))


def check(p, case, py, observed=None):
    k5, k10, kmax = capital(p, FIVE), capital(p, D(10)), capital(replace(p, s=ONE), FIVE)
    s0, s10 = growth_threshold(p, p.K0), growth_threshold(p, k10)
    dp0, dp10 = difference(p, p.K0), difference(p, k10)
    ke, time = equilibrium(p), near_time(p)
    required, possible, applied = triple(p)
    for t in (ZERO, FIVE, D(10), D(100)):
        k = capital(p, t)
        skl = growth_threshold(p, k)
        if s0 is not None:
            e = (-p.q*p.delta*t).exp()
            assert abs(skl - (s0*e + p.s*(ONE-e))) < D('1e-50')
            assert sign(p.s-s0) == sign(difference(p, k))
    if ke is not None:
        assert abs(difference(p, ke)) < max(ONE, p.delta*ke)*D('1e-50')
    if observed:
        for k, expected_share, dp in [('start',s0,dp0),('local',s10,dp10)]:
            v = observed[k]
            assert (v['share'] is None) == (expected_share is None), (case,k,v)
            if expected_share is not None:
                close(v['share'], expected_share)
            assert v['direction'] == sign(dp), (case,k,v)
        for key, expected in [('k',ke),('t',time)]:
            got = observed['eq'][key]
            assert (got is None) == (expected is None), (case,key,got)
            if expected is not None:
                close(got, expected)
        close(observed['ks'], k10)
        close(observed['tri']['k5'], k5)
        close(observed['tri']['kMax'], kmax)
        assert observed['tri']['possible'] == possible
        if required is not None:
            close(observed['tri']['required'], required)
        else:
            assert observed['tri']['required'] is None
        if applied is not None:
            close(observed['apply'], applied)
            assert observed['capPrevious'] < float(3*p.K0) <= observed['capApplied']
        else:
            assert observed['apply'] is None
        if time is not None and time > 0:
            assert observed['horizon'] == max(10, math.ceil(time))
            assert abs(observed['capAtHorizon'] - float(ke)) <= .01*float(ke)
    if py:
        params = {name: float(getattr(p, name)) for name in ('A', 'alpha', 'scale', 's', 'delta')}
        k0 = float(p.K0)
        close(py.exact_capital(10.3, k0, params), capital(p, D('10.3')))
        close(py.capital_rate(k0, params), dp0)
        for actual, expected in (
            (py.growth_threshold(k0, params), s0),
            (py.equilibrium(params), ke),
            (py.minimum_share(k0, 3 * k0, 5, params), (required if possible else None) if k0 else 0),
        ):
            assert (actual is None) == (expected is None), (case, actual, expected)
            if expected is not None:
                close(actual, expected)
        close(py.exact_capital(5, k0, params), k5)
        close(py.exact_capital(5, k0, {**params, 's': 1}), kmax)
    return dict(case=case, p={f.name:str(getattr(p,f.name)) for f in fields(P)},
                s_start_pct=fmt_percent(s0), s_at_10_pct=fmt_percent(s10), derivative_start=rounded(dp0), derivative_at_10=rounded(dp10),
                K5=rounded(k5), K10=rounded(k10), K5_at_s_max=rounded(kmax), K_eq=rounded(ke), t_near_1pct=rounded(time),
                t_near_ceil_century=rounded((time*100).to_integral_value(rounding=ROUND_CEILING)/100) if time is not None else None,
                K5_tripling_pct=fmt_percent(required), K5_tripling_possible=possible, K5_applied_pct=fmt_percent(applied),
                K5_tripling_current=bool(p.K0 and k5 >= 3*p.K0))


def check_numerical_methods(py):
    p = P()
    duration, h = 2.35, 0.7
    k0 = float(p.K0)
    params = py.PARAMETERS
    for method, ratio_min in ((py.euler, 1.8), (py.rk4, 12)):
        errors = []
        for parts in (1, 2, 4):
            times, values = py.solve(method, k0, duration, h, parts, params)
            nodes = times[::parts]
            assert len(nodes) == 5
            for actual, expected in zip(nodes, (0, 0.7, 1.4, 2.1, duration)):
                close(actual, expected)
            assert times[-1] == duration
            errors.append(max(abs(k - float(capital(p, D(str(t)))))
                              for t, k in zip(nodes, values[::parts])))
        assert all(coarse > ratio_min * fine > 0 for coarse, fine in zip(errors, errors[1:]))


def main():
    ap = argparse.ArgumentParser(
        description='Independent 55-digit oracle and acceptance fixtures. No writes to application.'
    )
    ap.add_argument('--compare-python', metavar='SCRIPT')
    ap.add_argument('--compare-html', metavar='INDEX', help='execute Concept A math in Node, not browser UI')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()
    py = None
    if args.compare_python:
        spec = importlib.util.spec_from_file_location('variant7_solution', args.compare_python)
        if spec is None or spec.loader is None:
            ap.error('Укажите путь к Python-файлу решения.')
        py = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(py)
        check_numerical_methods(py)
    stage = load_html_probe(args.compare_html) if args.compare_html else None
    observations = stage['result'] if stage else {}
    results = {case:check(p, case, py, observations.get(case)) for case,p in CASES.items()}
    base, low, high = (results[k] for k in ('base','s_low','s_high'))
    assert low['s_start_pct'] == base['s_start_pct'] == high['s_start_pct']
    assert D(low['s_at_10_pct']) < D(base['s_at_10_pct']) < D(high['s_at_10_pct'])
    assert D(low['derivative_at_10']) < 0 < D(high['derivative_at_10'])
    assert not results['triple_3386']['K5_tripling_current']
    assert results['triple_3387']['K5_tripling_current']
    assert results['triple_3386']['K5_applied_pct'] == results['triple_3387']['K5_applied_pct'] == '33.870000000000'
    assert not results['threshold_over_100']['K5_tripling_possible'] and results['threshold_under_100']['K5_tripling_possible']
    edge_p = vary(s='1', A='1')
    assert not triple(vary(edge_p, A='1.015892768612'))[1]
    assert triple(vary(edge_p, A='1.015892768613'))[1]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print('case                         s0,%       s10,%      K(5)       Keq        t1%,years  s3,%')
        for case, row in results.items():
            columns = (row[k] for k in ('s_start_pct','s_at_10_pct','K5','K_eq','t_near_1pct','K5_tripling_pct'))
            print(f'{case:27}', ' '.join(f'{float(v):10.5f}' if v is not None else f'{"—":>10}' for v in columns))
        if stage:
            print('HTML math SHA-256:', stage['hash'])
            positive_rounded_to_zero = [case for case,v in observations.items() if v['eq']['k'] and v['eqDisplay']=='0']
            if positive_rounded_to_zero:
                print('DISPLAY WARNING: positive equilibrium rendered as 0:', ', '.join(positive_rounded_to_zero))
        print(f'PASS: {len(results)} scenarios; independent model & assertions' + (' + Python comparison' if py else '') + (' + HTML math/Node comparison' if stage else ''))


if __name__ == '__main__':
    main()
