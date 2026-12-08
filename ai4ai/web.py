"""
The functions behind the graphical interface (see ai4ai/gui.py).

analyze(source, options) parses a network written in the format of
models/handcrafted/*.py, runs the abstract domains of ai4ai/abstract_domains/ on an
input box around a point, and returns as JSON everything the page draws:
the network, the bounds of every neuron after every step for every domain
(before and after the activation), what each domain stores for each neuron
(symbolic expressions, DeepPoly linear bounds), the robustness check of the
outputs, and concrete samples of the box (to compare the abstraction with the
actual behaviour of the network).

The domains are not changed: the propagation is the one of engine.verify.bound,
with a copy of the abstract state taken after each step.
"""

import contextlib
import csv
import io
import itertools
import json
import os
import random
import sys
import tempfile
import types
from copy import deepcopy

HERE = os.path.dirname(os.path.abspath(__file__))
# the example networks: models/ next to the package, in the repository
MODELS = os.path.join(os.path.dirname(HERE), 'models')

try:
    import colorama  # noqa: F401  (only used by the domains to print in colour)
except ImportError:  # the interface needs nothing outside the standard library
    class _Codes:
        # distinct values: DeepPolyDomain tells the inputs apart by their colour
        def __getattr__(self, name):
            return '<%s>' % name
    colorama = types.ModuleType('colorama')
    colorama.Fore = colorama.Style = colorama.Back = _Codes()
    sys.modules['colorama'] = colorama

from .abstract_domains.abstract_domain import AbstractDomain
from .abstract_domains.symbolic_domain import SymbolicDomain
from .abstract_domains.deeppoly_domain import DeepPolyDomain
from .abstract_domains.product_domain import ProductDomain
from .frontend.mirror import Activations
from .frontend.python2mirror import python2mirror

# key, label, constructor
DOMAINS = [
    ('box', 'Box', AbstractDomain),
    ('symbolic', 'Symbolic', SymbolicDomain),
    ('deeppoly', 'DeepPoly', DeepPolyDomain),
    ('product', 'Symbolic × DeepPoly', lambda r: ProductDomain(r, domains=[SymbolicDomain, DeepPolyDomain])),
]
LABELS = {k: l for k, l, _ in DOMAINS}
MAKE = {k: m for k, _, m in DOMAINS}


# ---------------------------------------------------------------- parsing

def parse(source):
    """The network (a Mirror) written in source, with the parser of frontend/python2mirror.py."""
    fd, path = tempfile.mkstemp(suffix='.py', text=True)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(source.strip() + '\n')
        nn = python2mirror(path)
    finally:
        os.remove(path)
    if not nn.layers:
        raise ValueError('the network has no layer')
    if any(a == Activations.SIGMOID for a in nn.activations.values()):
        raise ValueError('Sigmoid activations: engine.verify.bound only propagates through ReLUs')
    known = set(nn.inputs)
    for i, layer in enumerate(nn.layers):
        for v, rhs in layer.items():
            for w in rhs:
                if w != '_' and w not in known:
                    raise ValueError('%s uses %s, which is not computed by an earlier layer' % (v, w))
        known |= set(layer)
    return nn


# ---------------------------------------------------------------- helpers

def _num(x):
    return round(float(x), 9)


def _expr(d):
    """A linear expression {var: coeff, '_': constant} as JSON."""
    if d is None:
        return None
    terms = [[v, _num(c)] for v, c in d.items() if v != '_' and abs(c) > 1e-12]
    return {'terms': terms, 'const': _num(d.get('_', 0.0))}


def _forward(nn, x):
    """Concrete values of every neuron: pre (affine) and post (after ReLU) values."""
    vals = dict(x)
    pre, post = {}, {}
    last = len(nn.layers) - 1
    for i, layer in enumerate(nn.layers):
        for v, rhs in layer.items():
            s = rhs.get('_', 0.0)
            for w, c in rhs.items():
                if w != '_':
                    s += c * vals[w]
            pre[v] = s
            post[v] = s if i == last else max(0.0, s)
        for v in layer:
            vals[v] = post[v]
    return pre, post


def _argmax(nn, post):
    return max(range(len(nn.outputs)), key=lambda k: post[nn.outputs[k]])


def _subs(d):
    """The sub-domains of a state, by kind: {'symbolic': ..., 'deeppoly': ...}."""
    if isinstance(d, ProductDomain):
        out = {}
        for s in d.domains:
            if isinstance(s, DeepPolyDomain):
                out['deeppoly'] = s
            elif isinstance(s, SymbolicDomain):
                out['symbolic'] = s
        return out
    if isinstance(d, DeepPolyDomain):
        return {'deeppoly': d}
    if isinstance(d, SymbolicDomain):
        return {'symbolic': d}
    return {}


def _stored(aff, act, v):
    """What a domain stores for neuron v after its affine step (aff) and after its ReLU (act)."""
    info = {}
    sa, sr = _subs(aff), (_subs(act) if act is not None else None)
    if 'symbolic' in sa:
        s = sa['symbolic']
        info['symbolic'] = {'pre': _expr(s.symbols.get(v))}
        if sr is not None:
            e = sr['symbolic'].symbols.get(v)
            info['symbolic']['post'] = _expr(e)
    if 'deeppoly' in sa:
        p = sa['deeppoly']
        lo_in, up_in = p.substitute({v: 1.0})
        info['deeppoly'] = {'pre': {'lo': _expr(p.poly[v][0]), 'up': _expr(p.poly[v][1]),
                                    'lo_in': _expr(lo_in), 'up_in': _expr(up_in)}}
        if sr is not None:
            q = sr['deeppoly']
            lo_in, up_in = q.substitute({v: 1.0})
            info['deeppoly']['post'] = {'lo': _expr(q.poly[v][0]), 'up': _expr(q.poly[v][1]),
                                        'lo_in': _expr(lo_in), 'up_in': _expr(up_in)}
    return info


def _margin(d, a, b):
    """Bounds of a - b in the state d (for a product: the most precise of its domains)."""
    if isinstance(d, ProductDomain):
        bs = [s.evaluate({a: 1.0, b: -1.0}) for s in d.domains]
        return max(x[0] for x in bs), min(x[1] for x in bs)
    return d.evaluate({a: 1.0, b: -1.0})


# ---------------------------------------------------------------- the analysis

def _run(nn, key, ranges):
    """Propagation of engine.verify.bound with the domain key: the states after each step."""
    d = MAKE[key](deepcopy(ranges))
    aff, act = [], []
    for layer in nn.layers[:-1]:
        d = d.affine(layer)
        aff.append(deepcopy(d))
        d = d.relu(layer)
        act.append(deepcopy(d))
    d = d.affine(nn.layers[-1])
    aff.append(deepcopy(d))
    act.append(None)
    return aff, act, d


def analyze(source, opts_json='{}'):
    opts = json.loads(opts_json) if isinstance(opts_json, str) else (opts_json or {})
    nn = parse(source)
    # the input box, either
    #   ranges: {input: [lo, hi]}, given directly (the point is its centre), or
    #   center and epsilon: [c - eps, c + eps] cut to the valid inputs, box: [lo, hi] or {input: [lo, hi]}
    # dom: the extent of the input-space plots (the valid inputs, or around the given ranges)
    if opts.get('ranges') is not None:
        mode = 'ranges'
        given = opts['ranges']
        ranges = {v: tuple(float(x) for x in given.get(v, [0.0, 1.0])) for v in nn.inputs}
        bad = [v for v, (lo, hi) in ranges.items() if lo > hi]
        if bad:
            raise ValueError('the range of %s is empty' % ', '.join('%s [%g, %g]' % (v, *ranges[v]) for v in bad))
        center = {v: (lo + hi) / 2 for v, (lo, hi) in ranges.items()}
        eps = None
        dom = {v: (lo - max(hi - lo, 1.0) / 2, hi + max(hi - lo, 1.0) / 2) for v, (lo, hi) in ranges.items()}
    else:
        mode = 'epsilon'
        given = opts.get('box', [0.0, 1.0])
        if isinstance(given, dict):
            dom = {v: tuple(float(x) for x in given.get(v, [0.0, 1.0])) for v in nn.inputs}
        else:
            dom = {v: tuple(float(x) for x in given) for v in nn.inputs}
        bad = [v for v, (lo, hi) in dom.items() if lo > hi]
        if bad:
            raise ValueError('the valid inputs of %s are empty' % ', '.join('%s [%g, %g]' % (v, *dom[v]) for v in bad))
        eps = float(opts.get('epsilon', 0.1))
        given = opts.get('center') or {}
        center = {v: float(given.get(v, sum(dom[v]) / 2)) for v in nn.inputs}
        ranges = {v: (max(dom[v][0], c - eps), min(dom[v][1], c + eps)) for v, c in center.items()}
        empty = [v for v, (a, b) in ranges.items() if a > b]
        if empty:
            raise ValueError('the input box is empty: the point is outside the valid inputs of %s' %
                             ', '.join('%s [%g, %g]' % (v, *dom[v]) for v in empty))
    keys = [k for k in opts.get('domains', ['box', 'symbolic', 'deeppoly']) if k in MAKE] or ['deeppoly']
    sampling = bool(opts.get('sampling', True))
    nsamples = max(0, min(int(opts.get('samples', 300)), 5000))

    # the concrete network: the point, the corners of the box, random points of the box
    cpre, cpost = _forward(nn, center)
    c = _argmax(nn, cpost)
    cls = nn.outputs[c]
    rng = random.Random(0)
    points = []
    if sampling and len(nn.inputs) <= 10:
        points += [dict(zip(nn.inputs, corner)) for corner in itertools.product(*(ranges[v] for v in nn.inputs))]
    if sampling:
        points += [{v: rng.uniform(*ranges[v]) for v in nn.inputs} for _ in range(nsamples)]
    smin, smax = {}, {}
    pmin, pmax = {}, {}
    mmin, mmax = {}, {}
    shown = []
    counterexample = None
    for k, x in enumerate([center] + points):
        pre, post = _forward(nn, x)
        for v in pre:
            smin[v] = min(smin.get(v, pre[v]), pre[v])
            smax[v] = max(smax.get(v, pre[v]), pre[v])
            pmin[v] = min(pmin.get(v, post[v]), post[v])
            pmax[v] = max(pmax.get(v, post[v]), post[v])
        for o in nn.outputs:
            if o != cls:
                m = post[cls] - post[o]
                mmin[o] = min(mmin.get(o, m), m)
                mmax[o] = max(mmax.get(o, m), m)
        if k <= 150:
            shown.append({'x': {v: _num(x[v]) for v in nn.inputs},
                          'pre': {v: _num(pre[v]) for v in pre}, 'post': {v: _num(post[v]) for v in post}})
        if counterexample is None and any(post[o] > post[cls] for o in nn.outputs if o != cls):
            j = _argmax(nn, post)
            counterexample = {'x': {v: _num(x[v]) for v in nn.inputs}, 'class': j, 'output': nn.outputs[j],
                              'y': {o: _num(post[o]) for o in nn.outputs}}

    # the abstract network: one run per domain
    out = io.StringIO()
    results = {}
    with contextlib.redirect_stdout(out):
        for key in keys:
            aff, act, final = _run(nn, key, ranges)
            found = final.outcome(nn.outputs)
            verdict = 'INFEASIBLE' if found == '⊥' else 'VERIFIED' if found == cls else 'UNKNOWN'
            pre, post, flag, stored = {}, {}, {}, {}
            for i, layer in enumerate(nn.layers):
                for v in layer:
                    pre[v] = [_num(x) for x in aff[i].bounds[v]]
                    if act[i] is not None:
                        post[v] = [_num(x) for x in act[i].bounds[v]]
                        flag[v] = act[i].flags.get(v)
                    stored[v] = _stored(aff[i], act[i], v)
            margins = {o: [_num(x) for x in _margin(final, cls, o)] for o in nn.outputs if o != cls}
            results[key] = {'label': LABELS[key], 'verdict': verdict, 'pre': pre, 'post': post,
                            'flag': flag, 'stored': stored, 'margins': margins}

    # plots of the input space (one or two inputs) and of the output space (two outputs)
    plots = {}
    n = len(nn.inputs)
    if n == 2:
        N = 60
        a, b = nn.inputs
        grid = []
        for r in range(N):
            row = []
            yv = dom[b][0] + (dom[b][1] - dom[b][0]) * (r + 0.5) / N
            for q in range(N):
                xv = dom[a][0] + (dom[a][1] - dom[a][0]) * (q + 0.5) / N
                row.append(_argmax(nn, _forward(nn, {a: xv, b: yv})[1]))
            grid.append(row)
        plots['input2'] = {'grid': grid, 'n': N}
    elif n == 1:
        (a,) = nn.inputs
        xs = [dom[a][0] + (dom[a][1] - dom[a][0]) * t / 200 for t in range(201)]
        plots['input1'] = {'x': [_num(x) for x in xs],
                           'y': {o: [_num(_forward(nn, {a: x})[1][o]) for x in xs] for o in nn.outputs}}

    return json.dumps({
        'inputs': nn.inputs, 'outputs': nn.outputs,
        'layers': [{'vars': list(layer), 'eqs': {v: _expr(rhs) for v, rhs in layer.items()}} for layer in nn.layers],
        'mode': mode, 'box': {v: list(d) for v, d in dom.items()}, 'epsilon': eps, 'center': center, 'ranges': {v: list(r) for v, r in ranges.items()},
        'cls': c, 'clsvar': cls,
        'concrete': {'pre': {v: _num(x) for v, x in cpre.items()}, 'post': {v: _num(x) for v, x in cpost.items()},
                     'smin': {v: _num(x) for v, x in smin.items()}, 'smax': {v: _num(x) for v, x in smax.items()},
                     'pmin': {v: _num(x) for v, x in pmin.items()}, 'pmax': {v: _num(x) for v, x in pmax.items()},
                     'mmin': {o: _num(x) for o, x in mmin.items()}, 'mmax': {o: _num(x) for o, x in mmax.items()},
                     'sampled': sampling, 'count': 1 + len(points), 'shown': shown, 'counterexample': counterexample},
        'domains': keys, 'results': results, 'plots': plots,
    })


# ---------------------------------------------------------------- the page

def _examples():
    models = MODELS
    examples = []
    hand = os.path.join(models, 'handcrafted')
    # the default input box of some examples (defaults.json)
    try:
        with open(os.path.join(hand, 'defaults.json'), encoding='utf-8') as f:
            defaults = json.load(f)
    except (OSError, ValueError):
        defaults = {}
    for name in sorted(os.listdir(hand)) if os.path.isdir(hand) else []:
        if name.endswith('.py') and name != 'sigmoid.py':
            with open(os.path.join(hand, name), encoding='utf-8') as f:
                ex = {'name': name[:-3], 'source': f.read()}
            if isinstance(defaults.get(ex['name']), dict):
                ex['defaults'] = defaults[ex['name']]
            examples.append(ex)
    bcw = os.path.join(models, 'bcw')
    if os.path.exists(os.path.join(bcw, 'model.py')):
        with open(os.path.join(bcw, 'model.py'), encoding='utf-8') as f:
            ex = {'name': 'bcw (breast cancer)', 'source': f.read()}
        try:
            with open(os.path.join(bcw, 'bcw_Xtest.csv'), encoding='utf-8') as f:
                ex['rows'] = [[float(x) for x in r] for r in csv.reader(f) if r]
            with open(os.path.join(bcw, 'bcw_ytest.csv'), encoding='utf-8') as f:
                ex['labels'] = [int(float(r[0])) for r in csv.reader(f) if r]
        except OSError:
            pass
        examples.append(ex)
    return examples


def _stamp():
    """When each Python file of the package was last modified."""
    stamp = {}
    for root, _, files in os.walk(HERE):
        for name in files:
            if name.endswith('.py'):
                path = os.path.join(root, name)
                stamp[path] = os.path.getmtime(path)
    return stamp


# the page is read again at each request, the Python code only at start: if the
# code changed since, the page says the interface must be restarted
_STARTED = _stamp()


def page():
    """The page of the interface (gui.html), with the example networks embedded."""
    with open(os.path.join(HERE, 'gui.html'), encoding='utf-8') as f:
        text = f.read()
    text = text.replace('/*EXAMPLES*/[]', json.dumps(_examples()).replace('</', '<\\/'), 1)
    now = _stamp()
    changed = sorted(os.path.relpath(p, HERE) for p in set(now) | set(_STARTED) if now.get(p) != _STARTED.get(p))
    if changed:
        text = text.replace('<div class="app">', '<div role="alert" style="padding: 8px 14px; background: #b42318; color: #fff; '
                            'font: 14px system-ui, sans-serif">The Python code changed since this interface was started (%s): '
                            'the analysis still runs the old code. Stop it (Ctrl+C) and start it again.</div>\n'
                            '<div class="app">' % ', '.join(changed), 1)
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<style>body { margin: 0; } [hidden] { display: none !important; }</style>\n'
            + text.replace('<div class="app">', '</head>\n<body>\n<div class="app">', 1) + '\n</body>\n</html>\n')
