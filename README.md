# AI4AI

Abstract interpretation of neural networks: bound propagation and local
robustness verification with the Box (interval), Symbolic, DeepPoly and
Symbolic × DeepPoly domains.

## Layout

    ai4ai/
      abstract_domains/   Box, Symbolic, DeepPoly, product
      engine/verify.py    bound propagation and verification
      frontend/           network representation (Mirror) and readers: Python, Keras, ONNX
      demo.py             command-line demo
      gui.py, web.py, gui.html   graphical interface
    models/               example networks and datasets (handcrafted, bcw, mnist)

## Usage

Python 3.10 or later. From this folder:

    python3 -m ai4ai.demo [options]      # see --help
    python3 -m ai4ai.gui                 # graphical interface

or, after `pip install -e .` (add `".[all]"` for keras, onnx and pandas), the
commands `ai4ai-demo` and `ai4ai-gui`. The models are read from `models/` in
this folder, so an editable install is the one to use.

## Graphical interface

A local web interface for teaching local robustness verification, in the style
of the PyFuncTion and Pollicino interfaces. It needs only the standard library:
`colorama` is replaced by a stand-in if it is missing, and keras, onnx and
pandas are not used.

    python3 -m ai4ai.gui [--port 8767] [--no-browser]

### What it shows

- **Network graph**: layers in columns, one node per neuron. Edges are coloured
  by the sign of the weight, and their width is the size of the weight. Each
  hidden neuron shows its pre-activation and post-activation bounds, one bar per
  domain: green active, grey inactive, orange unstable. Above the bars, a black
  line is the actual range of the samples and ● is the value at the point.
  Drag to pan, scroll to zoom. Layers with more than 12 neurons switch to compact
  nodes.
- **Input box**, given in one of two ways:
  - *point ± ε*: a point and ε; each input ranges over [cᵢ − ε, cᵢ + ε], cut
    to the valid inputs (by default [0, 1]). The table shows the box analyzed.
  - *ranges*: the range of each input, given directly; the point (the centre
    of the box) only gives the class to keep.
  Switching keeps the same box. A test row (bcw) switches back to point ± ε.
  Some examples have their own default box, in `models/handcrafted/defaults.json`:
  mpri3 is the point 0 ± 1 within [−1, 1], mpri5 has the ranges [0, 1] and
  [−1, 1]. The others start from the point 0.5 ± 0.5 within [0, 1].
- **Replay**: input box, then each affine layer and each ReLU, then the check.
  Use ◀ ▶, the slider, space to play, Home and End.
- **Neuron details**: a table of bounds per domain, the ReLU relaxation plot
  (Box and Symbolic rectangles, the DeepPoly triangle, the samples), and what
  each domain stores (symbolic expressions, DeepPoly lower and upper bounds over
  the previous layer and over the inputs).
- **Robustness check**: the bounds of `y_c − y_j` per domain against the sampled
  range, a counterexample from sampling if there is one, the input space (1 or
  2 inputs) and the output space (2 outputs).

The analysis is the one of `ai4ai.engine.verify.bound`, with the domains of
`ai4ai/abstract_domains/` unchanged; `ai4ai/web.py` copies the state after each step.

### Links to a view

The URL hash selects the example, ε (or the ranges of the inputs), the domains,
the neuron and the step, e.g.

    http://127.0.0.1:8767/#ex=mpri2&eps=0.5&sel=x31
    http://127.0.0.1:8767/#ex=toy&eps=0.2&domains=box,deeppoly&step=4
    http://127.0.0.1:8767/#ex=mpri2&eps=0.5&sampling=0
    http://127.0.0.1:8767/#ex=mpri1&ranges=x00:0:0.5,x01:0.2:1

### Not yet

- MNIST (needs onnx; the 784 inputs should be drawn as a 28×28 image).
- Folding large layers (top-k neurons plus "… n more").
- Sigmoid networks: `engine.verify.bound` only propagates through ReLUs.
