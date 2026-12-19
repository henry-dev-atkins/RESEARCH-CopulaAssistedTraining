# Copula-Assisted Training (CAT)
An idea I had and have worked on on and off for a while. 

The *basic idea*: by treating each parameter in a model as a time-series parameter, we can train the model with sparse updates, and at each step infer the missing updates with a model.
For intuitiion: imagine dropout but use a conditional estimator to infer what the missing ones are.  
When the time-series model is cheaper than the backpropegation, we cheapen the training process.

I break it up into three independent modules:

| Choice | Question | Example |
| --- | --- | --- |
| [Selector](code/src/cat/selectors/) | Which gradients will we compute? | Choose whole rows of a weight matrix so the backward pass can skip work. |
| [Distribution](code/src/cat/distributions/) | How do the gradients vary together? | Fit a joint Gaussian, or use a copula to model dependence separately from each coordinate’s distribution. |
| [Estimator](code/src/cat/estimators/) | How will we predict the missing entries? | Use a low-rank approximation to compute a conditional mean. |

Some people have explored the problem before (see document/Related Work section!) but this solution appears novel.

[**Interactive walkthrough**](basic_idea.html) · [Read the workbook](CAT_WorkBook_doc.pdf) · [Try a CPU example](nanochat/README.md#run-a-small-example)

## One training step

![A schematic of CAT using an SVD decomposition on a covarience matrix to model a Gaussian Copula with Gaussian marginals (MultiVariiate Normal).](document/figures/readme-schematic.png)

![Worked example. The first and third gradients are 0.8 and −0.4. An illustrative fitted rule predicts the second as half the first plus a quarter of the third, giving 0.3. The optimiser receives 0.8, 0.3 and −0.4.](document/figures/cat-step.svg)

# Explore the project

| Section | What to look for |
| --- | --- |
| [**code**](code/) | Follow a [handwritten-digit experiment](code/basic_idea.ipynb), trace a CAT step in PyTorch, or browse the [saved figures](code/plots/). |
| [**nanochat**](nanochat/) | Try the same idea in a separate GPT implementation. The [WikiText-2 report guide](nanochat/docs/VALIDATION.md) distinguishes layer selection from gradient prediction. |
| [**document**](document/) | Start with Algorithm 1 on page 22 of the workbook. The [reading guide](document/README.md) maps the equations, assumptions and experiments to their LaTeX sources. |

# Current State
Work In Progress. 

A lot of notes, and to do's. 
The walkthrough compares validation accuracy at a given CPU time or estimated arithmetic cost. For a first comparison, open §4.1 and follow **Dense**, **Zero** and the **low-rank estimator** at the same budget. The GPU experiments have their own settings and timing conventions.

I’m sharing this as a working research project. Feedback on the examples, assumptions and ways to reproduce the experiments is welcome.


# AI Usage
Everywhere. 
My idea, my initial mathematics, generally AI's code.
It's not *Slop*, but AI was used extensively. 
I built this and used it to learn/practice/exploit clanker-coders.

# Story of the project:
This was rejected from ICML 25 and NeurIPS 26. 
These seem to be losing respect, and so until an attainable (for an alone independent researcher) or an alternative is made, I'm making the full research process available. 

The main difficulty of the project is implementing sparse ops on the GPU, because the maths works out pretty clearly, a dense-then-mask gives us a solid *does this break accuracy* answer, but reaslising the cost is a pain. 
Because of this, code wise, v0 is mostly code-by-hand, as is v1, but v3 is basically entirely AI/agent derived from my SPEC.
Take from that what you like. 

# License
Use as you like, please cite me. 
If anyone is looking for a colab, or is interested in this, please reach out. 
