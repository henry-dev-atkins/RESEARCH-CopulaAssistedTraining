# Copula-Assisted Training (CAT)
An idea I had and have worked on on and off for a while. 

The *basic idea*: by treating each parameter in a model as a time-series parameter, we can sparsify model training and infer the rest with a model. 
When the time-series model is cheaper than the backpropegation, we cheapen the training process.
The time-series model can't be expensive, and so it shoudl be statistical.
I generalise and use Copulae to model the joint distribution, and further generalise to:
- Selection,
- Distribution,
- Estimator.

Some people have explored the problem before (see document/Related Work section!) but this solution appears novel.

[**Interactive walkthrough**](basic_idea.html) · [Read the workbook](CAT_WorkBook_doc.pdf) · [Try a CPU example](nanochat/README.md#run-a-small-example)

On GitHub, download the HTML file and open it in a browser. In §2.2, switch between **Last layer** and **Earliest 4 weights** to see how the choice changes the work required.

## One training step

Suppose we compute the first and third entries of a gradient. How would we fill in the second?

![Worked example. The first and third gradients are 0.8 and −0.4. An illustrative fitted rule predicts the second as half the first plus a quarter of the third, giving 0.3. The optimiser receives 0.8, 0.3 and −0.4.](document/figures/cat-step.svg)

This illustration adds numbers to the [workbook’s three-coordinate example](document/README.md#start-with-one-step). The two exact entries stay unchanged. Only exact observations update the statistical model, so it never trains on its own predictions.

Three choices define a CAT experiment.

| Choice | Question | Example |
| --- | --- | --- |
| [Selector](code/src/cat/selectors/) | Which gradients will we compute? | Choose whole rows of a weight matrix so the backward pass can skip work. |
| [Distribution](code/src/cat/distributions/) | How do the gradients vary together? | Fit a joint Gaussian, or use a copula to model dependence separately from each coordinate’s distribution. |
| [Estimator](code/src/cat/estimators/) | How will we predict the missing entries? | Use a low-rank approximation to compute a conditional mean. |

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

**Henry Atkins** · I developed the idea and initial mathematics. I used AI extensively for the implementation and to help write the LaTeX. See the [nanochat credits](nanochat/docs/PROVENANCE.md) for the upstream work.




# AI Usage
Everywhere. 
My idea, my initial mathematics, generally AI's code.
It's not *Slop*, but AI was used extensively. 
I built this and used it to learn/practice/exploit clanker-coders.

